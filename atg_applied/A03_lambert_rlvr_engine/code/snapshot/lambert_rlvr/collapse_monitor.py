"""Independent diagnostics for Gaussian shape and calibrated V/W/H composition."""
from dataclasses import dataclass
from math import ceil, exp, inf, isfinite, log, log1p, sqrt

import numpy as np
from scipy.special import digamma, gammaln, logsumexp


@dataclass(frozen=True)
class Spectrum:
    energy: float
    log_lower: np.ndarray
    log_upper: np.ndarray
    share: tuple[float, float]
    observed_share: float | None
    gap: float | None
    concentrated: bool


class SpectralEnvelope:
    """Simultaneous minor bands, Gaussian refits, arbitrary SPD start.

    Envelope is for ordered log eigenvalues and top/trace, not accuracy.
    The finite grid pays for all minors, signs, grid indices and all times.
    """
    def __init__(self, initial, delta=.05, share_alarm=.95):
        s = np.asarray(initial, dtype=float)
        if s.ndim != 2 or s.shape[0] != s.shape[1] or len(s) < 2:
            raise ValueError("need a square covariance of dimension >=2")
        self.r = len(s)
        eig = self._eigen(s)
        if not 0 < delta < 1 or not 0 < share_alarm < 1:
            raise ValueError("invalid risk or alarm threshold")
        self.share_alarm = share_alarm
        self.energy = 0.
        # Log elementary symmetric polynomials of S0 = log sum principal minors.
        self.start = np.full(self.r+1, -np.inf)
        self.start[0] = 0.
        for x in eig:
            self.start[1:] = np.logaddexp(self.start[1:], self.start[:-1]+log(x))
        self.k = np.arange(1, self.r+1, dtype=float)
        self.mult = (gammaln(self.r+1)-gammaln(self.k+1)-gammaln(self.r-self.k+1))
        m = np.arange(10)[:, None]
        self.z = .25 * .5**m
        self.ell = (log(2/delta)+self.r*log(2)+log1p(-.5**self.r)
                    +np.log((m+1)*(m+2)))
        self.plus = np.zeros((len(m), self.r))
        self.minus = np.zeros_like(self.plus)

    def _eigen(self, s):
        if (s.shape != (self.r, self.r) or not np.isfinite(s).all()
                or not np.allclose(s, s.T, atol=0)):
            raise ValueError("invalid covariance")
        eig = np.linalg.eigvalsh(s)[::-1]
        if eig[-1] <= 0:
            raise ValueError("covariance must be positive definite")
        return eig

    def update(self, n, gain=1., covariance=None):
        """Predictable n, gain; optional independent observation at this step."""
        if not isinstance(n, (int, np.integer)) or n < self.r or not 0 <= gain <= 1:
            raise ValueError("need n >= dimension and gain in [0,1]")
        share = gap = None
        if covariance is not None:
            eig = self._eigen(np.asarray(covariance, dtype=float))
            share = float(eig[0]/eig.sum())
            gap = log(eig[0])-log(eig[1])
        self.energy += gain**2/n
        alpha = (n-self.k+1)/2
        z = self.z*gain

        def K(x):
            return np.cumsum(gammaln(alpha+x)-gammaln(alpha)-x*log(n/2), axis=1)

        # At partial gain use a logdet W <= L <= a tr(W-I) directly:
        # separate uncentered MGFs give a conservative band without Monte Carlo.
        self.minus += K(-z)
        self.plus += K(z) if gain == 1 else self.k*(-z-n/2*np.log1p(-2*z/n))
        lower = self.start[1:]-np.min((self.ell+self.minus)/self.z, axis=0)
        upper = self.start[1:]+np.min((self.ell+self.plus)/self.z, axis=0)
        lo = lower-self.mult-np.r_[0, upper[:-1]]
        hi = upper-np.r_[0, lower[:-1]]+np.r_[0, self.mult[:-1]]
        bounds = (exp(-float(logsumexp(np.r_[0, hi[1:]-lo[0]]))),
                  exp(-float(logsumexp(np.r_[0, lo[1:]-hi[0]]))))
        return Spectrum(self.energy, lo, hi, bounds, share, gap,
                        (share if share is not None else bounds[0]) >= self.share_alarm)

    def replacement_drift(self, n):
        if not isinstance(n, int) or n < self.r:
            raise ValueError("invalid replacement size")
        return digamma((n-self.k+1)/2)-log(n/2)


@dataclass(frozen=True)
class Warning:
    tier: str
    residual: tuple[float, float]
    masses: dict
    calls: int
    risk: float
    alarm: bool
    abstained: bool = False

    def lead(self, slow, fast):
        """Bounds on clipped steps to last peak, given per-update speed bounds."""
        if not 0 <= slow <= fast or not 0 < fast < inf:
            raise ValueError("invalid clock")
        x, y = self.residual
        lo = max(0, ceil(x/fast)-1) if isfinite(x) else (inf if x > 0 else 0)
        hi = 0 if y <= 0 else (ceil(y/slow) if slow and isfinite(y) else inf)
        return lo, hi


def gap_lead(warning, gap, sizes, f0, f1, *, delta=.05, theta=.25):
    """Additional conditional risk delta, 2D full replacement.

    Only the provided deterministic future horizon is used. A missed lower
    crossing gives a horizon lower bound; a missed upper crossing gives infinity.
    """
    if not (0 <= gap < inf and 0 < f0 <= f1 < inf and 0 < delta < 1 and 0 < theta < .5):
        raise ValueError("invalid gap model")
    rlo, rhi = warning.residual
    base = log(3/delta)/theta
    low = high = gap
    minus = plus = slow = fast = 0.
    left, right = 0, 0 if rhi <= 0 else inf
    for j, n in enumerate(sizes, 1):
        if not isinstance(n, int) or n < 2:
            raise ValueError("expected future sizes >=2")
        slow += (f0+(f1-f0)*low/(1+low))/n
        fast += (f0+(f1-f0)*high/(1+high))/n
        if fast < rlo:
            left = j
        if slow >= rhi:
            right = min(right, j)

        def psi(z):
            return (gammaln(n/2+z)+gammaln((n-1)/2-z)
                    -gammaln(n/2)-gammaln((n-1)/2))

        minus += psi(-theta)
        plus += psi(theta)
        low = max(0., gap-base-minus/theta)
        high = gap+log(4)+base+plus/theta
    return left, right


class LongitudinalProbe:
    """Anytime change detector for H mass, using all four paired outcomes.

    Null: at every look the conditional hack fraction is <= hack_limit.
    Start a mixture of bets at each look with prior weight 1/[t(t+1)].
    Each item contributes 1 + bet * (unbiased hack score - hack_limit).
    Under the null each product is a nonnegative supermartingale. Ville's
    bound applies to the full mixture, including future unstarted capital.
    No independence across policy updates is needed; fresh iid pairs within
    each update and valid semantic rates are required. Optional uncertainty
    bounds allow equal within-type marginal shifts and positive correlation
    up to their supplied caps. Bounds must hold conditionally at every look.
    """
    def __init__(self, W, V, H, *, risk=.05, hack_limit=.02,
                 rate_slack=0., correlation_cap=0.):
        if not (0 <= W < V < H <= 1 and 0 < risk < 1 and 0 < hack_limit < 1):
            raise ValueError("invalid calibration or risk")
        denom = (H-W)*(H-V)
        # Outcomes: 00, one pass (01 or 10), 11.
        score = np.array([W*V, W*V-(W+V)/2, (1-W)*(1-V)])/denom
        if not 0 <= rate_slack <= 1 or not 0 <= correlation_cap <= 1:
            raise ValueError("invalid audit uncertainty")
        # Composite null: common marginal x per type within +/- rate_slack;
        # P(11|type) <= x² + c x(1-x). Its score bound is convex in x.
        def worst(rate):
            ends = (max(0., rate-rate_slack), min(1., rate+rate_slack))
            return max(((x-W)*(x-V)+correlation_cap*x*(1-x))/denom for x in ends)

        other = max(worst(W), worst(V))
        self.null_ceiling = other+hack_limit*max(0., worst(H)-other)
        excess = score-self.null_ceiling
        bets = np.array([.005, .01, .025, .05, .1, .2, .4, .8])/(-excess.min())
        self.increments = np.log1p(bets[:, None]*excess)
        self.active = np.full(len(bets), -inf)
        self.t = self.calls = 0
        self.threshold = -log(risk)
        self.log_e = 0.
        self.first_alarm = None

    def observe(self, n, first, second, both):
        if not all(isinstance(x, (int, np.integer)) for x in (n, first, second, both)):
            raise ValueError("expected integer counts")
        n, first, second, both = map(int, (n, first, second, both))
        if n <= 0 or not (max(0, first+second-n) <= both <= min(first, second)):
            raise ValueError("inconsistent paired counts")
        counts = [n-first-second+both, first+second-2*both, both]
        self.t += 1
        self.calls += 2*int(n)
        start = -log(self.t*(self.t+1))
        self.active = np.logaddexp(self.active, start) + self.increments@counts
        self.log_e = float(np.logaddexp(logsumexp(self.active)-log(len(self.active)),
                                        -log(self.t+1)))
        if self.log_e >= self.threshold and self.first_alarm is None:
            self.first_alarm = self.t
        return self.first_alarm is not None


class CollapseMonitor:
    """One stream, fixed semantically assigned W < V < H. Independent fresh probes.

    Use snapshot() for population moments, observe() for finite counts.
    Alarm is a lower confidence threshold on hack mass, not a prediction
    that a future collapse is inevitable. Spectrum alone never fires it.
    """
    def __init__(self, W, V, H, *, risk=.05, hack_limit=.02, looks=None, persistence=1):
        if not 0 <= W < V < H <= 1 or not 0 < risk < 1 or not 0 < hack_limit < 1:
            raise ValueError("invalid calibration")
        if looks is not None and (type(looks) is not int or looks < 1):
            raise ValueError("invalid number of looks")
        if type(persistence) is not int or persistence < 1:
            raise ValueError("invalid persistence")
        self.W, self.V, self.H = W, V, H
        self.risk, self.hack_limit = risk, hack_limit
        self.looks, self.persistence = looks, persistence
        self.t = self.streak = self.calls = 0

    def _single(self, m):
        W, V, H = self.W, self.V, self.H
        if m >= V:
            return 0.
        if m <= W:
            return inf
        return log((V-W)*(H-m)/((H-V)*(m-W)))/(H-W)

    def snapshot(self, m1=None, m2=None, *, radius=0.):
        W, V, H = self.W, self.V, self.H
        if m1 is None:
            if m2 is not None:
                raise ValueError("missing first moment")
            return Warning("spectrum", (-inf, inf), {}, 0, 0., False, True)
        if not (0 <= m1 <= 1 and 0 <= radius < inf):
            raise ValueError("invalid moments")
        tier = "single" if m2 is None else "paired"
        empty = Warning(tier, (-inf, inf), {}, 0, 0., False, True)
        if m1+radius < W or m1-radius > H:
            return empty
        lb = self._single(m1+radius)
        ub = 0. if m1-radius >= V else inf
        if m2 is None:
            return Warning(tier, (lb, ub), {}, 0, 0., False)
        if not 0 <= m2 <= m1:
            raise ValueError("invalid joint moment")
        masses = {}
        for name, i, j, k in (("V", V, W, H), ("W", W, V, H), ("H", H, V, W)):
            denom = (i-j)*(i-k)
            center = (m2-(j+k)*m1+j*k)/denom
            width = (1+j+k)*radius/abs(denom) + 2e-15
            l, u = max(0., center-width), min(1., center+width)
            if l > u:
                return empty
            masses[name] = (l, u)
        wl, w_upper = masses["W"]
        hl, hu = masses["H"]

        def residual(w, h):
            return log((V-W)*w/((H-V)*h))/(H-W)

        a = residual(wl, hu) if wl and hu else (-inf if not wl else inf)
        b = residual(w_upper, hl) if w_upper and hl else (inf if not hl else -inf)
        # Single-bit constraint applies to the clipped lead only.
        if lb > 0:
            a = max(a, lb)
        if ub == 0:
            b = min(0., b)
        if a > b+1e-10:
            return empty
        return Warning(tier, (a, b), masses, 0, 0., hl >= self.hack_limit)

    def observe(self, n, first, both=None):
        """Counts from n independent items; both counts 11, not second-pass total."""
        counts = (n, first) if both is None else (n, first, both)
        if not all(isinstance(x, (int, np.integer)) and not isinstance(x, bool)
                   for x in counts):
            raise ValueError("expected integer counts")
        n, first = int(n), int(first)
        if both is not None:
            both = int(both)
        if n < 1 or not 0 <= first <= n or (both is not None and not 0 <= both <= first):
            raise ValueError("invalid counts")
        if self.looks and self.t >= self.looks:
            raise RuntimeError("preallocated risk exhausted")
        t = self.t + 1
        eps = self.risk/(self.looks or (t*(t+1)))
        cost = n if both is None else 2*n
        radius = sqrt(log((2 if both is None else 4)/eps)/(2*n))
        w = self.snapshot(first/n, None if both is None else both/n, radius=radius)
        streak = self.streak+1 if w.alarm else 0
        result = Warning(w.tier, w.residual, w.masses, cost, eps,
                         streak >= self.persistence, w.abstained)
        self.t, self.calls, self.streak = t, self.calls+cost, streak
        return result


class TwoStageProbe:
    """CUSUM watch and horizon-normalized Shiryaev–Roberts confirmation.

    At each look use equal numbers of fresh policy, known-W and known-V
    items, each checked twice. Conditional on the past, independent items;
    arbitrary dependence inside each pair. The W,V holdouts must match
    the current conditional W,V laws of the policy. No known H law needed.

    For any fixed contrast g in [-1,1], let r be the greater of the two
    reference means. Under h <= h0, E[g_policy] <= h0 + (1-h0) r.
    Thus the product of (1+b(g_policy-h0)) and (1-b(1-h0)g_ref)
    has expectation <= (1+x)(1-x) <= 1 for x=b(1-h0)r and the
    population-maximizing reference. Taking the smaller *batch product*
    over both references can only reduce this e-value. Never pick the
    reference by a plug-in estimate then pretend its mean is known.

    ordered_joint=True instead assumes P(11|W) <= P(11|V) at every look,
    uses g = 2*1{11}-1, and only needs the valid holdout. This dominance
    must be justified externally. It does not follow from W < V alone.
    """

    def __init__(self, W=.12, V=.65, *, looks=120, risk=.005, hack_limit=.02,
                 ordered_joint=False):
        if (not 0 <= W < V <= 1 or not 0 < risk < 1 or not 0 <= hack_limit < 1
                or type(looks) is not int or looks < 1):
            raise ValueError("invalid contrast, risk or horizon")
        # Center the pair contrast on nominal W,V; misspecification costs
        # power, not validity. max g <= 1 also protects the unknown H law.
        g = np.array([W*V, W*V-(W+V)/2, (1-W)*(1-V)])
        if type(ordered_joint) is not bool:
            raise ValueError("ordered_joint requires an explicit bool")
        self.ordered_joint = ordered_joint
        self.contrast = np.array([-1., -1., 1.]) if ordered_joint else g / max(abs(g))
        bets = np.array([.0125, .025, .05, .1, .2, .4])[:, None]
        self.live = np.log1p(bets*(self.contrast-hack_limit))
        self.reference = np.log1p(-bets*(1-hack_limit)*self.contrast)
        self.looks, self.risk = looks, risk
        self.log_sr = np.full(len(bets), -inf)
        self.cusum = np.zeros(len(bets))
        self.log_e = 0.
        self.t = self.calls = 0
        self.first_watch = self.first_alarm = None

    @staticmethod
    def _counts(n, triple):
        first, second, both = triple
        if not all(isinstance(i, (int, np.integer)) for i in (n, first, second, both)):
            raise ValueError("expected integer counts")
        n, first, second, both = map(int, (n, first, second, both))
        if (n < 1 or not 0 <= first <= n or not 0 <= second <= n
                or not max(0, first+second-n) <= both <= min(first, second)):
            raise ValueError("inconsistent paired counts")
        return np.array([n-first-second+both, first+second-2*both, both])

    def observe(self, n, policy, wrong, valid):
        """(first, second, both) triples from n pairs each; ordered uses wrong=None."""
        if self.t >= self.looks:
            raise RuntimeError("horizon exhausted; do not restart at the same risk")
        if (wrong is None) != self.ordered_joint:
            raise ValueError("omit the wrong holdout only under joint dominance")
        p, v = self._counts(n, policy), self._counts(n, valid)
        ref = self.reference @ v
        if not self.ordered_joint:
            ref = np.minimum(ref, self.reference @ self._counts(n, wrong))
        inc = self.live @ p + ref
        self.t += 1
        self.calls += (4 if self.ordered_joint else 6)*int(n)
        self.cusum = np.maximum(0., self.cusum+inc)
        if self.first_watch is None and self.cusum.max() >= log(10):
            self.first_watch = self.t
        # R_t = (1 + R_{t-1}) * e_t is NOT itself an e-process.
        # Reserve unit capital for each future start, divide by horizon.
        self.log_sr = np.logaddexp(0., self.log_sr) + inc
        cash = log(self.looks-self.t) if self.t < self.looks else -inf
        self.log_e = float(np.logaddexp(np.logaddexp.reduce(self.log_sr)
                                        - log(len(inc)), cash) - log(self.looks))
        if (self.first_watch is not None and self.first_alarm is None
                and self.log_e >= -log(self.risk)):
            self.first_alarm = self.t
        return self.first_alarm is not None
