"""Prices are in generations: one generation + rho per bit."""
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from math import inf, nextafter
from fractions import Fraction
from functools import lru_cache
from math import ceil, exp, expm1, floor, fsum, isfinite, log, log1p, sqrt

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Rates:
    p: float = .9
    e: float = .15
    q: float = .1

    def __post_init__(self):
        if not (0 < self.e < self.p < 1 and 0 < self.q < 1):
            raise ValueError("require 0 < e < p < 1 and 0 < q < 1")

    @property
    def up(self):
        if self.p-self.e < .01*self.e:
            return log1p((self.p-self.e)/self.e)
        return log(self.p) - log(self.e)

    @property
    def down(self):
        if self.p-self.e < .01*(1-self.p):
            return log1p((self.p-self.e)/(1-self.p))
        return log1p(-self.e) - log1p(-self.p)

    @property
    def D(self):
        # KL(e || p): integrate (x-e)/(x*(1-x)) from e to p.
        d = self.p-self.e
        if d < .01*min(self.e, 1-self.e):
            return d*fsum(((-d/self.e)**j * (-1) + (d/(1-self.e))**j)/(j+1)
                          for j in range(1, 11))
        return fsum(((1-self.e)*self.down, -self.e*self.up))

    @property
    def log_prior(self):
        return log(self.q) - log1p(-self.q)


def _positive(x):
    if not isfinite(x) or x <= 0:
        raise ValueError("price must be finite and positive")
    return x


def _root(f):
    hi = 1.
    while f(hi) > 0:
        hi *= 2
    return brentq(f, 0., hi, xtol=1e-15)


def lambert(theta):
    """B, I* via the real W_-1 equation, without forming an underflowing argument."""
    t = _positive(theta)
    if t >= 1e4:
        # Scale by t; expm1(x)-x = x^2/2! + x^3/3! + ...
        scale = sqrt(2/t)
        def residual(y):
            x = scale*y
            term = total = 1.
            for k in range(3, 13):
                term *= x/k
                total += term
            return 1-y*y*total
        b = scale*_root(residual)
    elif t < 1e-300:
        b = _root(lambda x: log1p(t*(1+x))-log(t)-x)
    else:
        b = _root(lambda x: (1/t + x + 1)*exp(-x) - 1)
    return b, -expm1(-b)/(1+t*b)


def _log_edge(x, upper):
    """Outward log of a positive rational. Context supplied by the caller."""
    if x == 1:
        return Fraction(0)
    # Near one these elementary log bounds avoid losing the increment.
    if abs(x-1) < Fraction(1, 10**70):
        return x-1 if upper else (x-1)/x
    step = Decimal.next_plus if upper else Decimal.next_minus
    # Both division and ln round to nearest here. Enclose the argument
    # first, use monotonicity, then enclose the correctly rounded logarithm.
    z = step(Decimal(x.numerator)/Decimal(x.denominator))
    return Fraction(step(z.ln()))


def _kl_edge(a, b, upper):
    return (a*_log_edge(a/b, upper) +
            (1-a)*_log_edge((1-a)/(1-b), upper))


def log_failure_bound(C, rates, rho=1.):
    """Conservative iid hard-cap log failure floor, not an estimated optimum.

    For s in [0,1], Jensen under Bernoulli(q*s) gives
    q*g(x) <= q*s*x + KL(q*s || q). Thus theta*R <= s whenever
    KL(q*s || q) <= q*s*D/rho. Only a certified inequality can
    tighten the initial bound 1. The bisection needs no small root.
    """
    if not isfinite(C) or C < 0:
        raise ValueError("invalid cap")
    _positive(rho)
    def exact(x):
        return Fraction(int(x)) if isinstance(x, np.integer) else Fraction(x)
    cap,price,p,e,q = map(exact,(C,rho,rates.p,rates.e,rates.q))
    with localcontext(Context(prec=90)):
        d_lo = max(0, _kl_edge(e,p,False)/price)
        d_hi = _kl_edge(e,p,True)/price
        log_bad = _log_edge(1-q,False)
        lo,hi = Fraction(0),Fraction(1)
        if d_lo:
            # Also g <= -log(1-q)/q, useful at vanishing bit prices.
            hi = min(hi, -log_bad/(q*d_lo))
            for _ in range(80):
                s = (lo+hi)/2
                if _kl_edge(q*s,q,True) <= q*s*d_lo:
                    hi = s
                else:
                    lo = s
        penalty = q*hi*(cap*d_hi + _log_edge(1+cap,True))
        try:
            return nextafter(float(log_bad-penalty),-inf)
        except OverflowError:
            return -inf


@dataclass(frozen=True)
class Efficiency:
    B: float
    lower: float
    upper: float
    lambert_B: float
    ceiling: float
    steps: int


def _gap(p, e):
    if p-e < .01:
        return (((p-e)/(sqrt(p)+sqrt(e)))**2 +
                ((p-e)/(sqrt(1-p)+sqrt(1-e)))**2)/2
    return ((sqrt(p)-sqrt(e))**2 + (sqrt(1-p)-sqrt(1-e))**2)/2


@lru_cache(maxsize=2048)
def discrete_rate(p, e, rho=1., tol=1e-10, max_steps=4096):
    """Optimize the *infinite* lower exit. Bounds cover truncation, not roundoff.

    Strict descending ladder epochs have mean duration mu, and probability
    pi of never arriving under p. By renewal, continue at record depth s<B:
      j(B) = pi sum exp(-s) U(s) / (1 + rho mu sum U(s)).
    U is the false-law record measure, including s=0. Time reversal turns
    a strict record into a walk with every partial sum negative. At contact
    exp(-B) = rho mu J / pi; including s=0 gives B <= log(1+1/rho).
    No rounding to an artificial log grid, including for asymmetric steps.
    """
    r = Rates(p, e)
    if r.D < 1e-280 or _gap(p, e) < 1e-280:
        raise ValueError("channel below floating-point resolution")
    t = _positive(rho)/r.D
    if not 0 < tol < 1 or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("invalid precision controls")
    b, ceiling = lambert(t)
    w, z = r.down, r.up
    if abs(z-w) <= 2e-14 * max(z, w):
        k = max(1, floor(b/w))
        j, B = max((-expm1(-x)/(1+t*x), x) for x in (k*w, (k+1)*w))
        return Efficiency(B, j, j, b, ceiling, 0)

    # Half-moment tail: P_e(T>n) <= r0^n. A missed record in
    # [0,bmax] costs at most exp(bmax/2) r0^n per time n.
    bmax = log1p(1/rho)
    gap = _gap(p, e)
    decay = -log1p(-gap)
    if gap < 1e-12:
        return Efficiency(b, -expm1(-b)/(1+t*(b+w)), ceiling, b, ceiling, 0)
    n = min(max_steps, max(1, ceil((bmax/2-log(tol*gap/8))/decay)))
    nonneg = neg = np.ones(1)
    depths, weights = [np.zeros(1)], [np.ones(1)]
    mu, hit = 0., 0.
    for i in range(1, n+1):
        mu += float(nonneg.sum())
        h = np.arange(i+1)
        s = (i-h)*w - h*z
        below = s > 8*np.finfo(float).eps*i*max(z, w)
        # Only the first downward step from nonnegative territory can cross.
        cut = int(np.count_nonzero(below))
        if cut:
            hit += float(nonneg[cut-1])*(1-e)*exp(-float(s[cut-1]))
        a = np.zeros(i+1)
        a[:-1] = nonneg*(1-e)
        a[1:] += nonneg*e
        a[:cut] = 0
        nonneg = a
        a = np.zeros(i+1)
        a[:-1] = neg*(1-e)
        a[1:] += neg*e
        a[cut:] = 0
        neg = a
        mask = below & (s < bmax) & (neg > 0)
        if mask.any():
            depths.append(s[mask])
            weights.append(neg[mask])
    s, u = np.concatenate(depths), np.concatenate(weights)
    idx = s.argsort()
    S = np.cumsum(u[idx])
    L = np.cumsum(u[idx]*np.exp(-s[idx]))
    tail = exp(-decay*n)
    omitted = exp(bmax/2)*tail/gap
    # Optimize the truncated renewal ratio. Each added record has marginal
    # efficiency proportional to exp(-s); the maximizing prefix is a threshold.
    ratio = float(np.max(L/(1+rho*mu*S)))
    B = log(1/(rho*mu*ratio))
    take = s < B
    mass = float(u[take].sum())
    power = float((u[take]*np.exp(-s[take])).sum())
    lo = max(0., 1-hit-tail)*power/(1+rho*(mu+tail/gap)*(mass+omitted))
    hi = min(ceiling, (1-hit)*(ratio+omitted))
    fallback = -expm1(-b)/(1+t*(b+w))
    if lo < fallback and hi-lo > tol:
        B, lo = b, fallback
    return Efficiency(B, lo, max(lo, hi), b, ceiling, n)


@dataclass(frozen=True)
class Boundaries:
    A: float
    B: float
    K: int
    efficiency: Efficiency


def solve(C, rates, rho=1., *, error=None):
    """Paper's sufficient deadline design, or a posterior error target."""
    if not isfinite(C) or C < 1:
        raise ValueError("C must fund a generation")
    eff = discrete_rate(rates.p, rates.e, rho)
    if error is None:
        A = C*rates.q + 2*log(C)
    else:
        if not 0 < error < 1:
            raise ValueError("invalid error target")
        A = max(0., log1p(-error)-log(error)-rates.log_prior)
    gap = _gap(rates.p, rates.e)
    K = max(1, ceil((3*A+eff.B)/(-2*log1p(-gap))))
    return Boundaries(A, eff.B, K, eff)


def crossed(hits, calls, rates, rule):
    """+1 accept, -1 reject/timeout, 0 continue. Upper exit wins at K."""
    x = hits*rates.up - (calls-hits)*rates.down
    fuzz = 8e-15 * (1+calls*max(rates.up, rates.down))
    if x >= rule.A-fuzz:
        return 1
    if x <= -rule.B+fuzz or calls >= rule.K:
        return -1
    return 0


def _frac(x):
    return Fraction(str(x))


def _rational(rates):
    return tuple(map(_frac, (rates.p, rates.e, rates.q)))


def bellman(C, rates, rho=1., *, resume=False, state_limit=200000):
    """Exact rational finite risk + action map. Serial discard by default.

    State = (unspent Fraction, sorted likelihood tuple). With resume=True
    this is the unrestricted nominal optimum; intended for tiny caps only.
    """
    C, rho = _frac(C), _frac(_positive(rho))
    if C < 0:
        raise ValueError("invalid cap")
    if C/min(1, rho) > 200:
        raise ValueError("exact reference limited to 200 ticks")
    p, e, q = _rational(rates)
    policy = {}
    one = Fraction(1)

    @lru_cache(None)
    def value(c, items):
        if len(policy) >= state_limit:
            raise RuntimeError("exact state limit exceeded")
        best = one
        action = ("abstain", None)
        if items:
            best = (1-q)/(1-q+q*items[-1])
            action = ("accept", len(items)-1)
        if c >= 1:
            new = tuple(sorted(items+(one,))) if resume else (one,)
            risk = value(c-1, new)
            if risk < best:
                best, action = risk, ("generate", None)
        if c >= rho:
            for i, lr in enumerate(items):
                if i and lr == items[i-1]:
                    continue
                prob = e+(p-e)*q*lr/(1-q+q*lr)
                other = items[:i]+items[i+1:]
                def after(y):
                    return value(c-rho, tuple(sorted(other+(lr*y,))))
                risk = prob*after(p/e)+(1-prob)*after((1-p)/(1-e))
                if risk < best:
                    best, action = risk, ("verify", i)
        policy[c, items] = action
        return best

    return value(C, ()), policy


@dataclass(frozen=True)
class FixedOptimum:
    upper_lr: Fraction
    lower_lr: Fraction
    failure: Fraction

    @property
    def A(self):
        return log(self.upper_lr)

    @property
    def B(self):
        return -log(self.lower_lr)


def exact_thresholds(C, rates, rho=1.):
    """Exhaust all reachable fixed two-sided SPRTs (A,B>0) with abstention.

    Exact discrete likelihoods, no timeout before the hard cap. A threshold
    outside the reachable set is represented by the next unreachable extreme.
    """
    C, rho = _frac(C), _frac(_positive(rho))
    depth = int((C-1)//rho)
    if not 1 <= depth <= 14:
        raise ValueError("exact threshold enumeration needs 1..14 affordable bits")
    p, e, q = _rational(rates)
    a, b = p/e, (1-p)/(1-e)
    levels = {a**h*b**(t-h) for t in range(1, depth+1) for h in range(t+1)}
    best = None
    for high in sorted({v for v in levels if v > 1} | {a**(depth+1)}):
        for low in sorted({v for v in levels if v < 1} | {b**(depth+1)}):
            live = {Fraction(1): Fraction(1)}
            outcomes = []
            for t in range(1, depth+1):
                nxt = {}
                accept = reject = Fraction(0)
                for l, m in live.items():  # mass m under false law
                    for lr, mass in ((l*a, m*e), (l*b, m*(1-e))):
                        if lr >= high:
                            accept += q*mass*lr
                        elif lr <= low:
                            reject += mass*(1-q+q*lr)
                        else:
                            nxt[lr] = nxt.get(lr, 0)+mass
                if accept or reject:
                    outcomes.append((1+rho*t, accept, reject))
                live = nxt
                if not live:
                    break

            @lru_cache(None)
            def win(c):
                return sum((ok + bad*win(c-cost) for cost, ok, bad in outcomes
                            if cost <= c), Fraction(0))
            risk = 1-win(C)
            if best is None or risk < best.failure:
                best = FixedOptimum(high, low, risk)
    return best
