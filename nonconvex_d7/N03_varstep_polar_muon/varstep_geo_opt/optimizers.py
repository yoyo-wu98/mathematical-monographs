"""NumPy gradient oracles and optional deterministic objective; all calls counted."""
from dataclasses import dataclass
from fractions import Fraction
from numbers import Rational
import math
import numpy as np
from ._spectral import UnresolvedDisplacement
from .metrics import (DampedPolarMetric, IdentityMetric, KroneckerMetric, matrix,
                      fro_leq, polar, _polar_scaled, flag, dot, Scaled,
                      _public_norm, _threshold)
from .schedules import (he_jiang, _hj_degree_squared, nacc, nacc_degree,
                        _degree, _exact_scalar, count, real)


@dataclass
class Result:
    x: np.ndarray
    evaluations: int
    values: int
    solves: int
    history: list
    status: str


def _square(v):
    # Avoid overflow and *nonzero* subnormal squares. Ordinary clips retain
    # their binary64 arithmetic; extreme energy accounting uses rationals.
    if isinstance(v, Rational):
        return _threshold(v)**2
    if type(v) is not float:
        v = real(v)
    return v**2 if 1e-140 < v < 1e140 else Fraction(v)**2


def _charge(h, energy):
    if isinstance(h, (int, float)) and isinstance(energy, float):
        product = h*energy
        if np.finfo(float).tiny <= abs(product) < 1e290:
            return product
        if not h or not energy:
            return 0.
    return Fraction(h)*Fraction(energy)


def _add(a,b):
    if isinstance(a,Fraction) or isinstance(b,Fraction) or max(abs(a),abs(b)) > 1e290:
        return Fraction(a)+Fraction(b)
    return a+b


def _score(v):
    """Keep the supplied scalar exact. None is a nonfinite observation."""
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v = v[()]
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    return _exact_scalar(v)


def _sufficient(f0, f1, cost, L):
    return f1 is not None and cost > 0 and (f0-f1)*16*Fraction(L) >= Fraction(cost)


_HALF_UNIT = Fraction(1, 1 << 1075)


class _MixedErasure(UnresolvedDisplacement):
    """The endpoint would discard only part of a nonzero displacement."""


def _half_gap(src, v):
    neighbor = math.nextafter(src, -math.copysign(math.inf, v))
    gap = abs(neighbor-src) if math.isfinite(neighbor) else math.ulp(src)
    return Fraction(gap)/2


def _outward(limit, peak):
    # Never round an exclusion threshold down or overflow conversion.
    return math.inf if limit >= peak else math.nextafter(float(limit), math.inf)


def _cell_motion(source, direction, magnitude, live, error, scale, cutoff):
    """True: some move. False: all absorbed. None: at least one uncertain.

    Work in mantissa units, scale = L/(h * 2**k). Sign and survival
    were screened separately. A clear move never settles a different
    entry. Skip the rational comparisons only for entries beyond even
    the largest directional half-gap in this array.
    """
    close = magnitude <= cutoff
    moves = bool((live & ~close).any())
    for i in np.flatnonzero(live & close):
        src, v = float(source.flat[i]), float(direction.flat[i])
        margin = Fraction(abs(v))-_half_gap(src, v)*scale
        if abs(margin) <= error:
            return None
        moves |= margin > 0
    return moves


def _checked_inverse(metric, g, d, h, L, source):
    """Refine before payment, including after a change of coefficient."""
    if type(metric) not in (KroneckerMetric, DampedPolarMetric) or d.y.dtype.kind == "O":
        return d
    if type(metric) is KroneckerMetric:
        # Even eps * an ordinary displacement exceeds .01 subnormal units.
        # Avoid relying on estimated eigenvalue condition numbers altogether.
        return Scaled(metric._proposal_inverse(g), 0)
    # Keep both the error and the half-unit in the mantissa's chart.
    # Fractions avoid overflow of ||g||/min_w and underflow of h/L.
    mag = np.abs(d.y)
    peak = float(mag.max())
    shift = Fraction(2)**(-d.k)
    scale = shift*Fraction(L)/abs(Fraction(h))
    unit = 2*_HALF_UNIT*scale
    # Bound ||g||_F without ever materializing a possibly overflowing norm.
    gmax = float(np.max(np.abs(g.astype(float, copy=False))))
    with np.errstate(under="ignore"):
        upper = Fraction(gmax)*math.ceil(float(np.linalg.norm(g/gmax))+1.)
    error = max(Fraction(peak)/10**10, metric._inverse_error*upper*shift)
    limit = max(256*unit, error+2*unit)
    # Round the screening threshold outward. Refinement itself tests
    # every nonzero displacement against the exact tie, not this screen.
    suspect = mag <= _outward(limit, peak)
    # Dense, scalar and sparse actions share one authorization rule.
    # Magnitude screens decide survival, not motion at this source.
    live = (g != 0 if metric._scalar or (g.all() and metric.ref.all())
            else metric._coupled_entries(g, g == 0))
    if (suspect & live).any():
        return Scaled(metric._exact_inverse(g), 0)
    gap = Fraction(math.ulp(float(np.max(np.abs(source)))))*scale
    motion = _cell_motion(source, d.y, mag, live, error, scale, _outward(error+gap/2, peak))
    if motion is None:
        return Scaled(metric._exact_inverse(g), 0)
    if live.all() or metric._scalar:
        # A proved stall needs no Gram roots. Leave the direction intact:
        # a different h (in particular a guarded unit) must be checked anew.
        return d

    isolated = ~live
    flat = isolated & (g != 0)
    leakage = isolated & (g == 0) & (d.y != 0)
    # With no coupled motion, retain the exact support check for a
    # mixed reconstruction. Do not infer a stall from an uncertain
    # null-axis residue or let that residue authorize a sample.
    if not motion:
        return Scaled(metric._exact_inverse(g), 0)
    if flat.any():
        # A well-scaled g/w can be at a midpoint even when the active
        # block moves. Refine the whole action so work, shortening and
        # the saved retry all use the same inverse.
        weight = Fraction(float(metric.weights[-1, -1]))
        cutoff = _outward(max(256*unit, error+gap), peak)
        for i in np.flatnonzero(flat & (mag <= cutoff)):
            sample = g.flat[i].item()
            true = Fraction(sample)*shift/weight
            value = float(d.y.flat[i])
            src = float(source.flat[i])
            rounded = Fraction(value)
            lo, hi = sorted((abs(true), abs(rounded)))
            if (true > 0) != (value > 0) or lo <= 256*unit:
                return Scaled(metric._exact_inverse(g), 0)
            # Include a few rounding units of slack: a provisional
            # binary64 clip can itself be a rounded quotient.
            half = _half_gap(src, value)*scale
            slack = half / 2**48
            if lo <= half+slack and hi >= half-slack:
                return Scaled(metric._exact_inverse(g), 0)
    # In a moving reconstruction preserve ordinary SVD rounding.
    # Mask structural leakage if it could enter the erasure test.
    if leakage.any() and Fraction(float(mag[leakage].min())) <= (1 << 52)*unit:
        d = Scaled(np.where(leakage, 0., d.y), d.k)
    return d


def _refined(d):
    return isinstance(d, Scaled) and d.y.dtype.kind == "O"


def _unit_energy(g, d, size):
    """Charge the very same refined action used for motion and the cross."""
    if _refined(d):
        energy = dot(d, g)
        if energy <= 0:
            raise OverflowError("unresolved fixed-chart energy")
        return energy
    return _square(size)


def _limited_step(h, energy, cap, spent, exact):
    if cap is None:
        return h, False
    remaining = Fraction(cap)-Fraction(spent) if exact else _add(cap, -spent)
    if _charge(h, energy) < remaining:
        return h, False
    if exact:
        h = remaining/energy
    else:
        h = (float(Fraction(remaining)/Fraction(energy))
             if isinstance(remaining, Fraction) or isinstance(energy, Fraction)
             else remaining/energy)
        if h < np.finfo(float).tiny:
            h = (Fraction(cap)-Fraction(spent))/Fraction(energy)
    if h <= 0:
        raise OverflowError("nonpositive remaining cap")
    return h, True


def _inverse_step(metric, g, d, size, nominal, L, cap, spent, source):
    # A shorter step can introduce a new underflow risk. Refinement is
    # one-way (binary64 -> exact), so at most one recomputation is needed.
    d = _checked_inverse(metric, g, d, nominal, L, source)
    while True:
        energy = _unit_energy(g, d, size)
        exact = _refined(d)
        h, clipped = _limited_step(nominal, energy, cap, spent, exact)
        checked = _checked_inverse(metric, g, d, h, L, source) if clipped else d
        if checked is d:
            return d, energy, h, clipped
        d = checked


def _round_endpoint(src, delta):
    try:
        return float(Fraction(float(src))-delta)
    except OverflowError:
        return math.inf


def _proposal(x, d, h, L, *, polar_scale=False):
    """Use ordinary binary64 away from source cells and range hazards."""
    tiny = np.finfo(float).tiny
    d, k = d if isinstance(d, Scaled) else (d, 0)
    exact = d.dtype.kind == "O"
    ratio = 0. if k or exact or isinstance(h, Fraction) else h/L
    if polar_scale and k and not exact:
        # Combine the SVD input scale with h/L before touching the entries.
        a, i = math.frexp(h)
        b, j = math.frexp(L)
        if -1021 <= i-j+k <= 1023:
            ratio = math.ldexp(a/b, i-j+k)
    if not exact and not np.isfinite(d).all():
        return np.full_like(x, np.nan)
    # A subnormal quotient may still have full relative precision. Otherwise
    # form h*d/L jointly, with one rounding per displacement.
    repair = exact or not ratio or not math.isfinite(ratio) or (ratio < tiny and
             abs(Fraction(ratio)*Fraction(L)-Fraction(h)) > Fraction(h)/2**53)
    if not repair:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            step = ratio*d
            z = x-step
            # Inspect each near-source subtraction, not the largest
            # relative step. The band covers both directional half-gaps
            # with slack for the rounded quotient and multiplication.
            close = (d != 0) & ((x == 0) | (np.abs(step) <= np.abs(x)*2.**-51))
        if np.isfinite(z).all() and not np.any((d != 0) & (np.abs(step) < tiny)):
            if close.any():
                scale = Fraction(h)*Fraction(2)**k/Fraction(L)
                for i in np.flatnonzero(close):
                    z.flat[i] = _round_endpoint(x.flat[i], scale*Fraction(float(d.flat[i])))
            return z

    scale = (Fraction(h)/Fraction(L))*Fraction(2)**k
    z = np.empty_like(x)
    erased = survives = False
    for index, (src, v) in enumerate(zip(x.flat, d.flat)):
        delta = scale * (v if exact else Fraction(float(v)))
        # Test exact displacements, not endpoints: a surviving component
        # can itself be absorbed by a large source coordinate.
        if delta:
            if abs(delta) <= _HALF_UNIT:
                erased = True
                z.flat[index] = src
                continue
            survives = True
        try:
            # One rounding of the displacement is the usual update. If the
            # sum absorbs it, try a single rounding of the exact endpoint.
            step = float(delta)
            dest = float(src) - step
        except OverflowError:
            dest = math.inf
        # At a midpoint, rounding delta first could also move an odd
        # source when the exact endpoint would have stayed in its cell.
        band = max(math.ulp(float(src)), abs(float(src))*2.**-51)
        if dest == src or not math.isfinite(dest) or abs(step) <= band:
            dest = _round_endpoint(src, delta)
        z.flat[index] = dest
    if erased and survives:
        raise _MixedErasure("unrepresentable component of proposed displacement")
    return z


def _prepare(metric,g):
    if type(metric) in (KroneckerMetric, DampedPolarMetric):
        size, inverse = metric._prepare_scaled(g)
        if type(metric) is KroneckerMetric and metric._coupled:
            # Do not materialize a redundant floating eigensolve.
            inverse = lambda: Scaled(metric._proposal_inverse(g), 0)
    elif hasattr(metric,"prepare"):
        size, inverse = metric.prepare(g)
    else:
        size, inverse = metric.norm(g), lambda: metric.inverse(g)
    if type(metric) not in (IdentityMetric, KroneckerMetric, DampedPolarMetric):
        size = _public_norm(size, g)
    elif not math.isfinite(size) or size < 0 or (not size and np.any(g)):
        raise OverflowError("invalid gradient norm")
    if type(metric) in (KroneckerMetric, DampedPolarMetric):
        return size, inverse

    def public_direction():
        # Keep the sampled gradient intact for predicates. Own the numerical
        # action across subsequent callbacks, rejected trials and retries.
        d = matrix(inverse())
        if d.shape != g.shape:
            raise ValueError("inverse direction shape mismatch")
        return d.copy()

    return size, public_direction


def _momentum(buffer, momentum, g):
    """Two binary64 operations per entry, with unrestricted binary shifts."""
    a, i = np.frexp(matrix(g))
    if buffer is None or not momentum:
        return a, i.astype(np.int64)
    b, j = buffer
    m, e = math.frexp(momentum)
    b, shift = np.frexp(m*b)
    j = j + e + shift
    # Align to the larger nonzero exponent. Beyond 54 places the smaller
    # operand cannot affect even the halfway case at a binade boundary.
    k = np.where(a == 0, j, np.where(b == 0, i, np.maximum(i, j)))
    def align(x, offset):
        return np.ldexp(np.where(offset < -54, 0., x), np.clip(offset, -54, 0))
    y, shift = np.frexp(align(a, i-k) + align(b, j-k))
    return y, k + shift


def _buffer_polar(buffer):
    y, e = buffer
    peak = int(e[y != 0].max())
    with np.errstate(under="ignore"):
        unit = np.ldexp(y, e-peak+1)
    if np.any((unit == 0) & (y != 0)):
        raise OverflowError("unresolved mixed-scale momentum direction")
    return polar(unit)


def _contracts(metric, g, base, size, initial):
    # Compare energies in the same chart. Custom metrics own their reductions.
    if hasattr(metric, "contracts"):
        return metric.contracts(g, base)
    return 400*Fraction(size)**2 <= 361*Fraction(initial)**2


class EuclideanGD:
    family = "gd"
    spectral = False

    def __setattr__(self, name, value):
        # Construction and later assignments must agree. Never derive an
        # exact stopping/degree input from its rounded update parameter.
        if name in ("L", "rho", "eps"):
            exact = _exact_scalar(value)
            value = real(exact, positive=True)
            super().__setattr__(f"_{name}_exact", exact)
        elif name in ("mu", "Lambda", "delta") or (name == "radius" and value is not None):
            value = real(_exact_scalar(value), positive=True)
        elif name == "noise" and value is not None:
            value = real(_threshold(value))
        elif name == "momentum":
            value = real(_threshold(value))
            if value >= 1:
                raise ValueError("momentum must be in [0,1)")
        elif name == "limit" and value is not None:
            value = _degree(value)
        super().__setattr__(name, value)

    def __init__(self, L=1., rho=1., eps=1e-6, *, metric=None, delta=1e-4,
                 mu=.5, Lambda=1., normalize=True, max_degree=None,
                 practical=False, guard=False, noise=None, adapt=False,
                 momentum=.9, scale="fro", table="hj", hold_contractions=False,
                 reject_failed=None, radius=None):
        self.L, self.rho, self.eps = L, rho, eps
        self.mu, self.Lambda, self.delta = mu, Lambda, delta
        if self.mu > self.Lambda:
            raise ValueError("invalid metric bounds")
        self.limit, self.radius, self.noise = max_degree, radius, noise
        self.normalize,self.practical,self.guard,self.adapt,self.hold_contractions = (
            flag(v) for v in (normalize,practical,guard,adapt,hold_contractions))
        self.reject_failed = self.spectral if reject_failed is None else flag(reject_failed)
        if self.adapt and not self.guard:
            raise ValueError("local adaptation requires an objective guard")
        if table not in ("hj","nacc") or scale not in ("fixed","fro","nuclear","spectral"):
            raise ValueError("unknown table or polar scale")
        self.momentum = momentum
        self.metric = IdentityMetric() if metric is None else metric
        self.scale,self.table = scale,table

    def minimize(self, grad, x0, *, budget=1000, value=None):
        """The budget includes the initial gradient and rejected trial gradients.

        Fixed methods target the dual norm. Spectral variants use eps/sqrt(Lambda).
        An optional radius is an operational cutoff, not a divergence test.
        """
        budget = count(budget)
        if self.guard and not callable(value):
            raise ValueError("value oracle required")
        x = matrix(x0).copy()
        calls = vals = solves = 0
        history = []

        def evaluate(z):
            nonlocal calls
            if calls >= budget:
                raise RuntimeError("gradient budget exhausted")
            calls += 1
            g = matrix(grad(z), finite=False, keep_integer=True).copy()
            if g.shape != x.shape:
                raise ValueError("gradient shape mismatch")
            return g

        def score(z):
            nonlocal vals
            vals += 1
            return _score(value(z))

        def result(status):
            return Result(x,calls,vals,solves,history,status)

        def invalid(z, source):
            if not np.isfinite(z).all():
                return "nonfinite"
            if self.radius is not None and not fro_leq(z, self.radius):
                return "radius"
            if np.array_equal(z, source):
                return "stalled"
            return None

        def certify(action, sample, size, h, limit, paid, source, saved=None):
            """The only refusal boundary, shared by trials and unit retries."""
            try:
                if saved is None:
                    d, unit, h, clipped = _inverse_step(
                        M, sample, action(), size, h, L, limit, paid, source)
                else:
                    d, unit = saved
                    checked = _checked_inverse(M, sample, d, h, L, source)
                    if checked is not d:
                        d, unit = checked, _unit_energy(sample, checked, size)
                    clipped = False
                # Certification includes materializing the endpoint. Do not
                # expose a retry flag or pay for a partially erased step.
                return d, unit, h, clipped, _proposal(source, d, h, L)
            except UnresolvedDisplacement:
                if self.radius is None:
                    raise
                return None

        bound2 = self._eps_exact**2
        if self.spectral:
            bound2 /= Fraction(self.Lambda)

        def assess(M, sample):
            # One predicate at entry, each trial endpoint and each accepted
            # retry. No SVD-coordinate products on an exactly zero endpoint.
            if not np.any(sample):
                return 0., None, True
            if type(M) is IdentityMetric:
                stop = fro_leq(sample, self._eps_exact)
            elif hasattr(M, "dual_leq"):
                stop = ((not self.spectral or fro_leq(sample, self._eps_exact))
                        and M.dual_leq(sample, bound2))
            else:
                # A custom metric owns the accuracy of its scalar norm.
                size, action = _prepare(M, sample)
                return size, action, Fraction(size)**2 <= bound2
            if stop:
                return 0., None, True
            try:
                return (*_prepare(M, sample), False)
            except OverflowError:
                # The exact test already failed. No scheduling norm is needed
                # at the budget boundary, even if it is out of float range.
                if calls == budget:
                    return None, None, False
                raise

        L,rho = self.L,self.rho
        L_exact, rho_exact = self._L_exact, self._rho_exact
        hj, na = self.family == "hj", self.family == "nacc"
        beta = 1.
        vel = None
        held = cached = None
        g = evaluate(x)
        while True:
            if not np.isfinite(g).all():
                return result("nonfinite")
            if not np.any(g):
                return result("tolerance")
            M = self.metric if held is None else held
            if self.spectral and held is None:
                M = DampedPolarMetric(g,self.delta,self.mu,self.Lambda,self.normalize)
                solves += 1
            G, direction, stop = cached if cached is not None else assess(M, g)
            if stop:
                return result("tolerance")
            if calls >= budget:
                return result("budget")
            old,base = x,g
            base_action = direction
            f0 = score(old) if self.guard else None
            if self.guard and f0 is None:
                return result("nonfinite")
            before = calls
            cap = None
            # Only the floating schedule needs a rounded magnitude. Preserve G
            # for exact decisions, contraction and the saved unit's energy.
            schedule = float(G) if isinstance(G, Fraction) and 1e-140 < G < 1e140 else G
            signal2 = Fraction(_charge(.75, schedule))**2 if self.practical else bound2
            if hj or self.family == "naive":
                m = _hj_degree_squared(L_exact, rho_exact, signal2)
                if self.limit:
                    m = self.limit if self.family == "naive" else min(m,self.limit)
            elif na:
                m = nacc_degree(L_exact,rho_exact,G,self.limit)
            else:
                m = 1
            gated = self.noise is not None and (10*Fraction(self.noise)*m*m)**2 > signal2
            if gated:
                m = 1
            if hj:
                steps = he_jiang(m)
                # Preserve the ordinary square-then-multiply clip latches.
                # Never round the transformed tolerance onto a subnormal grid.
                square = float(signal2) if 1e-280 < signal2 < 1e280 else signal2
                cap = _charge(.5*sum(steps)*beta, square)
            elif na and m > 1:
                a = nacc(m)
                steps = tuple(h/2 for h in a)
                # Preserve ordinary binary64 clip latches. Do not round theta*G
                # onto the subnormal grid before computing D.
                target2 = (Fraction(361,400)*Fraction(G)**2
                           if G < 1e-140 else _square(.95*schedule))
                cap = _charge(.25*a[-1], target2)
            elif self.family == "naive":
                steps = he_jiang(m) if self.table == "hj" else tuple(v/2 for v in nacc(m))
            else:
                steps = (1.5 if na and not gated else 1.,)
            spent = cross = 0.
            stop = clipped = exhausted = False
            bad = first = None
            size = G
            contracted = False
            for i,h in enumerate(steps):
                cancelled = shortening = False
                if self.family in ("muon", "naive"):
                    energy = _square(size)
                if self.family == "muon":
                    vel = _momentum(vel, self.momentum, g)
                    cancelled = not np.any(vel[0])
                    d = None if cancelled else _buffer_polar(vel)
                    solves += int(not cancelled)
                elif self.family == "naive":
                    d = _polar_scaled(g, self.scale, h, L)
                    solves += 1
                else:
                    step = certify(direction, g, size, h, None if hj and not i else cap, spent, x)
                    if step is None:
                        bad = "numerical_unresolved"
                        break
                    d, energy, h, shortening, z = step
                    if not i:
                        first = d, energy
                # A zero momentum buffer deliberately samples in place, at no
                # charge. A nonzero update lost to rounding is not a sample.
                if self.family in ("muon", "naive"):
                    try:
                        z = x.copy() if cancelled else _proposal(
                            x, d, h, L, polar_scale=self.family == "naive")
                    except _MixedErasure:
                        if self.radius is None:
                            raise
                        bad = "numerical_unresolved"
                        break
                bad = None if cancelled else invalid(z, x)
                if bad:
                    break
                q = evaluate(z)
                if not np.isfinite(q).all():
                    bad = "nonfinite"
                    break
                clipped = shortening
                if not cancelled:
                    spent = _add(spent,_charge(h,energy))
                # A successful clip is a discrete cap event, even one ULP short.
                exhausted = cap is not None and (clipped or spent >= cap)
                if hj:
                    # Symmetry: reuse M^{-1}g instead of solving again for q.
                    cross = _add(cross,_charge(h,dot(d,q)))
                x,g = z,q
                size, direction, stop = assess(M, g)
                if stop or exhausted:
                    break
                if na and m > 1 and size is not None:
                    contracted = _contracts(M, g, base, size, G)
                if contracted or calls >= budget:
                    break
            failed = hj and not stop and exhausted and _add(spent,_charge(2,cross)) < 0
            reject = fallback = accepted_retry = False
            terminal = None
            if bad == "numerical_unresolved":
                terminal = bad
                if self.guard:
                    x, g = old, base
            elif self.guard:
                reject = bool(bad or failed or not _sufficient(f0,score(x),spent,L))
                if reject:
                    x,g,stop = old,base,False
                    size,direction = G,None
                    if calls < budget:
                        step = certify(base_action, base, G, 1., None, 0., old, first)
                        if step is None:
                            terminal = "numerical_unresolved"
                        else:
                            fallback = True
                            _, unit, _, _, z = step
                            if not invalid(z, old) and _sufficient(f0,score(z),unit,L):
                                x,g = z,evaluate(z)
                                accepted_retry = True
                                if not np.isfinite(g).all():
                                    terminal = "nonfinite"
                                else:
                                    size, direction, stop = assess(M, g)
                    if not terminal and not accepted_retry and (calls == before or bad == "stalled"):
                        terminal = bad or "stalled"
            elif bad:
                terminal = bad
            elif failed and self.reject_failed:
                x,g = old,base
                reject = True
                size,direction = G,None
            if failed:
                beta *= .5
                if not beta:
                    raise OverflowError("cap multiplier underflow")
            if self.adapt and reject and terminal != "numerical_unresolved":
                L,rho = 2*L,2*rho
                L_exact, rho_exact = 2*L_exact, 2*rho_exact
                if not math.isfinite(max(L,rho)):
                    raise OverflowError("adapted smoothness outside binary64")
            contraction = (self.hold_contractions and na and self.spectral and not reject
                           and not stop and not bad and not exhausted and contracted)
            restored = reject and not accepted_retry
            held = M if self.spectral and (contraction or restored) else None
            if restored:
                # This is the saved sample, not a resampled gradient at an
                # equal point. L, rho and beta do not define its chart.
                direction = base_action if first is None else lambda d=first[0]: d
                cached = (G, direction, False)
            elif not self.spectral or contraction:
                cached = (size, direction, stop)
            else:
                cached = None
            history.append(dict(degree=m, calls=calls-before, gated=bool(gated),
                                retry=fallback, accepted_retry=accepted_retry,
                                rejected=bool(reject), failed=bool(failed), clipped=clipped,
                                exhausted=exhausted, held=bool(contraction), cap=cap, cross=cross,
                                beta=beta, spent=spent, L=L, rho=rho))
            if terminal:
                return result(terminal)
            if stop:
                return result("tolerance")
            if calls >= budget:
                return result("budget")


class HeJiangGD(EuclideanGD):
    """Algorithm 1, He and Jiang. Carries the cap multiplier through failures."""
    family = "hj"


class NACCGD(EuclideanGD):
    """Algorithm 1, Liu, Zeng and Zhang. Angle pi/2; theta=19/20."""
    family = "nacc"


class PolarMuon(EuclideanGD):
    """Heavy-ball buffer followed by an exact SVD polar; no weight decay."""
    family = "muon"


class NaivePolarVarStep(EuclideanGD):
    """Raw table; intentionally no clipping or HJ test."""
    family = "naive"


class EpochSpectralHJ(HeJiangGD):
    """Freeze a metric for each attempt; reject failed HJ tests by default."""
    spectral = True


class EpochSpectralNACC(NACCGD):
    """Freeze a metric for each NACC epoch."""
    spectral = True
