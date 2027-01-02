"""One-SVD audits, SVD-free estimates and conservative interval routing."""
from dataclasses import dataclass
from decimal import Decimal, localcontext
import math
from numbers import Integral, Real
import numpy as np
from ._exact import Q, enclosure, outward, sqrt_up


def _binary64(x):
    """Check the supplied scalar, not the result of NumPy type promotion."""
    if isinstance(x, (bool, np.bool_, np.timedelta64)) or not isinstance(x, Real):
        raise ValueError("real binary64 value required")
    try:
        f = float(x)
    except OverflowError as exc:
        raise ValueError("outside binary64 range") from exc
    if not math.isfinite(f):
        raise ValueError("nonfinite data")
    if isinstance(x, Integral):
        exact = int(x) == f  # NumPy integer == float can round the integer first.
    elif isinstance(x, np.floating):
        exact = x.as_integer_ratio() == f.as_integer_ratio()
    else:
        exact = x == f
    if not exact:
        raise ValueError("lossy binary64 conversion")
    return f


def number(x, low=0., high=math.inf, *, integer=False):
    if integer:
        if isinstance(x, (bool, np.bool_, np.timedelta64)) or not isinstance(x, Integral):
            raise ValueError("whole number required")
        x = int(x)
        if abs(x) > float(np.finfo(float).max):
            raise ValueError("integer outside supported range")
    else:
        x = _binary64(x)
    if not low <= x <= high:
        raise ValueError(f"expected a number in [{low}, {high}]")
    return x


def array(x):
    if hasattr(x, "detach"):
        if x.device.type != "cpu":
            raise ValueError("CPU only")
        # Tensor.numpy() permanently marks its storage non-resizable.
        # Export a private copy even when the caller supplied a gradient.
        x = x.detach().clone().numpy()
    if isinstance(x, (list, tuple)):
        # E.g. [2**53+1, 0.] or [1, True] loses information in asarray.
        if not x:
            raise ValueError("empty input")
        return np.stack([array(v) for v in x])
    if isinstance(x, Real):
        return np.asarray(_binary64(x))
    if np.ma.isMaskedArray(x):
        raise ValueError("masked data are not supported")
    if not isinstance(x, np.ndarray):
        try:
            x = memoryview(x)
        except TypeError as exc:
            raise ValueError("expected a real array") from exc
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or not a.size:
        raise ValueError("nonempty real array required")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        out = np.asarray(a, dtype=np.float64)
        if not np.isfinite(out).all():
            raise ValueError("nonfinite data")
        # Float-to-integer casts may saturate at an endpoint on arm64.
        if a.dtype.kind in "iu" and a.itemsize >= 8:
            if any(int(i) != float(f) for i, f in zip(a.flat, out.flat)):
                raise ValueError("lossy binary64 conversion")
        if a.itemsize > 8 and not np.array_equal(a, out.astype(a.dtype)):
            raise ValueError("lossy binary64 conversion")
    return out


def matrix(x):
    a = array(x)
    if a.ndim != 2:
        raise ValueError("expected a matrix")
    return a


def scaled(a):
    d = float(np.max(np.abs(a)))
    return (a / d if d else a), d


def _width(k):
    if (isinstance(k, (bool, np.bool_, np.timedelta64))
            or not isinstance(k, Integral) or int(k) < 1):
        raise ValueError("positive integer width required")
    return int(k)


def peak(k):
    """Peak rank (strictly below two) and binary64 peak height."""
    k = _width(k)
    cap = math.nextafter(2., 0.)
    if k.bit_length() > 1026:  # even k/4 exceeds the overflow midpoint
        return cap, math.inf
    with localcontext() as ctx:
        # Keep the integer intact, including when k alone is out of float
        # range. Extra digits resolve near-square offsets from dyadic ties.
        ctx.prec = 80 + 2*len(str(k))
        z = Decimal(k).sqrt()
        s = 2 - 2/(1+z)
        height = (Decimal(k+1) + 2*z)/4
        return min(float(s), cap), float(height)


def gain_ceiling(k, s):
    k = number(k, 1, integer=True)
    s = number(s, 1, k)
    if s == 1 or s == k:
        return 1.
    return (1/s + math.sqrt((k-1)/s)*math.sqrt((s-1)/s))**2


def lower_rank(s):
    s = number(s, 1)
    if s.is_integer():
        return s
    return (math.floor(s) + math.sqrt(s % 1))**2 / s


def audit(g):
    a, d = scaled(matrix(g))
    k = min(a.shape)
    if not d:
        return dict(k=k, s=0., r_eff=0., U=None, gain=None)
    v = np.linalg.svd(a, compute_uv=False)
    v /= v[0]
    s = min(float(k), max(1., float(v @ v)))
    r = min(float(k), float(v.sum()**2 / s))
    # Keep the tail separate: 1 + ||tail||^2 may round to 1.
    tail = math.hypot(*v[1:])
    ceiling = ((1 + math.sqrt(k-1)*tail)/s)**2
    return dict(k=k, s=s, r_eff=r, U=max(1., ceiling, r/s), gain=r/s)


def stable_rank(g):
    return audit(g)["s"]


def effective_rank(g):
    return audit(g)["r_eff"]


def _interval(k, lo, hi):
    k = _width(k)
    lo, hi = number(lo, 1, k), number(hi, 1, k)
    if lo > hi:
        raise ValueError("reversed interval")

    return k, lo, hi


def gain_interval(k, lo, hi):
    return _gain_interval(*_interval(k, lo, hi))


def _gain_interval(k, lo, hi):
    lo, hi = Q(lo), Q(hi)

    def edge(s, upper):
        x = (k-1)*(s-1)
        r = sqrt_up(x)
        if not upper and r*r > x:
            r -= Q(1, 1 << 160)
        return outward(((1+r)/s)**2, upper)

    # s <= s_star iff s <= 2 and s^2 <= k*(2-s)^2.
    if hi <= 2 and hi**2 <= k*(2-hi)**2:
        high = edge(hi, True)
    elif lo >= 2 or lo**2 >= k*(2-lo)**2:
        high = edge(lo, True)
    else:
        high = outward((1+sqrt_up(k))**2/4)
    return min(edge(lo, False), edge(hi, False)), high



@dataclass(frozen=True)
class Estimate:
    s_hat: float
    lo: float
    upper_gain: float | None
    vector: np.ndarray


def power_iteration(g, vector=None, steps=3, rel_error=None):
    """Bound s from above. rel_error is a caller guarantee, NOT inferred."""
    return _power_iteration(matrix(g), vector, steps, rel_error, None)


def _power_iteration(g, vector, steps, rel_error, parts):
    a, d = scaled(g)
    steps = number(steps, 1, integer=True)
    rho = 1. if rel_error is None else number(rel_error, 0, 1)
    k, n = min(a.shape), a.shape[1]
    v = np.random.default_rng(42).standard_normal(n) if vector is None else array(vector)
    if v.shape != (n,):
        raise ValueError("invalid warm start")
    v, _ = scaled(v)
    if not d:
        return Estimate(0., 0., None, v)
    for _ in range(steps):
        w = a.T @ (a @ v)
        v, scale = scaled(w)
        if not scale:
            # A row containing a largest entry is not in the nullspace.
            v = a[np.argmax(np.abs(a)) // n]
    v = v / np.linalg.norm(v)
    # PI is only a vector generator; certify using the original entries.
    lo, hi = enclosure(g, v, rho, parts)
    return Estimate(hi, lo, gain_interval(k, lo, hi)[1], v)


class SpectralGate:
    """Hysteresis never retains a fast route beyond tau. No implicit PI accuracy."""
    def __init__(self, tau=1.25, hysteresis=0.05, steps=3, rel_error=None,
                 sparse_fraction=0.75, mode="interval"):
        self.tau = number(tau, 1)
        self.width = number(hysteresis, 0, self.tau-1)
        self.steps = number(steps, 1, integer=True)
        self.rho = None if rel_error is None else number(rel_error, 0, 1)
        self.sparse = number(sparse_fraction, 0, 1)
        if mode not in ("interval", "estimate"):
            raise ValueError("unknown mode")
        self.mode = mode
        self.vectors, self.routes, self.estimates = {}, {}, {}

    def route(self, g, key=0):
        return self._route(matrix(g), key, None)

    def _route(self, a, key, parts):
        # Only the PI vector generator needs a bounded float matrix.
        # Orthogonal tails below its range still affect rank and sparsity.
        e = _power_iteration(a, self.vectors.get(key), self.steps, self.rho, parts)
        support = a if parts is None else parts[0]
        self.vectors[key], self.estimates[key] = e.vector, e
        score = e.upper_gain
        if score and self.mode == "estimate":
            score = gain_ceiling(min(a.shape), e.s_hat)
        limit = self.tau - (self.width if self.routes.get(key) not in (None, "fast_gd") else 0)
        if not score or score <= limit:
            route = "fast_gd"
        elif np.mean(~support.any(axis=1)) >= self.sparse:
            route = "streaming_bw"
        else:
            route = "polar_ns"
        self.routes[key] = route
        return route
