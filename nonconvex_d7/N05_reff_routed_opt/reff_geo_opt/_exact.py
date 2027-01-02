"""Dyadic accumulators and directed rational bounds for binary64 inputs."""
from fractions import Fraction as Q
import math
import numpy as np


def lift(a):
    """Integer entries and a common power of two, without any rounding.

    For a nonzero binary64 even a subnormal has a 53-bit frexp expansion.
    Use the smallest exponent only among nonzeros to limit integer widths.
    """
    return lift_parts(*np.frexp(a))


def lift_parts(m, e):
    """Lift an elementwise frexp pair without projecting to a float frame."""
    active = e[m != 0]
    e0 = int(active.min()) if active.size else 0
    mant = (m * (1 << 53)).astype(np.int64).ravel().tolist()
    shifts = (e-e0).ravel().tolist()
    return [x << j if x else 0 for x, j in zip(mant, shifts)], e0-53


def inner(x, y):
    return sum(a*b for a, b in zip(x, y))


def multiple(y, exponent, factor, shape):
    """Round each rational result once, including subnormal outputs."""
    factor *= Q(2)**exponent
    p, q = factor.numerator, factor.denominator
    try:
        return np.array([a*p/q for a in y]).reshape(shape)
    except OverflowError as exc:
        raise FloatingPointError("displacement out of range") from exc


def outward(x, upper=True):
    try:
        y = float(x)
    except OverflowError:
        # A formal width can exceed the range of a binary64 gain.
        y = math.inf if x > 0 else -math.inf
    if (y < x if upper else y > x):
        y = math.nextafter(y, math.inf if upper else -math.inf)
    return y


def sqrt_up(x):
    """Enclose sqrt(x) above on a 160-bit fractional grid."""
    p, q = x.numerator << 320, x.denominator
    t = math.isqrt(p // q)
    return Q(t + (t*t*q < p), 1 << 160)


def ratio_bound(k, lo, hi, q, penalty):
    """Max (1+a*x)^2 / (2*q*(1+x^2)-penalty), rounded upward.

    The stationary point is x=a*(2*q-penalty)/(2*q). Locate it
    by rational comparisons before bounding the only remaining radical.
    """
    lo, hi, q, penalty = map(Q, (lo, hi, q, penalty))
    if q <= 0 or 2*q*lo <= penalty:
        return math.inf
    s0 = 1 + (k-1)*(max(0, 2*q-penalty)/(2*q))**2
    s = min(hi, max(lo, s0))
    return outward((1 + sqrt_up((k-1)*(s-1)))**2 / (2*q*s-penalty))


def enclosure(g, v, rho, parts=None):
    """Exact G and v; the accuracy premise refers to this v / ||v||."""
    m, n = g.shape
    k = min(m, n)
    x, _ = lift(g) if parts is None else lift_parts(*parts)
    w, _ = lift(v)
    # Both common scales cancel in energy*(v @ v) / ((Gv) @ (Gv)).
    vv = inner(w, w)
    energy = response = max_row = 0
    cols = [0]*n
    for start in range(0, len(x), n):
        row = x[start:start+n]
        energy += inner(row, row)
        response += inner(row, w)**2
        absolute = list(map(abs, row))
        max_row = max(max_row, sum(absolute))
        cols = [a+b for a, b in zip(cols, absolute)]
    hi = min(k, Q(energy*vv, response)) if response else k
    lo = max(1, Q(energy, max_row*max(cols)), hi*(1-Q(rho))**2)
    if not 1 <= lo <= hi <= k or (not response and rho < 1):
        raise ValueError("inconsistent spectral premise")
    return outward(lo, False), outward(hi)
