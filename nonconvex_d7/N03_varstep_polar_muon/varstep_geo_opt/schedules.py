"""Dimensionless tables: divide HJ by L and NACC by 2L."""
from fractions import Fraction
from functools import lru_cache
import math
from numbers import Rational, Real
import numpy as np


MAX_DEGREE = 65536  # Explicit resource bound, never a silent change of degree.


def real(x, *, positive=False):
    if isinstance(x, (bool, np.bool_, np.timedelta64)) or not isinstance(x, Real):
        raise ValueError("expected a real scalar")
    try:
        v = float(x)
    except OverflowError as exc:
        raise ValueError("scalar outside binary64") from exc
    if not math.isfinite(v) or (positive and v <= 0):
        raise ValueError("expected a finite " + ("positive " if positive else "") + "scalar")
    return v


def count(n):
    if isinstance(n, (bool, np.bool_, np.timedelta64)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("expected a positive integer")
    return int(n)


def _degree(m):
    m = count(m)
    if m & (m-1):
        raise ValueError("degree must be a positive power of two")
    if m > MAX_DEGREE:
        raise ValueError(f"unsupported table degree (maximum {MAX_DEGREE})")
    return m


def he_jiang(m):
    return _hj(_degree(m))


@lru_cache(maxsize=32)
def _hj(m):
    a = [1., 2.]
    for j in range(1, m//2):
        b = 2/(1+math.sqrt(1-1/a[j]))
        a.extend((b, 4*a[j]-b))
    out = []
    for j, v in enumerate(a[:m], 1):
        r = (j & -j)**2 // (4*m)
        sub = _hj(r) if r else ()
        out.extend((*sub, v, *sub))
    return tuple(out)


def nacc(m, phi=math.pi/2):
    m, phi = _degree(m), real(phi, positive=True)
    if phi >= math.pi:
        raise ValueError("angle outside (0, pi)")
    return _nacc(m, phi)


@lru_cache(maxsize=128)
def _nacc(m, phi):
    if m == 1:
        d = math.sin(phi/2)**2
        if not d or not math.isfinite(1/d):
            raise OverflowError("coefficient outside binary64")
        return (1/d,)
    return _nacc(m//2, math.pi-phi/2) + _nacc(m//2, phi/2)


def _exact_scalar(value) -> Fraction:
    """Widen both sides of a ratio before any comparison or product."""
    # timedelta64 is a NumPy integer and a registered Rational.
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise ValueError("expected a finite real scalar")
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return Fraction(*value.as_integer_ratio())
    raise ValueError("expected a finite real scalar")


def _positive_ratio(x):
    q = _exact_scalar(x)
    # Internal scale-separated scheduling norms can lie between subnormals.
    if not isinstance(x, Fraction) or q <= 0:
        real(q, positive=True)
    return q


def _decision_inputs(L, rho, eps):
    """Preserve the submitted values, independently of update arithmetic."""
    return tuple(_positive_ratio(x) for x in (L, rho, eps))


def hj_degree(L, rho, eps):
    L, rho, eps = _decision_inputs(L, rho, eps)
    return _hj_degree_squared(L, rho, eps**2)


def _hj_degree_squared(L, rho, target2):
    """Largest dyadic m with m^8 rho^2 target2 <= L^4 (minimum 1)."""
    t = L**4 / (rho**2 * target2)
    return 1 << (max(0, (t.numerator//t.denominator).bit_length()-1)//8)


@lru_cache(maxsize=64)
def _sin4(m, bits):
    # cos(pi/(2m)) by repeated half angles, integer outward rounding.
    D = 1 << bits
    a = b = 0
    for _ in range(m.bit_length()-1):
        a = math.isqrt(D*(D+a)//2)
        b = math.isqrt(D*(D+b)//2)+1
    return (D-b)**2, (D-a)**2, 4*D*D


def nacc_degree(L, rho, g, limit=None):
    L, rho, g = _decision_inputs(L, rho, g)
    if limit is not None:
        limit = _degree(limit)
    ratio = 3*rho*g/(L*L)
    m = 4
    while limit is None or m <= limit:
        # Compare sin^4(pi/(4m)) to the exact binary-input threshold.
        # This irrational dyadic-angle value cannot tie a rational threshold.
        bits = 160
        while True:
            lo, hi, den = _sin4(m, bits)
            lhs = ratio.numerator*m.bit_length()**2*den
            if lhs <= lo*ratio.denominator:
                break
            if lhs > hi*ratio.denominator:
                return m//2 if m > 4 else 1
            bits *= 2
        _degree(m)
        m *= 2
    return m//2 if m > 4 else 1


def inspect_table(m, family="hj", points=4097):
    m, points = _degree(m), count(points)
    if family not in ("hj", "nacc"):
        raise ValueError("unknown table family")
    h = he_jiang(m) if family == "hj" else nacc(m)
    z = np.linspace(0, 1, points)
    p = np.ones_like(z)
    energy = np.zeros_like(z)
    worst = suffix = 0.
    for a in h:
        if family == "hj":
            energy += z*a*p*p
        p *= 1-a*z
        worst = max(worst, float(np.max(energy+p*p)))
    p.fill(1.)
    for a in reversed(h):
        p *= 1-a*z
        suffix = max(suffix, float(np.max(abs(p))))
    key = "max_prefix_squared_plus_energy" if family == "hj" else "max_prefix_squared"
    return dict(m=m, family=family, length=len(h), mass=sum(h), peak=max(h),
                grid=points, max_suffix=suffix, coefficients=h, **{key: worst})
