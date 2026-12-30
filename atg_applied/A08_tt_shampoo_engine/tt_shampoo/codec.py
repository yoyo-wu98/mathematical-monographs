"""Finite sign-box codes, separate from dense signed factor storage."""
import math


def layout(radii, delta):
    from fractions import Fraction
    if (not radii or not math.isfinite(delta) or delta <= 0 or
            any(not math.isfinite(a) or a <= 0 for a in radii)):
        raise ValueError("positive radii and tolerance required")
    # Divide exactly BEFORE taking the ceiling, including subnormal ratios.
    n = tuple(math.ceil(Fraction(a)/Fraction(delta)) for a in radii)
    if any(k < 1 or k > 2**52 for k in n):
        raise ValueError("cell count outside binary64 midpoint range")
    return n, 1 + sum(k > 1 for k in n), (math.prod(n)-1).bit_length()


def encode(t, radii, delta, rank, bits):
    from fractions import Fraction
    n, r, b = layout(radii, delta)
    if r > rank or bits < b or len(t) != len(n):
        raise ValueError("infeasible code")
    index = 0
    for x, a, k in zip(t, radii, n):
        if not math.isfinite(x) or abs(x) > a:
            raise ValueError("outside box")
        j = (Fraction(x)/Fraction(a)+1)*k//2
        index = index*k + min(k-1, j)
    return index


def decode(index, radii, delta):
    from fractions import Fraction
    n, _, _ = layout(radii, delta)
    if type(index) is not int or not 0 <= index < math.prod(n):
        raise ValueError("bad code")
    u = []
    for a, k in reversed(list(zip(radii, n))):
        index, j = divmod(index, k)
        x = float(Fraction(a)*(2*j+1-k)/k)
        if (Fraction(x)/Fraction(a)+1)*k//2 != j:
            raise ValueError("unrepresentable midpoint")
        u.append(x)
    return tuple(reversed(u))


def shared(theta, s, b, exponent):
    """Unsigned linear sign model: ties down, omitted coordinates zero."""
    if not 0 <= s <= len(theta) or b < 1 or exponent not in (-1, 0):
        raise ValueError("bad layout")
    if any(not 0 <= t < 1 for t in theta):
        raise ValueError("outside linear box")
    h = 2.**(exponent-b)
    return tuple(min(2**b-1, max(0, math.ceil(t/h-.5)))*h if i < s else 0.
                 for i, t in enumerate(theta))
