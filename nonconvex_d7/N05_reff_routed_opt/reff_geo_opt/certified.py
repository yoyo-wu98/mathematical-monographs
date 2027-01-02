"""Model-optimal robust scalar from a stable-rank interval; no SVD needed."""
from dataclasses import dataclass
import math
import numpy as np
from .spectral_gate import matrix, number, power_iteration, peak, _interval, _gain_interval
from .optimizers import positive
from ._exact import Q, inner, lift, multiple, ratio_bound, sqrt_up


def minimax_scalar(k, lo, hi):
    """Return (scalar, worst ratio) for an interval of possible stable ranks."""
    k, lo, hi = _interval(k, lo, hi)
    _, bound = _gain_interval(k, lo, hi)
    scalar = min(hi, max(lo, peak(k)[0]))
    # Enforce the open decrease constraint on the returned binary64.
    if scalar >= 2*lo:
        scalar = math.nextafter(2*lo, 0.)
    b = Q(scalar)
    return float(b), max(bound, ratio_bound(k, lo, hi, b, b*b))


@dataclass(frozen=True)
class Decision:
    displacement: np.ndarray | None
    scalar: float
    bound: float | None
    interval: tuple[float, float]
    vector: np.ndarray


def certified_skip(g, smoothness, tau, *, vector=None, steps=3, rel_error=None):
    """Subtract displacement only when returned. None means abstain.

    Numeric inputs must convert losslessly to binary64.
    g must be the current gradient and smoothness a valid operator constant.
    Supplying rel_error asserts its validity. Zero input returns zero.
    The scalar multiplies g / smoothness; no momentum or RMS scaling.
    """
    g = matrix(g)
    L, tau = positive(smoothness), number(tau, 1)
    e = power_iteration(g, vector, steps, rel_error)
    interval = (e.lo, e.s_hat)
    if not e.s_hat:
        return Decision(np.zeros_like(g), 0., None, interval, e.vector)
    b, bound = minimax_scalar(min(g.shape), *interval)
    h = None
    if bound <= tau:
        x, ex = lift(g)
        h = multiple(x, ex, Q(b)/Q(L), g.shape)
        if not h.any():
            return Decision(None, b, None, interval, e.vector)
        # Account for rounding of the displacement itself. Decompose
        # L*h = q*g + E orthogonally; ||E||_2 / ||g||_2 <= sqrt(k)*e.
        y, ey = lift(h)
        scale = Q(L)*Q(2)**(ey-ex)
        energy = inner(x, x)
        q = scale*inner(x, y)/energy
        err2 = scale**2*inner(y, y)/energy - q*q
        k = min(g.shape)
        penalty = (q + sqrt_up(k*err2))**2
        bound = max(bound, ratio_bound(k, *interval, q, penalty))
        if bound > tau:
            h = None
    return Decision(h, b, bound, interval, e.vector)
