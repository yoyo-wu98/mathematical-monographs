"""Descent certificates are not empirical speedup estimates."""
import numpy as np
from .optimizers import (LowPrecisionAdapter, _positive, _array, _product,
                         _singular_values_checked)


def _spectrum(g):
    g = _array(g)
    if g.ndim != 2:
        raise ValueError("expected matrix")
    scale = float(np.max(np.abs(g)))
    with np.errstate(under="ignore"):
        return scale, _singular_values_checked(g / (scale or 1.))


def effective_rank(g):
    return audit(g)["effective_rank"]


def condition_number(a):
    """Raw scaled-SVD estimate; infinity for computed zero or ratio overflow."""
    return audit(a)["condition"]


class _ThresholdRangeError(FloatingPointError):
    def __init__(self, kind):
        self.kind = kind
        super().__init__(f"threshold {kind}")


def stall_threshold(x, lr, fmt="bf16", direction=-1):
    """Midpoint magnitude for exact x + direction*lr*|g|, on-grid x.

    Parity applies to exact displacement, not equality with a rounded quotient.
    A positive finite-neighbor quotient rounding to zero or infinity raises
    FloatingPointError. A binary64 proposal can itself round
    onto a tie. Infinity denotes no outward *finite* neighbor (permanent
    stasis for saturating writes), not the IEEE overflow threshold.
    """
    lr = _positive(lr)
    q = LowPrecisionAdapter(fmt)
    x = _array(x)
    direction = _array(direction)
    if not np.array_equal(q.quantize(x), x) or not (np.abs(direction) == 1).all():
        raise ValueError("expected represented x and direction +/-1")
    a = np.abs(x)
    inward = (x * direction < 0)
    edge = (np.frexp(a)[0] == .5) & (a > 2.**q.emin)
    half = q.spacing(x) * np.where(inward & edge, .25, .5)
    missing = (a == q.top) & ~inward
    with np.errstate(over="ignore", under="ignore"):
        value = half / lr
    if np.any(~missing & np.isinf(value)):
        raise _ThresholdRangeError("overflow")
    if np.any(~missing & (value == 0)):
        raise _ThresholdRangeError("underflow")
    return np.where(missing, np.inf, value)


def audit(g, L=1.):
    """Checked scaled SVD. Out-of-range absolute results round to 0 or +inf.
    Condition uses the computed singular values without a support cutoff;
    it is not an exact singularity test.
    """
    L = _positive(L)
    scale, s = _spectrum(g)
    if not scale:
        return dict(effective_rank=0., condition=float("inf"), polar_certificate=0.,
                    gd_certificate=0., certificate_ratio=None, best_ray_ratio=None)
    with np.errstate(under="ignore"):
        a = s / s[0]
        u, v = float(a.sum()), float(a @ a)
    rank = u*u/v

    def certificate(weight):
        return _product((scale, scale, s[0], s[0], weight), (2., L))

    return dict(effective_rank=rank,
                condition=_product((s[0],), (s[-1],)) if s[-1] else float("inf"),
                polar_certificate=certificate(u*u), gd_certificate=certificate(v),
                certificate_ratio=rank, best_ray_ratio=(u/v)**2)
