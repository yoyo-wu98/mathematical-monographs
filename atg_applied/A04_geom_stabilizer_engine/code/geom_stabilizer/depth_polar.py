"""Residual and weight units are different."""
import math

import torch
from torch import nn

from .eos_damping import Polar, _nonnegative, polar_direction


def _scale(depth, alpha):
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 1:
        raise ValueError("depth must be a positive integer")
    if alpha is None:
        return 1 / math.sqrt(depth)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    return alpha


def depth_lr(lr: float, depth: int, alpha: float | None = None) -> float:
    """lr is the depth budget c. Return eta such that alpha * eta = c / L."""
    _nonnegative(lr=lr)
    return lr / (depth * _scale(depth, alpha))


class PolarResidual(nn.Module):
    """Wrap a residual *branch*, with no skip inside it."""

    def __init__(self, branch: nn.Module, depth: int, alpha: float | None = None):
        super().__init__()
        self.branch = branch
        self.alpha = _scale(depth, alpha)

    def forward(self, x, *args, **kwargs):
        return x + self.alpha * self.branch(x, *args, **kwargs)


class DepthScaledPolar(Polar):
    """Schedule group['lr'] as c; the actual weight step is c/(alpha*depth)."""

    def __init__(self, params, depth: int, lr: float = .1, *, alpha=None, weight_decay=0.):
        _scale(depth, alpha)
        super().__init__(params, lr, weight_decay, _settings=dict(depth=depth, alpha=alpha))
        for group in self.param_groups:
            self.effective_lr(group)

    @staticmethod
    def effective_lr(group):
        return depth_lr(group["lr"], group["depth"], group["alpha"])


@torch.no_grad()
def layer_imbalance(previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Adjacent Gram defect, Frobenius norm (not a matrix commutator)."""
    if previous.ndim != 2 or current.ndim != 2 or previous.size(0) != current.size(1):
        raise ValueError("expected composable matrices current @ previous")
    dtype = torch.float64 if torch.float64 in (previous.dtype, current.dtype) else torch.float32
    a, b = previous.to(dtype), current.to(dtype)
    return torch.linalg.matrix_norm(b.T @ b - a @ a.T)


def branch_lr(lr: float, depth: int, *, reference_depth=6, residual="scaled") -> float:
    """Hold sqrt(2L)*alpha*eta fixed; lr is eta at the reference depth.

    This is an RMS transfer heuristic, not the coherent worst-case depth_lr.
    """
    _nonnegative(lr=lr)
    _scale(depth, None)
    _scale(reference_depth, None)
    if residual == "scaled":  # alpha = 1/sqrt(2L)
        return lr
    if residual == "unscaled":  # alpha = 1
        return lr * math.sqrt(reference_depth / depth)
    raise ValueError("residual must be 'scaled' or 'unscaled'")


def _newton_schulz(g, steps):
    """Reference Muon BF16 arithmetic, not an exact partial polar.

    Requires a representable cast and norm for meaningful updates.
    As in Muon, norm overflow can zero a finite operand; do not silently
    change the parity backend to a rescaled normalization.
    """
    tall = g.size(0) > g.size(1)
    x = g.to(dtype=torch.bfloat16, copy=True)
    if tall:
        x = x.T
    x.div_(x.norm().clamp_min(1e-7))
    for _ in range(steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.addmm(x, poly, x, beta=3.4445)
    return x.T if tall else x


class DepthScaledMuon(Polar):
    """Muon momentum and shape adjustment, with branch-aware reference LR.

    residual='scaled' means the model already applies 1/sqrt(2L) to each
    branch. For alpha=1 use 'unscaled'. Select backend='exact' for thin SVD.
    Decay uses the transferred LR before the optional rectangular multiplier.
    """

    # Like reference Muon, advance momentum even during a zero-LR step.
    _advance_at_zero = True

    def __init__(self, params, depth, lr=.01, *, reference_depth=6, residual="scaled",
                 weight_decay=0., momentum=.95, nesterov=True, backend="ns",
                 ns_steps=5, adjust_lr=True):
        settings = dict(depth=depth, reference_depth=reference_depth, residual=residual,
                        momentum=momentum, nesterov=nesterov, backend=backend,
                        ns_steps=ns_steps, adjust_lr=adjust_lr)
        super().__init__(params, lr, weight_decay, _settings=settings)

    def add_param_group(self, param_group):
        self.effective_lr({**self.defaults, **param_group})
        super().add_param_group(param_group)

    @staticmethod
    def effective_lr(group):
        if not 0 <= group["momentum"] < 1 or group["backend"] not in ("ns", "exact"):
            raise ValueError("need 0<=momentum<1 and backend='ns' or 'exact'")
        if not all(isinstance(group[k], bool) for k in ("adjust_lr", "nesterov")):
            raise ValueError("adjust_lr and nesterov must be boolean")
        steps = group["ns_steps"]
        if type(steps) is not int or not 1 <= steps < 100:
            raise ValueError("ns_steps must be an integer in [1,99]")
        return branch_lr(group["lr"], group["depth"], reference_depth=group["reference_depth"],
                         residual=group["residual"])

    def _direction(self, p, group, eta):
        state, mu = self.state[p], group["momentum"]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p)
        buf = state["momentum_buffer"]
        buf.lerp_(p.grad, 1 - mu)
        g = p.grad.lerp(buf, mu) if group["nesterov"] else buf
        update = (polar_direction(g) if group["backend"] == "exact"
                  else _newton_schulz(g, group["ns_steps"]))
        if group["adjust_lr"]:
            eta *= math.sqrt(max(1., p.size(0) / p.size(1)))
        return update, eta
