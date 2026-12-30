"""Partial polar descent and the frozen-mode flip boundary."""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.optim import Optimizer


def _nonnegative(**values):
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")


def critical_damping(lr: float, curvature: float, weight_decay: float = 0.) -> float:
    """Flip boundary tau for the centered scalar map with decoupled shrinkage."""
    _nonnegative(lr=lr, curvature=curvature, weight_decay=weight_decay)
    if lr * weight_decay >= 2:
        raise ValueError("decay alone reaches or exceeds the flip boundary")
    return lr * curvature / (2 - lr * weight_decay)


def critical_weight_decay(lr: float, curvature: float, tau: float) -> float:
    """Upper flip boundary; <=0 means no strictly stable nonnegative decay."""
    _nonnegative(lr=lr, curvature=curvature, tau=tau)
    if not lr or not tau:
        raise ValueError("lr and tau must be positive")
    return 2 / lr - curvature / tau


def polar_direction(g: Tensor, tau: float | Tensor = 0.) -> Tensor:
    """Thin SVD; zero numerical singular modes for the undamped partial polar.

    Positive damping includes modes discarded at zero: a smooth tau can
    produce a discontinuous numerical step at the cutoff.
    Supports batches of real matrices. A tensor tau broadcasts to g.shape[:-2].
    Require finite SVD values and damping in working precision. Rescale
    extreme pairs before hypot; ordinary ratios keep the original rounding.
    """
    if not g.is_floating_point() or g.ndim < 2 or min(g.shape[-2:]) == 0:
        raise ValueError("expected nonempty real matrices")
    x = g if g.dtype == torch.float64 else g.float()
    t = torch.as_tensor(tau, dtype=x.dtype, device=x.device)
    if not (torch.isfinite(t) & (t >= 0)).all():
        raise ValueError("invalid damping")
    t = t.expand(x.shape[:-2]).unsqueeze(-1)
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    if not torch.isfinite(s).all():
        raise FloatingPointError("singular value outside working range")
    info = torch.finfo(s.dtype)
    tol = max(x.shape[-2:]) * info.eps * s[..., :1]
    peak = torch.maximum(s, t)
    extreme = (peak > info.max / 2) | ((peak > 0) & (peak < info.tiny))
    scale = torch.where(extreme, peak, 1.)
    scaled = s / scale
    denom = torch.hypot(scaled, t / scale)
    response = torch.where(t > 0, scaled / torch.where(denom == 0, 1., denom),
                           (s > tol).to(s.dtype))
    return ((u * response.unsqueeze(-2)) @ vh).to(g.dtype)


def _check_group(group):
    _nonnegative(lr=group["lr"], weight_decay=group["weight_decay"])
    if any(p.ndim != 2 or not p.is_floating_point() or not p.numel()
           for p in group["params"]):
        raise ValueError("polar optimizers require nonempty real matrices only")


class Polar(Optimizer):
    """Matrix-only exact partial polar optimizer; no momentum or width multiplier."""

    def __init__(self, params, lr: float = .01, weight_decay: float = 0., *, _settings=None):
        defaults = dict(lr=lr, weight_decay=weight_decay)
        defaults.update(_settings or {})
        super().__init__(params, defaults)

    def add_param_group(self, param_group):
        tensors = _as_list(param_group)
        _check_group({**self.defaults, **param_group, "params": tensors})
        super().add_param_group(param_group)

    @staticmethod
    def effective_lr(group):
        return group["lr"]

    _advance_at_zero = False

    def _tau(self, p, g, group, eta):
        return 0.

    def _direction(self, p, group, eta):
        return polar_direction(p.grad, self._tau(p, p.grad, group, eta)), eta

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # Validate all gradients before mutating the first weight or secant.
        active = []
        for group in self.param_groups:
            _check_group(group)
            eta = self.effective_lr(group)
            critical_damping(eta, 0., group["weight_decay"])
            for p in group["params"]:
                if p.grad is None or (not eta and not self._advance_at_zero):
                    continue
                if p.grad.layout != torch.strided:
                    raise ValueError("sparse gradients are not supported")
                if not torch.isfinite(p.grad).all():
                    raise FloatingPointError("nonfinite polar gradient")
                active.append((p, group, eta))
        for p, group, eta in active:
            update, step_lr = self._direction(p, group, eta)
            p.mul_(1 - eta * group["weight_decay"]).add_(update, alpha=-step_lr)
        return loss


def _as_list(group):
    ps = group["params"]
    if isinstance(ps, set):
        raise TypeError("use an ordered parameter collection")
    group["params"] = [ps] if isinstance(ps, Tensor) else list(ps)
    return [p[1] if isinstance(p, tuple) else p for p in group["params"]]


class EoSDampedPolar(Polar):
    """Damped polar with a supplied curvature or a per-matrix secant EMA.

    curvature=None is an estimate, not a spectral upper bound. No Hessian
    evaluations. State includes the preceding weight and gradient in that mode.
    """

    def __init__(self, params, lr=.01, *, curvature=None, weight_decay=0.,
                 safety=1.1, beta=.8, initial_curvature=1., tau_min=1e-8):
        settings = dict(curvature=curvature, safety=safety, beta=beta,
                        initial_curvature=initial_curvature, tau_min=tau_min)
        super().__init__(params, lr, weight_decay, _settings=settings)
        for group in self.param_groups:
            self._validate(group)

    @staticmethod
    def _validate(group):
        _nonnegative(**{k: group[k] for k in ("initial_curvature", "tau_min", "beta", "safety")})
        if group["curvature"] is not None:
            _nonnegative(curvature=group["curvature"])
        if group["safety"] < 1 or group["beta"] >= 1 or not group["tau_min"]:
            raise ValueError("need safety>=1, beta<1 and tau_min>0")
        critical_damping(group["lr"], 0., group["weight_decay"])

    def _tau(self, p, g, group, eta):
        self._validate(group)
        state = self.state[p]
        lam = group["curvature"]
        if lam is None:
            lam = state.get("curvature", group["initial_curvature"])
            if "prev_p" in state:
                dx = torch.linalg.vector_norm((p - state["prev_p"]).double()).item()
                if dx > 0:
                    dg = torch.linalg.vector_norm((g - state["prev_g"]).double()).item()
                    lam += (1 - group["beta"]) * (dg / dx - lam)
            state["prev_g"] = g.detach().clone()
            state["prev_p"] = p.detach().clone()
        state["curvature"] = lam
        edge = critical_damping(eta, lam, group["weight_decay"])
        state["tau"] = max(group["tau_min"], group["safety"] * edge)
        return state["tau"]


def local_secant(params, loss_fn, *, radius=.01):
    """One extra same-batch forward/backward along the joint negative gradient.

    Call after backward. loss_fn returns a deterministic scalar, with no backward,
    randomness or buffer updates. Weights are restored even on failure; autograd.grad
    does not accumulate into .grad. The result is not a Hessian norm bound.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    ps = [p for p in params if p.grad is not None]
    if not ps or len(set(map(id, ps))) != len(ps):
        raise ValueError("need distinct active parameters")
    norm = math.sqrt(sum(p.grad.double().square().sum().item() for p in ps))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("secant requires a finite nonzero gradient")
    saved = [p.detach().clone() for p in ps]
    try:
        with torch.no_grad():
            for p in ps:
                p.add_(p.grad, alpha=-radius / norm)
            dx2 = sum((p - old).double().square().sum().item() for p, old in zip(ps, saved))
        if not dx2:
            raise ValueError("secant step rounded to zero")
        with torch.enable_grad():
            shifted = torch.autograd.grad(loss_fn(), ps)
        dg2 = sum((v - p.grad).double().square().sum().item() for p, v in zip(ps, shifted))
        value = math.sqrt(dg2 / dx2)
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite local secant")
        return value
    finally:
        with torch.no_grad():
            for p, old in zip(ps, saved):
                p.copy_(old)


class SoftTriggeredPolar(Polar):
    """Zero damping through eta*L_hat <= 2*tau0, unless cosine reverses.

    curvature=None estimates L from successive weights and gradients per matrix.
    For noisy minibatches, set group['curvature'] to a same-batch local_secant
    before each step and disable the optional cosine channel. beta smooths either
    estimate, starting with the first measurement, not a synthetic prior.
    """

    def __init__(self, params, lr=.01, *, tau0=.04, curvature=None, beta=.95,
                 cosine_trigger=True, safety=1.1, softness=.25, weight_decay=0.):
        settings = dict(tau0=tau0, curvature=curvature, beta=beta,
                        cosine_trigger=cosine_trigger, safety=safety, softness=softness)
        super().__init__(params, lr, weight_decay, _settings=settings)

    def add_param_group(self, param_group):
        self.effective_lr({**self.defaults, **param_group})
        super().add_param_group(param_group)

    @staticmethod
    def effective_lr(group):
        _nonnegative(**{k: group[k] for k in ("tau0", "beta", "safety", "softness")})
        if group["curvature"] is not None:
            _nonnegative(curvature=group["curvature"])
        if not group["tau0"] or not group["softness"] or group["beta"] >= 1 or group["safety"] < 1:
            raise ValueError("need tau0,softness>0, beta<1, safety>=1")
        if not isinstance(group["cosine_trigger"], bool):
            raise ValueError("cosine_trigger must be boolean")
        return group["lr"]

    def _tau(self, p, g, group, eta):
        state = self.state[p]
        sample = group["curvature"]
        previous = state.get("prev_g")
        if sample is None:
            if "prev_p" in state:
                dx = (p - state["prev_p"]).double().norm().item()
                if dx:
                    sample = (g - previous).double().norm().item() / dx
            state["prev_p"] = p.detach().clone()
        else:
            state.pop("prev_p", None)
        cosine = 0.
        if group["cosine_trigger"] and previous is not None:
            cosine = torch.nn.functional.cosine_similarity(
                previous.double().flatten(), g.double().flatten(), dim=0, eps=1e-30).item()
        if group["cosine_trigger"] or group["curvature"] is None:
            state["prev_g"] = g.detach().clone()
        else:
            state.pop("prev_g", None)
        if sample is not None:
            old = state.get("curvature", sample)
            state["curvature"] = old + (1 - group["beta"]) * (sample - old)
        lam = state.get("curvature", 0.)
        edge = critical_damping(eta, lam, group["weight_decay"])
        excess = (eta * lam - 2 * group["tau0"]) / (2 * group["tau0"])
        t = min(1., max(0., excess, -cosine) / group["softness"])
        target = max(edge, group["tau0"]) if cosine < 0 else edge
        tau = group["safety"] * target * t*t*(3 - 2*t)
        state.update(tau=tau, cosine=cosine, triggered=tau > 0)
        return tau
