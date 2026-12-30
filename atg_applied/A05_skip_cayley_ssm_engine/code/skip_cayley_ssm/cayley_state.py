"""Fast weights [B,H,V,D]; token tensors [B,H,T,D] or [B,H,T,V]."""
from __future__ import annotations

import torch
from torch import Tensor


def unit(x: Tensor) -> Tensor:
    """Keep the ordinary path bit-stable; rescale before squaring at extremes.

    Finite FP32/64, no flush-to-zero. This protects forward normalization;
    derivatives at zero and unrepresentably large inverse norms are not promised.
    """
    peak = x.detach().abs().amax(-1, keepdim=True)
    fmt = torch.finfo(x.dtype)
    unsafe = (peak < fmt.tiny**.5) | (peak >= (fmt.max / (2*x.size(-1)))**.5)
    x = x / torch.where(unsafe & (peak > 0), peak, 1.)
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x / torch.where(n > 0, n, 1.0)


def _plane(e, u, omega):
    # A near-collinear second vector defines no reliable plane.
    f = unit(u)
    for _ in range(2):
        f = f - (e * f).sum(-1, keepdim=True) * e
    active = (f.norm(dim=-1, keepdim=True) > 32 * torch.finfo(e.dtype).eps)
    active = active & e.ne(0).any(dim=-1, keepdim=True)
    f = unit(torch.where(active, f, 0.0))
    # tan(theta/2) = omega; reciprocal coordinates avoid overflow.
    w = torch.where(active, omega, 0.0)
    far = w.abs() > 1
    z = torch.where(far, torch.where(far, w, 1.0).reciprocal(), w)
    scale = 2 / (1 + z.square())
    return f, torch.where(far, -scale, -scale * z.square()), scale * z


def cayley_matrix(k: Tensor, u: Tensor, omega: Tensor) -> Tensor:
    """Dense diagnostic only. C=(I-S)(I+S)^-1, S=w(e f' - f e')."""
    e = unit(k)
    f, cm1, sn = _plane(e, u, omega)
    basis = torch.stack([e, f], -2)
    change = torch.stack([cm1 * e - sn * f, sn * e + cm1 * f], -2)
    return torch.eye(k.size(-1), dtype=k.dtype, device=k.device) + basis.mT @ change


def _factors(kind, e, u, beta, omega):
    # A = I + P^T R = (I - beta e e^T) C. First row of P is the write key.
    if kind == "delta":
        return e.unsqueeze(-2), (-beta * e).unsqueeze(-2)
    f, cm1, sn = _plane(e, u, omega)
    r0 = ((1 - beta) * cm1 - beta) * e - (1 - beta) * sn * f
    return torch.stack([e, f], -2), torch.stack([r0, sn * e + cm1 * f], -2)


def _panel(q, e, v, alpha, p, r, state):
    """Block forward substitution for all innovations, parallel within a panel."""
    t = q.size(-2)
    if t == 1:
        if p is not None:
            state = state + (state @ r.squeeze(-3).mT) @ p.squeeze(-3)
        state = state * alpha + v.mT @ e
        return q @ state.mT, state

    prefix = alpha.cumprod(-2)
    if p is None:  # diagonal GLA, alpha >= 1/2, panel <= 64
        weighted_q, scaled_k = q * prefix, e / prefix
        y = weighted_q @ state.mT + (weighted_q @ scaled_k.mT).tril() @ v
        return y, (state + v.mT @ scaled_k) * prefix[..., -1:, :]

    rank = p.size(-2)
    p, r = p.flatten(-3, -2), r.flatten(-3, -2)
    # D[i,j] = alpha[j+1] ... alpha[i] for j<=i. Mask before use.
    d = (prefix / prefix.mT).tril()
    lower = d.tril(-1).repeat_interleave(rank, -2).repeat_interleave(rank, -1)
    system = -(r @ p.mT) * lower
    inj = v if rank == 1 else torch.stack([v, torch.zeros_like(v)], -2).flatten(-3, -2)
    rhs = inj + prefix.repeat_interleave(rank, -2) * (r @ state.mT)
    z = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    weights = d.repeat_interleave(rank, -1)
    y = prefix * (q @ state.mT) + ((q @ p.mT) * weights) @ z
    end = prefix[..., -1:, :] * state + z.mT @ (p * weights[..., -1:, :].mT)
    return y, end


def scan(q: Tensor, k: Tensor, v: Tensor, u: Tensor, alpha: Tensor, beta: Tensor,
         omega: Tensor, state: Tensor | None = None, *, kind: str = "cayley",
         skip: Tensor | None = None, chunk_size: int = 32) -> tuple[Tensor, Tensor]:
    """Inclusive read after write. v is the injection, not multiplied by beta here.

    alpha in [0.5,1], beta in [0,2], omega finite, all [B,H,T,1].
    GLA also accepts per-coordinate alpha. skip is bool [B,H,T].
    Use chunk_size=1 for token recurrence. Keys are normalized; q is used as given.
    """
    if kind not in ("cayley", "delta", "gla") or not 1 <= chunk_size <= 64:
        raise ValueError("kind must be cayley/delta/gla and chunk_size in [1,64]")
    if k.ndim != 4 or k.shape != q.shape or k.shape != u.shape or not k.size(-2):
        raise ValueError("q,k,u must agree on nonempty [B,H,T,D]")
    if k.dtype not in (torch.float32, torch.float64):
        raise TypeError("scan requires float32 or float64")
    shape = k.shape[:-1]
    if v.ndim != 4 or v.shape[:-1] != shape or beta.shape != (*shape, 1) or omega.shape != beta.shape:
        raise ValueError("value or scalar gate dimensions")
    if alpha.shape != beta.shape and not (kind == "gla" and alpha.shape == k.shape):
        raise ValueError("alpha dimensions")
    if not ((alpha >= .5) & (alpha <= 1)).all() or not ((beta >= 0) & (beta <= 2)).all():
        raise ValueError("alpha outside [0.5,1] or beta outside [0,2]")
    if not torch.isfinite(omega).all():
        raise ValueError("nonfinite Cayley parameter")
    expected = (*shape[:2], v.size(-1), k.size(-1))
    if state is None:
        state = k.new_zeros(expected)
    if state.shape != expected:
        raise ValueError("state dimensions")
    if any(x.dtype != k.dtype or x.device != k.device for x in (q, v, u, alpha, beta, omega, state)):
        raise ValueError("state and inputs must share device and dtype")
    e = unit(k)
    if skip is not None:
        if skip.dtype != torch.bool or skip.shape != shape:
            raise ValueError("skip must be bool [B,H,T]")
        hold = skip.unsqueeze(-1)
        # Disabling the key disables the plane, eraser AND injection.
        e, alpha = torch.where(hold, 0.0, e), torch.where(hold, 1.0, alpha)
    p, r = (None, None) if kind == "gla" else _factors(kind, e, u, beta, omega)
    output = []
    for start in range(0, k.size(-2), chunk_size):
        s = slice(start, start + chunk_size)
        panel = (None, None) if p is None else (p[:, :, s], r[:, :, s])
        y, state = _panel(q[:, :, s], e[:, :, s], v[:, :, s], alpha[:, :, s], *panel, state)
        output.append(y)
    return torch.cat(output, -2), state
