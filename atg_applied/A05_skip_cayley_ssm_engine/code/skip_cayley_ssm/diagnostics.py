"""Small dense oracles and resource accounting; not used by the hot path."""
from __future__ import annotations

import torch
from torch import Tensor

from .cayley_state import scan
from .hybrid_layer import HybridState
from .skip_router import SkipRouter


def state_bytes(state: HybridState) -> dict[str, int]:
    """Tensor payload, excluding Python objects, training graph and workspaces."""
    c = state.cache
    n = lambda x: x.numel() * x.element_size()
    return {"memory": n(state.memory), "keys": n(c.keys), "values": n(c.values),
            "valid": n(c.valid)}


def frame_losses(keys: Tensor, hits: Tensor, beta: float = 1., gain: float = 1.):
    """Finite-frame squared Frobenius losses, BEFORE division by M."""
    def residual(k):
        gram = k @ k.T
        eye = torch.eye(len(k), device=k.device, dtype=k.dtype)
        b = torch.linalg.solve_triangular(eye + beta * gram.triu(1), gram, upper=True)
        return gain * b - eye

    return (residual(keys)[:, ~hits].square().sum().item(),
            residual(keys[~hits]).square().sum().item())


@torch.no_grad()
def adversarial_frame():
    """Compare analytic norms with actual routed reads on indicator values."""
    k = torch.tensor([[.6, .8], [1., 0.], [.8, .6]], dtype=torch.float64, device="cpu")
    hit = torch.tensor([False, True, False], device="cpu")
    expected = frame_losses(k, hit)
    k = k[None, None]
    values = torch.eye(3, dtype=k.dtype, device="cpu")[None, None]
    a = torch.ones_like(k[..., :1])
    cache, keep, _, _ = SkipRouter(1, policy="known")(k, values, pin_mask=hit[None])
    actual = []
    for mask in (None, keep):
        _, state = scan(k, k, values, k, a, a, 0*a, skip=mask)
        out, found = cache.lookup(k, k @ state.mT)
        if not torch.equal(found, keep):
            raise ArithmeticError("unexpected hits")
        actual.append((out - values).square().sum().item())
    exact = (634194 / 390625, 691776 / 390625)
    if max(abs(x - y) for pair in (actual, expected) for x, y in zip(pair, exact)) > 1e-12:
        raise ArithmeticError("frame does not match the finite-frame identity")
    return {"formula": expected, "observed": actual, "all_minus_skip_per_query": (actual[0]-actual[1])/3}
