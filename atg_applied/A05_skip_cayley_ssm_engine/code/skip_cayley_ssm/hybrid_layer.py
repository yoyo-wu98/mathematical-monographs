"""Pre-normalized residual mixer with caller-owned streaming state."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn, Tensor
from torch.nn import functional as F

from .cayley_state import scan, unit
from .skip_router import KVCache, SkipRouter


@dataclass(frozen=True)
class HybridState:
    memory: Tensor
    cache: KVCache

    def detach(self):
        return HybridState(self.memory.detach(), self.cache.detach())

    def reorder(self, indices: Tensor):
        """Batch selection, including repeated beam indices."""
        c = self.cache
        return HybridState(self.memory.index_select(0, indices),
                           KVCache(*(x.index_select(0, indices) for x in (c.keys, c.values, c.valid))))


class SkipCayleyHybridBlock(nn.Module):
    """[B,T,d_model] -> same shape. Pass return_state=True to continue later."""

    def __init__(self, d_model: int, num_heads: int, cache_size: int = 8, *,
                 window_size: int = 0, routing: str = "coherence", threshold: float = .25,
                 anchors: int = 2, chunk_size: int = 32, kind: str = "cayley",
                 skip_write: bool = True, residual: bool = True):
        super().__init__()
        if num_heads < 1 or d_model < 1 or d_model % num_heads:
            raise ValueError("d_model must be a positive multiple of num_heads")
        if kind not in ("gla", "delta", "cayley") or not 1 <= chunk_size <= 64:
            raise ValueError("invalid recurrence or chunk_size")
        self.d_model, self.heads, self.d = d_model, num_heads, d_model // num_heads
        self.kind, self.skip_write, self.residual = kind, skip_write, residual
        self.chunk_size = chunk_size
        self.router = SkipRouter(cache_size, window_size, policy=routing,
                                 threshold=threshold, anchors=anchors)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, 4 * d_model + 3 * num_heads)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, state: HybridState | None = None, *,
                pin_mask: Tensor | None = None, return_state: bool = False):
        if x.ndim != 3 or x.size(-1) != self.d_model or not x.size(1):
            raise ValueError("expected nonempty [B,T,d_model]")
        b, t, _ = x.shape
        if pin_mask is not None and pin_mask.shape not in ((b, t), (b, self.heads, t)):
            raise ValueError("pin_mask dimensions")
        h, d = self.heads, self.d
        features = self.proj(self.norm(x)).reshape(b, t, h, 4*d + 3).transpose(1, 2)
        # Solve and accumulate in at least fp32, even with CPU autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = features.double() if features.dtype == torch.float64 else features.float()
            q, k, v, u, decay, write, mix = z.split((d, d, d, d, 1, 1, 1), dim=-1)
            q = unit(q)
            if self.kind == "gla":
                decay = decay + u
            a = .5 + .499 * torch.sigmoid(3.5 + decay)
            beta = write.sigmoid()
            omega = .25 * torch.tanh(u.mean(-1, keepdim=True) * math.sqrt(d))
            memory = state.memory if state is not None else None
            cache = state.cache if state is not None else None
            parts = []
            for start in range(0, t, self.chunk_size):
                s = slice(start, start + self.chunk_size)
                mask = None if pin_mask is None else pin_mask[..., s]
                cache, keep, context, has = self.router(
                    k[:, :, s], v[:, :, s], cache, pin_mask=mask,
                    q=q[:, :, s], scale=math.sqrt(d))
                y, memory = scan(
                    q[:, :, s], k[:, :, s], beta[:, :, s] * v[:, :, s], u[:, :, s],
                    a[:, :, s], beta[:, :, s], omega[:, :, s], memory,
                    kind=self.kind, skip=keep if self.skip_write and self.router.m else None,
                    chunk_size=self.chunk_size)
                gate = mix[:, :, s].sigmoid()
                if context is not None:
                    y = torch.lerp(y, context, gate * has)
                else:
                    y = y * (2 * gate)
                parts.append(y)
            hidden = torch.cat(parts, dim=2)
            hidden = F.normalize(hidden, dim=-1, eps=1e-5) * math.sqrt(d) * F.silu(u)
            hidden = hidden.transpose(1, 2).reshape(b, t, -1)
        y = self.out(hidden.to(features.dtype))
        if self.residual:
            y = x + y
        return (y, HybridState(memory, cache)) if return_state else y

    def step(self, token: Tensor, state: HybridState | None = None, *,
             pin_mask: Tensor | None = None) -> tuple[Tensor, HybridState]:
        """One [B,d_model] token, optional [B] or [B,H] mask."""
        if token.ndim != 2:
            raise ValueError("step expects [B,d_model]")
        mask = None if pin_mask is None else pin_mask.unsqueeze(-1)
        y, state = self(token.unsqueeze(1), state, pin_mask=mask, return_state=True)
        return y[:, 0], state
