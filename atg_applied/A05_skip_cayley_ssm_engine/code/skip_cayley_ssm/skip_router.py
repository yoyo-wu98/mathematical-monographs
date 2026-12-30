"""Causal pin/rolling cache. The skip gate reuses the admission bit."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .cayley_state import unit


@dataclass(frozen=True)
class KVCache:
    keys: Tensor      # [B,H,m,D] raw keys; left-packed pins, right-aligned FIFO
    values: Tensor    # [B,H,m,V]
    valid: Tensor     # [B,H,m] bool

    def detach(self):
        return KVCache(self.keys.detach(), self.values.detach(), self.valid.detach())

    def lookup(self, queries: Tensor, fallback: Tensor) -> tuple[Tensor, Tensor]:
        """Exact equality read for distinct, supplied KV codes; first slot wins ties."""
        if not self.keys.size(-2):
            return fallback, torch.zeros_like(queries[..., 0], dtype=torch.bool)
        match = (queries.unsqueeze(-2) == self.keys.unsqueeze(-3)).all(-1)
        match = match & self.valid.unsqueeze(-2)
        hit = match.any(-1)
        ix = match.int().argmax(-1, keepdim=True).expand_as(fallback)
        return torch.where(hit.unsqueeze(-1), self.values.gather(-2, ix), fallback), hit


def _compact(accept, old_slots, length):
    """Indices into old-cache + chunk; non-admissions go to a discarded sentinel."""
    new = torch.arange(accept.size(-1), device=accept.device) + old_slots
    dest = torch.where(accept, accept.long().cumsum(-1), 0)
    out = dest.new_zeros(*dest.shape[:-1], length + 1)
    return out.scatter(-1, dest, new.expand_as(dest))[..., 1:]


class SkipRouter:
    """Per-head, causal routing. A supplied pin mask takes precedence over policy."""

    def __init__(self, cache_size: int, window_size: int = 0, *,
                 policy: str = "coherence", threshold: float = .25, anchors: int = 2):
        if not 0 <= window_size <= cache_size or not 0 <= threshold <= 1 or anchors < 1:
            raise ValueError("invalid cache/window/threshold/anchors")
        if policy not in ("known", "prefix", "coherence"):
            raise ValueError("policy must be known, prefix or coherence")
        self.m, self.w = cache_size, window_size
        self.p = cache_size - window_size
        self.policy, self.threshold, self.anchors = policy, threshold, min(anchors, self.p)

    def empty(self, k: Tensor, v: Tensor) -> KVCache:
        shape = (*k.shape[:2], self.m)
        return KVCache(k.new_zeros(*shape, k.size(-1)), v.new_zeros(*shape, v.size(-1)),
                       torch.zeros(shape, device=k.device, dtype=torch.bool))

    @torch.no_grad()
    def _admit(self, k, old, mask, count):
        b, h, t, _ = k.shape
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[:, None, :].expand(-1, h, -1)
            if mask.shape != (b, h, t) or mask.dtype != torch.bool or mask.device != k.device:
                raise ValueError("pin_mask must be bool [B,T] or [B,H,T] on input device")
            if (count + mask.sum(-1, keepdim=True) > self.p).any():
                raise ValueError("pin mask exceeds remaining exact capacity")
            return mask
        if not self.p:
            return torch.zeros_like(k[..., 0], dtype=torch.bool)
        if self.policy == "known":
            raise ValueError("known policy requires pin_mask")
        pos = torch.arange(t, device=k.device)
        if self.policy == "prefix":
            return count + pos < self.p

        # The first A admissions are unconditional. Decisions for later keys
        # see only those A keys; no access to future values or a history bank.
        a = self.anchors
        slots = torch.arange(a, device=k.device)
        ix = (slots - count).clamp(0, t - 1).unsqueeze(-1).expand(b, h, a, k.size(-1))
        anchors = torch.where((slots < count).unsqueeze(-1), old.keys[:, :, :a], k.gather(-2, ix))
        scores = (unit(k) @ unit(anchors).mT).abs().amax(-1)
        proposed = (pos + count < a) | (scores >= self.threshold)
        return proposed & (proposed.long().cumsum(-1) + count <= self.p)

    def __call__(self, k: Tensor, v: Tensor, cache: KVCache | None = None, *,
                 pin_mask: Tensor | None = None, q: Tensor | None = None,
                 scale: float = 1.) -> tuple[KVCache, Tensor, Tensor | None, Tensor | None]:
        """Return final cache, retained-at-write mask, attention and has-context mask.

        q=None skips the attention read. No eviction replay; the window contains
        the last w non-pinned tokens. Softmax includes the present token if admitted.
        """
        if k.ndim != 4 or k.shape[:-1] != v.shape[:-1] or not k.size(-2):
            raise ValueError("expected nonempty [B,H,T,D] keys and aligned values")
        old = self.empty(k, v) if cache is None else cache
        b, h, t, d = k.shape
        if (old.keys.shape != (b, h, self.m, d) or old.valid.shape != (b, h, self.m)
                or old.values.shape != (b, h, self.m, v.size(-1)) or old.valid.dtype != torch.bool):
            raise ValueError("cache dimensions/validity")
        if (old.keys.dtype != k.dtype or old.values.dtype != v.dtype
                or any(x.device != k.device for x in (v, old.keys, old.values, old.valid))):
            raise ValueError("cache device/dtype mismatch")
        p, w, m = self.p, self.w, self.m
        count = old.valid[..., :p].sum(-1, keepdim=True)
        pin = self._admit(k, old, pin_mask, count)
        local = ~pin if w else torch.zeros_like(pin)
        keep = pin | local
        if not m:
            return old, keep, None, None

        keys = torch.cat((old.keys, k), -2)
        vals = torch.cat((old.values, v), -2)
        slot = torch.arange(m, device=k.device)
        ix = slot.expand(b, h, m)
        valid = old.valid
        if p:
            added = _compact(pin, m, p)
            rank = (slot[:p] - count).clamp_min(0)
            fixed = torch.where(slot[:p] < count, slot[:p], added.gather(-1, rank))
            live = slot[:p] < count + pin.sum(-1, keepdim=True)
            ix = torch.cat([fixed, ix[..., p:]], -1)
            valid = torch.cat([live, valid[..., p:]], -1)
        if w:
            rolling = _compact(local, m, t)
            offset = local.sum(-1, keepdim=True) + slot[:w]
            fifo = torch.cat((ix[..., p:], rolling), -1).gather(-1, offset)
            live = offset + old.valid[..., p:].sum(-1, keepdim=True) >= w
            ix = torch.cat([ix[..., :p], fifo], -1)
            valid = torch.cat([valid[..., :p], live], -1)

        def select(bank):
            index = ix.unsqueeze(-1).expand(b, h, m, bank.size(-1))
            return torch.where(valid.unsqueeze(-1), bank.gather(-2, index), 0.)

        updated = KVCache(select(keys), select(vals), valid)
        if q is None:
            return updated, keep, None, None

        # Attention over old + new bank; mask both future and expired entries.
        time = torch.arange(t, device=k.device)
        causal = time[:, None] >= time[None, :]
        active = torch.cat([old.valid.unsqueeze(-2).expand(b, h, t, m),
                            causal & keep.unsqueeze(-2)], -1)
        if w:
            seen = local.long().cumsum(-1)
            old_ok = (slot < p) | (slot - p >= seen.unsqueeze(-1))
            new_ok = pin.unsqueeze(-2) | (seen.unsqueeze(-1) - seen.unsqueeze(-2) < w)
            active = active & torch.cat((old_ok, new_ok), -1)
        has = active.any(-1, keepdim=True)
        scores = (unit(q) @ unit(keys).mT) * scale
        logits = scores.masked_fill(~active, -torch.inf)
        weights = torch.where(has, logits, 0.).softmax(-1).masked_fill(~active, 0.)
        return updated, keep, weights @ vals, has
