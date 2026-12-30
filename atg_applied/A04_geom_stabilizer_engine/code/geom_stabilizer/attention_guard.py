"""Frozen REM boundary, soft-cap fold and low-gain control."""
from collections import OrderedDict
import math

import torch
from torch import nn
from torch.nn import functional as F

# y solves 2 y tanh(y) = 1. a* = cosh(y)^2, c* = 2 a*/y.
FOLD_Y = 0.7717023192091041
CRITICAL_A = math.cosh(FOLD_Y) ** 2
CRITICAL_C = 2 * CRITICAL_A / FOLD_Y


def fold_margin(a: float, c: float | None = None) -> float:
    """Positive: liquid. Zero: critical. Negative: frozen. None: no cap."""
    if not math.isfinite(a) or a < 0:
        raise ValueError("a must be finite and nonnegative")
    if c is None:
        return 1 - a
    if not math.isfinite(c) or c <= 0:
        raise ValueError("c must be finite and positive")
    z = math.exp(-4 * a / c)
    return 1 - a * (4 * z / (1 + z) ** 2)


def context_scale(n: int, a: float, c: float | None = None):
    """Return raw target sigma and cap C for an N-way row (N>=2)."""
    if not isinstance(n, int) or n < 2:
        raise ValueError("n must be an integer >= 2")
    fold_margin(a, c)
    return a * math.sqrt(2 * math.log(n)), None if c is None else c * math.log(n)


def standardized_cosine(q, k):
    """Promote low precision for the forward norm, not the leaf gradient.

    The 1e-12 normalization floor allows derivatives of order 1e12.
    FP16 leaves near zero are unsupported for training: keep Q/K and
    their gradient path in FP32 or wider, not just a forward cast.
    """
    if q.dtype in (torch.bfloat16, torch.float16):
        q, k = q.float(), k.float()
    return (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)) * math.sqrt(q.size(-1))


def masked_softmax(scores, allowed):
    """Boolean mask: True is visible. Empty rows have zero output and gradient."""
    if allowed is None:
        return scores.softmax(-1)
    empty = ~allowed.any(-1, keepdim=True)
    logits = scores.masked_fill(~allowed, -torch.inf).masked_fill(empty, 0.)
    return logits.softmax(-1).masked_fill(empty, 0.)


class _AttentionBase(nn.Module):
    @torch.no_grad()
    def chunked(self, q, k, v, attn_mask=None, *, is_causal=False, chunk_size=256):
        """Eval-only, bounded working memory; no full matrix or per-row history."""
        if self.training or self._observers:
            raise RuntimeError("chunked inference needs eval() and no active observers")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        m, n = q.size(-2), k.size(-2)
        if m == 0 or k.size(-2) != v.size(-2) or (is_causal and m > n):
            raise ValueError("invalid query, key or value lengths")
        if attn_mask is not None:
            attn_mask = torch.broadcast_to(attn_mask, (*attn_mask.shape[:-2], m, n))
        outputs = []
        for start in range(0, m, chunk_size):
            stop = min(m, start + chunk_size)
            end = n - m + stop if is_causal else n
            mask = None if attn_mask is None else attn_mask[..., start:stop, :end]
            outputs.append(self(q[..., start:stop, :], k[..., :end, :], v[..., :end, :],
                                mask, is_causal=is_causal))
        return torch.cat(outputs, dim=-2)

    def forward(self, q, k, v, attn_mask=None, *, is_causal=False, need_weights=False):
        if min(q.ndim, k.ndim, v.ndim) < 2 or q.size(-1) != k.size(-1) or k.size(-2) != v.size(-2):
            raise ValueError("incompatible Q, K, V shapes")
        if not q.is_floating_point() or q.dtype != k.dtype or q.dtype != v.dtype:
            raise ValueError("Q, K, V must have the same floating dtype")
        m, n = q.size(-2), k.size(-2)
        if min(m, n, q.size(-1)) < 1 or (is_causal and m > n):
            raise ValueError("empty attention or causal query longer than cache")
        mask = attn_mask
        if mask is not None and mask.dtype != torch.bool:
            raise TypeError("attn_mask must be boolean, True means visible")
        if is_causal:
            idx = torch.arange(n, device=q.device)
            causal = idx <= idx[-m:, None]
            mask = causal if mask is None else mask & causal
        z = standardized_cosine(q, k)
        if mask is not None:
            mask = torch.broadcast_to(mask, torch.broadcast_shapes(z.shape, mask.shape))
        raw, logits = self._scores(z, mask)
        weights = masked_softmax(logits, mask)
        if self._observers:
            for observe in tuple(self._observers.values()):
                observe(weights, raw, logits, mask, self.margin)
        out = F.dropout(weights, self.dropout_p, self.training).to(v.dtype) @ v
        return (out, weights) if need_weights else out


def _check_cap(c, dtype):
    # Normal finite caps for 2..2**63-1 visible keys including the scalar
    # coefficient itself. Reserve extra headroom for the score/cap quotient.
    info = torch.finfo(dtype)
    if c is not None and not (math.sqrt(info.tiny) <= c <= info.max / 64):
        raise ValueError("cap coefficient outside safe scoring dtype range")


class GeomAttentionGuard(_AttentionBase):
    """Attention on [..., queries, d], [..., keys, d], [..., keys, dv].

    Uses visible key counts per row, including right-aligned causal KV caches.
    Rejects unsafe requested scales in strict mode, otherwise projects them to
    a low-gain region, never to the high-gain re-entrant liquid branch.
    """

    def __init__(self, a=.6, c=4., *, max_a=.95, strict=False, dropout_p=0.):
        super().__init__()
        fold_margin(a, c)
        if not 0 < max_a < 1 or not 0 < a or not 0 <= dropout_p < 1:
            raise ValueError("need a>0, 0<max_a<1 and 0<=dropout_p<1")
        self.requested = a, c
        self.a = min(a, max_a)
        self.c = None if c is None else min(c, CRITICAL_C * (1 - 1e-6))
        if strict and self.requested != (self.a, self.c):
            raise ValueError("requested gain/cap outside conservative guard envelope")
        self.dropout_p = dropout_p
        self._observers = OrderedDict()

    @property
    def margin(self):
        return fold_margin(self.a, self.c)

    def _scores(self, z, mask):
        _check_cap(self.c, z.dtype)
        if mask is None:
            n = z.size(-1)
            scale, cap = context_scale(max(2, n), self.a, self.c)
        else:
            log_n = mask.sum(-1, keepdim=True).to(z.dtype).clamp_min(2).log()
            scale = self.a * (2 * log_n).sqrt()
            cap = None if self.c is None else self.c * log_n
        raw = z * scale
        logits = raw if cap is None else cap * (raw / cap).tanh()
        return raw, logits


def safe_gain_limit(c: float) -> float:
    """95% of the *first* fold root, or of 1 if there is no frozen interval."""
    if c is None:
        raise ValueError("learned guard requires a positive cap coefficient")
    fold_margin(0., c)
    if c < CRITICAL_C:
        return .95
    # b(a,c) is increasing through the first contact; b(a*,c) >= 1.
    lo, hi = 1., CRITICAL_A
    for _ in range(60):
        mid = (lo + hi) / 2
        if fold_margin(mid, c) > 0:
            lo = mid
        else:
            hi = mid
    return .95 * lo


class LearnedSafeQKNormGuard(_AttentionBase):
    """Trainable per-head multiplier on sqrt(d) * cosine, [...,heads,T,d].

    Below the ramp both gain and scores are unchanged. The ramp finishes
    below the uncapped critical a=1; after it only the low fold branch is used.
    Strict tail inequalities are real-arithmetic statements; rounding can
    flatten the tail. Extreme c and gains nonfinite after conversion to
    the scoring dtype are rejected, even on inactive rows.
    """

    def __init__(self, num_heads: int, *, init_gain=1., c=6., dropout_p=0.):
        super().__init__()
        if type(num_heads) is not int or num_heads < 1:
            raise ValueError("num_heads must be a positive integer")
        if not math.isfinite(init_gain) or not 0 <= dropout_p < 1:
            raise ValueError("need finite init_gain and 0<=dropout_p<1")
        self.c, self.a_safe = c, safe_gain_limit(c)
        self.gain = nn.Parameter(torch.full((num_heads,), float(init_gain)))
        self.dropout_p = dropout_p
        self._observers = OrderedDict()

    @property
    def margin(self):
        """Conservative lower bound on nominal margin, including the blend."""
        return min(1 - .99 * min(1., self.a_safe), fold_margin(self.a_safe, self.c))

    def _scales(self, n):
        _check_cap(self.c, n.dtype)
        # Clamp only for the arithmetic. Empty/singleton rows need no gain.
        log_n = n.clamp_min(2).log()
        u = (2 * log_n).sqrt()
        gain = self.gain.to(n.dtype)[:, None, None]
        if not torch.isfinite(gain).all():
            raise ValueError("gain outside finite scoring dtype range")
        limit = self.a_safe * u
        end = min(1., self.a_safe) * u
        knee = .86 * end
        width = limit - knee
        excess = (gain.abs() - knee).clamp_min(0.)
        tail = knee + width * (excess / torch.hypot(excess, width))
        eff = torch.where(gain.abs() <= knee, gain, gain.sign() * tail)
        eff = torch.where(n > 1, eff, 0.)
        t = ((eff.abs() - knee) / (.13 * end)).clamp(0., 1.)
        return eff, self.c * log_n, t.square() * (3 - 2*t)

    def effective_gain(self, n: int):
        """Differentiable vector of signed gains for a single visible count."""
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        dtype = torch.float64 if self.gain.dtype == torch.float64 else torch.float32
        return self._scales(self.gain.new_tensor(n, dtype=dtype))[0].flatten()

    def _scores(self, z, mask):
        if z.ndim < 3 or z.size(-3) != self.gain.numel():
            raise ValueError("QK head dimension must match num_heads")
        n = (z.new_tensor(z.size(-1)) if mask is None
             else mask.sum(-1, keepdim=True).to(z.dtype))
        scale, cap, gate = self._scales(n)
        raw = z * scale
        return raw, torch.lerp(raw, cap * (raw / cap).tanh(), gate)
