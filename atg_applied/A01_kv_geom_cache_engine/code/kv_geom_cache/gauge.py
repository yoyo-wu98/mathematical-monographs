"""Column-vector gauges. All fitting and projection folding are offline, on CPU."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor


def power(a: Tensor, p: float) -> Tensor:
    e, u = torch.linalg.eigh((a + a.mT) * .5)
    if (e <= 0).any():
        raise ValueError("Moment must be positive definite; use a positive ridge")
    return (u * e.pow(p).unsqueeze(-2)) @ u.mT


def transport(a: Tensor, b: Tensor) -> Tensor:
    """Positive solution M A M = B, not a geodesic midpoint."""
    a, b = a.double(), b.double()
    root = power(a, .5)
    inv = torch.linalg.inv(root)
    m = inv @ power(root @ b @ root, .5) @ inv
    return (m + m.mT) / 2


def ridge(a, r):
    d = a.size(-1)
    return a + torch.eye(d, dtype=a.dtype) * (a.diagonal(dim1=-2, dim2=-1)
                .mean(-1).clamp_min(1e-12) * r)[..., None, None]


def gram(x):
    # [batch, physical head, samples, feature] -> [head, feature, feature]
    x = x.double()
    return (x.mT @ x).mean(0) / x.size(-2)


def hadamard(d):
    if d < 1 or d & (d - 1):
        raise ValueError("Hadamard width must be a power of two")
    h = torch.ones(1, 1, dtype=torch.double)
    while h.size(0) < d:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h / math.sqrt(d)


def pair_lift(a: Tensor, b: Tensor, phase=0.) -> Tensor:
    """T_j=(tr B_j/tr A_j)^.25 R(phi_j), in split-half RoPE ordering."""
    def traces(x):
        u, v = x.double().diagonal(dim1=-2, dim2=-1).chunk(2, -1)
        return u + v
    if a.shape != b.shape or a.size(-1) % 2 or a.size(-2) != a.size(-1):
        raise ValueError("Expected matching even square moments")
    ka, qb = traces(a), traces(b)
    if (ka <= 0).any() or (qb <= 0).any():
        raise ValueError("Nonpositive plane energy")
    gain = (qb / ka).pow(.25)
    phi = torch.as_tensor(phase, dtype=gain.dtype)
    c, s = [torch.diag_embed(f(phi) * gain) for f in (torch.cos, torch.sin)]
    return torch.cat((torch.cat((c, -s), -1), torch.cat((s, c), -1)), -2)


def fit_phase(k, bits=4, group=32, *, refine=False):
    """Select a free phase independently per plane by fit-set channel-grid SSE."""
    from .quant import quantize
    n, d = k.shape[-2:]
    x = k[..., :n//group*group, :].double()
    if not x.size(-2):
        raise ValueError("Need one complete key tile")
    costs = []
    for i in range(8):
        a = i * math.pi / 16
        left, right = x.chunk(2, -1)
        y = x * math.cos(a) + torch.cat((-right, left), -1) * math.sin(a)
        reconstructed = quantize(y, bits, group, channel=True, refine=refine).decode()
        costs.append((y-reconstructed).square().mean((0, 2)).reshape(-1, 2, d//2).sum(1))
    return torch.stack(costs).argmin(0).double() * (math.pi / 16)


@dataclass(frozen=True)
class Gauge:
    key: Tensor
    value: Tensor

    @classmethod
    def fit(cls, q, k, v, out_weight=None, *, phase=0., value_mode="balance", reg=.01):
        """Fit on calibration activations. A query moment is shared across its GQA group."""
        h, d = k.size(1), k.size(-1)
        if q.size(1) % h or v.shape != k.shape or q.size(-1) != d:
            raise ValueError("Incompatible GQA shapes")
        queries = q.reshape(q.size(0), h, -1, d)
        t = pair_lift(ridge(gram(k), reg), ridge(gram(queries), reg), phase)
        eye = torch.eye(d, dtype=torch.double).expand(h, -1, -1)
        if value_mode == "balance":
            b = eye
            if out_weight is not None:
                o = out_weight.detach().double().view(-1, h, q.size(1)//h, d).permute(1, 2, 0, 3)
                b = (o.mT @ o).mean(1)
            s = power(transport(ridge(gram(v), reg), ridge(b, reg)), .5)
        elif value_mode == "hadamard":
            s = hadamard(d).expand_as(eye)
        elif value_mode == "identity":
            s = eye
        else:
            raise ValueError("Unknown value mode")
        return cls(t, s)

    def transform(self, q, k, v):
        t = self.key.repeat_interleave(q.size(1)//k.size(1), 0)
        return q @ torch.linalg.inv(t).to(q), k @ self.key.mT.to(k), v @ self.value.mT.to(v)

    def restore_values(self, y):
        inv = torch.linalg.inv(self.value).mT.repeat_interleave(y.size(1)//len(self.value), 0)
        return y @ inv.to(y)

    @torch.no_grad()
    def fold_(self, attn):
        """Modify one *copy* of a plain separate-projection attention layer, once."""
        if getattr(attn, '_kv_geom_folded', False):
            raise ValueError("Gauge already folded")
        if any(getattr(attn, name, None) is not None for name in ("q_norm", "k_norm", "q_layernorm", "k_layernorm")):
            raise ValueError("Cannot commute a gauge through Q/K normalization")
        t, s = self.key.double(), self.value.double()
        h, d, _ = t.shape
        if s.shape != t.shape or d % 2:
            raise ValueError("Expected square split-half gauge for each physical head")
        # A generator with unequal positive frequencies detects cross-plane mixing.
        j = torch.diag(torch.arange(1, 1+d//2, dtype=t.dtype))
        z = torch.zeros_like(j)
        gen = torch.cat([torch.cat([z, -j], 1), torch.cat([j, z], 1)])
        if not torch.allclose(t @ gen, gen @ t, atol=1e-10, rtol=1e-10):
            raise ValueError("Key lift does not commute with split-half RoPE")
        r, rem = divmod(attn.q_proj.out_features, h*d)
        if rem or not r or getattr(attn, 'head_dim', d) != d:
            raise ValueError("Invalid GQA projection width")
        updates = []
        for proj, m in [(attn.q_proj, torch.linalg.inv(t).mT.repeat_interleave(r, 0)),
                        (attn.k_proj, t), (attn.v_proj, s)]:
            for param in (proj.weight, proj.bias):
                if param is not None:
                    p = param.double().reshape(len(m), d, -1)
                    updates.append((param, (m @ p).reshape_as(param).to(param)))
        w = attn.o_proj.weight
        o = w.double().view(w.size(0), h*r, d).transpose(0, 1)
        new = o @ torch.linalg.inv(s).repeat_interleave(r, 0)
        updates.append((w, new.transpose(0, 1).reshape_as(w).to(w)))
        if any(not torch.isfinite(y).all() for _, y in updates):
            raise OverflowError("Projection dtype overflow")
        for param, new in updates:
            param.copy_(new)
        attn._kv_geom_folded = True
        return attn
