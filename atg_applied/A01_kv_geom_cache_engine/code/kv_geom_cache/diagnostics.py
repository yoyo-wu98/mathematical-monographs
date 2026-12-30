"""Storage accounting and reference attention error, independent of allocator RSS."""
from dataclasses import fields, is_dataclass

import torch


def tensor_bytes(*roots):
    """Count each distinct CPU storage once, including retained base storage of views."""
    seen = set()
    def count(x):
        if torch.is_tensor(x):
            s = x.untyped_storage()
            key = (x.device, s.data_ptr())
            if key in seen:
                return 0
            seen.add(key)
            return s.nbytes()
        if is_dataclass(x):
            return sum(count(getattr(x, f.name)) for f in fields(x))
        if isinstance(x, dict):
            return count(tuple(x.values()))
        if isinstance(x, (list, tuple)):
            return sum(map(count, x))
        return 0
    return count(roots)


def compare(q, k, v, q_hat, k_hat, v_hat, positions=None, gauge=None):
    """Full-reference vs compressed attention for independent, unmasked probe queries."""
    q, k, v, q_hat, k_hat, v_hat = (x.double() for x in (q, k, v, q_hat, k_hat, v_hat))
    b, heads, m, d = q.shape
    h = k.size(1)
    def attend(query, key, value):
        logits = query.reshape(b, h, -1, d) @ key.mT / d**.5
        p = logits.softmax(-1)
        return logits, p, (p @ value).reshape(b, heads, m, d)
    ref, p, y = attend(q, k, v)
    z, _, pred = attend(q_hat, k_hat, v_hat)
    if gauge is not None:
        pred = gauge.restore_values(pred)
    if positions is not None:
        idx = positions.long().unsqueeze(-2).expand(-1, -1, ref.size(-2), -1)
        ref, p = ref.gather(-1, idx), p.gather(-1, idx)
    return dict(mse=float((pred-y).square().mean()), energy=float(y.square().mean()),
                relative=float((pred-y).norm()/y.norm().clamp_min(1e-30)),
                max_logit=float((z-ref).abs().max()), lost_mass=float((1-p.sum(-1)).clamp_min(0).mean()))
