"""Qwen2-shaped offline PyTorch adapters. CPU, eval, float32, weight-only."""
from copy import deepcopy
from functools import partial
import math
import numpy as np
import torch
from torch import nn
from .gauge_3way import attention_cuts, diagonal_chain, hadamard, value_basis
from .dyadic_align import grid_search

METHODS = ("rtn", "smooth", "had", "lr", "rl", "joint", "aligned")
VALUE = ("identity","orient","polar","diagonal","cap","shrink","ridge","safe","bounded")
POLICIES = METHODS + VALUE + ("norm","reverse")
FORMATS = ("mxfp4", "int4", "asym4", "dyadic4")


def block_scale(peak, cap=6):
    """Exponent and step, including upward correction at FP32 boundaries."""
    e = (peak/cap).log2().ceil().clamp(-127, 127)
    e = e + ((peak/torch.exp2(e) > cap) & (e < 127))
    return e, torch.exp2(e)


def quantize(w, fmt="mxfp4", *, diagnostics=False):
    """Simulate contiguous last-axis blocks of 32, ties to even, no bit packing."""
    if (w.device.type != "cpu" or w.dtype != torch.float32 or not w.numel()
            or w.shape[-1] % 32 or not torch.isfinite(w).all()):
        raise ValueError("finite float32 CPU weights, width divisible by 32")
    if fmt not in FORMATS:
        raise ValueError("unknown weight format")
    a = w.reshape(-1, 32)
    m = a.abs().amax(1, keepdim=True)
    excess = 0.
    if fmt == "asym4":
        lo = a.amin(1, keepdim=True).clamp_max(0)
        hi = a.amax(1, keepdim=True).clamp_min(0)
        step = (hi/15-lo/15).clamp_min(1e-38)
        zero = (-lo/step).round().clamp(0, 15)
        y = ((a/step+zero).round().clamp(0, 15)-zero)*step
    elif fmt == "int4":
        step = (m/7).clamp_min(1e-38)
        y = (a/step).round().clamp(-7, 7)*step
    else:
        cap = 6 if fmt == "mxfp4" else 7
        _, step = block_scale(m, cap)
        t = (a/step).abs()
        if diagnostics:
            excess = max(0., float(t.max())/cap-1.)
        if fmt == "mxfp4":
            unit = torch.where(t < 2, 0.5, torch.where(t < 4, 1., 2.))
            t = (t/unit).round()*unit
        else:
            t = t.round()
        y = a.sign()*t.clamp_max(cap)*step
    if not torch.isfinite(y).all():
        raise FloatingPointError("decoded block outside float32")
    result = y.reshape(w.shape)
    return (result, excess) if diagnostics else result


def _array(x):
    return x.detach().double().numpy()


def _var(x):
    return max(1e-20, float(np.mean(np.square(x)))/64)


def _smooth(x, inputs):
    w = torch.stack([p.weight.abs().amax(0) for p in inputs]).amax(0)
    return (w.clamp_min(1e-8)/x.abs().amax(0).clamp_min(1e-8)).sqrt()


def _had(w):
    d = math.gcd(w.shape[1], 128)
    h = torch.from_numpy(hadamard(d)).float()
    return (w.reshape(-1, d)@h).reshape(w.shape)


def _attn_maps(block, x, d, method, log=None):
    q, k, v, o = [getattr(block, s+"_proj") for s in "qkvo"]
    kv, n = k.out_features//d, q.out_features//d
    if (kv < 1 or n % kv or n*d != q.out_features or kv*d != k.out_features
            or k.out_features != v.out_features or n*d != o.in_features or d % 2):
        raise ValueError("unsupported GQA geometry")
    gqa = n//kv
    if method in ("rtn", "smooth", "had", "norm"):
        h = hadamard(d) if method == "had" else np.eye(d)
        return [(np.eye(d), h)]*kv
    qs = _array(q(x)).reshape(len(x), kv, gqa, d)
    ks, vs = [_array(p(x)).reshape(len(x), kv, d) for p in (k, v)]
    os = _array(o.weight).reshape(o.out_features, kv, gqa, d)
    result = []
    for i in range(kv):
        proxy = (qs[:, i].reshape(-1, d), ks[:, i], vs[:, i],
                 os[:, i].reshape(-1, d).T)
        diag = {}
        g,h = attention_cuts(*proxy, list(map(_var, proxy)), method,diag)
        if log is not None:
            log.append(diag)
        if method in VALUE:
            h=value_basis(h,method)
        if method in ("safe","bounded"):
            g=np.diag(np.clip(np.diag(g)**.25,.5,2.))
        result.append((g,h))
    return result


def _apply_attn(ps, maps, d):
    q, k, v, o = ps
    repeats = q.out_features//k.out_features
    for i, (g, h) in enumerate(maps):
        for p, count, mat in ((q, repeats, g.T), (k, 1, np.linalg.inv(g)), (v, 1, h.T)):
            t = torch.from_numpy(mat).float()
            for j in range(i*count, (i+1)*count):
                sl = slice(j*d, (j+1)*d)
                p.weight[sl].copy_(t@p.weight[sl])
                if p.bias is not None:
                    p.bias[sl].copy_(t@p.bias[sl])
        t = torch.from_numpy(np.linalg.inv(h).T).float()
        for j in range(i*repeats, (i+1)*repeats):
            sl = slice(j*d, (j+1)*d)
            o.weight[:, sl].copy_(o.weight[:, sl]@t)


def mlp_gains(raw, method):
    """Keep the solver's float64 gains through regularization, then cast once."""
    if method in ("safe", "bounded"):
        raw = [np.clip(t**.25, .5, 2.) for t in raw]
    return tuple(torch.from_numpy(s).float() for s in raw)


def _mlp_maps(block, x, method, log=None, *, cache=None):
    if method in ("rtn", "smooth", "had"):
        return torch.ones(x.shape[1]), torch.ones(block.up_proj.out_features)
    if method == "norm":
        return torch.ones(x.shape[1]), (block.down_proj.weight.norm(dim=0) /
                    block.up_proj.weight.norm(dim=1).clamp_min(1e-10)).clamp_min(1e-10).sqrt()
    gate = block.act_fn(block.gate_proj(x))
    rms = gate.square().mean(0).sqrt().clamp_min(1e-8)
    proxy = (_array(x), _array(block.up_proj.weight.T*rms), _array(block.down_proj.weight.T))
    sx,sz=diagonal_chain(*proxy, list(map(_var, proxy)), method,log)
    if cache is not None:
        cache[:] = [sx, sz]
    return mlp_gains((sx, sz), method)


@torch.no_grad()
def fold_(block, calibration, *, norm=None, method="aligned", fmt="mxfp4",
          head_dim=None, search=False, fixed=None, rounded=None, maps=None,
          diagnostics=None):
    """Modify a disposable eval block once. Supply post-norm calibration.

    If supplied, norm must be the private preceding affine RMSNorm.
    Without norm the simulated input change is undone in decoded weights.
    fmt=None is a clean identity experiment. Returns the three grid shifts.
    """
    if (method not in POLICIES or fmt not in (*FORMATS, None) or block.training
            or calibration.ndim < 2 or calibration.device.type != "cpu"
            or calibration.dtype != torch.float32 or not calibration.numel()
            or not torch.isfinite(calibration).all()):
        raise ValueError("check method, format and eval CPU calibration")
    x = calibration.reshape(-1, calibration.shape[-1])
    att = hasattr(block, "q_proj")
    names = "qkvo" if att else ("gate", "up", "down")
    ps = [getattr(block, s+"_proj") for s in names]
    ins = ps[:-1]
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in block.parameters()):
        raise ValueError("expected CPU float32 model")
    if any(p.in_features != x.shape[1] for p in ins) or (
            fmt is not None and any(p.in_features % 32 for p in ps)):
        raise ValueError("projection or group dimensions")
    if norm is not None and (norm.weight.shape != (x.shape[1],)
                             or getattr(norm, "bias", None) is not None
                             or norm.weight.device.type != "cpu" or norm.weight.dtype != torch.float32):
        raise ValueError("require matching scale-only RMSNorm")
    scale = _smooth(x, ins) if method == "smooth" else torch.ones(x.shape[1])
    if att:
        d = head_dim or block.head_dim
        if maps is None:
            maps = _attn_maps(block, x, d, method)
        _apply_attn(ps, maps, d)
    else:
        scale0, z = _mlp_maps(block, x, method) if maps is None else maps
        scale *= scale0
        ps[1].weight.mul_(z[:, None])
        if ps[1].bias is not None:
            ps[1].bias.mul_(z)
        ps[-1].weight.div_(z)
    for p in ins:
        p.weight.div_(scale)
    shifts = (0., 0., 0.)
    if fixed is not None or ((search or method=="aligned") and fmt is not None):
        weights = [_had(p.weight) if method=="had" and p in ins else p.weight for p in ps]
        shifts = tuple(fixed) if fixed is not None else grid_search(
            weights, partial(quantize,fmt=fmt),diagnostics=diagnostics)
        if len(shifts)!=3 or any(8*t not in range(-4,4) for t in shifts) or (not att and shifts[2]):
            raise ValueError("illegal shifts")
        a, b, t = shifts
        scale *= 2.**a
        for p, exponent in zip(ins, (t, -t, b) if att else (0., b)):
            p.weight.mul_(2.**(exponent-a))
            if p.bias is not None:
                p.bias.mul_(2.**exponent)
        ps[-1].weight.mul_(2.**(-b))
    if norm is not None:
        norm.weight.mul_(scale)
    for name,p in zip(names,ps):
        w = p.weight
        if fmt is not None and (rounded is None or name in rounded):
            if method == "had" and p in ins:
                w.copy_(_had(quantize(_had(w), fmt)))
            else:
                w.copy_(quantize(w, fmt))
        if norm is None and p in ins:
            w.mul_(scale)
    return shifts


class QuantizedBlock(nn.Module):
    """Drop-in eval simulator retaining the block's forward convention."""
    def __init__(self, block, calibration, **options):
        super().__init__()
        if options.get("norm") is not None:
            raise ValueError("use fold_ for an owned norm/block pair")
        self.block = deepcopy(block).eval()
        self.shifts = fold_(self.block, calibration, **options)
        self.eval()

    def forward(self, *args, **kwargs):
        return self.block(*args, **kwargs)
