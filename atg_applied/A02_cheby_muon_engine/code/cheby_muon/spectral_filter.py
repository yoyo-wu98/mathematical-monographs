"""Small-side Gram kernels. No decompositions, solves or spectral norm calls."""
import math
from typing import NamedTuple

import torch
from torch import Tensor


class FilterResult(NamedTuple):
    signal: Tensor       # calibrated estimate in input units
    degree: Tensor       # last Gram degree evaluated, including misses
    crossed: Tensor      # first passage; amplitude may still be zero
    y_hat: Tensor        # in noise units
    amplitude: Tensor    # nu * w_F


def _batch(x: Tensor):
    if (x.device.type != "cpu" or x.layout != torch.strided or
            x.ndim not in (2, 3) or not x.numel() or not x.is_floating_point()):
        raise ValueError("expected nonempty real dense CPU [m,n] or [batch,m,n]")
    single = x.ndim == 2
    if single:
        x = x.unsqueeze(0)
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    tall = x.size(1) > x.size(2)
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite matrix")
    return x.mT if tall else x, tall, single


def _scaled(x):
    """Factor each matrix independently; use a unit divisor for exact zero."""
    x = x.double()
    peak = x.abs().amax(dim=(-2, -1))
    return x / peak.masked_fill(peak == 0, 1.)[..., None, None], peak


def _norm(x):
    y, peak = _scaled(x)
    return peak * torch.linalg.vector_norm(y, dim=(-2, -1))


def _unit(x):
    y, _ = _scaled(x)
    # A nonzero scaled matrix contains at least one entry of magnitude 1.
    return y / torch.linalg.vector_norm(y, dim=(-2, -1), keepdim=True).clamp_min_(1.)


def _checked(x, dtype):
    out = x.to(dtype)
    if not torch.isfinite(out).all():
        raise FloatingPointError("output exceeds destination precision")
    return out


def _mp(y, nu, max_degree, *, smooth=False, destination=None):
    """Batched wide input already divided by nu. Retire first hits individually."""
    b, m, n = y.shape
    g = m / n
    root = math.sqrt(g)
    cap = math.ceil(math.log(m) ** 2)
    if max_degree is not None:
        cap = min(cap, max_degree)
    threshold = math.sqrt(m) * math.log(m)
    # A Gram polynomial contains huge null components before cancellation.
    # Carry the *applied* polynomial only, in double even for FP32 inputs.
    dtype = destination or y.dtype
    y, nu = y.double(), nu.double()
    gram = torch.bmm(y, y.mT)
    if not torch.isfinite(gram).all():
        raise FloatingPointError("nonfinite MP Gram")
    cur = y
    op = gram.clone()
    op.diagonal(dim1=-2, dim2=-1).sub_(1 + g)
    op.div_(root)
    prev = None
    active = list(range(b))
    degrees = [cap] * b
    hits = [False] * b
    # Auto mode uses a soft first-passage rule. Only ambiguous crossings
    # need extra projections. Fixed MP and the public oracle stay literal.
    partial = {}
    remaining = [1.] * b
    chosen = torch.zeros_like(cur)
    for k in range(cap + 1):
        # At lambda=0 the growing characteristic root is 1/sqrt(g).
        # Reserve at least twelve mantissa bits; never silently truncate.
        if k * math.log2(n / m) > 80:
            raise FloatingPointError("unsupported MP null growth; lower max_degree")
        sizes = _norm(cur).tolist()
        keep = []
        for j, size in enumerate(sizes):
            if not math.isfinite(size):
                raise FloatingPointError("nonfinite MP recurrence; check the noise scale")
            i = active[j]
            if smooth and threshold and .8 * threshold < size < 1.2 * threshold:
                hits[i] |= size >= threshold
                weight = remaining[i] * _ramp(size / threshold, .8, 1.2)
                remaining[i] -= weight
                ray = cur[j] / size
                z = float((ray * (gram[i] @ ray)).sum())
                if z > (1 + root)**2:
                    w = math.sqrt((z - (1+root)**2) * (z - (1-root)**2) / z)
                    term = ray.mul_(float(nu[i]) * w * weight)
                    partial[i] = partial[i] + term if i in partial else term
                keep.append(j)
            elif size >= threshold:
                degrees[i], hits[i] = k, True
                if size:
                    chosen[i].copy_(cur[j]).div_(size)
            else:
                keep.append(j)
        if not keep or k == cap:
            break
        if len(keep) != len(active):
            active = [active[j] for j in keep]
            cur = cur[keep]
            op = op[keep]
            if prev is not None:
                prev = prev[keep]
        nxt = (torch.bmm(op, cur) if prev is None else
               torch.baddbmm(prev, op, cur, beta=-1))
        prev, cur = cur, nxt

    z = (chosen * torch.bmm(gram, chosen)).sum((-2, -1)).clamp_min_(0)
    y_hat = z.sqrt()
    # Factored discriminant; clamp BOTH factors to suppress the lower edge.
    disc = (z - (1 + root)**2).clamp_min_(0) * (z - (1 - root)**2).clamp_min_(0)
    amp = nu * (disc / z.clamp_min(torch.finfo(z.dtype).tiny)).sqrt()
    if not torch.isfinite(amp).all():
        raise FloatingPointError("nonfinite MP amplitude")
    chosen.mul_(amp[:, None, None])
    for i, extra in partial.items():
        chosen[i].mul_(remaining[i]).add_(extra)
        amp[i] = _norm(chosen[i])
    if smooth:
        for i, weight in enumerate(remaining):
            if i not in partial and weight != 1:
                chosen[i].mul_(weight)
                amp[i] *= weight
    chosen, amp = chosen.to(dtype), amp.to(dtype)
    if not torch.isfinite(amp).all() or not torch.isfinite(chosen).all():
        raise FloatingPointError("MP output exceeds destination precision")
    return FilterResult(chosen, torch.tensor(degrees),
                        torch.tensor(hits), _checked(y_hat, dtype), amp)


@torch.no_grad()
def chebyshev_mp(gradient: Tensor, nu: float | Tensor, max_degree: int | None = None):
    """Hard first passage and calibrated ray. Positive row-noise scale(s); zero on miss.

    nu is the entry noise standard deviation times sqrt(max(rows, cols)).
    A user cap can shorten, never extend, the paper's search. Returns FP32
    for reduced precision inputs. Not differentiable.
    """
    x, tall, single = _batch(gradient)
    if max_degree is not None and (type(max_degree) is not int or max_degree < 0):
        raise ValueError("max_degree must be a nonnegative integer or None")
    scale = torch.as_tensor(nu, dtype=torch.float64, device="cpu").expand(x.size(0))
    if not ((scale > 0) & scale.isfinite()).all():
        raise ValueError("nu must be finite and positive")
    with torch.autocast("cpu", enabled=False):
        r = _mp(x.double() / scale[:, None, None], scale, max_degree, destination=x.dtype)
    if tall:
        r = r._replace(signal=r.signal.mT)
    return FilterResult(*(v[0] for v in r)) if single else r


def _polar(x, damping, steps):
    _, m, _ = x.shape
    x = _unit(x).to(x.dtype)
    if not isinstance(damping, Tensor) and damping == 0:  # Jordan quintic, not the convergent cubic below
        for _ in range(steps):
            a = torch.bmm(x, x.mT)
            b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
            x = torch.baddbmm(x, b, x, beta=3.4445)
        return x

    # Shifted NS in Frobenius-normalized coordinates. The shift
    # stays inside R through every iteration, including for rank-deficient x.
    r = torch.bmm(x, x.mT)
    ridge = damping**2 / m
    if isinstance(ridge, Tensor):  # one relative shift per matrix
        ridge = ridge[:, None, None]
    d2 = r.abs().sum(-1).amax(-1, keepdim=True).unsqueeze(-1).add_(ridge)
    r.diagonal(dim1=-2, dim2=-1).add_(ridge.squeeze(-1) if isinstance(ridge, Tensor) else ridge)
    r.div_(d2)
    eye = torch.eye(m, dtype=x.dtype, device=x.device)
    eye.mul_(1.5)
    for j in range(steps):
        h = torch.add(eye, r, alpha=-0.5)
        inv = h if not j else torch.bmm(h, inv)
        if j + 1 < steps:
            r = torch.bmm(torch.bmm(h, r), h)
    return torch.bmm(inv, x.div_(d2.sqrt()))


@torch.no_grad()
def polar_ns(gradient: Tensor, damping: float = 1.0, steps: int | None = None):
    """Approximate SoftPolar with tau=damping*||G||_F/sqrt(m).

    Default steps=10 targets positive damping of order one, not uniform
    accuracy. For small explicit damping (e.g. 0.05), increase steps and
    check convergence, especially on ill-conditioned matrices.
    Damping zero explicitly selects raw Muon's quintic instead.
    """
    x, tall, single = _batch(gradient)
    if steps is None:
        steps = 5 if damping == 0 else 10
    if not (math.isfinite(damping) and damping >= 0 and type(steps) is int and steps > 0):
        raise ValueError("invalid damping or step count")
    with torch.autocast("cpu", enabled=False):
        out = _checked(_polar(x, damping, steps), x.dtype)
    if tall:
        out = out.mT
    return out[0] if single else out


def _ramp(x, left, right):
    """C1 transition with flat endpoints; works on scalars."""
    t = min(1., max(0., (x - left) / (right - left)))
    return t*t*(3 - 2*t)


def _check_half(g, h):
    if (not isinstance(h, Tensor) or h.shape != g.shape or h.device.type != "cpu"
            or h.layout != torch.strided or not h.is_floating_point()):
        raise ValueError("expected a matching dense real CPU microbatch gradient")
    if not torch.isfinite(h).all():
        raise FloatingPointError("nonfinite split gradient")


def _entry_variance(x, halves):
    """One FP32+ matrix. Compute in original entry units, not MP row units."""
    if halves is not None:
        a, b = halves
        _check_half(x, a)
        _check_half(x, b)
        diff, peak = _scaled(a.double() - b.double())
        half = float(peak) * .5
        var = float(diff.square().mean()) * half * half
        if not math.isfinite(var) or (half and not var):
            raise FloatingPointError("split variance outside FP64 range")
        return var
    if x.size(0) > x.size(1):
        x = x.T
    m, n = x.shape
    if m == 1:
        return 0.
    # For white noise the normalized second MP moment is about 1 + m/n.
    # Fit the trace scale only to MP-compatible spectra. Concentrated
    # spikes or nearly flat spectra provide no trustworthy white tail.
    size = float(_norm(x))
    if not size:
        return 0.
    y = x.double() / size
    gram = y @ y.T
    q = (m * float(gram.square().sum()) - 1) * (n / m)
    confidence = _ramp(q, .2, .7) * (1 - _ramp(q, 1.35, 2.))
    var = confidence * (size / (m*n)) * size
    if not math.isfinite(var):
        raise FloatingPointError("bulk variance outside FP64 range")
    return var


@torch.no_grad()
def noise_estimator(gradient: Tensor, split_grads=None, *, full_batch=False) -> float:
    """Estimate mean per-entry variance of one matrix gradient.

    Supply two independent equal-size mean gradients at the same weights
    for an unbiased estimate. With no split the two-moment MP fit is a
    conservative heuristic. Use full_batch for known deterministic data.
    """
    x, _, single = _batch(gradient)
    if not single or (full_batch and split_grads is not None):
        raise ValueError("expected one matrix and unambiguous noise source")
    if full_batch:
        return 0.
    with torch.autocast("cpu", enabled=False):
        return _entry_variance(gradient.to(x.dtype), split_grads)
