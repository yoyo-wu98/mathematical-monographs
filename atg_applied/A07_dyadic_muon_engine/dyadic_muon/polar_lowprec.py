"""CPU reference, not a low-bit matrix multiplication kernel."""
from time import perf_counter_ns as clock
import numpy as np

# Five-step Polar Express coefficients from karpathy/nanochat,
# nanochat/optim.py (polar_express_coeffs). Only the schedule is borrowed.
PE = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

from .formats import quantize, canonical


def separate(x):
    """Normalize by a shared power of two without materializing its inverse."""
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite block")
    peak = np.max(np.abs(a), initial=0.)
    e = int(np.frexp(peak)[1]) - 1 if peak else 0
    return np.ldexp(a, -e), e


def store_block(x, fmt, separate_first, rounding, rng):
    a, e = separate(x) if separate_first else (x, 0)
    return quantize(a, fmt, rounding, rng=rng), e


def _rank(s, shape):
    return int(np.count_nonzero(s > s[0] * max(shape) * np.finfo(np.float32).eps))


def polar(g, fmt="BF16", *, steps=5, exponent_separation=True,
          guard=True, compensate=True, stochastic_rounding=False, seed=0,
          rng=None, return_info=False, schedule=None, recover=None,
          profile=False):
    """Approximate partial polar with optional numerical rank recovery.

    The guard inspects the pre-store input and returns a truncated SVD
    direction in high precision if ranks disagree or a degree-five step
    escapes. This cost and these escapes must be counted.
    """
    if hasattr(g, "detach"):
        import torch
        if g.device.type != "cpu" or not g.is_floating_point():
            raise ValueError("floating CPU matrix required")
        result = polar(g.detach().double().numpy(), fmt, steps=steps,
                       exponent_separation=exponent_separation, guard=guard,
                       compensate=compensate, stochastic_rounding=stochastic_rounding,
                       rng=rng, seed=seed, return_info=return_info,
                       schedule=schedule, recover=recover, profile=profile)
        if return_info:
            return torch.from_numpy(result[0]).to(g.dtype), result[1]
        return torch.from_numpy(result).to(g.dtype)
    if np.iscomplexobj(g):
        raise ValueError("real matrix required")
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 2 or not g.size or steps < 1 or not np.isfinite(g).all():
        raise ValueError("nonempty finite matrix, positive step count required")
    fmt = canonical(fmt)
    rng = np.random.default_rng(seed) if rng is None else rng
    mode = "SR" if stochastic_rounding else "RN"
    schedule = ("mix" if guard else "raw") if schedule is None else schedule
    recover = guard if recover is None else recover
    if schedule not in ("raw", "mix", "pe", "wide") or (schedule == "pe" and steps != 5):
        raise ValueError("unknown polynomial or wrong PE budget")
    info = dict(exponent=0, fallback=False, selected=0, escaped=False,
                checks_ns=0, replacement_ns=0, direct_ns=0)
    if schedule == "wide":
        t = clock() if profile else 0
        ref, info["exponent"] = separate(g)
        u, s, vt = np.linalg.svd(ref, full_matrices=False)
        r = _rank(s, ref.shape)
        x = u[:, :r] @ vt[:r]
        if profile:
            info["direct_ns"] = clock() - t
        return (x, info) if return_info else x
    a, e = store_block(g, fmt, exponent_separation, mode, rng)
    info["exponent"] = e
    trans = a.shape[0] > a.shape[1]
    a = a.T if trans else a
    norm = np.linalg.norm(a)
    x = quantize(a / norm, fmt, mode, rng=rng) if norm else np.zeros_like(a)
    eye = np.eye(len(x))
    best, score, residual = x, np.inf, 0.
    if norm:
        for k in range(steps + 1):
            # FP32 work for reference Muon, binary64 accumulation otherwise.
            w = x.astype(np.float32) if fmt == "FP32" else x
            gram = w @ w.T
            if guard:
                err = np.linalg.norm(gram - eye)
                if err < score:
                    best, score, info["selected"] = x, err, k
                if not np.isfinite(err) or err > 4 * np.sqrt(len(x)):
                    info["escaped"] = True
                    break
            if k == steps:
                break
            if schedule == "mix" and k >= steps - 2:
                z = 1.5 * w - .5 * (gram @ w)
            elif schedule == "raw" or schedule == "mix":
                z = 3.4445 * w + (-4.775 * gram + 2.0315 * (gram @ gram)) @ w
            if schedule == "pe":
                # Evaluated instead of the fixed polynomial (see branch above).
                a0, b0, c0 = PE[k]
                z = a0 * w + (b0 * gram + c0 * (gram @ gram)) @ w
            if compensate:
                z = z + residual
            x = quantize(z, fmt, mode, rng=rng)
            if compensate:
                residual = z - x
    x = best if guard else x
    x = x.T if trans else x
    if recover:
        t = clock() if profile else 0
        ref, _ = separate(g)
        s = np.linalg.svd(ref, compute_uv=False)
        r = _rank(s, ref.shape)
        rx = _rank(np.linalg.svd(x, compute_uv=False), x.shape)
        info.update(rank_in=r, rank_candidate=rx)
        if profile:
            info["checks_ns"] = clock() - t
        if r != rx or info["escaped"]:
            t = clock() if profile else 0
            u, _, vt = np.linalg.svd(ref, full_matrices=False)
            x = u[:, :r] @ vt[:r]
            info["fallback"] = True
            if profile:
                info["replacement_ns"] = clock() - t
    return (x, info) if return_info else x
