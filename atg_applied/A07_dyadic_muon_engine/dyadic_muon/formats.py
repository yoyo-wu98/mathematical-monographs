"""Finite saturating binary stores. NumPy output is a binary64 decoding."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Format:
    p: int
    emin: int
    maximum: float

    @property
    def tick(self):
        return 2.0 ** (self.emin - self.p)


BF16 = Format(7, -126, 255 * 2.0**120)
FP16 = Format(10, -14, 65504.)
E4M3 = Format(3, -6, 448.)
E5M2 = Format(2, -14, 57344.)
E2M1 = Format(1, 0, 6.)
FORMATS = dict(BF16=BF16, FP16=FP16, E4M3=E4M3, E5M2=E5M2, E2M1=E2M1)
ALIASES = {"FP8-E4M3": "E4M3", "E4M3FN": "E4M3", "FP8-E5M2": "E5M2",
           "FP4-E2M1+E8M0": "MXFP4"}


def canonical(fmt):
    if isinstance(fmt, Format):
        return next(k for k, v in FORMATS.items() if v == fmt)
    name = str(fmt).upper().replace(" ", "")
    name = ALIASES.get(name, name)
    if name not in (*FORMATS, "MXFP4", "FP32"):
        raise ValueError("unknown format: " + name)
    return name


def mx_exponents(x):
    """One signed exponent per contiguous 32 values, zero-padded last block."""
    a = np.abs(np.asarray(x, dtype=np.float64)).ravel()
    if not np.isfinite(a).all():
        raise ValueError("finite inputs required")
    if a.size % 32:
        a = np.pad(a, (0, -a.size % 32))
    peak = a.reshape(-1, 32).max(axis=1)
    e = np.frexp(peak)[1] - 3
    return np.where(peak == 0, 0, np.clip(e, -127, 127)).astype(np.int16)


def _sr(u, a, shift, rng):
    # u = a / 2**shift. Draw uniformly below the exact binary denominator.
    lo = np.floor(u)
    prob = u - lo
    z = rng.random(u.shape) < prob
    scaled = prob * 2.0**53
    rare = (scaled != np.floor(scaled)) | ((a != 0) & (u == 0))
    if np.any(rare):
        z = np.asarray(z).copy()
        for j in np.flatnonzero(rare):
            n, d = float(a.flat[j]).as_integer_ratio()
            s = int(shift.flat[j])
            n <<= max(0, -s)
            d <<= max(0, s)
            bits = d.bit_length() - 1
            draw = int.from_bytes(rng.bytes((bits + 7) // 8), "little")
            z.flat[j] = (draw & (d - 1)) < n % d
    return lo + z


def quantize(x, fmt="BF16", rounding="RN", *, seed=0, rng=None):
    """RN or SR at adjacent codes; supply a Generator to advance a stream.

    Inputs are interpreted as finite binary64. FP32 is an RN carrier only.
    A CPU torch.Tensor is detached and returned decoded in torch.float64.
    """
    if hasattr(x, "detach"):
        import torch
        if x.device.type != "cpu" or x.is_complex():
            raise ValueError("real CPU tensors only")
        return torch.from_numpy(np.asarray(quantize(x.detach().double().numpy(),
                                fmt, rounding, seed=seed, rng=rng)))
    if np.iscomplexobj(x):
        raise ValueError("real inputs required")
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or rounding not in ("RN", "SR"):
        raise ValueError("finite inputs and RN/SR required")
    name = canonical(fmt)
    if name == "FP32":
        if rounding != "RN":
            raise ValueError("FP32 carrier requires RN")
        limit = float(np.finfo(np.float32).max)
        return np.clip(x, -limit, limit).astype(np.float32).astype(np.float64)
    if name == "MXFP4":
        e = np.repeat(mx_exponents(x), 32)[:x.size].reshape(x.shape).astype(np.int32)
        f = E2M1
        limit = np.ldexp(f.maximum, e)
    else:
        f = FORMATS[name]
        e, limit = 0, f.maximum
    a = np.minimum(np.abs(x), limit)
    shift = np.maximum(np.frexp(a)[1] - 1, f.emin + e) - f.p
    with np.errstate(under="ignore"):
        u = np.ldexp(a, -shift)
    q = (np.rint(u) if rounding == "RN" else
         _sr(u, a, shift, np.random.default_rng(seed) if rng is None else rng))
    return np.copysign(np.ldexp(q, shift), x)


def packed_bytes(n, fmt):
    name = canonical(fmt)
    if name == "MXFP4":
        return 17 * ((n + 31) // 32)
    bits = dict(FP32=32, BF16=16, FP16=16, E4M3=8, E5M2=8, E2M1=4)[name]
    return (n * bits + 7) // 8
