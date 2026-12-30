"""Independent NumPy midpoint oracle for OCP MX v1.0 and two scale variants."""
import numpy as np
import torch

LEVELS = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
MID = (LEVELS[:-1]+LEVELS[1:])/2


def _codes(x):
    a = np.abs(x)
    i = np.searchsorted(MID, a)
    i += ((i % 2 == 1) & (a == MID[np.minimum(i, 6)]))
    return (i + np.signbit(x)*8).astype("u1")


def e2m1(x):
    return np.copysign(LEVELS[_codes(x) & 7], x)


def _convert(x, mode, c):
    z = x.astype(float).reshape(-1, 32)
    peak = np.max(np.abs(z), axis=1, keepdims=True)
    if mode == "rms":
        peak = np.sqrt(np.mean(z*z, axis=1, keepdims=True))*c
    raw = np.frexp(peak)[1]-3
    exp = np.where(peak == 0, -127, raw.clip(-127, 127))
    if mode == "opt_e8m0":
        candidates = (exp+np.arange(-1, 2)).clip(-127, 127)
        grid = np.exp2(candidates[..., None].astype(float))
        y = grid*e2m1(z[:, None, :]/grid)
        err = ((y-z[:, None, :])**2).sum(-1)
        exp = np.take_along_axis(candidates, err.argmin(1)[:, None], axis=1)
    scale = np.exp2(exp.astype(float))
    codes = _codes(z/scale)
    pairs = codes[:, ::2] | (codes[:, 1::2] << 4)
    data = np.hstack(((exp+127).astype("u1"), pairs))
    return (scale*e2m1(z/scale)).reshape(x.shape), data.reshape(*x.shape[:-1], x.shape[-1]//32, 17)


def pack(x):
    return _convert(x, "ocp", None)[1]


def quantize_mxfp4(x, mode, c):
    out = _convert(x.double().numpy(), mode, c)[0]
    return torch.from_numpy(out).to(torch.float64 if x.dtype == torch.float64 else torch.float32)


def pack_mxfp4_with_scale(x, mode, c):
    return torch.from_numpy(_convert(x.double().numpy(), mode, c)[1])
