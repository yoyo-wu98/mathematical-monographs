"""Byte-packed affine channel K, token V and optional fitted post-RoPE codecs."""
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from .gauge import gram, hadamard, power, ridge, transport


def _lanes(bits):
    if bits not in (2, 4):
        raise ValueError("Expected INT2 or INT4")
    return 8 // bits


def pack(codes: Tensor, bits: int) -> Tensor:
    """Pack validated unsigned grid indices along the last dimension, low lane first."""
    lanes = _lanes(bits)
    if codes.dtype != torch.uint8 or codes.size(-1) % lanes:
        raise ValueError("Use aligned uint8 codes")
    # Split into contiguous planes, avoiding per-scalar loops and int64 reductions.
    x = codes.chunk(lanes, -1)
    if bits == 4:
        return x[0] | (x[1] << 4)
    return x[0] | (x[1] << 2) | (x[2] << 4) | (x[3] << 6)


def unpack4_into(data: Tensor, dest: Tensor) -> Tensor:
    """Two vectorized uint8 lanes written directly into reusable output storage."""
    if (data.dtype != torch.uint8 or dest.dtype != torch.uint8
            or dest.shape != (*data.shape[:-1], data.size(-1)*2)):
        raise ValueError("Use a matching pair of uint8 planes")
    lo, hi = dest.chunk(2, -1)
    torch.bitwise_and(data, 15, out=lo)
    torch.bitwise_right_shift(data, 4, out=hi)
    return dest


def unpack(data: Tensor, bits: int) -> Tensor:
    lanes = _lanes(bits)
    if bits == 4:
        return unpack4_into(data, data.new_empty(*data.shape[:-1], data.size(-1)*2))
    return torch.cat([(data >> (i*bits)) & 3 for i in range(lanes)], -1)


@dataclass
class Grid:
    payload: Tensor
    low: Tensor
    high: Tensor | None
    bits: int
    group: int
    channel: bool

    def decode(self):
        x = unpack(self.payload, self.bits).float()
        if self.high is None:
            mid = (1 << (self.bits - 1)) - 1
            return x.sub_(mid).mul_(self.low.float() / mid)
        y = _tiles(x, self.group, self.channel)
        lo = self.low.float()
        return y.mul_((self.high.float() - lo) / (2**self.bits-1)).add_(lo).view_as(x)

    def select(self, idx):
        self.payload = self.payload.index_select(0, idx)
        self.low = self.low.index_select(0, idx)
        if self.high is not None:
            self.high = self.high.index_select(0, idx)


def _tiles(x, g, channel):
    b, h, n, d = x.shape
    return x.reshape(b, h, n//g, g, d) if channel else x.reshape(b, h, n, d//g, g)


def quantize(x: Tensor, bits=4, group=32, *, channel=False, symmetric=False, refine=False):
    """GQA input is [batch, kv_head, time, width]. No padding or hidden FP master."""
    if x.ndim != 4 or not x.is_floating_point() or not x.numel() or x.size(-1) % _lanes(bits):
        raise ValueError("Expected nonempty aligned rank-4 floats")
    if group < 1 or (not symmetric and x.size(-2 if channel else -1) % group):
        raise ValueError("Incomplete grid; keep partial time tiles in the residual")
    x = x.detach().float()
    if symmetric:
        hi = x.abs().amax(-1, keepdim=True).half()
        if not torch.isfinite(hi).all():
            raise OverflowError("Nonfinite FP16 scale")
        mid = (1 << (bits-1)) - 1
        code = (x * (mid / hi.float().clamp_min(1e-20))).round_().clamp_(-mid, mid).add_(mid)
        return Grid(pack(code.byte(), bits), hi, None, bits, group, False)

    y = _tiles(x, group, channel)
    axis = -2 if channel else -1
    lo, hi = torch.aminmax(y, dim=axis, keepdim=True)
    lo, hi = lo.half(), hi.half()
    if not (torch.isfinite(lo).all() and torch.isfinite(hi).all()):
        raise OverflowError("Nonfinite FP16 endpoints")
    levels = 2**bits - 1

    def assign(a, b):
        left = a.float()
        return ((y-left) * (levels / (b.float()-left).clamp_min(1e-20))).round_().clamp_(0, levels)

    c = assign(lo, hi)
    if refine:
        # One Lloyd regression step. Accept only improvements *after* FP16 rounding.
        def avg(t):
            return t.mean(axis, keepdim=True)
        mu, center = avg(c), avg(y)
        z = c - mu
        step = avg(z*y) / avg(z.square()).clamp_min(1e-20)
        a = center - step*mu
        a, b = a.half(), (a + step*levels).half()
        trial = assign(a, b)

        def sse(code, left, right):
            decoded = code * ((right.float()-left.float())/levels) + left.float()
            return (y.double()-decoded.double()).square().sum(axis, keepdim=True)
        ok = (a < b) & (sse(trial, a, b) < sse(c, lo, hi))
        lo, hi, c = torch.where(ok, a, lo), torch.where(ok, b, hi), torch.where(ok, trial, c)
    return Grid(pack(c.reshape_as(x).byte(), bits), lo, hi, bits, group, channel)


def allocate_bits(costs: Sequence[float], budget: int) -> tuple[int, ...]:
    """Exact equal-width minimizer of sum(cost_h 4^-b_h) for b_h in {2,4}."""
    a = torch.as_tensor(costs, dtype=torch.double)
    if a.ndim != 1 or not len(a) or (a < 0).any() or not a.isfinite().all() or budget < 2*len(a):
        raise ValueError("Invalid sensitivity or insufficient bit budget")
    chosen = a.argsort(descending=True, stable=True)[:(budget-2*len(a))//2]
    bits = torch.full((len(a),), 2)
    bits[chosen] = 4
    return tuple(bits.tolist())


def _probs(q, k):
    # Last m causal queries; [B,H,R*M,N] without expanding K/V to query heads.
    b, heads, m, d = q.shape
    h, n = k.size(1), k.size(2)
    z = q.reshape(b, h, -1, d) @ k.mT / d**.5
    mask = torch.arange(n)[None, :] > torch.arange(n-m, n)[:, None]
    return z.view(b, heads, m, n).masked_fill_(mask, -torch.inf).softmax(-1).view(b, h, -1, n)


def sensitivities(q, k, v):
    """Per-group isotropic trace proxy from centered logit leverage and value mixing."""
    q, k, v = q.double(), k.double(), v.double()
    h, d = k.size(1), k.size(-1)
    p = _probs(q, k)
    o = p @ v
    dist = (v.square().sum(-1).unsqueeze(-2) + o.square().sum(-1, keepdim=True)
            - 2*(o @ v.mT)).clamp_min_(0)
    norm = q.reshape(q.size(0), h, -1, d).square().sum(-1)/d
    ak = (p.square()*dist).sum(-1) * norm
    av = p.square().sum(-1)
    return (ak.mean((0, 2))*k.square().mean((0, 2, 3))
            + av.mean((0, 2))*v.square().sum(-1).mean((0, 2)))


def _eigh(a):
    e, u = torch.linalg.eigh((a+a.mT)/2)
    pivot = u.gather(-2, u.abs().argmax(-2, keepdim=True))
    return e, u * pivot.sign()


@dataclass(frozen=True)
class Codec:
    """Row maps on *rotated* keys. Decoder includes the inverse key gauge."""
    key: Tensor
    key_decoder: Tensor
    value: Tensor
    value_decoder: Tensor
    bits: int
    group: int
    selected_ridge: tuple = ()

    @classmethod
    @torch.no_grad()
    def fit(cls, name, q, k, v, *, bits=4, group=32, validation=None,
            ridges=(.0001, .001, .01, .1, 1.)):
        """Fit hybridH.decoder or kivi.rawOwn.decoder. Use only calibration data."""
        q, k, v = q.double(), k.double(), v.double()
        b, h, n, d = k.shape
        if q.size(1) % h or q.size(-2) > n or n % group or v.shape != k.shape:
            raise ValueError("Use aligned causal calibration data")
        p = _probs(q, k)
        target = p @ v
        c = gram(q.reshape(b, h, -1, d))
        eye = torch.eye(d, dtype=k.dtype).expand(h, -1, -1)
        selected = ()
        if name == "hybridH.decoder":
            if d < 16 or bits != 4:
                raise ValueError("hybridH uses rank 16 and INT4")
            # Mean covariance under the causal attention distributions (Fisher).
            fisher = (k.mT @ (p.mean(-2).unsqueeze(-1)*k)).mean(0) - gram(p @ k)
            s = power(ridge(c, .001)/d, .5)
            u = _eigh(s @ fisher @ s)[1].flip(-1)[..., :16]
            ek, dk = s @ u, u.mT @ torch.linalg.inv(s)
            ev = _eigh(gram(target))[1].flip(-1)[..., :16] @ hadamard(16)
        elif name == "kivi.rawOwn.decoder":
            if validation is None:
                raise ValueError("Supply a disjoint validation (q,k,v) for rawOwn ridge selection")
            y, z, w = (t.double() for t in validation)
            ref = _probs(y, z) @ w
            a, trials = gram(k), []
            for r in ridges:
                if r <= 0:
                    raise ValueError("Use positive ridge candidates")
                aa, cc = ridge(a, r), ridge(c, r)
                # Select the raw moment's own ridge with the symmetric lift.
                t = power(transport(aa, cc), .5)
                losses = []
                for width in (2, 4):
                    dec = quantize(z @ t, width, group, channel=True).decode().double()
                    pred = _probs(y, dec @ torch.linalg.inv(t)) @ w
                    losses.append((pred-ref).square().mean((0, 2, 3)))
                trials.append(sum(losses))
            idx = torch.stack(trials).argmin(0)
            selected = tuple(ridges[i] for i in idx.tolist())
            r = k.new_tensor(selected)
            l = torch.linalg.cholesky(ridge(c, r))
            e, u = _eigh(l.mT @ ridge(a, r) @ l)
            ek = l @ (u * e.pow(-.25).unsqueeze(-2)) @ hadamard(d)
            dk, ev = torch.linalg.inv(ek), eye
        else:
            raise ValueError("Unknown codec")
        keys = quantize(k @ ek, bits, group, channel=True).decode().double() @ dk
        values = quantize(v @ ev, bits, min(group, ev.size(-1))).decode().double()
        def rows(x):
            return x.transpose(0, 1).reshape(h, -1, x.size(-1))
        features = rows(_probs(q, keys) @ values)
        # Full conditional least squares; rank <=16 automatically for hybridH.
        dv = torch.linalg.pinv(features) @ rows(target)
        return cls(*(x.float().contiguous() for x in (ek, dk, ev, dv)), bits, group, selected)


@dataclass
class Block:
    keys: list[Grid]
    values: list[Grid]

    @classmethod
    def encode(cls, k, v, bits, group, *, symmetric=False, refine=False, codec=None):
        if codec:
            if (bits, group, symmetric, refine) != (codec.bits, codec.group, False, False):
                raise ValueError("Codec must use its fitted grid")
            k, v = k.float() @ codec.key, v.float() @ codec.value
        widths = (bits,) if isinstance(bits, int) else tuple(bits)
        if not isinstance(bits, int) and len(widths) != k.size(1):
            raise ValueError("Need one bit width per KV head")
        def encode(x, channel):
            g = group if channel else min(group, x.size(-1))
            return [quantize(t, w, g, channel=channel, symmetric=symmetric, refine=refine)
                    for t, w in zip(x.chunk(len(widths), 1), widths)]
        return cls(encode(k, True), encode(v, False))

    def decode(self, codec=None):
        def join(grids):
            return grids[0].decode() if len(grids)==1 else torch.cat([g.decode() for g in grids], 1)
        k, v = join(self.keys), join(self.values)
        if codec:
            k, v = k @ codec.key_decoder, v @ codec.value_decoder
        return k, v
