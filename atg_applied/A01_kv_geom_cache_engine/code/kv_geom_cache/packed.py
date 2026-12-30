"""Contiguous append-only INT4 arena. Only the unfinished window moves."""
import torch

from .quant import quantize, unpack4_into


class Packed4:
    def __init__(self, k, cfg):
        b, h, _, d = k.shape
        self.sinks, self.residual, self.g = cfg['sinks'], cfg['residual'], cfg['group']
        self.refine = cfg['refine']
        self.used = self.hot = self.capacity = self.growths = self.encoded_rows = 0
        self.window = torch.empty(2, b, h, self.sinks+self.residual+self.g, d,
                                  dtype=torch.float16, device='cpu')
        self.bounds = (self.window.new_empty(()), self.window.new_empty(()))
        self.codes = self.ends = None
        if cfg['reserve']:
            self.reserve(max(0, (cfg['reserve']-self.sinks-self.residual)//self.g))

    def reserve(self, tiles):
        if tiles <= self.capacity:
            return
        # Exact initial prefill; grow in blocks on exhaustion. Only copy packed bytes.
        cap = max(tiles, self.capacity+max(4,self.capacity//4)) if self.capacity else tiles
        _, b, h, _, d = self.window.shape
        codes = torch.empty(2, b, h, cap*self.g, d//2, dtype=torch.uint8, device='cpu')
        ends = self.window.new_empty(4, b, h, cap, d)
        if self.used:
            codes[..., :self.used, :].copy_(self.codes[..., :self.used, :])
            ends[..., :self.used//self.g, :].copy_(self.ends[..., :self.used//self.g, :])
        self.codes, self.ends, self.capacity = codes, ends, cap
        self.growths += 1

    def select(self, idx):
        for name in ('codes', 'ends', 'window'):
            x = getattr(self, name)
            if x is not None:
                setattr(self, name, x.index_select(1, idx))

    def append(self, k, v):
        m, g = k.size(-2), self.g
        hot = self.hot
        # Normal token append writes into existing contiguous FP16 slots.
        # Scalar reductions avoid allocating a mask or converted K/V tensors.
        def store(start, a, b):
            for i, x in enumerate((a, b)):
                dest = self.window[i, :, :, start:start+x.size(-2)]
                dest.copy_(x)
                low, high = torch.aminmax(dest, out=self.bounds)
                if not (-65504 <= low.item() and high.item() <= 65504):
                    raise OverflowError("KV outside FP16 storage range")

        if hot+m < self.window.size(-2):
            store(hot, k, v)
            self.hot += m
            return
        # Fill initial sinks once. Never round incoming complete tiles via FP16.
        take = max(0, self.sinks-hot)
        if take:
            store(hot, k[..., :take, :], v[..., :take, :])
            k, v = k[..., take:, :], v[..., take:, :]
            m, hot = m-take, hot+take
        old = hot-self.sinks
        cut = (old+m-self.residual)//g*g
        end = self.used+cut
        self.reserve(end//g)
        for i, x in enumerate((k, v)):
            prev = self.window[i, :, :, self.sinks:hot]
            part = x[..., :max(0, cut-old), :]
            if old:
                part = prev[..., :cut, :] if old >= cut else torch.cat((prev, part), -2)
            grid = quantize(part, 4, g, channel=i==0, refine=self.refine)
            self.codes[i, :, :, self.used:end].copy_(grid.payload)
            for j, buf in enumerate((grid.low, grid.high)):
                meta = self.ends[2*i+j, :, :, self.used//g:end//g]
                meta.copy_(buf.reshape_as(meta))
        # Validate incoming remainder before moving the previous tail.
        skip = max(0, cut-old)
        incoming = k[..., skip:, :], v[..., skip:, :]
        if skip < m:
            for x in incoming:
                lo, hi = torch.aminmax(x)
                if not (-65520 < lo.item() and hi.item() < 65520):
                    raise OverflowError("KV outside FP16 storage range")
        left = max(0, old-cut)
        if left:
            src = self.window[..., self.sinks+cut:hot, :]
            self.window[..., self.sinks:self.sinks+left, :].copy_(src if left<=cut else src.clone())
        if skip < m:
            store(self.sinks+left, *incoming)
        self.used, self.hot = end, hot+m-cut
        self.encoded_rows += cut

    def read(self, dtype, extra=None):
        # Caller owns the returned dense update; it is never reused across calls.
        n, g, s = self.used, self.g, min(self.hot, self.sinks)
        _, b, h, _, d = self.window.shape
        length = n+self.hot+(extra[0].size(-2) if extra else 0)
        out = torch.empty(2, b, h, length, d, dtype=dtype, device='cpu')
        out[..., :s, :].copy_(self.window[..., :s, :])
        out[..., s+n:n+self.hot, :].copy_(self.window[..., s:self.hot, :])
        if extra:
            for i, x in enumerate(extra):
                out[i, :, :, n+self.hot:].copy_(x)
        if n:
            codes = self.codes.new_empty(b, h, n, d)
            for i in range(2):
                unpack4_into(self.codes[i, :, :, :n], codes)
                shape = (b, h, n//g, 1, d) if i==0 else (b, h, n, d//g, 1)
                low, high = (self.ends[j, :, :, :n//g].reshape(shape).float()
                             for j in (2*i, 2*i+1))
                tile = out[i, :, :, s:s+n]
                x = tile if dtype == torch.float32 else codes.float()
                if x is tile:
                    x.copy_(codes)
                y = x.unflatten(-2, (n//g, g)) if i==0 else x.unflatten(-1, (d//g, g))
                y.mul_(high.sub_(low).div_(15)).add_(low)
                if x is not tile:
                    tile.copy_(x)
        return out.unbind(0)
