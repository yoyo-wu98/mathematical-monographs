"""Seeded controls and finite-code witnesses, no network or checkpoint."""
from pathlib import Path
import math
import json
import numpy as np
import torch
from torch import nn
from tri_quant import align, encode_decode, balance, rotate, risk
from tri_quant.modules import METHODS, quantize, QuantizedBlock

FORMATS = ("mxfp4", "int4", "dyadic4")


def witness():
    d, e = np.diag([3., 1.]), np.diag([3., 2.])
    z, j = np.array([[16., 2.], [2., 1.]]), np.diag([1., -1.])
    x = j@np.linalg.inv(z)@j
    def root(a):
        r, u = np.linalg.eigh(a)
        return (u*r**0.5)@u.T
    g, h = root(x), root(z)
    return (d@g, np.linalg.solve(g, e@h), np.linalg.solve(h, d)), (5/6, 4/3, 5/6)


def variants(fs, v):
    return dict(rtn=fs, had=rotate(fs),
                lr=balance(fs, v, sweeps=1).factors,
                rl=balance(fs, v, order="rl", sweeps=1).factors,
                joint=balance(fs, v, sweeps=256).factors)


def dither(fs, v, rng, samples):
    out = None
    for f, variance in zip(fs, v):
        step = math.sqrt(12*variance)
        u = rng.random((samples, *f.shape))-0.5
        y = (np.floor(f/step+u+0.5)-u)*step
        out = y if out is None else out@y
    return ((out-fs[0]@fs[1]@fs[2])**2).sum(axis=(1, 2))


def witnesses():
    fs, v = witness()
    ans = {}
    for name, factors in variants(fs, v).items():
        errors = dither(factors, v, np.random.default_rng(721), 65536)
        ans[name] = dict(theory=risk(factors, v), empirical=errors.mean(),
                         se=errors.std(ddof=1)/math.sqrt(len(errors)))
    p = [np.array([[1.2]])]*3
    packed = []
    for groups in (((0, 1, 2),), ((0, 1), (2,)), ((0,), (1,), (2,))):
        plan = align(p, groups=groups)
        rng = np.random.default_rng(722)
        errs = []
        for i in range(8192):
            stream, value = encode_decode(p, plan, rng)
            if i == 0:
                first = stream
            errs.append((float(value.item())-1.2**3)**2)
        packed.append(dict(bits=plan.bits, total=sum(plan.exponents),
                           first=first, theory=plan.risk, empirical=np.mean(errs),
                           se=np.std(errs, ddof=1)/np.sqrt(len(errs))))
    return ans, packed


class Gated(nn.Module):
    def __init__(self, rng, d=32):
        super().__init__()
        self.act_fn = nn.SiLU()
        self.gate_proj, self.up_proj, self.down_proj = [
            nn.Linear(d, d, bias=False) for _ in range(3)]
        k = np.exp(rng.uniform(-2, 2, d))
        for layer, scale in zip((self.gate_proj, self.up_proj, self.down_proj),
                                (1., k[:, None], 1/k)):
            layer.weight.data.copy_(torch.tensor(rng.normal(size=(d, d))*scale/math.sqrt(d)))

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))


def chain(rng, n=32):
    def orth():
        return np.linalg.qr(rng.normal(size=(n, n)))[0]
    def gauge():
        u = orth()
        return (u*np.geomspace(.25, 4, n))@u.T
    x, z = gauge(), gauge()
    return orth()@x, np.linalg.solve(x, orth()@z), np.linalg.solve(z, orth())


@torch.inference_mode()
def suite():
    data = []
    for seed in range(16):
        rng = np.random.default_rng(4100+seed)
        fs = chain(rng)
        v = (0.001,)*3
        vs = variants(fs, v)
        ref = fs[0]@fs[1]@fs[2]
        mlp = Gated(rng).eval()
        train, test = [torch.tensor(rng.normal(size=(n, 32)), dtype=torch.float32)
                       for n in (128, 256)]
        truth = mlp(test)
        row = dict(seed=4100+seed, condition=list(map(np.linalg.cond, fs)),
                   risk={k: risk(f, v) for k, f in vs.items()},
                   dither={k: dither(f, v, np.random.default_rng(8200+seed), 128).mean()
                           for k, f in vs.items()})
        for fmt in FORMATS:
            c, m = {}, {}
            for name, f in vs.items():
                a, b, t = [quantize(torch.tensor(w, dtype=torch.float32), fmt).numpy() for w in f]
                c[name] = float(np.mean((a@b@t-ref)**2))
            for name in METHODS:
                y = QuantizedBlock(mlp, train, method=name, fmt=fmt)(test)
                m[name] = float((truth-y).square().mean())
            row[fmt] = dict(chain=c, gated=m)
        data.append(row)
    return data


def main():
    sweep, headers = witnesses()
    data = suite()
    result = dict(sweep=sweep, headers=headers, trials=data)
    print(sweep, headers)
    for t in ("risk", "dither", *FORMATS):
        for kind in (("chain", "gated") if t in FORMATS else ("",)):
            rows = [r[t][kind] if kind else r[t] for r in data]
            method = "aligned" if kind == "gated" else "joint"
            print(t, kind, {k: round(float(np.mean([a[k] for a in rows])), 8)
                            for k in rows[0]}, "wins",
                  sum(all(a[method] < a[k] for k in ("lr", "rl", "had")) for a in rows))
    from .cross import suite as matched
    expanded=matched()
    for fmt in FORMATS:
        print(fmt,"canonical strict wins against all",sum(
            row[fmt]['chain_gap']<0 for row in expanded['rows']),"/",len(expanded['rows']))
    path = Path(__file__).resolve().parents[1]/"evidence/controlled.json"
    path.write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
