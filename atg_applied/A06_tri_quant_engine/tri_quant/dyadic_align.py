"""Finite dyadic block model; the last function handles a distinct W4 search."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
import math
import numpy as np
from .gauge_3way import _chain, terms


@dataclass(frozen=True)
class Alignment:
    groups: tuple
    exponents: tuple
    shifts: tuple
    slack: tuple
    precision: tuple
    limits: tuple
    bits: int
    risk: float
    kkt: float


def _split(total, n):
    base, rem = divmod(total, n)
    return [base+int(j < rem) for j in range(n)]


def _ceil_log_product(amplitudes):
    # Binary64 inputs are rational: no decision from a rounded log sum.
    f = math.prod(Fraction.from_float(float(a)) for a in amplitudes)
    p, q = f.numerator, f.denominator
    k = p.bit_length()-q.bit_length()
    return k+int((p << max(-k, 0)) > (q << max(0, k)))


def align(factors, precision=(2, 2, 2), groups=((0, 1, 2),), limits=(-127, 127)):
    """Exact integer carry; numerical convex slack minimization by pair transfers."""
    fs = _chain(factors)
    groups = tuple(tuple(g) for g in groups)
    lo, hi = limits
    if (not all(groups) or sorted(sum(groups, ())) != [0, 1, 2] or
            not (-127 <= lo <= hi <= 127) or
            not all(isinstance(i, int) for i in limits) or len(precision) != 3 or
            not all(isinstance(b, int) and 0 <= b <= 30 for b in precision)):
        raise ValueError("partition, precision or limits")
    peaks = [float(abs(f).max()) for f in fs]
    if min(peaks) == 0:
        raise ValueError("nonzero blocks required")
    a = np.log2(peaks)
    e, delta = np.zeros(3, dtype=int), np.zeros(3)
    bits = sum(f.size*(b+2) for f, b in zip(fs, precision))
    for g in groups:
        n = len(g)
        total = max(n*lo, _ceil_log_product(peaks[i] for i in g))
        if total > n*hi:
            raise OverflowError("no feasible exponent split")
        e[list(g)] = _split(total, n)
        delta[list(g)] = max(0., total-math.fsum(a[list(g)]))/n
        bits += (n*(hi-lo)).bit_length()
    base = terms(fs, np.exp2(2*(a-precision))/12)
    if not (base[(0, 1, 2)] > 0 and np.isfinite(list(base.values())).all()):
        raise FloatingPointError("distortion terms outside float64 range")

    def cost(s):
        return base[s]*2.**(2*sum(delta[i] for i in s))

    pairs = [pair for g in groups for pair in combinations(g, 2)]
    for _ in range(500):
        old = delta.copy()
        for i, j in pairs:
            # Terms containing both are constant under this transfer.
            u = sum(cost(s) for s in base if i in s and j not in s)
            w = sum(cost(s) for s in base if j in s and i not in s)
            step = min(delta[j], max(-delta[i], (math.log2(w)-math.log2(u))/4))
            delta[i] += step
            delta[j] -= step
        if np.max(abs(delta-old)) < 1e-13:
            break
    total_risk = sum(map(cost, base))
    grad = [sum(cost(s) for s in base if i in s)/total_risk for i in range(3)]
    gap = max([0.] + [grad[i]-grad[j] for g in groups for i in g for j in g
                      if delta[i] > 1e-11])
    if not math.isfinite(total_risk) or gap > 1e-9:
        raise ArithmeticError("slack certificate failed")
    return Alignment(groups, tuple(map(int, e)), tuple(e-a-delta), tuple(delta),
                     tuple(precision), tuple(limits), bits, total_risk, gap)


def encode_decode(factors, plan, rng):
    """Pack one block triple, then decode it using only bits, layout and dither."""
    fs = _chain(factors)
    lo, hi = plan.limits
    stream, dithers = [], []
    for g in plan.groups:
        n = (len(g)*(hi-lo)).bit_length()
        if n:
            stream.append(format(sum(plan.exponents[i]-lo for i in g), f"0{n}b"))
    for f, b, e, shift in zip(fs, plan.precision, plan.exponents, plan.shifts):
        raw = rng.random(f.shape)
        if not np.all((raw >= 0) & (raw < 1)):
            raise ValueError("dither stream outside [0,1)")
        u = raw-0.5
        dithers.append(u)
        x = f*np.exp2(shift-e+b)
        if abs(x).max() > 2**b*(1+1e-12):
            raise OverflowError("overload")
        x = np.clip(x, -2**b, 2**b)
        trunc = np.trunc(x)
        frac = x-trunc
        # For negative fractions use raw < -frac without cancellation.
        positive = np.where(frac >= .5, raw >= 1-frac, 1-raw <= frac)
        # When both are < .5 the sum is strictly below one.
        positive &= (frac >= .5) | (raw >= .5)
        indices = (trunc + np.where(frac<0, -(raw < -frac).astype(int), positive)).astype(np.int64)
        if abs(indices).max() > 2**b:
            raise OverflowError("index overflow")
        stream.extend(format(int(t)+2**b, f"0{b+2}b") for t in indices.flat)
    bits = "".join(stream)
    if len(bits) != plan.bits:
        raise ValueError("length mismatch")
    return bits, decode(bits, plan, [f.shape for f in fs], dithers)


def decode(bits, plan, shapes, dithers):
    """Only layout fields, bit string, shapes and centered shared stream needed."""
    lo, hi = plan.limits
    if len(bits)!=plan.bits or set(bits)-set("01") or len(shapes)!=3 or len(dithers)!=3:
        raise ValueError("invalid message")
    pos = 0
    def read(n):
        nonlocal pos
        pos += n
        return int(bits[pos-n:pos] or "0", 2)
    exps = np.zeros(3, dtype=int)
    for g in plan.groups:
        total = read((len(g)*(hi-lo)).bit_length())+len(g)*lo
        if total>len(g)*hi:
            raise ValueError("invalid exponent")
        exps[list(g)] = _split(total, len(g))
    out = []
    for shape, b, e, u in zip(shapes, plan.precision, exps, dithers):
        if u.shape!=shape or not np.all((u>=-.5)&(u<.5)):
            raise ValueError("stream mismatch")
        m = np.array([read(b+2)-2**b for _ in range(math.prod(shape))]).reshape(shape)
        if abs(m).max()>2**b:
            raise ValueError("reserved payload")
        out.append(np.ldexp(m-u, int(e-b)))
    if pos!=len(bits):
        raise ValueError("length mismatch")
    return out[0]@out[1]@out[2]


def grid_search(weights, codec, bins=8, *, diagnostics=None):
    """Score every input group. Audit equal-count stride and rotated strata."""
    import torch
    if len(weights) not in (3,4) or bins<1:
        raise ValueError("expected three or four weight arrays")
    audit = diagnostics is not None
    def table(w):
        a = w.reshape(-1,32)
        n = len(a)
        skip = math.ceil(n/1024)
        legacy = torch.arange(0,n,skip)
        # One group in each stride interval. Deterministic random offset.
        gen = torch.Generator().manual_seed(231+n)
        strat = legacy+(torch.rand(len(legacy),generator=gen)*
                         (n-legacy).clamp_max(skip)).long()
        indices = [None,legacy,strat] if audit else [None]
        scores = {}
        mx = getattr(codec,'keywords',{}).get('fmt') in ('mxfp4','dyadic4')
        # Float32 dyadic rounding is octave periodic in normal range.
        m = a.abs().amax(1)
        periodic = mx and float(m.max())<1e12 and float(m.min())>1e-10
        for j in range(-bins,bins+1):
            if periodic and j>=0:
                scores[j]=scores[j-bins]
                continue
            t=a*2.**(j/bins)
            r,excess=codec(t,diagnostics=True)
            err=(r-t).square().sum(1,dtype=torch.float64)
            den=t.square().sum(1,dtype=torch.float64)
            def score(idx):
                e,d=(err,den) if idx is None else (err[idx],den[idx])
                return float(e.sum()/d.sum().clamp_min(1e-30))
            scores[j]=(excess,[score(idx) for idx in indices])
        return scores
    tables=list(map(table,weights))
    opts=range(-(bins//2),bins-bins//2)
    all_scores={}
    for x,z,t in product(opts,opts,opts if len(tables)==4 else (0,)):
        shifts=(t-x,-t-x,z-x,-z) if len(tables)==4 else (-x,z-x,-z)
        costs=[tab[j] for tab,j in zip(tables,shifts)]
        all_scores[x/bins,z/bins,t/bins]=(max(c[0] for c in costs),
            [sum(y) for y in zip(*(c[1] for c in costs))])
    excess=min(c[0] for c in all_scores.values())
    feasible=[k for k,v in all_scores.items() if v[0]==excess]
    def best(i):
        low=min(all_scores[k][1][i] for k in feasible)
        return min((k for k in feasible if all_scores[k][1][i]<=low+1e-7),
                   key=lambda k:(sum(map(abs,k)),k))
    key=best(0)
    if audit:
        for i,name in enumerate(['full','stride','stratified']):
            k=best(i)
            diagnostics[name]=dict(shift=k,score=all_scores[k][1][i],
                                   evaluated=all_scores[k][1][0])
        diagnostics['zero']=all_scores[0,0,0][1][0]
    return key
