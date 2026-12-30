"""Common-peak trajectory experiment. The C99 loop only evaluates frozen rules."""
import ctypes as ct
import itertools
import math
import subprocess
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import t
from . import run_benchmarks as rb
from lambert_rlvr import EmpiricalBayes, Rates
from lambert_rlvr.scheduler import SerialPolicy

SEED, RUNS, MARGIN = 61032027, 16, .02
N, SPLIT, BLOCK = 2048, 512, 128
GRID = list(itertools.product(range(1,6), range(1,4)))


@contextmanager
def engine():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"loop.so"
        subprocess.run(["cc", "-std=c99", "-shared", "-fPIC", "-O3",
                        "-ffp-contract=off", str(Path(__file__).with_name("kernels.c")),
                        "-o", str(path), "-lm"], check=True)
        f = ct.CDLL(str(path)).replay
        arr = lambda typ: np.ctypeslib.ndpointer(dtype=typ, flags="C_CONTIGUOUS")
        f.argtypes = [ct.c_int]*3+[arr(np.uint8)]*2+[ct.c_int,arr(np.float64),arr(np.int32)]

        def evaluate(y, bits, rules):
            y, bits = (np.ascontiguousarray(a, dtype=np.uint8) for a in (y,bits))
            r = np.ascontiguousarray(rules, dtype=np.float64)
            n, arms, depth = bits.shape
            if (y.shape != (n,arms) or r.shape != (len(r),8) or not n or not len(r)
                    or bits.size >= 2**31 or not np.isfinite(r).all()
                    or np.any(r[:,0] > 2*arms) or np.any(r[:,0] < 2)
                    or np.any(r[:,1] > depth) or np.any(r[:,1] < 0)
                    or np.any(r[:,1]+1 > r[:,0]) or np.any(r[:,7] > 2**30)):
                raise ValueError("invalid tape or rule")
            out = np.empty((n,len(r),5), dtype=np.int32)
            if f(n,arms,depth,y,bits,len(r),r,out):
                return None
            return out
        yield evaluate


FRESH = 93475031
DEPTHS = (1, 2) + rb.DEPTHS
PANEL = ("pruned","plus2","short","liveD","frozenD","sign","walk","wideSign","frozenLR")


def options(caps, online, frozen, depths=DEPTHS):
    for cap in caps:
        for k in depths:
            if k+1 <= cap:
                for j,name in enumerate(("eager","perfect","pruned")):
                    yield (name,cap,k), [cap,k,j,0,0,0,0,0]
        for a,b in GRID:
            yield ("sign",cap,a,b), [cap,0,0,1,1,a,b,cap]
            yield ("wideSign",cap,2*a,b), [cap,0,0,1,1,2*a,b,cap]
        for prefix,policy in (("live",online),("frozen",frozen)):
            u,d,r = policy.up, policy.down, policy.rule
            for name,B in (("D",r.B),("W",r.efficiency.lambert_B),("B",.5)):
                yield (prefix+name,cap), [cap,0,0,u,d,r.A,B,r.K]
            for a,b in GRID:
                yield (prefix+"LR",cap,a,b), [cap,0,0,u,d,a*u,b*d,cap]
                yield (prefix+"Wide",cap,2*a,b), [cap,0,0,u,d,2*a*u,b*d,cap]
        yield ("abstain",cap), [cap,0,1,online.up,online.down,online.rule.A,
                                 online.rule.B,online.rule.K]


def choose(keys, tune):
    # Exact one-constraint hull, with an explicit infeasible rescue (no exclusions).
    ids = np.asarray(keys)
    x = tune[ids]
    a = x[:,0]
    ok = a >= rb.TARGET
    if not ok.any():
        i = min(keys,key=lambda i:(-tune[i,0],tune[i,2]))
        return i,i,1.,False
    i = np.where(ok,x[:,2],np.inf).argmin()
    best = x[i,2],int(ids[i]),int(ids[i]),1.
    lo,hi = np.where((~ok[:,None]) & (a[None,:]>rb.TARGET))
    if len(lo):
        w = (a[hi]-rb.TARGET)/(a[hi]-a[lo])
        cost = w*x[lo,2]+(1-w)*x[hi,2]
        j = cost.argmin()
        if cost[j]<best[0]:
            best = cost[j],int(ids[lo[j]]),int(ids[hi[j]]),float(w[j])
    return *best[1:],True


def trajectory(evaluate, cell, rep, *, panel=None):
    # None reproduces the published historical menu exactly. For the reused
    # streams, only count decisions need recomputing; the base RNG is separate
    # from extension bits and from the test plan uniforms.
    if panel not in (None,"reuse","fresh"):
        raise ValueError("unknown panel")
    seed = FRESH if panel=="fresh" else SEED
    r, C = rb.CELLS[cell]
    caps = sorted({max(2,C//k) for k in (1,2,4,8,16)} | {2*C})
    rng, ext, mix = [np.random.default_rng(s) for s in
                     np.random.SeedSequence([seed,list(rb.CELLS).index(cell),rep]).spawn(3)]
    eb = EmpiricalBayes(Rates(.85,.2,.08),strength=16)
    chunks = []
    for start in range(0,N,BLOCK):
        live = SerialPolicy(2*C,1,eb.estimate())
        if start <= SPLIT:
            frozen = live
        rules = dict(options(caps,live,frozen,DEPTHS if panel else rb.DEPTHS))
        if panel:
            keep = {"eager","perfect","pruned"}
            if panel=="fresh":
                keep.update(PANEL)
            rules = {k:v for k,v in rules.items() if k[0] in keep}
        if not start:
            labels = list(rules)
        assert labels == list(rules)
        y = rng.random((BLOCK,C)) < r.q
        prob = np.where(y,r.p,r.e)[:,:,None]
        bits = rng.random((BLOCK,C,36)) < prob
        while (out := evaluate(y,bits,list(rules.values()))) is None:
            bits = np.concatenate((bits,ext.random(bits.shape)<prob),axis=2)
        chunks.append(out)
        for a,b in zip(y[:,0],bits[:,0,0]):
            eb.observe(a,b)
    data = np.concatenate(chunks)
    assert np.all(data[:,:,2] <= np.array([k[1] for k in labels]))
    assert np.all(data[:,:,2] > data[:,:,1])
    tune = data[:SPLIT].mean(axis=0)
    draw = mix.random(N-SPLIT)
    families = defaultdict(list)
    for i,k in enumerate(labels):
        if k[0]=="pruned" and panel:
            families["short"].append(i)
            if k[2]!=1:
                families["plus2"].append(i)
        if k[0] not in ("eager","perfect","pruned") or k[2] in rb.DEPTHS:
            families[k[0]].append(i)
        if k[0]=="sign" and k[2:]==(3,1):
            families["walk"].append(i)
        if k[0]=="eager":
            assert np.array_equal(data[:,i,3],data[:,i+1,3])
            assert np.array_equal(data[:,i,3],data[:,i+2,3])
            assert np.all(data[:,i,2]>=data[:,i+1,2]) and np.all(data[:,i+1,2]>=data[:,i+2,2])
    plans = {k:choose(v,tune) for k,v in families.items()}
    # Separate policy substitution at *identical* realized caps from re-tuning.
    for src,targets in (("eager",("pruned","perfect")),
                         ("liveD",("liveW","liveB","frozenD","frozenW","frozenB","abstain","walk"))):
        if panel:
            continue
        i,j,w,ok = plans[src]
        for dest in targets:
            def sub(idx):
                return labels.index((dest,*labels[idx][1:]) if dest!="walk"
                                    else ("sign",labels[idx][1],3,1))
            plans[dest+"@"+src] = sub(i),sub(j),w,ok
    result = {}
    for key,(i,j,w,ok) in plans.items():
        z = np.where((draw<w)[:,None],data[SPLIT:,i],data[SPLIT:,j])
        p,b,c,_,accepted = z.mean(axis=0)
        result[key] = dict(plan=[list(labels[i]),list(labels[j]),w],feasible=ok,
            tune=float(w*tune[i,0]+(1-w)*tune[j,0]),peak=int(z[:,2].max()),
            p=float(p),bits=float(b),cost=float(c),upper=float(accepted))
    return {k:result[k] for k in PANEL if k in result} if panel else result


def interval(x):
    n = len(x)
    return [float(np.mean(x)),float(t.ppf(.975,n-1)*np.std(x,ddof=1)/math.sqrt(n))]


def aggregate(reps):
    rows = {}
    for name in reps[0]:
        a = [r[name] for r in reps]
        audit = int(name.split("@")[0].startswith("live") or name.startswith("abstain"))
        stats = {}
        for k in ("p","bits","cost"):
            x = np.array([r[k] for r in a])
            base = np.array([r["liveD"][k] for r in reps])
            stats[k],stats["d"+k] = interval(x),interval(x-base)
        delta,hw = stats["dp"]
        rows[name] = dict(**stats, feasible=sum(r["feasible"] for r in a),
            hits=sum(r["p"]>=rb.TARGET for r in a),peak=max(r["peak"] for r in a),
            audits=audit,price1=stats["cost"][0]+audit,
            auditBreakEven=None if audit else stats["dcost"][0],
            within=bool(abs(delta)+hw<MARGIN))
    return rows


def tiny(r,C,kind):
    """Exact branch weights. Start with a birth+bit; no resuming discarded arms.
    Bellman may stop at any endpoint. Older endpoints can win but not be checked.
    """
    p,e,q = map(lambda x:F(str(x)),(r.p,r.e,r.q))
    policy = SerialPolicy(C,1,r)
    @lru_cache(None)
    def value(left, h, n, old):
        lr = (p/e)**h*((1-p)/(1-e))**(n-h)
        z = q*lr/(1-q+q*lr)
        stop = max(old,z)
        def check():
            u = e+(p-e)*z
            return u*value(left-1,h+1,n+1,old)+(1-u)*value(left-1,h,n+1,old)
        if not n:
            return check()
        def restart():
            return value(left-1,0,0,stop)
        if kind=="opt":
            return max(stop,check() if left else 0,restart() if left>=2 else 0)
        d = policy.decision(h,n)
        if d==1:
            return z
        if d==-1 and left>=2:
            return restart()
        if not d and left:
            return check()
        return stop if kind=="best" else F(0)
    return value(C-1,0,0,F(0))


def regret():
    out = {}
    for name,(r,_) in rb.CELLS.items():
        out[name] = {}
        for cap in range(2,11):
            opt,best,abstain = (tiny(r,cap,k) for k in ("opt","best","abstain"))
            assert opt>=best>=abstain
            out[name][str(cap)] = dict(accuracy=str(opt),regret=str(opt-best),
                                        abstainRegret=str(opt-abstain))
    return out


def run():
    cells = {}
    with engine() as evaluate:
        for cell in rb.CELLS:
            reps = [trajectory(evaluate,cell,i) for i in range(RUNS)]
            cells[cell] = dict(rows=aggregate(reps),trajectories=reps)
            print(cell,cells[cell]["rows"]["liveD"],flush=True)
    return dict(seed=SEED,runs=RUNS,margin=MARGIN,cells=cells,regret=regret())

def paired_short(reps):
    """Differences with and without continuing rate audits; no filtering."""
    rows = {}
    for key in ("liveD","frozenD","sign","frozenLR","wideSign","walk","pruned","plus2"):
        def diff(field):
            return [r["short"][field]-r[key][field] for r in reps]
        dp,dc = interval(diff("p")),interval(diff("cost"))
        matched = (all(r[k]["feasible"] for k in ("short",key) for r in reps)
                   and abs(dp[0])+dp[1]<MARGIN)
        direction = ("lower" if dc[0]+dc[1]<0 else
                     "higher" if dc[0]-dc[1]>0 else "unresolved")
        rows[key] = dict(dp=dp,dcost=dc,dbits=interval(diff("bits")),
                         cheaper=sum(x<0 for x in diff("cost")),matched=matched,
                         comparableCost=direction if matched else "unmatched")
    return rows


def draw_panel(evaluate, old, panel, cell, i):
    rep = trajectory(evaluate,cell,i,panel=panel)
    if panel=="reuse":
        src = old["cells"][cell]["trajectories"][i]
        if rep["pruned"]!=src["pruned"]:
            raise ValueError("historical pruning did not reproduce")
        rep.update({k:src[k] for k in PANEL if k not in rep})
    return rep


def replicate(old):
    out = {}
    with engine() as evaluate:
        for panel,seed in (("reuse",SEED),("fresh",FRESH)):
            cells = {}
            for cell in rb.CELLS:
                reps = [draw_panel(evaluate,old,panel,cell,j) for j in range(RUNS)]
                rows = aggregate(reps)
                pairs = paired_short(reps)
                cells[cell] = dict(rows=rows,shortMinus=pairs,trajectories=reps)
                print(panel,cell,rows["short"],pairs["liveD"],flush=True)
            out[panel] = dict(seed=seed,cells=cells)
    return out
