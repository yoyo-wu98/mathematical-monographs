"""Second experiment: select on validation only, commit choices, then fit fresh seeds."""
from pathlib import Path
import argparse, hashlib, json, math, multiprocessing, random, sys, time
from statistics import mean, median
import benchmark as b
import numpy as np
import torch
from dyadic_muon import DyadicMuon

# Unmarked low-bit arms accumulate in binary64. Bracket the original ceiling.
GRIDS = {"polar": [.016,.032,.064,.096,.128,.256],
         "Adam": [.001,.004,.008,.016,.032,.064]}
EXTRA = {"polar": [.008,.512], "Adam": [.0005,.128]}
A = ("FP32 Adam Raw32 Scale32 Raw Scale EF32 EF Both Cheap Select Inner "
     "NoRank NoInner First Later Full Wide PE Master16 Master32 SR32 GSR "
     "BRaw32 BScale32 BRaw BScale BEF BSR BFull").split()
B = "Adam FP32 Raw Scale EF Both Cheap NoRank First Full Wide PE Master16 Master32 BSR".split()
BOOKS = {"Alice": (16,A,[401,402],list(range(501,506))),
         "Austen": (32,B,[411,412],list(range(511,516)))}
CLOCK_ARMS = "Full NoRank First Wide Cheap EF PE Master16 Master32 BSR Adam".split()
CLOCK_NS = 2_000_000_000
COUNTERS = ("checked","inflated","lost","dminus","escaped","fallbacks")
TIMERS = ("state_ns","checks_ns","replacement_ns","direct_ns")


def grid(arm):
    return "Adam" if arm=="Adam" else "polar"


def config(arm):
    if arm not in A or arm in ("FP32","Adam"):
        raise ValueError(arm)
    bf = arm.startswith("B") and arm != "Both"
    a = arm[1:] if bf else arm
    sr = a in ("SR32","SR","GSR")
    m = int(a[6:]) if a.startswith("Master") else 0
    sep = a not in ("Raw32","Raw","EF","EF32","SR32","SR","GSR")
    ef = not (sr or m or a.startswith(("Raw","Scale")))
    guard = a in ("Full","First","Later","NoRank","NoInner","Select","GSR")
    inner = a in ("Full","First","Later","NoRank","Inner")
    schedule = ("pe" if a=="PE" else "wide" if a=="Wide" else
                "mix" if guard or a in ("Cheap","Inner") else "raw")
    recovery = {"First":"first","Later":"later","Full":"all","NoInner":"all","GSR":"all"}.get(a,"none")
    return dict(fmt="BF16" if bf else "E4M3", master_bits=m, guard=guard,
                exponent_separation=sep, error_feedback_bits=16 if ef else 0,
                stochastic_rounding=sr, compensate=inner, schedule=schedule,
                accumulator_bits=32 if a in ("Raw32","Scale32","EF32","SR32","GSR","SR") else 64,
                recovery=recovery)


def factory(params, arm, lr, seed):
    if arm in ("FP32","Adam"):
        return b.make(params,arm,lr,seed)
    return DyadicMuon(params,lr=lr,seed=50000+seed,**config(arm))


def split(book,name):
    return name if book=="Alice" else "austen_"+name


def init(book,arm,seed,lr,steps):
    b.D = BOOKS[book][0]
    torch.random.default_generator.manual_seed(seed)
    model = b.model()
    opt = factory(model.parameters(),arm,lr,seed)
    corpus = b.load(split(book,"train"))
    idx = np.random.default_rng(10000+seed).integers(0,len(corpus)-b.T,(steps,b.B))
    batches = corpus[torch.from_numpy(idx)[:,:,None] + torch.arange(b.T+1)]
    return model,opt,batches


def digest(x):
    return hashlib.sha256(x.numpy().astype("<i8").tobytes()).hexdigest()


def update(net,opt,batch):
    opt.zero_grad(set_to_none=True)
    loss = b.ce(net,batch)
    loss.backward()
    opt.step()
    if not math.isfinite(loss.item()):
        raise FloatingPointError("nonfinite training loss")


def fit(job):
    book,arm,seed,lr,pilot = job
    net,opt,batches = init(book,arm,seed,lr,144)
    row = dict(book=book,arm=arm,seed=seed,lr=lr,pilot=pilot,batches=digest(batches))
    trace,times = [],[]
    row["initial"] = b.evaluate(net,split(book,"val"))
    try:
        for i,x in enumerate(batches,1):
            start = time.perf_counter_ns()
            update(net,opt,x)
            times.append(time.perf_counter_ns()-start)
            trace.append([opt.last[k] for k in COUNTERS])
            if i==48:
                row["short"] = b.evaluate(net,split(book,"val"))
        row["val"] = b.evaluate(net,split(book,"val"))
        if not pilot:
            row["test"] = b.evaluate(net,split(book,"test"))
        if not all(math.isfinite(v) for v in row.values() if isinstance(v,float)):
            raise FloatingPointError("nonfinite score")
    except (FloatingPointError,ValueError,np.linalg.LinAlgError) as e:
        if isinstance(e,ValueError) and "finite" not in str(e):
            raise
        row.update(failed_at=i,failure=str(e))
        for k,v in list(row.items()):
            if isinstance(v,float) and not math.isfinite(v):
                row[k] = None
    row.update(opt.memory(),steps=len(trace),ns=sum(times),median_ns=median(times) if times else 0)
    if pilot:
        row["totals"] = list(map(sum,zip(*trace)))
    else:
        row["trace"] = trace
    return row


def write(out,key,data):
    path = out/(key+".json")
    with path.open("x") as fp:
        json.dump(data,fp,sort_keys=True,separators=(",",":"),allow_nan=False)
        fp.write("\n")
    raw = path.read_bytes()
    print(key,len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
    return json.loads(raw)


def best(rows):
    def loss(rate):
        cell = [r for r in rows if r["lr"]==rate]
        return math.inf if any("failure" in r for r in cell) else mean(r["val"] for r in cell)
    rates = sorted({r["lr"] for r in rows})
    choice = min(rates,key=loss)
    if not math.isfinite(loss(choice)):
        raise ValueError("no finite rate")
    return choice


def slice_rows(rows,book,a):
    return [r for r in rows if r["book"]==book and r["arm"]==a]


def run(out,workers):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("empty output directory required")
    write(out,"design",dict(books=BOOKS,grids=GRIDS,extra=EXTRA,clock=CLOCK_ARMS,
           clock_ns=CLOCK_NS,clock_seeds=[601,602,603],steps=144,anchor=.064,
           counters=COUNTERS,controls={a:config(a) for a in A if a not in ("Adam","FP32")},
           hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
           [Path(__file__),Path(b.__file__),*sorted((b.ROOT/"dyadic_muon").glob("*.py"))]}))
    rng = random.Random(9237)
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        def collect(jobs):
            rng.shuffle(jobs)
            rows = []
            for i,r in enumerate(pool.imap(fit,jobs),1):
                rows.append(r)
                if i%20==0 or i==len(jobs):
                    print(i,"/",len(jobs),"failed",sum("failure" in v for v in rows),flush=True)
            return rows
        pilots = collect([(d,a,s,l,True) for d,(_,arms,ss,_) in BOOKS.items()
                          for a in arms for s in ss for l in GRIDS[grid(a)]])
        extra = []
        for d,(_,arms,ss,_) in BOOKS.items():
            for a in arms:
                rates = GRIDS[grid(a)]
                v = best(slice_rows(pilots,d,a))
                if v in (rates[0],rates[-1]):
                    extra.extend((d,a,s,EXTRA[grid(a)][int(v==rates[-1])],True) for s in ss)
        pilots = write(out,"validation",pilots+collect(extra))
        picks = write(out,"frozen",{d:{a:best(slice_rows(pilots,d,a)) for a in arms}
                                    for d,(_,arms,_,_) in BOOKS.items()})
        print(picks,flush=True)
        jobs = [(d,a,s,l,False) for d,(_,arms,_,ss) in BOOKS.items() for a in arms
                for s in ss for l in sorted({picks[d][a]} | ({.064} if d=="Alice" and a!="Adam" else set()))]
        write(out,"confirmation",collect(jobs))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    run(args.output,args.workers)
