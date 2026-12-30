"""Orthogonal diagnostics and serial timing. Run after study.py (stress can run earlier)."""
import argparse, hashlib, json, math, random, time
from pathlib import Path
from unittest.mock import patch
import study as s
from study import b, np, torch
from dyadic_muon import polar, separate


def stress(out):
    # Keep exactly the original exception order; observe loss/gradient just before step.
    rows = []
    train,make = b.train,b.make
    def instrument(opt,loss,steps):
        def wrapped(i):
            y = loss(i)
            state["bad_loss"] = not math.isfinite(y.item())
            return y
        step = opt.step
        def observed():
            state["bad_grad"] = any(not torch.isfinite(p.grad).all().item()
                                   for group in opt.param_groups for p in group["params"])
            return step()
        opt.step = observed
        return train(opt,wrapped,steps)

    def factory(params,name,lr0,seed):
        if name=="GSR-MXFP4":
            return s.DyadicMuon(params,fmt="MXFP4",lr=rate,seed=seed+50000,
                      stochastic_rounding=True,exponent_separation=False,
                      compensate=False,guard=True,accumulator_bits=32)
        return make(params,name,rate,seed)

    with patch.object(b,"train",instrument),patch.object(b,"make",factory):
        for seed in range(201,211):
            for t in ("tied","bilinear"):
                for k in (10,100,1000):
                    for fmt in ("MXFP4","BF16","E4M3"):
                        for rate in ([.004] if fmt=="MXFP4" else [.016,.064]):
                            for arm in (["SR","GSR"] if fmt=="MXFP4" else ["Raw","SR","EF","Dyadic"]):
                                state = {}
                                r = b.matrix(t,fmt,k,seed,arm)
                                r.update(state,lr=rate,bad_endpoint=r.get("failed_at")==48)
                                rows.append(r)
            print(seed,len(rows),flush=True)
    s.write(out,"stress",rows)


def offsets(out):
    result = {}
    for book,(_,_,vs,hs) in s.BOOKS.items():
        n = len(b.load(s.split(book,"train")))
        for seed in vs+hs+([101,102,*range(301,306),601,602,603] if book=="Alice" else []):
            steps = 48 if seed<200 else 512 if seed>=600 else 144
            result[str(seed)] = np.random.default_rng(10000+seed).integers(0,n-48,(steps,8)).tolist()
    s.write(out,"offsets",result)


# Column centering (axis 0) for output/down, row centering (axis 1) otherwise.
def axis(j):
    return 0 if j in range(2,25,2) else 1


class CenterFirst(s.DyadicMuon):
    def _direction(self,p,st,h,stats):
        first = "moment" not in st
        x = super()._direction(p,st,h,stats)
        if first:
            a = self.axes[id(p)]
            x = (x.astype(np.float64)-x.mean(axis=a,keepdims=True,dtype=np.float64)).astype(np.float32)
        return x


def center(params,arm,lr,seed):
    assert arm=="NoRank"
    ps = list(params)
    assert len(ps)==26
    opt = CenterFirst(ps,lr=lr,seed=50000+seed,**s.config(arm))
    opt.axes = {id(p):axis(i) for i,p in enumerate(ps)}
    return opt


def project(out):
    # Supplement, not a tuned entry. Match NoRank at a declared common .064.
    rows = []
    with patch.object(s,"factory",center):
        for seed in range(501,506):
            row = s.fit(("Alice","NoRank",seed,.064,False))
            row["arm"] = "Center"
            rows.append(row)
    s.write(out,"center",rows)


def bank(out, observe=None):
    # Same wide proposals for every method. No gradients are fed back from the probes.
    rows = []
    for seed in range(501,506):
        net,opt,xs = s.init("Alice","NoRank",seed,.064,144)
        for i,x in enumerate(xs,1):
            blocks = []
            opt.observe = blocks.append if i in (1,2,24,72,144) else None
            s.update(net,opt,x)
            for j,g in enumerate(blocks):
                a = axis(j)
                v = np.ones(g.shape[a])/math.sqrt(g.shape[a])
                def leak(y):
                    return float(np.linalg.norm((y if a else y.T)@v))
                ref = separate(g)[0]
                u,z,vt = np.linalg.svd(ref,full_matrices=False)
                tol = max(g.shape)*2.**-23*z[0]
                rank = int(sum(z>tol))
                q = u[:,:rank]@vt[:rank]
                assert rank>0
                row = dict(seed=seed,step=i,block=j,rank=rank,axis=a,
                           digest=hashlib.sha256(g.astype("<f8").tobytes()).hexdigest(),
                           qleak=leak(q),ratio=leak(ref)/float(tol),scores={})
                for arm in ("Raw","Both","Cheap","Select","Inner","NoRank","NoInner",
                            "First","Later","Full","Wide","PE","GSR","SR32","BFull","BSR"):
                    c = s.config(arm)
                    rule = c["recovery"]
                    replace = rule=="all" or (rule=="first" and i==1) or (rule=="later" and i>1)
                    y,info = polar(g,c["fmt"],schedule=c["schedule"],guard=c["guard"],
                            exponent_separation=c["exponent_separation"],compensate=c["compensate"],
                            stochastic_rounding=c["stochastic_rounding"],seed=100000*seed+100*i+j,
                            recover=replace,return_info=True)
                    def score(k,d):
                        err = np.linalg.norm(d-q)/math.sqrt(rank)
                        cos = np.sum(d*q)/max(np.linalg.norm(d)*math.sqrt(rank),1e-100)
                        row["scores"][k] = [float(err),float(cos),leak(d),int(info["fallback"])]
                    score(arm,y)
                    if observe is not None:
                        observe(arm,row,g,y,info)
                    if arm=="NoRank":
                        score("Center",y-y.mean(axis=a,keepdims=True) if i==1 else y)
                rows.append(row)
        print(seed,len(rows),flush=True)
    s.write(out,"directions",rows)


def timed(out):
    picks = json.loads((out/"frozen.json").read_text())["Alice"]
    rng = random.Random(9035)
    results = []
    # Independent warmups, then interleave one step per arm until the first
    # completed step crossing a common elapsed-training budget (no evaluation).
    for arm in s.CLOCK_ARMS:
        net,opt,batches = s.init("Alice",arm,600,picks[arm],5)
        for x in batches:
            s.update(net,opt,x)
    for seed in [601,602,603]:
        jobs = {a:s.init("Alice",a,seed,picks[a],512) for a in s.CLOCK_ARMS}
        pending = list(jobs)
        clocks = {a:[] for a in pending}
        while pending:
            rng.shuffle(pending)
            for a in pending.copy():
                net,opt,batches = jobs[a]
                opt.profile = True
                k = len(clocks[a])
                start = time.perf_counter_ns()
                cpu = time.thread_time_ns()
                s.update(net,opt,batches[k])
                active = time.thread_time_ns()-cpu
                wall = time.perf_counter_ns()-start
                clocks[a].append([wall,active]+[opt.last[t] for t in s.TIMERS]+[opt.last["fallbacks"]])
                if sum(t[0] for t in clocks[a])>=s.CLOCK_NS:
                    pending.remove(a)
        for a,(net,opt,batches) in jobs.items():
            results.append(dict(seed=seed,arm=a,lr=picks[a],times=clocks[a],
                           batches=s.digest(batches[:len(clocks[a])]),
                           test=b.evaluate(net,"test"),**opt.memory()))
        print(seed,len(results),flush=True)
    s.write(out,"clock",results)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    ap.add_argument("parts",nargs="+",choices=["stress","offsets","project","bank","timed"])
    args = ap.parse_args()
    for name in args.parts:
        globals()[name](args.output)
