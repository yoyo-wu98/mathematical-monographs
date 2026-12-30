"""Second finite-pool study. Pooled training, tuning, testing separated by problem."""
from collections import defaultdict
from hashlib import sha256
from math import ceil, sqrt
import numpy as np
from . import frontier as fr
from .run_benchmarks import FIXTURE

ORDERS, MARGIN = 5,.02


def partitions(native,steps,domain,local):
    # Keep the lexical training partition out of both policy stages.
    ids = sorted(k for k in native if k.startswith(domain+"-") and fr.partition(k)=="calibrate")
    sets = [ids[::2],ids[1::2],
            [k for k in native if k.startswith(domain+"-") and fr.partition(k)=="test"]]
    def make(keys):
        pools = []
        for k in keys:
            labels,values = zip(*native[k])
            streams = steps[k] if local else [[x] for x in values]
            orders = [sorted(range(len(labels)), key=lambda i:
                sha256(f"{salt}:{k}:{i}".encode()).digest())
                for salt in ["R2",*[f"independent-{j}" for j in range(1,ORDERS)]]]
            pools.append((labels,streams,list(map(len,steps[k])),orders))
        return pools
    return [make(s) for s in sets], [sha256("\n".join(s).encode()).hexdigest() for s in sets]


def rules(train,local):
    rows = {i:(labels,streams) for i,(labels,streams,_,_) in enumerate(train)}
    grid = fr.Grid(rows,local)
    yield "zero","first",None
    yield "zero","short",None
    yield "zero","long",None
    yield "full","full",None
    for k in ([1,2,4,"quarter","half"] if local else ["quarter","half"]):
        yield "fixed",f"fixed-{k}",k
    scores = [s[0] for _,streams,_,_ in train for s in streams]
    for j in (50,75,90,95):
        threshold = float(np.percentile(scores,j))
        yield "raw",f"raw-{j}",threshold
    for k,b in grid.exits.items():
        yield "llr",k,(grid.model,b)
    for b in (.01,.05,.1,.2):
        yield "hybrid",f"gap-{b}",b


def decide(streams,lengths,spec,local):
    # Only these metadata and already purchased values can influence a decision.
    family,name,arg = spec
    n = len(streams)
    half = [ceil(len(s)/2) for s in streams] if local else [1]*ceil(n/2)
    budget = sum(half)
    depth = [0]*n
    total = [0.]*n
    def pull(i,j):
        while depth[i]<j:
            total[i] += streams[i][depth[i]]
            depth[i] += 1
        return total[i]/depth[i]
    def score(i):
        return total[i]/depth[i]
    def end(i,early=False):
        calls = sum(depth)
        if family!="full" and calls>budget:
            raise AssertionError("common peak violated")
        return i,calls,calls-depth[i],int(early),int(calls<budget)
    if family=="zero":
        i = 0 if name=="first" else (min if name=="short" else max)(range(n),key=lengths.__getitem__)
        return end(i)
    if family=="full":
        return end(max(range(n),key=lambda i:pull(i,len(streams[i]))))
    if family=="fixed":
        for i,d in enumerate(half):
            if arg=="quarter" and not local and i>=ceil(n/4):
                break
            pull(i,d if arg=="half" else ceil(len(streams[i])/4) if arg=="quarter" else min(d,arg))
    elif family=="raw":
        for i in range(len(half)):
            if pull(i,1)>=arg:
                return end(i,True)
    elif family=="llr":
        model,A = arg
        best,idx = -np.inf,None
        for i,d in enumerate(half):
            z = 0.
            for j in range(d):
                pull(i,j+1)
                z += model.llr(streams[i][j],j)
                e = z/(1+j*model.rho)
                if e>=A:
                    return end(i,True)
                if e<=-.5:
                    break
            if e>best:
                best,idx = e,i
        return end(idx)
    elif family=="hybrid":
        # Pilot all local arms; for scalar channels pilot the first quarter.
        pilot = range(n if local else ceil(n/4))
        top = sorted(pilot,key=lambda i:-pull(i,1))
        if len(top)>1 and score(top[0])-score(top[1])>=arg:
            return end(top[0],True)
        if local:
            for i in top[:2]:
                pull(i,half[i])
        else:
            for i in range(len(top),len(half)):
                pull(i,1)
    else:
        raise KeyError(family)
    return end(max((i for i,d in enumerate(depth) if d),key=score))


def evaluate(pools,specs,local):
    results = defaultdict(list)
    for labels,streams,lengths,orders in pools:
        for order in orders:
            seq = [streams[i] for i in order]
            sizes = [lengths[i] for i in order]
            for spec in specs:
                i,c,w,e,u = decide(seq,sizes,spec,local)
                results[spec[1]].append([labels[order[i]],c,w,e,u,order[i]])
    return {k:np.asarray(v).reshape(len(pools),ORDERS,6) for k,v in results.items()}


def paired(x):
    # Collapse permutations before estimating sampling variation.
    d = x.mean(axis=1)
    m = float(d.mean())
    hw = float(1.96*d.std(ddof=1)/sqrt(len(d)))
    return dict(mean=m,ci=[m-hw,m+hw],within=bool(abs(m)+hw<MARGIN))


def select(dev,specs):
    group = defaultdict(list)
    for family,name,arg in specs:
        group[family].append(name)
    def key(k):
        a = dev[k]
        return int(a[:,:,0].sum()),-int(a[:,:,1].sum())
    return {g:max(options,key=key) for g,options in group.items()}


def summarize(pools,data):
    mixed = np.array([0<sum(y)<len(y) for y,*_ in pools])
    info = dict(n=len(pools),mixed=int(mixed.sum()),wrong=sum(not any(y) for y,*_ in pools),
                right=sum(all(y) for y,*_ in pools),uniform=sum(sum(y)/len(y) for y,*_ in pools),
                births=sum(len(y) for y,*_ in pools),discarded=sum(len(y)-1 for y,*_ in pools),
                generatedSteps=sum(sum(lengths) for _,_,lengths,_ in pools))
    rows = {}
    for k,v in data.items():
        wins = v[:,:,0]
        rows[k] = dict(wins=wins.sum(axis=0).tolist(),mixedWins=wins[mixed].sum(axis=0).tolist(),
                       checks=v[:,:,1].sum(axis=0).tolist(),
                       wasted=v[:,:,2].sum(axis=0).tolist(),exits=v[:,:,3].sum(axis=0).tolist(),
                       belowCap=v[:,:,4].sum(axis=0).tolist(),
                       versusFirst=paired(wins-data["first"][:,:,0]))
    # Dominance includes free selection, using order-averaged counts.
    pareto = [k for k,x in rows.items() if not any(
        sum(y["wins"])>=sum(x["wins"]) and sum(y["checks"])<=sum(x["checks"]) and
        (sum(y["wins"])>sum(x["wins"]) or sum(y["checks"])<sum(x["checks"]))
        for y in rows.values())]
    return dict(**info,rows=rows,pareto=pareto)


def forecast(dev,test,k,ref):
    # No test outcome in the forecast. Under first-tie ranking, identical
    # winners force zero gain. Estimate gain per change on selection IDs.
    def changed(data):
        return data[k][:,:,5]!=data[ref][:,:,5]
    def delta(data):
        return data[k][:,:,0]-data[ref][:,:,0]
    mask = changed(dev)
    slope = float(delta(dev)[mask].mean()) if mask.any() else 0.
    predicted = slope*changed(test).mean(axis=1)
    actual = delta(test).mean(axis=1)
    assert not np.any(delta(test)[~changed(test)])
    return dict(slope=slope,changes=int(changed(test).sum()),predicted=float(predicted.mean()),
                observed=paired(delta(test)),mse=float(np.mean((predicted-actual)**2)),
                zeroMse=float(np.mean(actual**2)))


def equal_calls(pools,data,chosen,local):
    # Ex-post cost coupling, NOT a stand-alone stopping rule. The round-robin
    # ranking sees the adaptive number of queries, but not their answers.
    out = {}
    for g in ("raw","hybrid","llr"):
        policy = data[chosen[g]]
        wins = np.zeros(policy.shape[:2],int)
        mixed = []
        for a,(labels,streams,_,orders) in enumerate(pools):
            mixed.append(0<sum(labels)<len(labels))
            for b,order in enumerate(orders):
                left = int(policy[a,b,1])
                depth = [0]*len(labels)
                while left:
                    before = left
                    for i in order:
                        if depth[i]<ceil(len(streams[i])/2) and left:
                            depth[i] += 1
                            left -= 1
                    assert left<before
                best = max((i for i in order if depth[i]),
                           key=lambda i:sum(streams[i][:depth[i]])/depth[i])
                assert sum(depth)==policy[a,b,1]
                wins[a,b] = labels[best]
        out[g] = dict(reference=wins.sum(axis=0).tolist(),
                      mixedReference=wins[mixed].sum(axis=0).tolist(),
                      delta=paired(policy[:,:,0]-wins))
    return out


def panel(native,steps,domain,local):
    (train,dev,test),digests = partitions(native,steps,domain,local)
    specs = list(rules(train,local))
    cal = evaluate(dev,specs,local)
    chosen = select(cal,specs)
    # Determine the cheapest family within two points of the top development score.
    best = max(cal[k][:,:,0].mean() for k in chosen.values())
    pick = min((k for k in chosen.values() if cal[k][:,:,0].mean()>=best-MARGIN),
               key=lambda k:cal[k][:,:,1].sum())
    results = evaluate(test,specs,local)
    contrast = {g:forecast(cal,results,k,chosen["fixed"]) for g,k in chosen.items()}
    contrast["fullVsFirst"] = forecast(cal,results,"full","first")
    constant = [len({s[0] for s in streams})==1 for y,streams,_,_ in test]
    return dict(coupled=equal_calls(test,results,chosen,local),orderCount=ORDERS,margin=MARGIN,split=digests,train=len(train),
                select=summarize(dev,cal),test=summarize(test,results),chosen=chosen,pick=pick,
                constant=sum(constant),constantMixed=sum(b and 0<sum(t[0])<len(t[0])
                for b,t in zip(constant,test)),contrast=contrast)


def run():
    native = fr._load(FIXTURE,fr.NATIVE_SHA)
    steps = fr._load(FIXTURE.with_name("step_scores.jsonl"),fr.STEP_SHA)
    return {d+("-local" if local else "-native"):panel(native,steps,d,local)
            for local in (False,True) for d in ("math","code")}
