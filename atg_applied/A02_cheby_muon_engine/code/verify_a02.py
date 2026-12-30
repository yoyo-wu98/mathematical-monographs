"""Offline audit of the deposited evidence. Python 3.10+, no third-party imports."""
import argparse
import base64
import csv
import re
import ast
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import statistics as st
import zipfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit_round2

HERE = Path(__file__).resolve().parent
ARCHIVE = "17b9acef85f47557210d5976aec2dcaa7d91ef1638903b1963ecb7aa88420fee"
RECEIPT = "589852c021eb7774570aeacacbd1bfb7fb41d865e402e0ae3ca64144b1205176"
TASKS = ("A", "B", "C-noisy", "C-clean", "A-low", "B-noisy")
METHODS = ("AdamW", "Raw", "Soft", "Cheby")
GRID = [.00075, .003, .006, .012, .025, .05, .1, .2]
TEST = list(range(9101,9111))
PILOT = [2101,2102,2103]
PROBES = [0,75,150]
LIB = ["__init__", "optimizer", "spectral_filter", "diagnostics"]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(a):
    return hashlib.sha256(a).hexdigest()


def file(name):
    p = Path(name)
    roots = [HERE]
    if HERE.name == "code":
        roots.append(HERE.parent)
    paths = [HERE / p.name]
    for root in roots:
        paths.extend((root / p, root / Path(*p.parts[1:])))
    found = set(x for x in paths if x.is_file())
    need(len(found) == 1, "missing or ambiguous: "+name)
    return found.pop().read_bytes()


def strict(data):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    def bad(s):
        raise ValueError("nonfinite JSON: "+s)
    return json.loads(data, object_pairs_hook=unique, parse_constant=bad)


# Parse expected expressions with the running interpreter. No stored AST
# serialization, offsets, filenames or dependence on ast.unparse formatting.
SPEC = [
    ("spectral_filter","_scaled","x.double()"),
    ("spectral_filter","_scaled","x.abs().amax(dim=(-2,-1))"),
    ("spectral_filter","_scaled","peak.masked_fill(peak==0,1.)"),
    ("spectral_filter","_norm","peak*torch.linalg.vector_norm(y,dim=(-2,-1))"),
    ("spectral_filter","_unit","torch.linalg.vector_norm(y,dim=(-2,-1),keepdim=True).clamp_min_(1.)"),
    ("spectral_filter","_entry_variance","_scaled(a.double()-b.double())"),
    ("spectral_filter","_entry_variance","float(peak)*.5"),
    ("spectral_filter","_entry_variance","float(diff.square().mean())*half*half"),
    ("spectral_filter","_polar","_unit(x).to(x.dtype)"),
    ("spectral_filter","chebyshev_mp","x.double()/scale[:,None,None]"),
    ("spectral_filter","chebyshev_mp","torch.as_tensor(nu,dtype=torch.float64,device='cpu')"),
    ("spectral_filter","_mp","_checked(y_hat,dtype)"),
    ("spectral_filter","_checked","torch.isfinite(out).all()"),
    ("optimizer","_filtered","x.double()/scale[:,None,None]"),
    ("optimizer","_apply_batch","x.new_tensor([t[3].nu for t in items],dtype=torch.float64)"),
    ("optimizer","_apply_batch","x.new_tensor([t[4] for t in items],dtype=torch.float64)"),
    ("optimizer","_apply_batch","_checked(self._direction(x,update),x.dtype)"),
    ("optimizer","step","p.detach().clone()"),
    ("optimizer","step","v.clone()"),
    ("optimizer","step","torch.isfinite(v).all()"),
    ("optimizer","step","p.copy_(candidate)"),
    ("spectral_filter","_entry_variance","(m*float(gram.square().sum())-1)*(n/m)"),
    ("spectral_filter","_entry_variance","_ramp(q,.2,.7)*(1-_ramp(q,1.35,2.))"),
    ("spectral_filter","_polar","torch.baddbmm(a,a,a,beta=-4.775,alpha=2.0315)"),
    ("spectral_filter","_polar","torch.baddbmm(x,b,x,beta=3.4445)"),
    ("spectral_filter","_polar","damping**2/m"),
    ("spectral_filter","_mp","math.ceil(math.log(m)**2)"),
    ("spectral_filter","_mp","math.sqrt(m)*math.log(m)"),
    ("spectral_filter","_mp","torch.baddbmm(prev,op,cur,beta=-1)"),
    ("spectral_filter","_mp","y.double()"),
    ("spectral_filter","_mp","nu.double()"),
    ("spectral_filter","_mp","k*math.log2(n/m)>80"),
    ("spectral_filter","_mp","_norm(cur).tolist()"),
    ("spectral_filter","_mp","op.diagonal(dim1=-2,dim2=-1).sub_(1+g)"),
    ("spectral_filter","_mp","torch.bmm(y,y.mT)"),
    ("spectral_filter","polar_ns","5 if damping==0 else 10"),
    ("spectral_filter","_mp","(z-(1+root)**2).clamp_min_(0)*(z-(1-root)**2).clamp_min_(0)"),
    ("spectral_filter","_mp","_ramp(size/threshold,.8,1.2)"),
    ("diagnostics","noise_stats","math.sqrt((1-beta**2)**2*power+beta**4*old)"),
    ("diagnostics","weights","_ramp(frac,.55,.9)"),
    ("diagnostics","weights","_ramp(frac,.02,.20)-mp"),
    ("optimizer","_prepare","torch.lerp(grad,buf,beta)"),
    ("optimizer","_filtered","rem.div_(denom).mul_(g['residual']).addcdiv_(f.signal,gain)"),
    ("optimizer","_filtered","torch.hypot(_norm(rem)[:,None,None],rms)"),
    ("optimizer","_filtered","torch.hypot(f.amplitude[:,None,None],rms)"),
    ("optimizer","_apply_batch","_polar(x,shift,10)"),
    ("optimizer","_apply_batch","candidate.add_(u,alpha=-lr*factor)"),
    ("optimizer","_due","state['step']%g['refresh']==0"),
    ("optimizer","_splits","torch.isfinite(p.grad).all()"),
    ("optimizer","_splits","p.grad is None or not p.numel()"),
    ("optimizer","_check","type(v) is not int or v<lower"),
    ("optimizer","_prepare","n*var"),
    ("optimizer","_apply_batch","math.sqrt(max(1.,p0.size(0)/p0.size(1)))"),
]


def contract(tree, fn, pattern):
    funcs = [x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name==fn]
    need(len(funcs)==1, "missing or duplicate "+fn)
    expr = ast.parse(pattern,mode="eval").body
    hits = [x for x in ast.walk(funcs[0]) if type(x) is type(expr) and ast.dump(x)==ast.dump(expr)]
    need(len(hits)==1, "semantic contract: "+fn+" "+pattern)
    return hits[0]


def mutants(src):
    trees = {k:ast.parse(v) for k,v in src.items()}
    for tree in trees.values():
        for x in ast.walk(tree):
            if isinstance(x,ast.Call):
                need(getattr(x.func,"attr","") not in
                     "svd svdvals eig eigh eigvalsh eigvals qr solve cholesky inv pinv".split(),
                     "decomposition or solve in library")
    for name,fn,pattern in SPEC:
        tree = trees[name]
        hit = contract(tree,fn,pattern)
        # Modify the AST in memory; never import or overwrite the library.
        for node in ast.walk(hit):
            if isinstance(node,ast.Constant) and type(node.value) in (int,float):
                saved = node.value
                node.value = saved + 1
                break
            if isinstance(node,ast.BoolOp):
                saved = node.op
                node.op = ast.Or() if isinstance(saved,ast.And) else ast.And()
                break
            if isinstance(node,ast.BinOp):
                saved = node.op
                node.op = ast.Add() if not isinstance(saved,ast.Add) else ast.Sub()
                break
            if isinstance(node,ast.Attribute):
                saved = node.attr
                node.attr = "changed"
                break
        else:
            if not isinstance(hit,ast.Call) or not isinstance(hit.func,ast.Name):
                raise ValueError("no mutable AST node "+pattern)
            node = hit.func
            saved = node.id
            node.id = "changed"
        compile(tree,"<variant>","exec")
        try:
            contract(tree,fn,pattern)
        except ValueError:
            pass
        else:
            raise ValueError("mutation survived: "+pattern)
        if isinstance(node,(ast.BinOp,ast.BoolOp)):
            node.op = saved
        elif isinstance(node,ast.Constant):
            node.value = saved
        elif isinstance(node,ast.Name):
            node.id = saved
        else:
            node.attr = saved
        contract(tree,fn,pattern)
    init = next(n for n in ast.walk(trees["optimizer"]) if isinstance(n,ast.FunctionDef) and n.name=="__init__")
    opts = {a.arg:d for a,d in zip(init.args.kwonlyargs,init.args.kw_defaults)}
    need(not {"lora","batch_size"} & opts.keys(),"obsolete options")
    for k,v in (("residual",.25),("refresh",1)):
        d = opts[k]
        def check_default():
            need(isinstance(d,ast.Constant) and d.value==v,"default "+k)
        check_default()
        d.value += 1
        compile(trees["optimizer"],"<variant>","exec")
        try:
            check_default()
        except ValueError:
            pass
        else:
            raise ValueError("default mutation survived")
        d.value = v
    return len(SPEC)+2


def math_checks():
    # Exhaust all equally likely independent two-point half errors.
    pairs = list(itertools.product((-2,2),repeat=2))
    for drift in (0,1,4):
        half = st.mean(((a+drift)-(b+drift))**2/4 for a,b in pairs)
        full = st.mean(((a+b)/2)**2 for a,b in pairs)
        cross = st.mean(((a+drift)-b)**2/2 for a,b in pairs)
        need(half==full==2 and cross==4+drift**2/2, "variance identity")
    for m,n in [(48,64),(64,64),(128,256)]:
        g = m/n
        for s in [0., .5, 1., 1+math.sqrt(g), 2.4]:
            z = (s*s-1-g)/(2*math.sqrt(g))
            a,b = 0.,s
            for k in range(7):
                # closed-form Chebyshev-II polynomial vs rectangular recurrence
                c = s*sum((-1)**j*math.comb(k-j,j)*(2*z)**(k-2*j) for j in range(k//2+1))
                need(math.isclose(c,b,abs_tol=1e-10,rel_tol=1e-10),"Gram recurrence")
                a,b = b,2*z*b-a
    for a,b in [(77,270),(37,200)]:
        for u,v in [(1,2),(8,1)]:
            need((a*u>(b-a)*v)==(a/b>v/(u+v)),"occupancy")
    return True


def flip(d):
    # Use exact integers after lifting the finite binary floats to a common scale.
    r = [x.as_integer_ratio() for x in d]
    scale = max(y for x,y in r)
    w = [x*(scale//y) for x,y in r]
    total = sum(w)
    sums = [0]
    for x in w:
        sums += [a+x for a in sums]
    return sum(abs(total-2*a)>=abs(total) for a in sums)/len(sums)


def avg(rows,k):
    return st.mean(r[k] for r in rows)


def se(values):
    return st.stdev(values)/math.sqrt(len(values))


def summarize():
    sources = {n:file("code/cheby_muon/"+n+".py") for n in LIB}
    count = mutants(sources)
    need(math_checks() and flip([1.]*10)==2/1024 and flip([0.]*10)==1, "self-test")
    data = file("evidence/benchmark.zip")
    receipt = file("evidence/test_receipt.json")
    need(sha(data)==ARCHIVE and sha(receipt)==RECEIPT,"frozen input digest")
    tests = strict(receipt)
    need(tests["archive"]==ARCHIVE and tests["exit"]==0 and
         len(set(t for t,x in tests["tests"] if x=="passed"))==len(tests["tests"])==115,"test receipt")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None,"bad snapshot")
        inputs = {n:z.read(n) for n in z.namelist()}
    def load(name):
        return strict(inputs["results/"+name+".json"])
    def lines(name):
        return list(map(strict,inputs["results/"+name+".jsonl"].splitlines()))
    proto,design,selection,K = map(load,["protocol","design","selection","kernels"])
    need(all((v.items()<=proto[k].items() if k=="corpus" else v==proto[k]) for k,v in design.items()),"design")
    need(proto["grid"]==GRID and proto["test"]==TEST and proto["pilot"]==PILOT and
         proto["near_band"]==[.75,1.25] and proto["probe_steps"]==PROBES and
         proto["probe_draws_per_half"]==32 and proto["steps"]==150 and proto["interval"]==10 and
         proto["methods"]==list(METHODS) and proto["comparison_family"]==18 and
         (proto["device"],proto["threads"],proto["cuda_visible"],proto["omp"])==("cpu",1,"","1")
         and not proto["smoke"],"protocol")
    for n in ("pilot.jsonl","selection.json"):
        need(sha(inputs["results/"+n])==proto[n.split(".")[0]+"_sha256"],"frozen selection")
    inputs.update({"cheby_muon/"+n+".py":b for n,b in sources.items()})
    # Historical digests describe v0.2.0. Check its immutable protocol separately.
    need(sha(inputs["results/protocol.json"])=="768f80be8957e66411a1aafe44ab559f66d933ba1872a772e93a495780a9e85c","legacy protocol")
    for name,payload in inputs.items():
        candidate = HERE/name
        if candidate.is_file():
            need(candidate.read_bytes()==payload,"expanded source/data mismatch "+name)
    pilot,held,old = map(lines,["pilot","heldout","v0.1.0/heldout"])
    P = {(r["task"],r["method"],r["lr"],r["seed"]):r for r in pilot}
    H = {(r["task"],r["method"],r["seed"]):r for r in held}
    need(len(P)==len(pilot)==576 and len(H)==len(held)==240 and len(old)==160,"run count")
    starts = {}
    for r in pilot+held:
        t,s = r["task"],r["seed"]
        curve,ts = r["curve"],r["elapsed_ms"]
        need(r["failed"] is None and len(curve)==len(ts)==16 and all(map(math.isfinite,curve))
             and curve[-1]==r["final"] and ts[0]==0 and all(y>x for x,y in zip(ts,ts[1:]))
             and math.isclose(ts[-1],150*r["ms"]) and 0<r["opt_ms"]<=r["ms"],"run")
        need(starts.setdefault((t,s),curve[0])==curve[0],"initial pairing")
        if r["method"]=="Cheby":
            v = r["routes"]
            need(sum(v.values())==r["matrices"]==150*dict(A=9,B=8,C=3)[t[0]] and
                 r["mp_steps"]==v.get("mp",0)+v.get("soft_mp",0) and r["raw_steps"]==v.get("raw",0)
                 and 0<=r["mp_weight"]<=r["mp_rate"]==r["mp_steps"]/r["matrices"],"routes")
    cells,tests18,probe,router,targets = {},{},{},{},{}
    def rows(t,m):
        return [H[t,m,s] for s in TEST]
    for t in TASKS:
        sel = selection[t]
        initial = st.mean(starts[t,s] for s in PILOT)
        need(initial==sel["initial"],"pilot start")
        best = []
        for m in METHODS:
            trials = [(st.mean(P[t,m,lr,s]["final"] for s in PILOT),lr) for lr in GRID]
            score,rate = min(trials)
            best.append(score)
            need(sel["selected"][m]==dict(lr=rate,mean=score,boundary=rate in [GRID[0],GRID[-1]],tried=GRID),"choice")
            rr = rows(t,m)
            for r in rr:
                hit = next((10*j for j,x in enumerate(r["curve"]) if x<=sel["target"]),None)
                need(r["lr"]==rate and r["hit"]==hit and r["hit_ms"]==
                     (None if hit is None else r["elapsed_ms"][hit//10]),"hit or rate")
            hitrows = [r for r in rr if r["hit"] is not None]
            cells[t+"/"+m] = dict(lr=rate,pilot=score,loss=avg(rr,"final"),se=se([r["final"] for r in rr]),
                ms=avg(rr,"ms"),ms_se=se([r["ms"] for r in rr]),opt=avg(rr,"opt_ms"),
                hits=len(hitrows),hit=avg(hitrows,"hit") if hitrows else None,
                hit_ms=avg(hitrows,"hit_ms") if hitrows else None,
                curve=[st.mean(r["curve"][j] for r in rr) for j in range(16)])
            if m!="Cheby":
                d = [H[t,"Cheby",s]["final"]-H[t,m,s]["final"] for s in TEST]
                tests18[t+"/"+m] = dict(delta=st.mean(d),se=se(d),p=flip(d),lower=sum(x<0 for x in d),
                    tied=sum(x==0 for x in d),min=min(d),max=max(d))
        need(sel["target"]==.2*initial+.8*min(best),"target")
        targets[t] = [initial,sel["target"]]
        c = rows(t,"Cheby")
        router[t] = {k:avg(c,k) for k in ["mp_rate","mp_weight","degree","calibrated","bulk"]}
        router[t].update(cost=100*(avg(c,"ms")/avg(rows(t,"Raw"),"ms")-1),
                         improvement=100*(1-avg(c,"final")/avg(rows(t,"Raw"),"final")))
        if t in ("A-low","B-noisy"):
            layers = 9 if t=="A-low" else 8
            probe[t] = []
            for step in PROBES:
                batch = []
                for r in c:
                    b = [q for q in r["probes"] if q["step"]==step]
                    need(len(b)==layers==len(set(q["layer"] for q in b)) and len(r["probes"])==3*layers,"probe set")
                    need(all(q["draws"]==32 and (q["ratio"] is None)==(q["nu"]==0.) for q in b),"probe variance")
                    batch.extend(b)
                a = [q["ratio"] for q in batch if q["ratio"] is not None]
                probe[t].append(dict(step=step,below=sum(x<.75 for x in a),above=sum(x>1.25 for x in a),
                    near=sum(.75<=x<=1.25 for x in a),measured=len(a),undefined=len(batch)-len(a),median=st.median(a)))
    running = 0.
    for i,k in enumerate(sorted(tests18,key=lambda k: tests18[k]["p"])):
        running = max(running,min(1.,(18-i)*tests18[k]["p"]))
        tests18[k]["holm"] = running
    clean = rows("C-clean","Cheby")
    need(sum(r["mp_steps"] for r in clean)==0 and sum(r["raw_steps"] for r in clean)==4500 and
         all(a["curve"]==b["curve"] for a,b in zip(clean,rows("C-clean","Raw"))),"clean parity")
    need(all(tests18["C-noisy/"+m]["lower"]==10 and tests18["C-noisy/"+m]["holm"]==36/1024
             for m in METHODS[:-1]),"noisy paired test")
    legacy = {}
    for t in ("C-clean","C-noisy"):
        a,b = [[r for r in old if r["task"]==t and r["method"]==m] for m in ["Cheby","Raw"]]
        for group in [a,b]:
            need(sorted(r["seed"] for r in group)==list(range(7101,7111)) and
                 all(not r["failed"] and r["final"]==r["curve"][-1] for r in group),"legacy rows")
        legacy[t] = dict(loss=avg(a,"final"),raw=avg(b,"final"),mp=avg(a,"mp_rate"),
                         improvement=100*(1-avg(a,"final")/avg(b,"final")))
    ratio = legacy["C-clean"]["loss"]/cells["C-clean/Cheby"]["loss"]
    spikes,auto = [],[]
    need(len(K["spikes"])==96 and len(K["router"])==192,"kernel sizes")
    for x in [0.,.6,1.6]:
        a = [q for q in K["spikes"] if q["x"]==x]
        need(sorted(q["seed"] for q in a)==list(range(8201,8233)),"spike seeds")
        rec = {k:avg(a,k) for k in ["Input","Raw","Soft","MP","degree"]}
        rec.update(x=x,nonzero=sum(q["nonzero"] for q in a),hits=sum(q["crossed"] for q in a),
                   se={k:se([q[k] for q in a]) for k in ("Raw","MP")})
        spikes.append(rec)
    for mode in ("split","bulk"):
        for x in (0.,.5**.25,1.6):
            a = [q for q in K["router"] if q["source"]==mode and q["x"]==x]
            need(sorted(q["seed"] for q in a)==list(range(8301,8333)),"router seeds")
            auto.append(dict(mode=mode,x=x,variance=avg(a,"entry_variance"),degree=avg(a,"degree"),
                calls=sum(q["weight"]>0 for q in a),hits=sum(q["crossed"] for q in a),
                nonzero=sum(q["amplitude"]>0 for q in a),cosine=avg(a,"cosine"),se=se([q["cosine"] for q in a])))
    timing = []
    for q in K["clean"]+K["timing"]:
        med = {k:st.median(v) for k,v in q["samples"].items()}
        need(all(len(v)==80 and min(v)>0 for v in q["samples"].values()) and
             med==(q["median"] if "median" in q else {"1":q["unbatched"],"8":q["batched"]}),"timing")
        timing.append(dict(shape=q["shape"],median=med))
    return dict(round3=audit_round2.audit(inputs,strict,held),files={n:sha(b) for n,b in inputs.items()},mutations=count,unit_cases=len(tests["tests"]),
        counts=[len(P),len(H)],cells=cells,comparisons=tests18,targets=targets,probes=probe,routing=router,
        clean=dict(mp=0,raw=4500,curves=len(clean)),legacy=legacy,clean_ratio=ratio,spikes=spikes,
        alignment_ratio=spikes[-1]["MP"]/spikes[-1]["Raw"],auto=auto,timing=timing)

def tables(s):
    """Recreate the numeric body of every results table from individual observations."""
    out = {}
    def row(key,*values):
        out.setdefault(key,[]).append(" & ".join(map(str,values))+r" \\")
    def fmt(v,d=6):
        return f"{v:.{d}f}"
    def ms(v):
        return fmt(v,3)
    def pm(x,y,d=6):
        return "$"+fmt(x,d)+r"\pm "+fmt(y,d)+"$"
    for t in TASKS:
        cells = [s["cells"][t+"/"+m] for m in METHODS]
        a = s["routing"][t]
        row("loss",t,*[fmt(q["loss"]) for q in cells])
        row("rates",t,*[f'{q["lr"]:g}' for q in cells],*[fmt(x) for x in s["targets"][t]])
        row("routing",t,*[fmt(a[k]*100,2) for k in ("bulk","mp_rate","mp_weight")],
            fmt(100*a["calibrated"],2) if a["mp_rate"] else "--",fmt(a["degree"],2) if a["mp_rate"] else "--")
        row("cost",t,*[ms(q["ms"]) for q in cells],f'+{a["cost"]:.1f}',ms(cells[-1]["opt"]))
        for m,c in zip(METHODS,cells):
            row("audit",t,m,fmt(c["pilot"]),pm(c["loss"],c["se"]),pm(c["ms"],c["ms_se"],3),
                c["hits"],"--" if c["hit"] is None else fmt(c["hit"],1),
                "--" if c["hit_ms"] is None else fmt(c["hit_ms"],1))
            if m!="Cheby":
                q = s["comparisons"][t+"/"+m]
                row("pairs", t,m,pm(q["delta"],q["se"]), q["lower"], q["tied"],fmt(q["p"],4),fmt(q["holm"],4))
    for t,rr in s["probes"].items():
        a = sum(q["near"] for q in rr)/sum(q["measured"] for q in rr)
        b = s["routing"][t]["mp_rate"]
        row("figure",t,r"\meter{accent}{%.3f}"%(105*a),fmt(100*a,1)+r"\%",
            r"\meter{ink}{%.3f}"%(105*b),fmt(100*b,2)+r"\%")
        for q in rr:
            row("probes",t,q["step"],ms(q["median"]),q["below"],q["near"],q["above"],q["undefined"])
    for q in s["spikes"]:
        row("oracle",q["x"],fmt(q["Input"],4),pm(q["Raw"],q["se"]["Raw"],4),fmt(q["Soft"],4),
            pm(q["MP"],q["se"]["MP"],4),q["hits"],q["nonzero"],fmt(q["degree"],2))
    for q in s["auto"]:
        row("auto",q["mode"],ms(q["x"]),fmt(q["variance"],7),q["calls"],q["hits"],
            q["nonzero"],fmt(q["degree"],2),pm(q["cosine"],q["se"],4))
    for q in s["timing"]:
        sh = "$"+r"\times ".join(map(str,q["shape"]))+"$"
        med = q["median"]
        if "Raw" in med:
            row("declared",sh,*[fmt(med[k],1) for k in ("Raw","Declared","Auto")],
                *[fmt(100*(med[k]/med["Raw"]-1),1) for k in ("Declared","Auto")])
        else:
            row("batch",sh,fmt(med["1"],1),fmt(med["8"],1),fmt(med["1"]/med["8"],2))
    with zipfile.ZipFile(io.BytesIO(file("evidence/benchmark.zip"))) as z:
        h = {(r["task"],r["seed"],r["method"]):r for r in map(strict,z.read("results/heldout.jsonl").splitlines())}
    for seed in TEST:
        row("seed",seed,*[fmt(h["C-noisy",seed,m]["final"]) for m in METHODS],fmt(h["C-clean",seed,"Cheby"]["final"]))
    for t,v in s["legacy"].items():
        row("legacy",t,fmt(v["loss"]),fmt(s["cells"][t+"/Cheby"]["loss"]),
            fmt(v["raw"]),fmt(s["cells"][t+"/Raw"]["loss"]),fmt(100*v["mp"],2),fmt(100*s["routing"][t]["mp_rate"],2))
    for m in METHODS:
        c = s["cells"]["C-noisy/"+m]
        row("trace",m,*[fmt(c["curve"][j],5) for j in (0,1,3,5,10,15)])
    audit_round2.rows(s["round3"],row)
    return {k:"\n".join(v) for k,v in out.items()}


def editorial(tex,doc):
    numbers = re.findall(r"\\captext\{Table (\d+)\.\}",tex)
    need(numbers==list(map(str,range(1,25))),"caption order")
    need("Tables 23 and 24" in tex and "(Table 24)" in tex and "Table 14 task" in tex,"references")
    need(not any(x in tex for x in ("96.11", "0.130973421", "0.129453260","0.130618")),"external replay")
    need("basis-dependent" in tex and "zero singular directions" in tex,"completion")
    need("observed zero" in tex and "auto screen" in tex,"clean comparator")
    need("per-seed" in tex and "shared host" in tex and "block drift" in tex,"clock uncertainty")
    need("move, do not copy" in tex and "mv __init__.py diagnostics.py optimizer.py spectral_filter.py cheby_muon/" in tex
         and "unzip benchmark.zip" in tex,"flat extraction")
    need("steps=10" in doc and "increase steps" in doc,"damping guidance")


def check_edits():
    tex=file("blind/paper.tex").decode("ascii")
    doc=ast.get_docstring(next(f for f in ast.parse(file("code/cheby_muon/spectral_filter.py")).body
                               if isinstance(f,ast.FunctionDef) and f.name=="polar_ns"))
    editorial(tex,doc)
    changes=[("Table 13.","Table 15."),("Tables 23 and 24","Tables 13 and 14"),
             ("Abstract.","Abstract. 96.11"),("basis-dependent","unique"),("observed zero","always zero"),
             ("per-seed","pooled"),("block drift","constant"),("move, do not copy","copy"),
             ("unzip benchmark.zip",""),("increase steps","fixed steps")]
    for old,new in changes:
        try:
            editorial(tex.replace(old,new),doc.replace(old,new))
        except ValueError:
            continue
        raise ValueError("editorial mutation survived "+old)
    return len(changes)


def check_record(z):
    prefix="cheby_muon-0.4.0.dist-info/"
    rec=prefix+"RECORD"
    expected={prefix+n for n in ("METADATA","WHEEL","RECORD")}|{"cheby_muon/"+n+".py" for n in LIB}
    need(set(z.namelist())==expected and not z.comment,"wheel members")
    rows=list(csv.reader(io.StringIO(z.read(rec).decode("ascii"))))
    need(len(rows)==7 and {r[0] for r in rows}==expected,"RECORD membership")
    for name,digest,size in rows:
        data=z.read(name)
        ref=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        need((digest,size)==(("","") if name==rec else ("sha256="+ref,str(len(data)))),"RECORD "+name)


def certificate():
    s = summarize()
    s["editorial_mutations"] = check_edits()
    tex = file("blind/paper.tex").decode("ascii")
    pdf = file("blind/paper.pdf")
    need(tex.splitlines()[0]==r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi" and
         pdf.startswith(b"%PDF-") and b"%%EOF" in pdf[-256:],"document")
    for k,body in tables(s).items():
        need(tex.count("% begin:"+k+"\n"+body+"\n% end:"+k+"\n")==1,"table "+k)
    wheel = file("code/dist/cheby_muon-0.4.0-py3-none-any.whl")
    with zipfile.ZipFile(io.BytesIO(wheel)) as z:
        need(z.testzip() is None and len(z.namelist())==7 and all(
             i.date_time==(1980,1,1,0,0,0) and not i.extra and not i.comment for i in z.infolist()),"wheel")
        check_record(z)
        for module in LIB:
            name = "cheby_muon/"+module+".py"
            need(z.read(name)==file("code/"+name),"wheel differs "+name)
        need(b"Version: 0.4.0" in z.read("cheby_muon-0.4.0.dist-info/METADATA"),"wheel version")
    files = ["code/verify_a02.py","code/audit_round2.py","code/dist/cheby_muon-0.4.0-py3-none-any.whl","evidence/benchmark.zip","evidence/test_receipt.json",
             "blind/paper.tex","blind/paper.pdf"]+["code/cheby_muon/"+n+".py" for n in LIB]
    return {"version":"0.4.0","inputs":{n:sha(file(n)) for n in files},"results":s}


def encode(obj):
    return (json.dumps(obj,allow_nan=False,sort_keys=True,indent=2)+"\n").encode("ascii")


def compare(x,y,path="certificate"):
    need(type(x) is type(y),path+" type")
    if isinstance(x,dict):
        need(x.keys()==y.keys(),path+" fields")
        for k in x:
            compare(x[k],y[k],path+"/"+k)
    elif isinstance(x,list):
        need(len(x)==len(y),path+" length")
        for i,(a,b) in enumerate(zip(x,y)):
            compare(a,b,path+"/"+str(i))
    elif isinstance(x,float):
        need(math.isfinite(y) and math.isclose(x,y,abs_tol=1e-14,rel_tol=1e-13),path)
    else:
        need(x==y,path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true",help="recompute tables and require canonical certificate bytes")
    ap.add_argument("--check-numeric",action="store_true",help="compare every typed field, allowing roundoff only")
    ap.add_argument("--mutations",action="store_true",help="test in-memory AST edits (also run by both checks)")
    args = ap.parse_args()
    if not any(vars(args).values()):
        ap.error("choose --check, --check-numeric or --mutations")
    if args.mutations and not (args.check or args.check_numeric):
        print("AST killed",mutants({n:file("code/cheby_muon/"+n+".py") for n in LIB}),"editorial killed",check_edits())
        return
    actual = certificate()
    data = file("evidence/a02_certificate.json")
    if args.check_numeric:
        compare(actual,strict(data))
    if args.check:
        need(encode(actual)==data,"certificate bytes differ")
    s = actual["results"]
    print("PASS",s["counts"],"runs; contrasts",len(s["comparisons"]),"clean",s["clean"],
          "AST killed",s["mutations"],"test receipt",s["unit_cases"])
    print("v0.4.0",s["round3"]["counts"],"boundary hits",s["round3"]["boundaries"])
    print("Historical v0.2.0 C-noisy relative improvement (%)",s["routing"]["C-noisy"]["improvement"],
          "Archival loss ratio",s["clean_ratio"],"oracle alignment ratio",s["alignment_ratio"])
    for task,rs in s["probes"].items():
        print(task,sum(r["near"] for r in rs),"/",sum(r["measured"] for r in rs))


if __name__=="__main__":
    main()
