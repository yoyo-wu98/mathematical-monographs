"""Independent identities, extremizers, descent trials, conditioning and table audit."""
from pathlib import Path
import argparse
from collections import Counter

if not __debug__:
    raise RuntimeError("run verifier without -O")
import hashlib
import zipfile
import math
import re
import json
from statistics import mean, median
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT/"evidence"
NAMES = ["Adam","Polar","Stream","Frozen","Routed","Point"]


def theory():
    # z = sqrt(k), x = sqrt(s-1); positive root expressed without cancellation.
    z,x = sp.symbols("z x",positive=True)
    s = sp.Symbol("s",positive=True)
    a = sp.sqrt(z*z-1)
    U = (1+a*sp.sqrt(s-1))**2/s**2
    derivative = sp.diff(U,s)
    factor = (1+a*x)*(a-2*x-a*x*x)/(x*(1+x*x)**3)
    assert sp.simplify(derivative.subs(s,x*x+1)-factor)==0
    A = sp.symbols("A",positive=True)
    y = sp.symbols("y",real=True)
    roots = sp.solve(A-2*y-A*y*y,y)
    assert len(roots)==2
    assert any(sp.simplify(r-A/(1+sp.sqrt(1+A*A)))==0 for r in roots)
    assert sp.simplify((a-2*x-a*x*x).subs(x,a/(1+z)))==0
    critical = sp.factor(1+(a/(1+z))**2)
    assert sp.simplify(critical-2*z/(1+z))==0
    top = sp.factor(((1+a*x)/(1+x*x))**2).subs(x,a/(1+z)).simplify()
    assert sp.simplify(top-(z+1)**2/4)==0
    b = sp.symbols("b",positive=True)
    robust = (1+A*x)**2/(b*(2+2*x*x-b))
    slope = 2*(1+A*x)*(A*(2-b)-2*x)/(b*(2+2*x*x-b)**2)
    assert sp.factor(sp.diff(robust,x)-slope)==0
    assert sp.simplify(a*(2-critical)-2*a/(1+z))==0
    rng = np.random.default_rng(202612)
    n = 0
    for k in (2,4,8,16,64,256):
        star = 2*np.sqrt(k)/(1+np.sqrt(k))
        def ceiling(t):
            return ((1+np.sqrt((k-1)*(t-1)))/t)**2
        assert ceiling(1)==ceiling(k)==1
        for t in np.r_[np.linspace(1,k,161),star,np.arange(1,k+1)]:
            q = int(t)
            lower = (q+np.sqrt(t-q))**2/t
            u = np.r_[1,np.full(k-1,np.sqrt((t-1)/(k-1)))]
            v = np.r_[np.ones(q),np.sqrt(t-q)] if q<k else np.ones(q)
            for vec,goal in ((u,t*ceiling(t)),(v,lower)):
                assert abs(vec@vec-t)<1e-10
                assert abs(vec.sum()**2/t-goal)<1e-9
            assert lower>=t-1e-12 and ceiling(t)<=ceiling(star)+1e-10
            n+=1
        for _ in range(120):
            v=rng.random(k)
            v/=v.max()
            t=v@v
            r=v.sum()**2/t
            assert (int(t)+np.sqrt(t%1))**2/t-1e-10<=r<=t*ceiling(t)+1e-10
            eta=rng.uniform(0,.95)
            hi=min(k,t/(1-eta)**2)
            lo=max(1.,hi*(1-eta)**2)
            assert lo<=t+1e-12 and hi>=t-1e-12
            b0=min(hi,max(lo,star))
            assert ceiling(t)<=ceiling(b0)+1e-9
            assert 0 < b0 < 2*lo
            ss = np.linspace(lo,hi,101)
            rr = (1+np.sqrt((k-1)*(ss-1)))**2/(b0*(2*ss-b0))
            assert np.max(rr) <= ceiling(b0)+1e-9
    # Alternating block geometries on a smooth nonconvex sine potential.
    for geometry in ("fro","op"):
        X = [rng.normal(size=(6,4)),rng.normal(size=(3,7))]
        L = 1 if geometry=="fro" else 4
        for t in range(100):
            total=0.
            for j,w in enumerate(X):
                g=np.cos(w)
                u,v,h=np.linalg.svd(g,full_matrices=False)
                d=[g, u@h, g*np.linspace(.5,2,g.size).reshape(g.shape),
                   u@np.diag(1+.15*rng.uniform(-1,1,len(v)))@h][(t+j)%4]
                den=np.linalg.norm(d,"fro" if geometry=="fro" else 2)**2
                dot=float((d*g).sum())
                loss=dot**2/(2*L*den)
                p=w-dot/(L*den)*d
                total+=float(np.sum(np.sin(w)-np.sin(p)))-loss
                X[j]=p
                assert loss>=.04*np.sum(g*g)/(2*L)-1e-13
            assert total>=-1e-10
    # Independent factor updates and condition checks in original units.
    A,B=np.zeros((100,100)),np.zeros((7,7))
    for j in range(64):
        g=np.zeros((100,7))
        g[(19*j)%100]=rng.normal(size=7)*10.**rng.uniform(-8,8)
        A,B=.91*A+.09*g@g.T,.91*B+.09*g.T@g
        for a in (A,B):
            lam=max(1e-7,.3*np.trace(a)/len(a))
            ev=np.linalg.eigvalsh(a+np.eye(len(a))*lam)
            assert ev[-1]/ev[0]<=1+len(a)/.3+1e-8
    return dict(minimax_derivative=str(slope),minimax_intervals=720,derivative=str(derivative),roots=list(map(str,roots)),s_star=str(critical),
                peak=str(top),symbol="z = sqrt(k); A = sqrt(k-1)",fixed_rank_trials=n,random_spectra=720,
                descent_steps=200,ema_checks=128)


def get(d,name):
    return [r for r in d["runs"] if r["name"]==name]


def avg(rows,key):
    return mean(r[key] for r in rows)


def bypass(rows):
    return mean(r["telemetry"]["bypass_pct"] for r in rows)


def tables(data):
    out={}
    def add(key, *cells):
        out.setdefault(key,[]).append(" & ".join(map(str,cells))+r" \\")
    for regime,label in zip(("low","middle","high"),("Near rank one","Middle","Near flat")):
        d=data["controlled"][regime]
        a,b,c,e=[get(d,n) for n in ("GD","Adam","Polar","Routed")]
        add("control",label,*[f'{avg(h,"loss"):.6f}' for h in (a,b,c,e)],
            f'{avg(c,"ms"):.2f}',f'{avg(e,"ms"):.2f}',f'{bypass(e):.1f}')
    for name in ("GD","Adam","Stream","Frozen","Frozen scaled"):
        panel = "sparse_scaled" if name.endswith("scaled") else "sparse"
        r=get(data[panel], name.split()[0])
        failed=sum(x["failed_at"] is not None for x in r)
        label = "Frozen stress" if name == "Frozen" else name
        errors = ["--","--"] if failed else [f'{avg(r,k):.3g}' for k in ("loss","weighted")]
        add("sparse",label,f'{r[0]["lr"]:.6g}',failed,f'{avg(r,"peak"):.3g}',*errors)
    for name in NAMES:
        r=get(data["lm"],name)
        add("lm",name,f'{r[0]["lr"]:.3f}',
            *[f'{avg(r,k):.3f}' for k in ("step_nll","step_ppl","clock_nll","clock_ppl")],
            f'{avg(r,"clock_steps"):.1f}')
        add("time",name,f'{avg(r,"optimizer_ms"):.3f}',f'{avg(r,"train_ms"):.3f}',
            f'{bypass(r):.1f}',sum(x["telemetry"]["polar_calls"] for x in r),
            sum(x["audited"] for x in r),sum(x["ceiling_misses"] for x in r))
    for seed in data["seeds"]:
        pair={r["name"]:r for r in data["lm"]["runs"] if r["seed"]==seed}
        a,b=pair["Routed"],pair["Polar"]
        add("pairs",seed,f'{a["budget_ns"]/1e9:.3f}',a["clock_steps"],b["clock_steps"],
            *[f'{a[k]-b[k]:+.4f}' for k in ("step_nll","clock_nll","train_ms")])
    for k in (32,128,512,1024):
        rows=[r for r in data["kernels"] if r["k"]==k]
        assert len(rows)==9
        pi,ns=[median(r[key] for r in rows) for key in ("pi","ns")]
        add("kernels",k,f"{pi:.4f}",f"{ns:.4f}",f"{ns/pi:.2f}")
    return {k:"\n".join(v) for k,v in out.items()}


SPLITS = {'test': {'bytes': 1287656,
          'rows': 4358,
          'sha256': 'bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a'},
 'train': {'bytes': 10914845,
           'rows': 36718,
           'sha256': 'fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3'},
 'validation': {'bytes': 1144248,
                'rows': 3760,
                'sha256': '8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f'}}
LAYERS = ['pos',
 'token.weight',
 'block.self_attn.in_proj_weight',
 'block.self_attn.in_proj_bias',
 'block.self_attn.out_proj.weight',
 'block.self_attn.out_proj.bias',
 'block.linear1.weight',
 'block.linear1.bias',
 'block.linear2.weight',
 'block.linear2.bias',
 'block.norm1.weight',
 'block.norm1.bias',
 'block.norm2.weight',
 'block.norm2.bias',
 'readout.0.weight',
 'readout.0.bias',
 'readout.1.weight',
 'readout.1.bias']
HEADERS = {'control': 'Regime & GD & Adam & Polar & Routed & P ms & R ms & Skip (\\%)',
 'kernels': 'Width & Warm power & Polar & Polar / power',
 'lm': 'Method & Rate & Step NLL & Step PPL & Time NLL & Time PPL & Updates',
 'pairs': 'Seed & Budget & R & P & $\\Delta$ step NLL & $\\Delta$ time NLL & $\\Delta$ ms',
 'sparse': 'Method (grid) & Rate & Failures & Peak & MSE & Weighted MSE',
 'time': 'Method & Optimizer & Training & Skip (\\%) & NS & Audited & Misses'}

SHAPES = [[48,32],[256,32],[96,32],[96],[32,32],[32],[64,32],[64],[32,64],[32],
          [32],[32],[32],[32],[32],[32],[256,32],[256]]
ROUTES = dict(Polar="polar_ns",GD="fast_gd",Adam="adam",Frozen="frozen_bw",Stream="streaming_bw")


def counts(t, name, steps, ids):
    assert set(t["layers"]) == ids and t["steps"] == steps
    allowed = {ROUTES[name]} if name in ROUTES else {"polar_ns","fast_gd","streaming_bw"}
    for c in t["layers"].values():
        assert set(c) <= allowed and all(type(n) is int and n>0 for n in c.values())
        assert sum(c.values()) == steps
    assert t["matrix_calls"] == len(ids)*steps
    assert t["polar_calls"] == sum(c.get("polar_ns",0) for c in t["layers"].values())
    assert math.isclose(t["bypass_pct"],100*(1-t["polar_calls"]/t["matrix_calls"]))
    times=t["times_ns"]
    assert all(type(v) is int and v>=0 for v in times.values())
    assert sum(times.values()) == 2*times["total"]


def validate(d):
    assert d["threads"]==1 and d["seeds"]==[17,29,43] and d["validation_seed"]==101
    assert d["revision"]=="b08601e04326c79dfdd32d625aee71d232d685c3" and d["data"]==SPLITS
    expected={"benchmarks/run_benchmarks_e.py"} | {str(p.relative_to(ROOT)) for p in (ROOT/"reff_geo_opt").glob("*.py")}
    assert set(d["source"])==expected
    # Keep historical timing provenance separate from the patched wheel.
    with zipfile.ZipFile(EV/"timed-source.zip") as timed:
        assert sorted(timed.namelist()) == sorted(expected)
        for name,digest in d["source"].items():
            assert hashlib.sha256(timed.read(name)).hexdigest()==digest,name
    assert set(d["controlled"])=={"low","middle","high"}
    stress=dict(GD=[.01,.1,.5], Adam=[.01,.1,.5], Stream=[.001,.01,.1], Frozen=[.001,.01,.1])
    control={n:[.01,.025,.05] for n in ("GD","Adam","Polar","Routed")}
    panels=[(None,d["sparse"],stress),(None,d["sparse_scaled"],{"Frozen":[1e-6,3e-6,5e-6]})]
    for regime,experiment,rates in panels+[(r,e,control) for r,e in d["controlled"].items()]:
        assert set(experiment["validation"])==set(rates) and len(experiment["runs"])==3*len(rates)
        for name,grid in experiment["validation"].items():
            assert [i["lr"] for i in grid]==rates[name] and all(i["seed"]==101 for i in grid)
            good=[r for r in grid if not r.get("failed_at")]
            win=(min(good,key=lambda r:(r["loss"],r["lr"])) if good else
                 min(grid,key=lambda r:(-r["failed_at"],r["lr"])))
            runs=get(experiment,name)
            assert sorted(i["seed"] for i in runs)==d["seeds"]
            assert all(i["lr"]==win["lr"] for i in runs)
            for r in grid+runs:
                assert r["name"]==name and math.isfinite(r["loss"]) and r["loss"]>=0
                if regime:
                    assert r["regime"]==regime and r["initial"]["k"]==128 and r["ms"]>0
                    counts(r["telemetry"],name,16,{"0"})
                else:
                    failed=r["failed_at"]
                    assert (failed is not None)==(r["peak"]>1e6)
                    assert failed is None or (type(failed) is int and 1<=failed<=96)
                    assert math.isfinite(r["peak"]) and 0<=r["weighted"]<=r["loss"]
    assert Counter(r["k"] for r in d["kernels"])=={k:9 for k in (32,128,512,1024)}
    assert all(0<r[key]<math.inf for r in d["kernels"] for key in ("pi","ns"))
    lm=d["lm"]
    assert len(lm["runs"])==18 and lm["lrs"]==[.001,.004,.012]
    assert set(lm["validation"])==set(lm["chosen"])==set(NAMES)
    assert lm["layer_names"]==LAYERS and lm["layer_shapes"]==SHAPES
    assert lm["parameters"]==sum(map(math.prod,SHAPES))==26784
    assert (lm["batch"],lm["length"],lm["width"])==(8,48,32)
    assert (lm["validation_steps"],lm["eval_steps"],lm["validation_windows"],lm["test_windows"])==(48,80,256,512)
    ids={str(i) for i,s in enumerate(SHAPES) if len(s)==2}
    for name in NAMES:
        runs=get(lm,name)
        assert sorted(i["seed"] for i in runs)==d["seeds"]
        grid=lm["validation"][name]
        assert len(grid)==3 and all(0<v<math.inf for v in grid)
        assert lm["chosen"][name]==lm["lrs"][grid.index(min(grid))]
        assert all(i["lr"]==lm["chosen"][name] for i in runs)
    for seed in d["seeds"]:
        paired=[r for r in lm["runs"] if r["seed"]==seed]
        assert [r["name"] for r in paired]==np.random.default_rng([seed,3]).permutation(NAMES).tolist()
        budget=min(sum(r["wall_ns"]) for r in paired)
        for r in paired:
            name=r["name"]
            assert r["budget_ns"]==budget and r["replay_equal"] is True
            w,o,t=r["wall_ns"],r["optimizer_ns"],r["telemetry"]
            counts(t,name,80,ids)
            assert len(w)==len(o)==r["steps"]==lm["eval_steps"]
            assert all(type(a) is type(b) is int and 0<a<=b for a,b in zip(o,w))
            assert math.isclose(mean(w)/1e6,r["train_ms"])
            assert math.isclose(mean(o)/1e6,r["optimizer_ms"])
            j=r["clock_steps"]
            assert type(j) is int and 0<=j<=len(w)
            assert sum(w[:j])==r["clock_ns"]<=budget and (j==len(w) or sum(w[:j+1])>budget)
            for key in ("step","clock"):
                assert 0<r[key+"_nll"]<math.inf and math.isclose(math.exp(r[key+"_nll"]),r[key+"_ppl"])
            assert all(type(r[k]) is int for k in ("audited","gain_misses","ceiling_misses"))
            assert 0<=r["gain_misses"]<=r["ceiling_misses"]<=r["audited"]
            if name in ("Routed","Point"):
                assert len(r["routes"])==80 and all(set(step)==ids for step in r["routes"])
                for i,c in t["layers"].items():
                    assert Counter(step[i] for step in r["routes"])==c
                assert sum(c.get("fast_gd",0) for c in t["layers"].values())==r["audited"]
                if name=="Routed":
                    assert r["ceiling_misses"]==0
            else:
                assert r["routes"]==[] and r["audited"]==0


def check_paper(tex,expected):
    # Compare complete rows, not just numbers that happen to occur elsewhere.
    blocks=re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}",tex,re.S)
    assert len(blocks)==len(expected)==tex.count(r"\begin{table}")
    seen=set()
    labels=re.findall(r"\\label\{tab:(\w+)\}",tex)
    assert len(labels)==len(blocks)
    for label,block in zip(labels,blocks):
        m=re.search(r"% START (\w+)\n(.*?)\n% STOP",block,re.S)
        assert m and m[1] not in seen
        key=m[1]
        assert label==key and key in HEADERS
        assert block[:m.start()].split(r"\toprule",1)[1].strip()==HEADERS[key]+r"\\\midrule",key
        assert m[2]==expected[key], (key,m[2],expected[key])
        assert not re.search(r"\d",block[:m.start()]+block[m.end():]),key
        seen.add(key)
    assert seen==set(expected)
    for tag in re.findall(r"\\label\{((?:tab|fig):[^}]+)\}",tex):
        assert r"\ref{"+tag+"}" in tex,tag
    return sum(len(re.findall(r"(?<!\w)\d+(?:\.\d+)?(?:e[+-]?\d+)?",b)) for b in expected.values())


def main():
    parser=argparse.ArgumentParser()
    for key in ("write","check","rows"):
        parser.add_argument("--"+key,action="store_true")
    args=parser.parse_args()
    evidence=EV/"benchmarks_e.json"
    d=json.loads(evidence.read_text())
    rows=tables(d)
    if args.rows:
        print(json.dumps(rows,indent=2))
        return
    report=theory()
    validate(d)
    report["benchmark_sha256"]=hashlib.sha256(evidence.read_bytes()).hexdigest()
    if args.check:
        p=ROOT/"paper/paper.tex"
        report["table_numbers"]=check_paper(p.read_text(),rows)
        report["tex_sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
        report["release_source"]={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                  for name in sorted(d["source"])}
    path=EV/"verification_e.json"
    if args.check and not args.write:
        assert json.loads(path.read_text())==report,"stale verification snapshot"
    if args.write:
        path.write_text(json.dumps(report,indent=2)+"\n")
        print(path,path.read_bytes().splitlines()[0],path.stat().st_size)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
