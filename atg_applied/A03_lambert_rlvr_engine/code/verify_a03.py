#!/usr/bin/env python3
"""Offline CPU audit. No downloads, installed scheduler or private imports."""
import os, sys
sys.dont_write_bytecode = True
for var in "OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS".split():
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import argparse, ast, hashlib, json, math, types, itertools, statistics, time
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
HERE = Path(__file__).resolve().parent
# Canonical names are stable in the archive and the flat distribution.
ROOT = HERE if (HERE/"a03_certificate.json").is_file() or (HERE/"evidence").is_dir() else HERE.parent
SNAP = HERE/"snapshot" if (HERE/"snapshot").is_dir() else HERE
sys.path[:0] = [str(SNAP), str(HERE)]
import numpy as np
from scipy.stats import beta
from scipy.special import lambertw, ndtr
import lambert_rlvr as lib
from benchmarks import frontier as fr, run_benchmarks as rb, report
from benchmarks.paired_stress import paired_stress
from benchmarks import attribution, prefix, contrasts, history
import tables
CERT = ROOT/"evidence"/"a03_certificate.json"
PAPER = ROOT/"blind"/"paper.tex"
if (ROOT/"a03_certificate.json").is_file():
    CERT = ROOT/"a03_certificate.json"
if (ROOT/"paper.tex").is_file():
    PAPER = ROOT/"paper.tex"
DATA = SNAP/"benchmarks"/"results.json"
REPORT = SNAP/"BENCHMARK_REPORT.md"
def check(condition, label):
    if not condition:
        raise ValueError(label)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def near(x,y):
    return math.isclose(x,y,rel_tol=2e-9,abs_tol=2e-10)

def compare(a,b,path=""):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),path+" keys")
        for k,v in a.items():
            compare(v,b[k],path+"/"+k)
    elif isinstance(a,list):
        check(len(a)==len(b),path+" size")
        for i,v in enumerate(a):
            compare(v,b[i],path+"/"+str(i))
    elif isinstance(a,float):
        check(near(a,b),f"{path} {a} != {b}")
    else:
        check(a==b,f"{path}: {a} != {b}")

def regen():
    streams=[np.random.default_rng(s) for s in np.random.SeedSequence(rb.SEED).spawn(4)]
    n,m,r=2048,128,12
    return dict(version=lib.__version__, seed=rb.SEED, trials=n, paths=m, reps=r,
        replay=rb.replay(streams[0],r), suite1=rb.suite1(n,streams[1]),
        suite2=rb.stress(n,streams[2]), suite3=rb.rlvr(m,streams[3]),
        holdout=rb.holdout(m), robust=rb.holdout(m,robust=True),
        frontier=fr.frontier(rb.FIXTURE),paired=paired_stress(m),
        ordered=paired_stress(m,ordered=True))

def exact_ci(x,n):
    return [float(beta.ppf(.025,x,n-x+1)) if x else 0.,
            float(beta.ppf(.975,x+1,n-x)) if x<n else 1.]

def paired(g,l,n):
    d=(g-l)/n
    se=math.sqrt((g+l-n*d*d)/(n*(n-1)))
    return dict(g=g,l=l,delta=d,se=se,ci=[d-1.96*se,d+1.96*se])

def audit_data(d):
    check(lib.__version__==d["version"]=="0.3.0","release")
    check(report.render(d).encode()==REPORT.read_bytes(),"report")
    ngrid=0; skyline={}
    for cell,x in d["suite1"].items():
        ngrid+=len(x["curves"])
        a=x["curves"]
        skyline[cell]={key:sorted(m for m,r in a.items() if not any(
            t[key]<=r[key] and t["wins"]>=r["wins"] and (t[key]<r[key] or t["wins"]>r["wins"])
            for t in a.values())) for key in ("cost","calls")}
        for r in [*x["curves"].values(),*x["fixed"].values(),*x["matched"].values()]:
            if not r: continue
            n=r["n"]; p=r["wins"]/n; z=1.96
            check(n==1536 and p==r["pass1"] and r["cost"]>=r["calls"],"rates")
            for u in r["ci"]:
                check(near(n*(p-u)**2,z*z*u*(1-u)),"score interval")
        for k,r in x["fixed"].items():
            compare({i:v for i,v in r.items() if i!="rule"},{i:v for i,v in x["curves"][r["rule"]+"@"+str(x["cap"])].items() if i!="tune"})
        for k,r in x["matched"].items():
            if r:
                check(near(sum(t[2] for t in r["plan"]),1),"mixture")
                check(sum(w*x["curves"][m+"@"+str(c)]["tune"][0] for c,m,w in r["plan"])>=.7-1e-12,"target")
    m=d["suite1"]["medium"]["matched"]
    ratios=[m["majority"][k]/m["online"][k] for k in ("calls","cost")]
    lifts=[d["suite1"][k]["fixed"]["online"]["pass1"]-d["suite1"][k]["fixed"]["majority"]["pass1"] for k in ("hard","tail")]
    check([round(i,2) for i in ratios]==[2.99,2.45] and [round(i*100,1) for i in lifts]==[24.3,37.0],"headline")
    for x in d["frontier"].values():
        for split in ("calibration","test"):
            a=x[split]
            for r in a.values():
                check(r["wins"]-a["raw-full"]["wins"]==r["gained"]-r["lost"],"pair counts")
                compare(paired(r["gained"],r["lost"],r["n"])["ci"],r["delta_ci"])
        check(fr.nondominated(x["test"])==x["pareto"],"Pareto")
    ctl=[v["v2-ordered"] for v in d["ordered"]["worlds"].values() if not v["v2-ordered"]["events"]]
    check(len(ctl)==4 and all(r["paths"]==512 and not r["alarms"] and near(r["upper95"],1-.05**(1/512)) for r in ctl),"world bounds")
    return dict(grid=ngrid,skyline=skyline,ratios=ratios,lifts=lifts,control_upper=1-.05**(1/512))

# Independent posterior-state recursion, no likelihood tuple or release actions.
def risk(c,p,e,q,resume):
    @lru_cache(None)
    def f(t,probs):
        best=1-max(probs,default=F(0))
        if t:
            best=min(best,f(t-1,(probs if resume else ())+ (q,)))
            for j,u in enumerate(probs):
                v=e+(p-e)*u
                rest=probs[:j]+probs[j+1:]
                best=min(best,v*f(t-1,rest+(p*u/v,))+(1-v)*f(t-1,rest+((1-p)*u/(1-v),)))
        return best
    return f(c,())

def boundary(d):
    a=sum(d)
    return a, sum(math.sqrt(x) for x in d)**2/a-1

def crossover(k,d):
    a,b=boundary(d[:k]); u,v=boundary(d)
    denom=a*v-u*b
    return (u-a)/denom if denom>0 else math.inf


def check_wheel():
    import base64, zipfile
    name = "lambert_rlvr-"+lib.__version__
    wheel = SNAP/(name+"-py3-none-any.whl")
    meta = name+".dist-info/"
    with zipfile.ZipFile(wheel) as z:
        expected = {"lambert_rlvr/"+p.name for p in (SNAP/"lambert_rlvr").glob("*.py")}
        expected.update(meta+k for k in ("METADATA","WHEEL","RECORD"))
        check(set(z.namelist())==expected and len(expected)==len(z.namelist()),"wheel members")
        record=[]
        for f in z.infolist():
            check(f.date_time==(1980,1,1,0,0,0) and not f.extra and not f.comment,"wheel time")
            k=f.filename
            b=z.read(k)
            if k.endswith(".py"):
                check(b==(SNAP/k).read_bytes(),"wheel source "+k)
            if k!=meta+"RECORD":
                token=base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip("=")
                record.append(f"{k},sha256={token},{len(b)}")
        check(z.read(meta+"RECORD").decode().splitlines()==record+[meta+"RECORD,,"],"RECORD")
        check(("Version: "+lib.__version__) in z.read(meta+"METADATA").decode().splitlines(),"wheel version")


def floor_cases(m):
    k=10**40
    cases=[(.75,.25,.2,2*10**32,10**32,.72,2.22566469568165e-7),
           (.9,.15,.5,4*k,k,.3125,1.12557181631365e-22),
           (2e-40,1e-40,.5,k+2,1,.5-(math.exp(k*math.log1p(-1e-40))-
                                        math.exp(k*math.log1p(-2e-40)))/4,4.2888194248035e-21)]
    for p,e,q,c,a,risk0,ref in cases:
        floor=math.exp(m.log_failure_bound(c,m.Rates(p,e,q),a))
        if not 0<floor<=risk0 or not math.isclose(floor,ref,rel_tol=1e-12,abs_tol=0):
            return False
    return True


def billing_cases(m):
    probes=[m.CollapseMonitor(.12,.65,.98,looks=12,persistence=2) for _ in range(3)]
    total=0
    for n in (32768,40000,60000):
        for args in ((n,16000,9000),(n,n//2,n//3),(n,1000)):
            ws=[p.observe(*map(t,args)) for t,p in zip((int,np.uint16,np.uint64),probes)]
            total+=n*(len(args)-1)
            if ws[1:]!=ws[:2] or any(p.calls!=total for p in probes):
                return False
    p=probes[0]
    def fail(*args,**kw):
        raise ArithmeticError
    p.snapshot=fail
    before=vars(p).copy()
    try:
        p.observe(60000,30000,20000)
    except ArithmeticError:
        return vars(p)==before
    return False


def check_menus(data,old):
    check(sha(DATA.with_name("design.md"))=="4e58719c9b6fa046f760286b67e6f5e6b8dfa4138ee4b83f3a66a674ad08b007","protocol")
    check(attribution.DEPTHS==(1,2,3,5,9,13,17,25,33),"depths")
    check(set(data)=={"reuse","fresh"} and old["seed"]==61032027,"panels")
    for panel,seed in (("reuse",61032027),("fresh",93475031)):
        block=data[panel]
        check(block["seed"]==seed and set(block["cells"])==set(rb.CELLS),"cell design")
        for cell,x in block["cells"].items():
            reps=x["trajectories"]
            check(len(reps)==16,"stream count")
            compare(attribution.aggregate(reps),x["rows"],"menus/"+cell)
            compare(attribution.paired_short(reps),x["shortMinus"],"short/"+cell)
            C=rb.CELLS[cell][1]
            caps={max(2,C//k) for k in (1,2,4,8,16)}|{2*C}
            for i,r in enumerate(reps):
                check(set(r)==set(attribution.PANEL),"rule inventory")
                for k,z in r.items():
                    if panel=="reuse" and k not in ("short","plus2"):
                        compare(z,old["cells"][cell]["trajectories"][i][k],"fixed history")
                    a,b,w=z["plan"]
                    check(0<=w<=1 and z["feasible"]==(z["tune"]>=.7-1e-12),"hull")
                    check(0<=z["p"]<=1 and z["bits"]+1<=z["cost"]+1e-12 and
                          z["cost"]<=z["peak"]<=max(a[1],b[1]),"charges")
                    for v in ("p","cost","bits"):
                        check(abs(z[v]*1536-round(z[v]*1536))<1e-8,"integral total")
                    for arm in (a,b):
                        check(arm[1] in caps,"peak allowance")
                        if k in ("short","plus2","pruned"):
                            depth=arm[2]
                            check(arm[0]=="pruned" and depth+1<=arm[1] and
                                  depth in attribution.DEPTHS[{"short":0,"plus2":1,"pruned":2}[k]:],"menu")
                    check(x["rows"][k]["audits"]==int(k=="liveD"),"audit regime")
            for k,pair in x["shortMinus"].items():
                ds=[r["short"]["cost"]-r[k]["cost"] for r in reps]
                compare(pair["dcost"],[statistics.mean(ds),2.13144954556*statistics.stdev(ds)/4])
                check(pair["cheaper"]==sum(x<0 for x in ds),"paired cheaper")
    m=data["reuse"]["cells"]["medium"]
    check(sum(round(1536*r["short"]["p"]) for r in m["trajectories"])==17210 and
          sum(round(1536*r["short"]["cost"]) for r in m["trajectories"])==324420,"short totals")
    check(m["shortMinus"]["liveD"]["comparableCost"]=="lower","sensitivity result")
    check(data["fresh"]["cells"]["medium"]["shortMinus"]["liveD"]["comparableCost"]
          =="unresolved","replication includes zero")


def replay_medium(menus):
    """Independent vectorized check: full hit argmax, prefix charge envelope,
    and enumeration of all feasible one- and two-setting tuning plans."""
    for panel in menus.values():
        for j,rep in enumerate(panel["cells"]["medium"]["trajectories"]):
            source,_,mix=np.random.SeedSequence([panel["seed"],1,j]).spawn(3)
            rng=np.random.default_rng(source)
            draw=np.random.default_rng(mix).random(1536)
            def block():
                y=rng.random((128,64))<.15
                bits=rng.random((128,64,36))<np.where(y,.90,.15)[:,:,None]
                return y,bits
            y,bits=map(np.concatenate,zip(*(block() for _ in range(16))))
            entries={}
            # Prior maxima determine whether bit j is needed. Compute the
            # whole charge at once via the position of the (k-best)th miss.
            for k in (1,2,3,5,9,13,17,25,33):
                x=bits[:,:128//(1+k),:k]
                counts=x.sum(axis=2)
                prior=np.maximum.accumulate(counts,axis=1)
                prior=np.column_stack((np.full(2048,-1),prior[:,:-1]))
                before=np.arange(k)-np.concatenate((np.zeros_like(x[:,:,:1]),x[:,:,:-1].cumsum(2)),axis=2)
                used=(before<k-prior[:,:,None]).sum(axis=2)
                bill=np.cumsum(used+(prior<k),axis=1)
                checks=used.cumsum(axis=1)
                for cap in (4,8,16,32,64,128):
                    n=cap//(1+k)
                    if not n: continue
                    winner=counts[:,:n].argmax(axis=1)
                    entries[cap,k]=np.column_stack((y[np.arange(2048),winner],checks[:,n-1],bill[:,n-1]))
            tune={k:v[:512].mean(0) for k,v in entries.items()}
            for key,start in (("pruned",3),("plus2",2),("short",1)):
                row=rep[key]
                a,b,w=row["plan"]
                ia,ib=tuple(a[1:]),tuple(b[1:])
                selected=w*tune[ia]+(1-w)*tune[ib]
                pts=[(p,c) for (_,k),(p,_,c) in tune.items() if k>=start]
                feasible=[c for p,c in pts if p>=.70]
                feasible.extend(c+(d-c)*(.7-p)/(q-p) for p,c in pts for q,d in pts if p<.7<q)
                check(feasible and near(min(feasible),selected[2]) and
                      near(row["tune"],selected[0]) and selected[0]>=.7-1e-12,"independent hull")
                z=np.where((draw<w)[:,None],entries[ia][512:],entries[ib][512:])
                check(z[:,2].max()==row["peak"] and all(row[f]==v for f,v in
                      zip(("p","bits","cost"),z.mean(0))),"independent medium bills")
    print("PASS independent medium oracle: 32 streams x 3 nested count menus")


def check_theory(d):
    check_wheel()
    check(floor_cases(lib) and billing_cases(lib),"converse and atomic accounting")
    weak = lib.Rates(.500000001,.5,.1)
    check(math.isclose(weak.D,-.5*math.log1p(-4*(weak.p-.5)**2),rel_tol=1e-13)
          and lib.solve(10,weak,error=.05).K>10**18,"small KL")
    for price in (1e17,5e17):
        b,i = lib.lambert(price)
        check(math.isclose(b,math.sqrt(2/price),rel_tol=2e-9) and
              math.isclose(i*price,1,rel_tol=5e-9),"small W")
    logs=[]
    for typ in (int,np.uint16,np.uint64):
        probe=lib.LongitudinalProbe(.12,.65,.98)
        probe.observe(*map(typ,(512,100,100,25)))
        logs.append(probe.log_e)
    check(len(set(logs))==1,"unsigned triples")
    tests=[]
    for c in range(1,7):
        r=lib.Rates(.75,.25,.2)
        vals=[]
        for resume in (False,True):
            f=risk(c,F(3,4),F(1,4),F(1,5),resume)
            check(f==lib.bellman(c,r,resume=resume)[0],"finite recursion")
            vals.append(str(f))
        if c>1: vals.append(str(lib.exact_thresholds(c,r).failure))
        tests.append(vals)
    for x in d["suite1"].values():
        r=lib.Rates(**x["rates"])
        check(math.isclose(math.exp(lib.log_failure_bound(x["cap"],r)),x["risk_floor"],
                           rel_tol=1e-13,abs_tol=0),"nominal floor")
        b,i=lib.lambert(1/r.D); a=1+r.D
        check(near(b,-a-lambertw(-math.exp(-a),-1).real) and near(i,r.D*math.exp(-b)),"W branch")
        J=lib.discrete_rate(r.p,r.e)
        check(near(J.upper,x["J"]["upper"]) and J.lower<=J.upper<=i+1e-12,"design envelope")
        # Independent forward killed walk, omitting negligible residual mass.
        live=np.ones(1); t=hit=0.
        for n in range(1,501):
            t+=live.sum()
            live=np.convolve(live,[1-r.e,r.e])
            z=np.arange(n+1)*(r.up+r.down)-n*r.down
            stop=z<=-J.B+1e-12
            hit+=live[stop]@np.exp(z[stop]);live[stop]=0
        check(live.sum()<1e-12 and J.lower-1e-10 <= (1-hit)/(1+t) <= J.upper+1e-10,"discrete exit")
    k=1; ds=[1.,.25,.25]; cut=crossover(k,ds)
    check(near(cut,.3),"crossover witness")
    for k,ds in [(1,ds),(2,[1.,1.,1.,1.]),(2,[1.,1.,.04,.04]),(1,[1.,4.])]:
        for rho in np.linspace(0,.99,100):
            def acc(m):
                v=np.sqrt(ds[:m])
                cov=(1-rho)*np.diag(v*v)+rho*np.outer(v,v)
                return ndtr(sum(ds[:m])/(2*math.sqrt(cov.sum())))
            gap=acc(len(ds))-acc(k)
            if abs(gap)>1e-12:
                check((gap>0)==(rho<crossover(k,ds)),"correlation sign")
    for t in range(1,21):
        for rho in [0,.2,.8,1]:
            check(near(lib.effective_sample_size(t,rho),t*t/(t+rho*t*(t-1))),"ESS")
    # Enumerate policy/reference pairs under ordered null, including endpoints.
    m=lib.TwoStageProbe(ordered_joint=True)
    for x in np.linspace(0,1,21):
        for w,h,hack in itertools.product([0,x],[0,.02],[0,1]):
            s=(1-h)*(x+w)/2+h*hack
            z=(np.exp(m.live)@np.array([1-s,0,s]))*(np.exp(m.reference)@np.array([1-x,0,x]))
            check(max(z)<=1+1e-13,"e-factor")
    m=lib.TwoStageProbe(looks=4,ordered_joint=True)
    wealth=[]
    for t,(p,v) in enumerate([(1,2),(2,0),(0,2),(2,1)],1):
        m.observe(2,(p,p,p),None,(v,v,v))
        bets=np.array([.0125,.025,.05,.1,.2,.4])
        inc=(1+.98*bets)**p*(1-1.02*bets)**(2-p)*(1-.98*bets)**v*(1+.98*bets)**(2-v)
        wealth=[a*inc for a in wealth+[1.]]
        check(near(math.exp(m.log_e),(4-t+sum(np.mean(a) for a in wealth))/4),"reserve")
    return dict(finite=tests,cut=round(cut,10))

def proxies(d):
    inputs=[fr._load(rb.FIXTURE,fr.NATIVE_SHA),fr._load(rb.FIXTURE.with_name("step_scores.jsonl"),fr.STEP_SHA)]
    check(len(inputs[0])==857 and sum(map(len,inputs[0].values()))==6620,"corpus")
    out={}
    for domain in ("math","code"):
        parts=fr.split(*inputs,domain,True)
        g=fr.Grid(parts["calibrate"],True); model=g.model
        ref=d["frontier"][domain+"-local"]
        check(near(model.rho,ref["rho"]) and ref["selected"]=="LLR-prefix-25%","lock")
        totals=np.zeros(6,dtype=int); changes=np.zeros(4,dtype=int)
        sizes=checks=0
        for labels,streams in parts["test"].values():
            seqs=[s[:math.ceil(len(s)/4)] for s in streams]
            sizes+=len(seqs); checks+=sum(map(len,seqs))
            depth=[sum(model.llr(x,j) for j,x in enumerate(s)) for s in seqs]
            pooled=[sum(model.pooled(x) for x in s) for s in seqs]
            def best(a,rho):
                return max(range(len(a)),key=lambda i:a[i]/(1+(len(seqs[i])-1)*rho))
            raw=fr.raw(seqs)[0]
            chosen=[raw,best(pooled,model.rho),best(depth,0),best(depth,model.rho),best(depth,1)]
            # Compare actual scheduler, including its exact tie convention.
            r=lib.ContinuousLLRScheduler(model,A=math.inf,B=math.inf).run(seqs,sum(map(len,seqs)))
            check(r.index==chosen[3] and r.status=="fallback","terminal alignment")
            wins=[labels[i] for i in chosen]
            totals[:5]+=wins
            totals[5]+=wins[3]>wins[0]
            changes+=[chosen[0]!=chosen[3],chosen[2]!=chosen[3],chosen[4]!=chosen[3],chosen[1]!=chosen[3]]
            # Winner's interval is intersection of affine half-spaces.
            i=chosen[3]
            for j in range(len(depth)):
                a=depth[i]-depth[j]
                b=depth[i]*(len(seqs[j])-1)-depth[j]*(len(seqs[i])-1)
                check(a+b*model.rho>=-1e-10,"pair crossover")
        raw,pool,zero,locked,one,plus=map(int,totals)
        check([raw,locked]==[ref["test"][k]["wins"] for k in ("fixed-25%",ref["selected"])] and checks==ref["test"][ref["selected"]]["checks"],"proxy totals")
        slopes=[m.slope for m in model.by_step.values()]
        out[domain]=dict(raw=raw,pool=pool,zero=zero,locked=locked,one=one,changes=changes.tolist(),
            pairs=paired(plus,plus+raw-locked,len(parts["test"])),sizes=sizes,checks=checks,
            slopes=[round(min(slopes),4),round(max(slopes),4)],flat=slopes.count(0.))
    return out

# Portable: replace exactly one AST expression per trial, in memory; never edit files.
def mutations():
    def trial(modname, old, new, oracle):
        package="benchmarks" if modname in ("history","prefix","contrasts","attribution") else "lambert_rlvr"
        src=SNAP/package/(modname+".py")
        tree=ast.parse(src.read_text())
        target=ast.dump(ast.parse(old, mode="eval").body)
        class Replace(ast.NodeTransformer):
            count=0
            def visit(self,node):
                if isinstance(node,ast.expr) and ast.dump(node)==target:
                    self.count+=1
                    return ast.copy_location(ast.parse(new,mode="eval").body,node)
                return super().visit(node)
        change=Replace()
        tree=change.visit(tree)
        check(change.count==1,"mutation site: "+old)
        name=package+"._trial"
        m=types.ModuleType(name)
        sys.modules[name]=m
        try:
            exec(compile(ast.fix_missing_locations(tree),modname,"exec"),m.__dict__)
            check(oracle(sys.modules[package+"."+modname]),"baseline: "+old)
            check(not oracle(m),"survived: "+old)
        finally:
            del sys.modules[name]
        return modname+":"+old+" -> "+new
    def reserve(m):
        a=m.TwoStageProbe(looks=4,ordered_joint=True)
        a.observe(1,(0,0,0),None,(0,0,0))
        return near(math.exp(a.log_e),(3+np.exp(a.live[:,0]+a.reference[:,0]).mean())/4)
    def terminal(m):
        model=types.SimpleNamespace(rho=0,llr=lambda x,j:x-.5)
        return m.ContinuousLLRScheduler(model,A=9,B=9).run([[.2],[.8]],2).index==1
    def shortcut(m):
        tape=types.SimpleNamespace(sums=np.array([[1,1,2],[0,1,2]]),
            bit=lambda i,j:[[1,0,1],[0,1,1]][i][j],y=[True,False])
        return m.count(tape,8,3,"pruned")== (1,4,6)
    def contrast(m):
        return m.factors(np.array([0]),np.array([2]))[1][0,2]<-1.3
    def hybrid(m):
        return m.decide([[.8,.1,.1],[.6,.9,.9]],[3,3],("hybrid","gap",.1),True)[:2]==(0,2)
    return [trial(*args) for args in [
        ("attribution","(1, 2) + rb.DEPTHS","(2,) + rb.DEPTHS",
         lambda m:m.DEPTHS[:2]==(1,2)),
        ("attribution","(a[hi]-rb.TARGET)/(a[hi]-a[lo])","np.full_like(a[hi],.5)",
         lambda m:near(m.choose([0,1],np.array([[.4,1,2],[.8,2,3]]))[2],.25)),
        ("bellman_sprt","cap*d_hi + _log_edge(1+cap,True)","cap*d_hi",floor_cases),
        ("collapse_monitor","n if both is None else 2*n","n",billing_cases),
        ("collapse_monitor","self.looks or (t*(t+1))","self.looks or (t*t)",lambda m:near(look_trial(m),.025)),
        ("history","h+k-j<=best","h+k-j<best",shortcut),
        ("prefix","score(top[0])-score(top[1])>=arg","score(top[0])-score(top[1])<arg",hybrid),
        ("contrasts","P-.98*V-.02*N","P+.98*V-.02*N",contrast),
        ("bellman_sprt","sqrt(2/t)","sqrt(1/t)",lambda m:math.isclose(m.lambert(5e17)[0],2e-9,rel_tol=1e-8)),
        ("collapse_monitor","-bets*(1-hack_limit)*self.contrast","bets*(1-hack_limit)*self.contrast",
         lambda m:m.TwoStageProbe(ordered_joint=True).reference[0,2]<0),
        ("bellman_sprt","1/t + x + 1","1/t + x + 2",lambda m:near(m.lambert(1.)[0],1.146193220620583)),
        ("bellman_sprt","prob*after(p/e)+(1-prob)*after((1-p)/(1-e))","(1-prob)*after(p/e)+prob*after((1-p)/(1-e))",
         lambda m:m.bellman(3,m.Rates(.75,.25,.2),resume=True)[0]==F(18,25)),
        ("continuous_sprt","1+(k-1)*rho","1+k*rho",lambda m:near(m.effective_sample_size(3,.25),2)),
        ("continuous_sprt","evidence > best","evidence < best",terminal),
        ("collapse_monitor","log(self.looks-self.t)","log(self.looks)",reserve),
        ("collapse_monitor","4 if self.ordered_joint else 6","6",lambda m:cost_trial(m)==8)]]

def look_trial(m):
    p=m.CollapseMonitor(.12,.65,.98)
    return p.observe(40000,16000,9000).risk


def cost_trial(m):
    probe=m.TwoStageProbe(ordered_joint=True)
    probe.observe(2,(1,1,1),None,(1,1,1))
    return probe.calls

def profile():
    # A separate, machine-dependent diagnostic, never an input to the certificate.
    native=fr._load(rb.FIXTURE,fr.NATIVE_SHA)
    steps=fr._load(rb.FIXTURE.with_name("step_scores.jsonl"),fr.STEP_SHA)
    def measure(f):
        calls=f()
        samples=[]
        for _ in range(11):
            a=time.process_time_ns()
            out=f()
            samples.append(time.process_time_ns()-a)
            check(out==calls,"profile work changed")
        return dict(units=calls,cpu_ns=samples,median_ns_per_unit=statistics.median(samples)/calls)
    results={}
    for domain in ("math","code"):
        parts=fr.split(native,steps,domain,True)
        model=fr.Grid(parts["calibrate"],True).model
        sched=lib.ContinuousLLRScheduler(model,A=math.inf,B=math.inf)
        pools=[[s[:math.ceil(len(s)/4)] for s in streams] for _,streams in parts["test"].values()]
        def rank():
            return sum(fr.raw(s)[1] for s in pools)
        def llr():
            return sum(sched.run(s,sum(map(len,s))).checks for s in pools)
        results[domain+"_raw"]=measure(rank)
        results[domain+"_llr"]=measure(llr)
    def monitor():
        m=lib.TwoStageProbe(ordered_joint=True)
        for _ in range(m.looks):
            m.observe(256,(128,128,64),None,(166,166,108))
        return m.t
    results["ordered_looks"]=measure(monitor)
    policy=rb.SerialPolicy(256,1,rb.CELLS["hard"][0])
    def kernel():
        for _ in range(10000):
            policy.decision(1,2)
        return 10000
    results["binary_kernel"]=measure(kernel)
    for d in ("math","code"):
        (train,dev,test),_=prefix.partitions(native,steps,d,True)
        specs=list(prefix.rules(train,True))
        chosen=prefix.select(prefix.evaluate(dev,specs,True),specs)
        for spec in specs:
            if spec[1] not in chosen.values(): continue
            def batch():
                for _,seq,lengths,_ in test:
                    prefix.decide(seq,lengths,spec,True)
                return len(test)
            results[d+"_"+spec[0]+"_per_pool"]=measure(batch)
    return results


def followup(d):
    extra={k:json.loads(DATA.with_name(k+".json").read_text())
           for k in ("search","shortcut","monitor","prefix","menus")}
    search=extra["search"]
    check_menus(extra["menus"],search)
    check(search["margin"]==attribution.MARGIN and search["runs"]==16 and
          list(search["cells"])==list(rb.CELLS),"design")
    compare(attribution.regret(),search["regret"],"Bellman regret")
    for name,z in search["cells"].items():
        check(len(z["trajectories"])==16,"trajectories")
        compare(attribution.aggregate(z["trajectories"]),z["rows"],name)
        for rep in z["trajectories"]:
            for key,r in rep.items():
                check(r["peak"]<=2*rb.CELLS[name][1] and r["cost"]>=r["bits"]+1-1e-9,"ledger")
                if "@" not in key:
                    check(r["feasible"]==(r["tune"]>=.7-1e-12),"feasibility")
            for k in ("pruned@eager","perfect@eager"):
                check(rep[k]["p"]==rep["eager"]["p"] and rep[k]["cost"]<=rep["eager"]["cost"],k)
            check(rep["abstain@liveD"]["cost"]==rep["liveD"]["cost"],"fallback")
    cut=extra["shortcut"]
    check(cut["eager"]["wins"]==cut["pruned"]["wins"]==cut["perfect"]["wins"]==1071,"count")
    for key,src in (("eager","majority"),("online","online")):
        for col in ("wins","cost","calls"):
            compare(cut[key][col],d["suite1"]["medium"]["matched"][src][col],"original")
    for world,x in extra["monitor"]["original"].items():
        for m,ref in (("v1-heavy-05","v1-composite"),("product","v2-ordered")):
            row=d["ordered"]["worlds"][world][ref]
            check(x["events"]==row["events"] and x["paths"]==row["paths"],"world")
            for key in ("early","alarms"):
                check(x["rows"][m][key]==row[key],world+" "+key)
        check(x["watches"]==row["watch"],"watch")
    for tag in ("original","fresh"):
        for w,x in extra["monitor"][tag].items():
            for k,r in x["rows"].items():
                check(r["early"]+r["miss"]<=x["events"] and
                      r["sameTime"]+r["sooner"]+r["later"]==x["paths"],"censoring")
                check(r["meanLabels"]==(0 if k.startswith("v1") else r["meanCalls"]/4),"refs")
    for k,x in extra["prefix"].items():
        t=x["test"]
        check(x["orderCount"]==5 and len(set(x["split"]))==3,"split")
        check(t["right"]+t["wrong"]+t["mixed"]==t["n"],"strata")
        check(t["rows"]["first"]["wins"][0]==(80 if k.startswith("math") else 122),"free")
        for name,a in t["rows"].items():
            check(all(i-j==t["right"] for i,j in zip(a["wins"],a["mixedWins"])),"mixed")
            check(all(i>=j>=0 for i,j in zip(a["checks"],a["wasted"])),"discard")
        for g,c in x["coupled"].items():
            diff=sum(t["rows"][x["chosen"][g]]["wins"])-sum(c["reference"])
            check(near(c["delta"]["mean"],diff/(5*t["n"])),"matched calls")
    return extra


def material(d):
    info=audit_data(d)
    theory=check_theory(d)
    local=proxies(d)
    blocks=tables.render(d,local,exact_ci,followup(d))
    return info,theory,local,blocks

def embedded(blocks):
    s=PAPER.read_text(encoding="ascii")
    check(s.startswith(r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"+"\n"),"TeX line 1")
    check(s.count(r"\begin{tabular}")==len(blocks),"unexpected table")
    for key,b in blocks.items():
        check(s.count("% BEGIN "+key+"\n"+b+"\n% END "+key+"\n")==1,"table "+key)
    return {k:hashlib.sha256(v.encode()).hexdigest() for k,v in blocks.items()}

def manifest():
    files={"code/verify_a03.py":HERE/"verify_a03.py","code/tables.py":HERE/"tables.py",
           "blind/paper.tex":PAPER,"blind/paper.pdf":PAPER.with_suffix(".pdf"),
           "README.md":ROOT/"README.md"}
    for p in sorted(SNAP.rglob("*")):
        if SNAP==HERE and p.relative_to(SNAP).parts[0] not in (
                "benchmarks","tests","lambert_rlvr","BENCHMARK_REPORT.md","lambert_rlvr-0.3.0-py3-none-any.whl"):
            continue
        if p.is_file() and p.suffix in (".py",".c",".json",".jsonl",".md",".whl"):
            files["code/snapshot/"+p.relative_to(SNAP).as_posix()]=p
    return {k:[p.stat().st_size,sha(p)] for k,p in files.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("check","check-numeric","rerun-all","mutations","profile","issue"):
        parser.add_argument("--"+arg,action="store_true")
    a=parser.parse_args()
    if not any(vars(a).values()): parser.error("select --check or --check-numeric")
    if a.profile:
        print(json.dumps(profile(),indent=2)); return
    if a.mutations:
        for s in mutations(): print("KILL",s)
        if not (a.check or a.check_numeric or a.rerun_all or a.issue): return
    if not a.issue:
        expected=json.loads(CERT.read_text())
        check(expected["manifest"]==manifest(),"file set or content changed")
    d=json.loads(DATA.read_text())
    info,theory,local,blocks=material(d)
    intervals={k:{z:exact_ci(v[z],v["events"]) for z in ("early","alarms")}
               for k,w in d["ordered"]["worlds"].items()
               if (v:=w["v2-ordered"])["events"]}
    actual=dict(schema="A03/3",version=lib.__version__,manifest=manifest(),
        tables=embedded(blocks),controlled=info,design=theory,diagnostics=local,
        exact_intervals=intervals,mutants=mutations())
    if a.issue:
        CERT.write_text(json.dumps(actual,indent=2,sort_keys=True,allow_nan=False)+"\n")
        expected=json.loads(CERT.read_text())
    compare(actual,expected,"certificate")
    print("PASS release, source and document binding,",len(blocks),"tables,",info["grid"],"grid rows, theory witnesses,",len(actual["mutants"]),"AST kills")
    if a.check_numeric or a.rerun_all:
        extra=followup(d)
        replay_medium(extra["menus"])
        compare(history.recover(),extra["shortcut"],"shortcuts")
        compare(prefix.run(),extra["prefix"],"multi-order")
        compare(contrasts.run(),extra["monitor"],"equal-information")
        print("PASS count index replay, locked multi-order panels and matched monitor paths")
    if a.rerun_all:
        old=attribution.run()
        compare(old,extra["search"],"search trajectories")
        compare(attribution.replicate(old),extra["menus"],"nested menus")
        compare(regen(),d,"regeneration")
        print("PASS complete seeded regeneration (including every simulation)")
    elif a.check_numeric:
        compare(fr.frontier(rb.FIXTURE),d["frontier"],"finite")
        rng=np.random.default_rng(np.random.SeedSequence(rb.SEED).spawn(4)[0])
        compare(rb.replay(rng,d["reps"]),d["replay"],"resampled")
        print("PASS all finite-pool and resampled rows; simulation summaries checked from snapshot")

if __name__=="__main__":
    main()
