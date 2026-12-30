"""Independent, stdlib-only reconstruction from individual v0.4 observations."""
import hashlib
import math
import random
import statistics as st
from collections import Counter

CORE = ["AdamW", "Raw", "Soft", "BulkBoost", "Gate", "Cheby"]
EXTRA = ["Lazy", "Cap1", "Pure", "RMS", "Shift", "Matched", "LegacyGate", "Unsplit"]
JOBS = ["A-0","B-0","A-low-0","B-noisy-0","C-clean-0","C-noisy-0","C-noisy-1","D-0"]
GRID = [.00003, .00015, .000375, .00075, .0015, .003, .006, .012, .025, .05, .1, .2, .4, .8]


def need(ok, message):
    if not ok:
        raise ValueError("replay: "+message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def stats(x):
    a = list(x)
    return [st.mean(a),st.stdev(a)/math.sqrt(len(a))]


def sensitivity(rows):
    # Whole-seed cluster resampling; undefined measurements never enter denominators.
    counts = []
    for r in rows:
        qs = r["probes"]
        valid = [q for q in qs if q["ratio"] is not None]
        need(all(q["projection_se"]>=0 and math.isfinite(q["ratio"]) for q in valid),"probe")
        near = sum(.75<=q["ratio"]<=1.25 for q in valid)
        touch = [sum(min(abs(q["ratio"]-b) for b in (.75,1.25))<=z*q["projection_se"]
                     for q in valid) for z in (1.,1.96)]
        counts.append([len(qs)-len(valid),len(valid),near,*touch])
    rng = random.Random(2091)
    samples = []
    for _ in range(2000):
        cluster = rng.choices(counts,k=len(counts))
        den = sum(a[1] for a in cluster)
        if den:
            samples.append([sum(a[i] for a in cluster)/den for i in (2,3,4)])
    return dict(counts=[sum(a) for a in zip(*counts)],
                intervals=[[sorted(a)[49],sorted(a)[1949]] for a in zip(*samples)])


def checkrow(r,name,held=True):
    ts,curve = r["ms"],r["curve"]
    need(ts[0]==0 and len(ts)==len(curve) and all(x<y for x,y in zip(ts,ts[1:]))
         and all(math.isfinite(x) for x in ts+curve),"curve")
    if r["failed"]:
        need(not held and len(ts)<=16,"failed evaluation")
        return
    arm = r["arm"]
    split = name!="C-clean" and arm not in ("AdamW","Raw","Soft","Unsplit","RMS")
    need(len(ts)==16 and 0<r["opt_ms"]<=ts[-1] and
         r["splits"]==((19 if arm=="Lazy" else 150) if split else 0),"timer/split")
    need(0<=r["positive"]<=r["calls"]<=150*dict(A=9,B=8,C=3,D=1)[name[0]],"calls")
    if arm not in ("Gate","LegacyGate","Shift"):
        need(sum(r["hist"].values())==r["calls"],"degrees")
    if arm=="Cap1":
        need(set(r["hist"])<={"0","1"},"cap")
    if arm=="Unsplit" and name=="C-noisy":
        need(r["raw"]==450,"rank abstention")


def select(rows,seeds):
    rates = sorted({r["lr"] for r in rows})
    by = {(r["lr"],r["seed"]):r for r in rows}
    need(len(rows)==len(by)==len(rates)*len(seeds),"pilot duplicates")
    score = {}
    for lr in rates:
        sub = [by[lr,s] for s in seeds]
        if not any(r["failed"] for r in sub):
            score[lr] = st.mean(r["curve"][-1] for r in sub)
    def best(rs):
        return min((score[x],x) for x in rs if x in score)[1]
    expected = GRID.copy()
    for _ in range(10):
        k = best(expected)
        if k not in (min(expected),max(expected)):
            break
        expected.append(k/4 if k==min(expected) else k*2)
    expected.sort()
    i = expected.index(k)
    if 0<i<len(expected)-1:
        expected.extend([math.sqrt(k*expected[i-1]),math.sqrt(k*expected[i+1])])
    need(rates==sorted(expected),"extension/refinement")
    lr = best(rates)
    return dict(tried=rates,coarse=k,lr=lr,mean=score[lr],boundary=lr in (rates[0],rates[-1])),[
        [r,score.get(r)] for r in rates]


def revisions(inputs,strict):
    """Match records by experimental units, not by changed order or elapsed time."""
    def rows(rev,part,key):
        data=list(map(strict,inputs["results/"+rev+"/"+part+".jsonl"].splitlines()))
        by={tuple(r.get(k) for k in key):r for r in data}
        need(len(data)==len(by),"replay duplicates")
        return by
    result={}
    clean=rows("r3","clean",["arm","seed","lr"])
    missing=rows("r3","clean-pilot",["arm","seed","lr"])
    design=strict(inputs["results/r3/clean-design.json"])
    old,new=[inputs["results/"+v+"/C-clean-0/freeze.json"] for v in ("r2","r3")]
    need(design["old"]==sha(old) and design["new"]==sha(new),"sensitivity freeze")
    need(set(clean)=={(k,t,strict(old)["chosen"][k]["lr"]) for k in design["arms"]
                      for t in design["seeds"]},"sensitivity design")
    used,extras=set(),set()
    def pair(part,key):
        a,b=[rows(v,part,["arm","seed"]+key) for v in ("r2","r3")]
        common=a.keys() & b.keys()
        changed=[k for k in common if a[k]["curve"]!=b[k]["curve"]]
        equal_lr=[k for k in common if a[k]["lr"]==b[k]["lr"]]
        # For a changed rate, recover the original treatment in a separate
        # sensitivity run. Repeated clocks share one deterministic loss path.
        identical=ends=0
        for k,r in a.items():
            same=b.get(k)
            if same is None or same["lr"]!=r["lr"]:
                need(part.startswith("C-clean-0/") or
                     (part=="clock" and r["name"]=="C-clean"),"unexpected rate change")
                unit=(r["arm"],r["seed"],r["lr"])
                pilot=part.endswith("/pilot")
                same=(missing if pilot else clean)[unit]
                (extras if pilot else used).add(unit)
                checkrow(same,"C-clean",not pilot)
            need(r["curve"][0]==same["curve"][0],"replay start "+part)
            identical+=same["curve"]==r["curve"]
            ends+=same["curve"][-1]!=r["curve"][-1]
        result[part]=dict(before=len(a),after=len(b),matched=len(common),
             original_lr_changed=len(a)-identical,original_lr_endpoints=ends,
             same_lr=len(equal_lr),curve_changes=len(changed),
             same_lr_changes=sum(a[k]["curve"]!=b[k]["curve"] for k in equal_lr),
             changed_endpoints=sum(a[k]["curve"][-1]!=b[k]["curve"][-1] for k in common),
             max_same_lr_gap=max((abs(x-y) for k in equal_lr for x,y in zip(a[k]["curve"],b[k]["curve"])),default=0.))
        if "pilot" not in part:
            need(len(common)==len(a)==len(b),"missing replay "+part)
    for job in JOBS:
        pair(job+"/pilot",["lr"])
        pair(job+"/eval",[])
    pair("depth",["frame","fixed"])
    pair("panel",["map","batch","noise"])
    pair("clock",["block","name"])
    need(used==set(clean) and extras==set(missing),"unmatched sensitivity row")
    return result


def numeric_cases(obj):
    tests=obj["blocks"]
    expected={("pairs",1.),("pairs",4603/4096),("pairs",4602/4096),("blocks",10.),("blocks",11.28)}
    need(len(tests)==30 and {(r["family"],r["value"],r["factor"],r["tall"]) for r in tests}==
         {(a,b,c,t) for a,b in expected for c in (2.**-10,1.,2.**10) for t in (False,True)},"case coverage")
    for r in tests:
        miss=r["value"] in (1.,10.)
        need(r["hard"][:2]==[13 if miss else 9,not miss] and
             r["soft"][:2]==[13 if miss else 10 if r["family"]=="pairs" else 9,not miss],"crossing")
        for rule in ("hard","soft"):
            _,_,x,y=r[rule]
            need(math.isclose(x,y,rel_tol=1e-7) and (y>0)==(not miss),"calibration")
        need(r["fp64_cast_exact"] and 0<=r["hard_ulp"]<=1 and 0<=r["step_relative_error"]<7e-8,"FP32 step")
    ds=obj["diagonal"]
    need([r["scale"] for r in ds]==[1e-25,1e-23,1e-12,1.,1e12,1e19,1e20],"scales")
    for r in ds:
        need(r["variance"]==r["stored"]**2/8 and 0<r["step"]<.1 and
             3<r["raw"]<3.1 and 1.99<r["soft"]<2.01,"diagonal")
    return dict(cases=len(tests),max_ulp=max(r["hard_ulp"] for r in tests),
                max_relative=max(r["step_relative_error"] for r in tests),scales=len(ds))


def audit(inputs,strict,old):
    def raw(name):
        return inputs["results/r3/"+name]
    def load(name):
        return strict(raw(name+".json"))
    def lines(name):
        return list(map(strict,raw(name+".jsonl").splitlines()))
    out = dict(cells={},probes={},counts=[0,0],failures=0,boundaries=[],minima={},paired={},panel={},
               clocks={},targets={},precision={},win_counts={},fixed={})
    for name in ("A-low","B-noisy"):
        out["probes"]["old "+name] = sensitivity([r for r in old if r["task"]==name and r["method"]=="Cheby"])
    out["changes"]=revisions(inputs,strict)
    out["numerics"]=numeric_cases(load("numerics"))
    live = {}
    for job in JOBS:
        name,block = job.rsplit("-",1)
        b = int(block)
        path = job+"/"
        design,frozen,proto = [load(path+k) for k in ("design","freeze","protocol")]
        arms = CORE+(EXTRA if name in ("C-noisy","D") else ["Lazy"] if name=="C-clean" else [])
        seeds = list(range(12101+100*b,12111+100*b))
        pilots = list(range(3101+100*b,3104+100*b))
        need((design["device"],design["threads"],design["name"],design["block"])==("cpu",1,name,b)
             and design["arms"]==arms and design["seeds"]==seeds and design["pilot"]==pilots,"design")
        need(len(design["sources"])==10 and all(sha(inputs[k])==v for k,v in design["sources"].items()),"sources")
        need(frozen["pilot"]==sha(raw(path+"pilot.jsonl")) and frozen["design"]==sha(raw(path+"design.json"))
             and proto["freeze"]==sha(raw(path+"freeze.json")),"freeze")
        pilot,ev = lines(path+"pilot"),lines(path+"eval")
        out["counts"][0]+=len(pilot)
        out["counts"][1]+=len(ev)
        out["failures"]+=sum(r["failed"] is not None for r in pilot)
        starts = {}
        for rows,held in ((pilot,False),(ev,True)):
            for r in rows:
                checkrow(r,name,held)
                need(r["arm"] in arms and starts.setdefault(r["seed"],r["curve"][0])==r["curve"][0],"pairing")
        ref = {(r["arm"],r["seed"]):r for r in ev}
        need(len(ref)==len(ev)==len(arms)*10,"eval coverage")
        live[job] = ref
        if name=="C-clean":
            bb=[ref["BulkBoost",s] for s in seeds]
            out["clean_screen"]=[sum(r[k] for r in bb) for k in ("screen_zero","screen_count")]
            need(out["clean_screen"]==[4500,4500],"observed zero on clean trajectories")
        out["cells"][job] = cells = {}
        for a in arms:
            sel,curve = select([r for r in pilot if r["arm"]==a],pilots)
            need(sel==frozen["chosen"][a],"selected policy "+job+" "+a)
            if sel["boundary"]:
                out["boundaries"].append(job+"/"+a)
            rr = [ref[a,s] for s in seeds]
            need(all(r["lr"]==sel["lr"] for r in rr),"rate")
            hist = Counter()
            for r in rr:
                hist.update(r["hist"])
            cells[a] = dict(lr=sel["lr"],pilot=curve,loss=stats(r["curve"][-1] for r in rr),
                step=stats(r["ms"][-1]/150 for r in rr),hist=dict(hist),
                calls=sum(r["calls"] for r in rr),positive=sum(r["positive"] for r in rr),
                delta=stats(ref["Cheby",s]["curve"][-1]-ref[a,s]["curve"][-1] for s in seeds))
        out["minima"][job]=[a for a in arms if cells[a]["loss"][0]==min(c["loss"][0] for c in cells.values())]
        out["win_counts"][job] = {a:sum(ref[a,s]["curve"][-1]==min(ref[t,s]["curve"][-1] for t in arms)
                                         for s in seeds) for a in arms}
        if name in ("A-low","B-noisy","C-noisy"):
            rr = [ref["Cheby",s] for s in seeds]
            for r in rr:
                need(len({(q["step"],q["layer"]) for q in r["probes"]})==
                     len(r["probes"])==3*dict(A=9,B=8,C=3)[name[0]],"probe set")
            out["probes"][job] = sensitivity(rr)
    rates = out["cells"]["C-noisy-0"]
    p = load("panel-design")
    need(p["freeze"]==sha(raw("C-noisy-0/freeze.json")) and p["maps"]==list(range(6501,6507))
         and p["arms"]==CORE+["Lazy","Cap1","Matched","RMS"] and p["batches"]==[8,32]
         and p["noise"]==[0,2] and p["equal"]==["Cheby","Cap1","Gate","Matched","Pure","LegacyGate"],"panel design")
    panel = lines("panel")
    need(len(panel)==300,"panel")
    for r in panel:
        checkrow(r,"C-noisy")
        need(r["lr"]==rates[r["arm"] if r["map"] else "Cheby"]["lr"],"panel lr")
    for b in p["batches"]:
        for z in p["noise"]:
            block = {(r["arm"],r["map"]):r for r in panel if r["map"] and r["batch"]==b and r["noise"]==z}
            record = {}
            for a in p["arms"]:
                vals = [block[a,i]["curve"][-1] for i in p["maps"]]
                dif = [block["Cheby",i]["curve"][-1]-block[a,i]["curve"][-1] for i in p["maps"]]
                record[a]=dict(loss=stats(vals),delta=stats(dif),lower=sum(x<0 for x in dif))
            out["panel"][str(b)+"/"+str(z)] = record
    matched = {(r["arm"],r["seed"]):r for r in panel if r["map"] is None}
    for a in p["equal"]:
        seeds = range(12101,12111)
        need(all(matched["Cheby",s]["curve"]==live["C-noisy-0"]["Cheby",s]["curve"] for s in seeds),"replay")
        out["fixed"][a]=stats(matched["Cheby",s]["curve"][-1]-matched[a,s]["curve"][-1] for s in seeds)
    align = load("alignment")
    need(len(align)==288,"matched directions")
    out["alignment"]={}
    for m in (32,64,128):
        for x in (0.,.5**.25,1.6):
            group = [r for r in align if r["m"]==m and r["x"]==x]
            need(sorted(r["seed"] for r in group)==list(range(8301,8333)) and
                 all(0<=r["residual"]<=.25 and 0<=r["signal"]<=1 for r in group),"bounded terms")
            out["alignment"][f"{m}/{x:.3f}"] = {k:stats(r[k] for r in group)
                for k in ("Input","Raw","Soft","Auto","legacy","residual","signal","weight")}
    ds = load("depth-design")
    need(ds==dict(freeze=sha(raw("D-0/freeze.json")),arms=CORE+["Cap1","Pure","Matched","Lazy","Unsplit"],
                  frames=list(range(5601,5607)),fixed=["Cap1","Gate","Pure","Matched"]),"frame design")
    depth = lines("depth")
    need(len(depth)==90,"frame count")
    out["frames"] = {}
    for r in depth:
        checkrow(r,"D")
        need(r["seed"]==r["frame"]+12000 and r["lr"]==out["cells"]["D-0"]["Cheby" if r["fixed"] else r["arm"]]["lr"],"frame rate")
    def ends(a,fixed):
        pairs = sorted((r["frame"],r["curve"][-1]) for r in depth if r["arm"]==a and r["fixed"]==fixed)
        need([i for i,v in pairs]==ds["frames"],"frames")
        return [v for i,v in pairs]
    for fixed in (False,True):
        for a in ds["fixed" if fixed else "arms"]:
            vals = ends(a,fixed)
            delta = [u-v for u,v in zip(ends("Cheby",False),vals)]
            out["frames"][a+("Fixed" if fixed else "")] = dict(loss=stats(vals),delta=stats(delta),lower=sum(x<0 for x in delta))
    cd,obs,rss = load("clock-design"),lines("clock"),load("rss")
    need(cd["target"]==.15 and cd["blocks"]==2 and cd["seeds"]==[15101,15102,15103] and len(obs)==210,"clock")
    need(set(rss)==set(rates) and min(rss.values())>0,"memory")
    out["rss"]=rss
    for name in ("C-noisy","C-clean","D"):
        meta = cd["jobs"][name]
        budget = meta["budget"]
        need(budget==st.median(meta["cal"]) and meta["freeze"]==sha(raw(name+"-0/freeze.json")),"budget")
        out["targets"][name]=budget
        out["clocks"][name]=cost={}
        for a,cell in out["cells"][name+"-0"].items():
            rows = [r for r in obs if r["name"]==name and r["arm"]==a]
            need(sorted((r["block"],r["seed"]) for r in rows)==[(k,s) for k in range(2) for s in cd["seeds"]],"clock coverage")
            hits,at,step = [],[],[]
            for r in rows:
                checkrow(r,name)
                need(r["lr"]==cell["lr"]==meta["rates"][a],"timer rate")
                j = max(i for i,v in enumerate(r["ms"]) if v<=budget)
                at.append(r["curve"][j])
                step.append(j*10)
                if name=="C-noisy":
                    hit = next((r["ms"][i] for i,x in enumerate(r["curve"]) if x<=.15),None)
                    if hit is not None:
                        hits.append(hit)
            values=[[next(r["ms"][-1]/150 for r in rows if r["seed"]==s and r["block"]==i)
                    for i in range(2)] for s in cd["seeds"]]
            cost[a]=dict(per_seed=values,seed_sd=st.stdev(map(st.mean,values)),step=st.mean(step),loss=st.mean(at),hits=len(hits),time=st.mean(hits) if hits else None,
                         ms=st.mean(r["ms"][-1]/150 for r in rows),
                         blocks=[st.mean(r["ms"][-1]/150 for r in rows if r["block"]==i) for i in (0,1)])
    for n in (128,512,2048):
        for b in (32,64):
            times = [t for m,k,t in load("precision") if n==m and b==k]
            need(len(times)==20 and min(times)>0,"precision cost")
            out["precision"][str(n)+"/"+str(b)] = st.median(times)/1000
    return out


def rows(out,row):
    def pm(pair):
        return r"$%.5f\pm %.5f$"%tuple(pair)
    for j in JOBS:
        c=out["cells"][j]
        row("newloss",j,*["%.5f"%c[a]["loss"][0] for a in CORE])
        row("newlr",j,*["%.4g"%c[a]["lr"] for a in CORE])
    for a in CORE+EXTRA:
        c,d,e=[out["cells"][j][a] for j in ("C-noisy-0","C-noisy-1","D-0")]
        fixed=out["fixed"].get(a)
        row("ablate",a,"%.4g"%c["lr"],"%.5f"%c["loss"][0],"%.5f"%d["loss"][0],
            pm(c["delta"]), "--" if not fixed else "%.6f"%fixed[0], "%.5f"%e["loss"][0])
    for j in ("C-noisy-0","C-noisy-1","D-0"):
        for a in ("Cheby","Cap1"):
            c=out["cells"][j][a]
            h=c["hist"]
            row("depth",j,a,c["calls"],c["positive"],h.get("0",0),h.get("1",0),
                sum(v for k,v in h.items() if 2<=int(k)<=4),sum(v for k,v in h.items() if int(k)>4))
    for key,arms in out["panel"].items():
        row("maps",key,*["%.5f"%arms[a]["loss"][0] for a in CORE])
        for a in ("Soft","BulkBoost","Gate","Cap1"):
            v=arms[a]
            row("effects",key,a,pm(v["delta"]),v["lower"])
    for a,v in out["clocks"]["C-noisy"].items():
        row("clock",a,*["%.3f"%t for t in v["blocks"]],"%.1f"%v["step"],"%.5f"%v["loss"],
            v["hits"],"%.1f"%v["time"] if v["time"] else "--","%.1f"%(out["rss"][a]/2**20))
    for a in ("Raw","Cheby","Lazy"):
        row("lazy",a,*["%.3f"%out["clocks"][n][a]["ms"] for n in ("C-clean","C-noisy","D")],
            *["%.5f"%out["clocks"][n][a]["loss"] for n in ("C-clean","D")])
    for j,c in out["probes"].items():
        undef,defined,near,one,two=c["counts"]
        low,high=c["intervals"][0]
        row("uncertainty",j,undef,defined,near,one,two,"%.1f--%.1f"%(100*low,100*high))
    for n in (128,512,2048):
        row("precision",n,*["%.1f"%out["precision"][str(n)+"/"+b] for b in ("32","64")])
