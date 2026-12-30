"""Standard-library checks and table rendering for the second experiment."""
import hashlib
import itertools
import math
import struct
from statistics import mean, stdev, median


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(data,offsets,steps):
    require(len(offsets)>=steps and steps>0,"offset count")
    h = hashlib.sha256()
    for row in offsets[:steps]:
        require(len(row)==8,"batch size")
        for i in row:
            require(0<=i<=len(data)-49,"window")
            h.update(struct.pack("<49q",*data[i:i+49]))
    return h.hexdigest()


def r2(read,key):
    return read("evidence/r2/"+key+".json")


def complete(rows,keys,expected):
    keys = keys.split()
    actual = [tuple(r[k] for k in keys) for r in rows]
    require(len(actual)==len(set(actual)) and set(actual)==set(expected),"cells "+str(keys))


def select(rows,field="val"):
    def score(rate):
        subset = [r for r in rows if r["lr"]==rate]
        if any("failure" in r or r.get(field) is None for r in subset):
            return math.inf
        return mean(r[field] for r in subset)
    rates = sorted({r["lr"] for r in rows})
    rate = min(rates,key=score)
    require(math.isfinite(score(rate)),"unstable grid")
    return rate


def group(rows,book,a,lr=None):
    return sorted((r for r in rows if r["book"]==book and r["arm"]==a and
                   (lr is None or r["lr"]==lr)),key=lambda r:r["seed"])


def check_cost(r,design,n):
    a = r["arm"]
    if a in ("Adam","FP32"):
        packed,decoded = (6*n,12*n) if a=="Adam" else (8*n,8*n)
    else:
        c = design["controls"]["NoRank" if a=="Center" else a]
        bits = c["master_bits"]+c["error_feedback_bits"]
        packed = n*((4 if c["fmt"]=="BF16" else 2)+bits//8)+52*c["exponent_separation"]
        decoded = n*(8+4*bool(bits))
    require((r["n"],r["packed"],r["decoded"])==(n,packed,decoded),"study payload")


def r3(read,key):
    return read("evidence/r3/"+key+".json")


def frozen_sources(d,file):
    # Keep design.json as recorded. Only version and checkpoint loading changed.
    names = {"study.py","benchmark.py","__init__.py","formats.py","optimizer.py","polar_lowprec.py"}
    require(set(d["hashes"])==names,"source inventory")
    for name,sha in d["hashes"].items():
        path = ("code/" if name in ("study.py","benchmark.py") else "dyadic_muon/")+name
        raw = file(path).read_bytes()
        if name=="__init__.py":
            raw = raw.replace(b'__version__ = "0.3.0"',b'__version__ = "0.2.0"')
        if name=="optimizer.py":
            compat = b'''        from contextlib import nullcontext
        preserve = getattr(torch.optim, "preserve_state_dtype_on_load", nullcontext)
        with preserve():
            super().load_state_dict(saved)
        # Older torch may cast'''
            require(raw.count(compat)==1,"checkpoint compatibility")
            raw = raw.replace(compat,b"        super().load_state_dict(saved)\n        # torch casts")
        require(hashlib.sha256(raw).hexdigest()==sha,"frozen source "+name)


def matrix_key(r):
    return r["task"],r["kappa"],r["seed"]


def completed_mx(r,recover):
    calls = 48 if r["task"]=="tied" else 96
    require("failure" not in r and "failed_at" not in r and
            type(r["loss"]) in (int,float) and 0<=r["loss"]<math.inf and
            all(type(r[k]) is int for k in ("steps","polar_calls","fallbacks","total","stalled")) and
            r["steps"]==48 and r["polar_calls"]==calls and
            0<=r["fallbacks"]<=(calls if recover else 0) and
            0<=r["stalled"]<=r["total"]==64*calls,"MX completion/counters")


def check_mix(stress, extra, old):
    gs = {matrix_key(r):r for r in stress if r["arm"]=="GSR"}
    for key,r in gs.items():
        require(r["initial"]==old[key]["initial"] and 0<r["initial"]<math.inf,"GSR pairing")
        require(all(r[k] is False for k in ("bad_loss","bad_grad","bad_endpoint")),"GSR failure flag")
        completed_mx(r,True)
        require(r["loss"]<r["initial"],"GSR strict improvement")
    def total(rows,k):
        return sum(r[k] for r in rows)
    require((len(gs),total(gs.values(),"fallbacks"),total(gs.values(),"polar_calls"))==
            (60,250,4320),"GSR totals")
    complete(extra,"task kappa seed fmt arm lr",
             (key+("MXFP4",arm,.004) for key in gs for arm in ("MixOff","MixOn","GSR")))
    by_arm = {arm:{} for arm in ("MixOff","MixOn","GSR")}
    for r in extra:
        key,arm = matrix_key(r),r["arm"]
        by_arm[arm][key] = r
        orig = gs[key]
        require(r["initial"]==orig["initial"],"mix pairing")
        recover = arm=="GSR"
        require(all(type(r[k]) is int and r[k]>=0 for k in
                    ("checked","svds","escaped","replacements")),"mix counters")
        if r["loss"] is None:
            require(arm=="MixOff" and key==("tied",1000,203) and r["failed_at"]==13 and
                    r["failure"]=="FloatingPointError: nonfinite gradient" and
                    r["checked"]==r["svds"]==r["replacements"]==r["escaped"]==0,"mix failure")
            continue
        completed_mx(r,recover)
        require(r["checked"]==(r["polar_calls"] if recover else 0) and
                r["svds"]==2*r["checked"]+r["replacements"] and
                r["replacements"]==r["fallbacks"] and
                r["escaped"]<=(0 if arm=="MixOff" else r["polar_calls"]),"mix work")
        if recover:
            require(r["escaped"]==r["fallbacks"] and
                    all(r[k]==orig[k] for k in ("loss","polar_calls","fallbacks","total","steps",
                                                 "stalled","n","packed","decoded")),"GSR replay")
    stats = {}
    for arm,grouped in {"SR":old,**by_arm}.items():
        rows = list(grouped.values())
        ok = [r for r in rows if r["loss"] is not None]
        stats[arm] = [len(ok),sum(r["loss"]<r["initial"] for r in ok)]
        if arm!="SR":
            stats[arm] += [total(rows,"escaped"),total(rows,"svds")]
    require(stats=={"SR":[35,0],"MixOff":[59,16,0,0],"MixOn":[60,60,253,0],
                    "GSR":[60,60,250,8890]} and all(r["loss"] is None or r["loss"]>r["initial"]
                    for r in old.values()),"MX outcomes")
    diffs = [r["loss"]-by_arm["MixOn"][key]["loss"] for key,r in gs.items()]
    pairs = [sum(x<0 for x in diffs),diffs.count(0),sum(x>0 for x in diffs)]
    require(pairs==[26,12,22],"GSR vs MixOn")
    return dict(outcomes=stats,lower_equal_higher=pairs,replaced=250,calls=4320)


def check_choices(g,choices):
    index = {(r["seed"],r["step"],r["block"]):r for r in g}
    complete(choices,"seed step block arm",(k+(a,) for k in index for a in ("Select","NoRank")))
    for x in choices:
        r = index[x["seed"],x["step"],x["block"]]
        require(x["digest"]==r["digest"] and x["selected"]==5 and x["escaped"] is False,
                "iterate choice")
    for r in g:
        require(type(r["rank"]) is int and r["rank"]==(15 if r["step"]==1 else 16),
                "direction rank by step")
        for a,b in (("Cheap","Select"),("Inner","NoRank")):
            require(r["scores"][a]==r["scores"][b] and len(r["scores"][a])==4,
                    "direction score tie")
    hist = [sum(r["rank"]==k for r in g) for k in (15,16)]
    require(hist==[130,520],"rank histogram")
    return hist


def check_austen(rows,train,offsets,held):
    complete(rows,"seed",[(i,) for i in range(511,516)])
    observed = []
    for r in sorted(rows,key=lambda r:r["seed"]):
        seed = r["seed"]
        n = len(set(b"".join(train[i:i+48] for i in offsets[str(seed)][0])))
        observed.append(n)
        expected = [[n,n],[n,32]]+[[31,32]]*24
        require(r["distinct"]==n and r["ranks"]==expected,"Austen token/rank pattern")
        first = next(x["trace"][0] for x in held if x["seed"]==seed and x["arm"]=="Full")
        require(first==[26,25,0,24+int(n==31),0,25],"Austen first trace")
    require(observed==[29,31,27,29,30],"Austen coverage")
    return observed


def check_refinement(bounds,cert,first):
    complete(bounds,"seed block",first)
    base = {(x["seed"],x["block"]):x for x in cert}
    count = 0
    for x in bounds:
        key = x["seed"],x["block"]
        orig,r = base[key],first[key]
        require(x["step"]==1 and x["digest"]==orig["digest"],"refined input")
        f,u,v = x["fro"],x["row"],x["col"]
        require(0<f<math.inf and 0<min(u,v)<=max(u,v)<=4*f,"norm bounds")
        eta = orig["eta"]*(f/max(f,u,v))
        l = orig["leak"]
        lower = l*(l-2*eta)
        change = r["rank"]*(r["scores"]["NoRank"][0]**2-r["scores"]["Center"][0]**2)
        require(x["eta"]==eta and x["lower"]==lower and eta>=r["ratio"]-1.e-8 and
                orig["lower"]<=lower<=change+1.e-8,"refined bound")
        count += lower>0
    require(count==130,"refined count")
    return count


def audit(read,file,matrix):
    d,v,f,h,t,m,g,o,c = [r2(read,k) for k in ("design","validation","frozen","confirmation",
                                               "clock","stress","directions","offsets","center")]
    frozen_sources(d,file)
    require(d["grids"]==dict(polar=[.016,.032,.064,.096,.128,.256],Adam=[.001,.004,.008,.016,.032,.064])
            and d["anchor"]==.064 and d["steps"]==144 and d["clock_ns"]==2000000000,"design")
    require(set(d["books"])==set(f)=={"Alice","Austen"},"books")
    expected_v,expected_h,edges,hashes,initial = [],[],[],{},{}
    for book,(width,arms,pilots,seeds) in d["books"].items():
        alice = book=="Alice"
        require((width,len(arms),pilots,seeds)==((16,30,[401,402],list(range(501,506))) if alice
                else (32,15,[411,412],list(range(511,516)))) and set(arms)==set(f[book]),"protocol")
        prefix = "evidence/"+("" if alice else "austen_")
        splits = [file(prefix+key+".txt").read_bytes() for key in ("train","val","test")]
        require(list(map(len,splits))==([109467,11298,21828] if alice else [145926,36615,19942]),"bytes")
        spans = [{x[i:i+49] for i in range(len(x)-48)} for x in splits]
        require(all(not (x&y) for x,y in itertools.combinations(spans,2)),"shared span")
        for seed in pilots+seeds:
            hashes[seed] = digest(splits[0],o[str(seed)],144)
        for a in arms:
            pool = group(v,book,a)
            key = "Adam" if a=="Adam" else "polar"
            rates = d["grids"][key].copy()
            best = select([r for r in pool if r["lr"] in rates])
            if best in (rates[0],rates[-1]):
                rates.append(d["extra"][key][int(best==rates[-1])])
            lr = select(pool)
            if lr in (min(rates),max(rates)):
                edges.append([book,a,lr])
            require(lr==f[book][a],"validation minimum")
            expected_v.extend(itertools.product([book],[a],pilots,rates))
            expected_h.extend(itertools.product([book],[a],seeds,{lr,.064} if alice and a!="Adam" else {lr}))
    complete(v,"book arm seed lr",expected_v)
    complete(h,"book arm seed lr",expected_h)
    complete(c,"arm seed lr",itertools.product(["Center"],range(501,506),[.064]))
    for pilot,rows in [(True,v),(False,h+c)]:
        for r in rows:
            seed,a = r["seed"],r["arm"]
            require(r["pilot"] is pilot and (not pilot or "test" not in r),"split")
            require(hashes[seed]==r["batches"],"new digest")
            require(not r.get("failure") and r["steps"]==144 and r["ns"]>0 and r["median_ns"]>0,
                    "training completion")
            require(all(0<r[k]<math.inf for k in ["initial","short","val"]+([] if pilot else ["test"])),"CE")
            check_cost(r,d,16384 if r["book"]=="Alice" else 57344)
            fmt = "FP32" if a=="FP32" else "BF16" if a=="Adam" else d["controls"][a if a!="Center" else "NoRank"]["fmt"]
            require(initial.setdefault((seed,fmt),r["initial"])==r["initial"],"common initial")
            rule = d["controls"].get(a,{}).get("recovery","none")
            trace = [r["totals"]] if pilot else r["trace"]
            require(len(trace)==(1 if pilot else 144),"rank trace")
            for i,counts in enumerate(trace):
                checks,up,down,plus,esc,fb = counts
                n = 144 if pilot else 1
                count = {"none":0,"all":n,"first":int(i==0),"later":n-int(i==0)}[rule]
                require(all(type(x)==int and x>=0 for x in counts) and checks==26*count
                        and plus<=up and esc<=26*n and up+down<=fb<=min(checks,up+down+esc),"guard accounting")
    complete(t,"arm seed",itertools.product(d["clock"],d["clock_seeds"]))
    train = file("evidence/train.txt").read_bytes()
    for r in t:
        check_cost(r,d,16384)
        xs = r["times"]
        require(xs and all(len(x)==7 and min(x)>=0 and x[0]>0 and sum(x[2:6])<=x[0] for x in xs),"timers")
        elapsed = sum(x[0] for x in xs)
        require(elapsed-xs[-1][0]<d["clock_ns"]<=elapsed and 0<r["test"]<math.inf
                and r["lr"]==f["Alice"][r["arm"]],"clock stop")
        require(digest(train,o[str(r["seed"])],len(xs))==r["batches"],"clock batches")
    complete(g,"seed step block",itertools.product(range(501,506),[1,2,24,72,144],range(26)))
    ranks = check_choices(g,r3(read,"choices"))
    austen = check_austen(r3(read,"austen_ranks"),file("evidence/austen_train.txt").read_bytes(),o,h)
    for left,right in (("Select","Cheap"),("NoRank","Inner")):
        scores = [[r["test"] for r in group(h,"Alice",arm,.064)] for arm in (left,right)]
        require(scores[0]==scores[1],"Alice paired endpoints")
    for r in g:
        require(r["axis"]==int(r["block"] not in range(2,25,2)) and len(r["scores"])==17,"axes")
        require(0<r["rank"]<=16 and 0<=r["qleak"]<=r["ratio"]+1.e-8,"null bound")
        for a,(err,cos,leak,fb) in r["scores"].items():
            require(abs(cos)<=1.000001 and 0<=err<math.inf and fb in (0,1),"direction")
            require(err*math.sqrt(r["rank"])+1.e-8>=abs(leak-r["qleak"]),"leakage inequality")
            if a=="Wide" or fb:
                require(err<1.e-8,"wide target")
        if r["step"]==1:
            before,_,l,_ = r["scores"]["NoRank"]
            after,_,z,_ = r["scores"]["Center"]
            require(z<1.e-10 and abs(r["rank"]*(before**2-after**2)-l*l)<=2*l*r["qleak"]+1.e-8,"projection identity")
    cert = r2(read,"nulls")
    complete(cert,"seed block",itertools.product(range(501,506),range(26)))
    first = {(x["seed"],x["block"]):x for x in g if x["step"]==1}
    refined = check_refinement(r3(read,"refinement"),cert,first)
    wins = safe = 0
    for x in cert:
        r = first[x["seed"],x["block"]]
        err,_,leak,_ = r["scores"]["NoRank"]
        change = r["rank"]*(err**2-r["scores"]["Center"][0]**2)
        require(r["digest"]==x["digest"] and r["rank"]==15 and abs(leak-x["leak"])<1.e-8,"null input")
        require(r["ratio"]-1.e-8<=x["eta"]<=4*r["ratio"]+1.e-8 and
                abs(x["lower"]-leak*(leak-2*x["eta"]))<1.e-8 and change>=x["lower"]-1.e-8,"certificate")
        wins += change>0
        safe += x["lower"]>0
    require((wins,safe)==(130,125),"null counts")
    dims = [["tied","bilinear"],[10,100,1000],range(201,211)]
    complete(m,"task kappa seed fmt arm lr",itertools.chain(
        itertools.product(*dims,["MXFP4"],["SR","GSR"],[.004]),
        itertools.product(*dims,["BF16","E4M3"],["Raw","SR","EF","Dyadic"],[.016,.064])))
    old = {(r["task"],r["kappa"],r["seed"]):r for r in matrix if r["fmt"]=="MXFP4" and r["arm"]=="SR"}
    mx = check_mix(m,r3(read,"mix"),old)
    for r in m:
        if r["fmt"]=="MXFP4" and r["arm"]=="SR":
            x = old[r["task"],r["kappa"],r["seed"]]
            for k in ("initial","loss","failure","failed_at","stalled","fallbacks"):
                require(r.get(k)==x.get(k),"matrix replay "+k)
            require(r["bad_grad"]==(r.get("failure")=="FloatingPointError: nonfinite gradient") and
                    r["bad_endpoint"]==(r.get("failed_at")==48) and
                    r["bad_loss"]==(r["loss"] is None and not r["bad_endpoint"]),"failure overlap")
        else:
            require(0<=r["loss"]<math.inf and r["steps"]==48,"stress finite")
    return dict(rank_histogram=ranks,refined=refined,austen_distinct=austen,mx=mx,
                validation=len(v),confirmation=len(h),center=len(c),boundary=edges,
                null_certified=safe,null_better=wins,fixed_directions=len(g),clock=len(t),stress=len(m),nonfinite_lm=sum('failure' in x for x in v+h+c),
                finite_validation_over_six=sum(x['val']>6 for x in v))


def paired(x,y):
    require(len(x)==len(y)==5,"paired seeds")
    ds = [a-b for a,b in zip(x,y)]
    m = mean(ds)
    h = 2.776445105*stdev(ds)/math.sqrt(5)
    return [f"{m:+.4f}",f"{m-h:+.4f}",f"{m+h:+.4f}",sum(d<0 for d in ds)]


def abstract(read):
    h,f = r2(read,"confirmation"),r2(read,"frozen")
    def avg(book,arm):
        return mean(r["test"] for r in group(h,book,arm,f[book][arm]))
    return ("At 144 steps, mean test losses (Full / no rank checks / simple three-plus-two)\n"
            "are "+" and\n".join(" / ".join(f"{avg(b,a):.4f}" for a in ("Full","NoRank","Cheap"))
                                  for b in ("Alice","Austen"))+" nats on Alice and Austen, respectively.")


def tables(read):
    d,v,f,h,t,m,g,c = [r2(read,k) for k in ("design","validation","frozen","confirmation",
                                            "clock","stress","directions","center")]
    result = {}
    def add(k,*cells):
        result.setdefault(k,[]).append(" & ".join(map(str,cells))+r" \\")
    def fmt(x):
        return f"{x:.4f}"
    def rate(x):
        return str(x).lstrip("0")
    for book,(_,arms,_,_) in d["books"].items():
        def rows(a,lr=None):
            return group(h,book,a,lr or f[book][a]) if a!="Center" else c
        def ce(a,lr=None):
            return [r["test"] for r in rows(a,lr)]
        for a in arms:
            x = rows(a)
            vals = ce(a)
            trial = group(v,book,a)
            add(book,a,rate(select(trial,"short")),rate(f[book][a]),
                fmt(mean(r["val"] for r in trial if r["lr"]==f[book][a])),
                fmt(mean(vals)),fmt(stdev(vals)),*paired(ce("Full"),vals),
                x[0]["packed"],f'{median(r["median_ns"] for r in x)/1e6:.1f}')
            if book=="Alice" and a in ("Raw","Scale","Both","EF","Cheap","NoRank","Full","PE","BSR","Adam"):
                chosen = d["grids"]["polar" if a!="Adam" else "Adam"]
                add("rates",a,*(fmt(mean(r["val"] for r in trial if r["lr"]==lr)) for lr in chosen))
            if a in ("Full","First","Later","GSR","BFull","NoInner"):
                traces = [q["trace"] for q in x]
                totals = list(map(sum,zip(*(step for trace in traces for step in trace))))
                add("ranktime",book,a,totals[0],sum(z[0][3] for z in traces),
                    sum(z[0][5] for z in traces),sum(z[1][5] for z in traces),
                    sum(sum(p[5] for p in z[2:]) for z in traces),totals[4])
        if book=="Alice":
            for left,right in (("Raw","Raw32"),("Scale","Scale32"),("Scale32","Raw32"),("Scale","Raw"),
                               ("BRaw","BRaw32"),("BScale","BScale32"),("BScale32","BRaw32"),("BScale","BRaw"),
                               ("EF","Raw"),("Both","Scale"),("Both","EF"),("Cheap","Both"),
                               ("Select","Cheap"),("Inner","Cheap"),("NoRank","Select"),("NoRank","Inner"),
                               ("Full","NoInner"),("Full","NoRank"),("First","NoRank"),("Later","NoRank"),
                               ("Full","First"),("Full","Later"),("Center","NoRank"),("Full","Center"),
                               ("Full","Cheap"),("Full","PE"),("Full","Wide"),("GSR","SR32")):
                x,y = ce(left,.064),ce(right,.064)
                add("edges",left,right,fmt(mean(x)),fmt(mean(y)),*paired(x,y))
    for a in ("Raw","Both","Cheap","Select","Inner","NoRank","Center","NoInner","First","Later","Full",
              "Wide","PE","SR32","GSR","BSR","BFull"):
        first,later = [[r["scores"][a] for r in g if (r["step"]==1)==first] for first in (True,False)]
        def med(xs,k=0):
            return fmt(median(r[k] for r in xs))
        add("geometry",a,med(first),med(first,2),med(later),
            fmt(sorted(r[0] for r in later)[math.ceil(.95*len(later))-1]),med(later,1),
            sum(r[3] for r in first),sum(r[3] for r in later))
    for a in d["clock"]:
        def tr(k):
            return sorted((r for r in t if r["arm"]==k),key=lambda r:r["seed"])
        tests = tr(a)
        def time(x,k):
            return mean(v[k] for v in x["times"])/1.e6
        def average(k):
            return f"{mean(time(x,k) for x in tests):.2f}"
        pairs = [time(x,0)-time(y,0) for x,y in zip(tr("Full"),tests)]
        add("wall",a,"/".join(str(len(r["times"])) for r in tests),fmt(mean(r["test"] for r in tests)),
            average(0),average(1),average(2),average(3),average(4),average(5),
            f"{min(pairs):+.1f}",f"{max(pairs):+.1f}")
    extra = r3(read,"mix")
    for arm in ("SR","MixOff","MixOn","GSR"):
        rows = [r for r in (m if arm in ("SR","GSR") else extra)
                if r["fmt"]=="MXFP4" and r["arm"]==arm]
        ok = [r for r in rows if r["loss"] is not None]
        largest = max(r["loss"] for r in ok)
        add("mix",arm,f"{len(ok)}/{len(rows)}",
            f'{sum(r["loss"]<r["initial"] for r in ok)}/{len(rows)}',
            f"{largest:.2e}" if largest>1 else f"{largest:.8f}",
            sum(r["escaped"] for r in extra if r["arm"]==arm),
            sum(r["svds"] for r in extra if r["arm"]==arm))
    old = read("evidence/runs/matrix.json")
    for task in ("tied","bilinear"):
        for fmtname in ("BF16","E4M3"):
            for lr in (.004,.016,.064):
                def losses(arm):
                    return {(r["seed"],r["kappa"]):r["loss"]*1000 for r in (old if lr==.004 else m)
                         if r["task"]==task and r["fmt"]==fmtname and r["lr"]==lr and r["arm"]==arm}
                l = list(map(losses,["Raw","SR","EF","Dyadic"]))
                add("stress",task,fmtname,rate(lr),*(f"{mean(x.values()):.3f}" for x in l),
                    *(sum(l[-1][k]<x[k] for k in x) for x in l[:3]))
    return result
