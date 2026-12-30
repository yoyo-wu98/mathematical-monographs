"""Pure stdlib reductions and typesetting shared by author and auditor."""
import math
from statistics import mean, stdev, median

ATT = "dense top window stride cluster lloyd prefix selected fixed median proxy".split()
from protocol import (METHODS, SEEDS, PILOTS, STEPS, PILOT, GRID, MARGIN,
                      FACTORS, SEVERE, select, flat_choice, ETAS, MATCHED)
def need(ok, name):
    if not ok:
        raise ValueError(name)


def ids(*values):
    """JSON booleans and integral floats compare equal to integer IDs."""
    return all(type(i) is int for i in values)


def interval(values):
    m = mean(values)
    e = 2.7764451052 * stdev(values) / math.sqrt(len(values))
    return [m, m-e, m+e]


def attention(data, controls):
    result = {}
    rows = data["rows"]
    need(len(rows) == 20, "context count")
    for n in (1024, 4096):
        mid = (n.bit_length()-1)//2
        depth = mid*2
        for kind in ("hier", "flat"):
            key = kind + str(n)
            cases = [r for r in rows if r["kind"] == kind and r["n"] == n]
            need([r["seed"] for r in cases] == list(range(701,706)), "context seeds")
            obs = {}
            for c in cases:
                need(len(c["records"]) == 24*3*len(ATT), "query count")
                need(len(c["build_ms"]) == 4 and min(c["build_ms"]) > 0, "build")
                for f, j, m, mse, hit, best, mass, ns, cut in c["records"]:
                    uid = (c["seed"], j, f, m)
                    need(ids(c["seed"], c["n"], j, f, cut) and uid not in obs and 0 <= j < 24 and f in (5,10,20)
                         and m in ATT, "query key")
                    need(mse >= 0 and hit in (0,1) and 0 < best <= 1 and
                         hit*best-1e-12 <= mass <= 1+1e-12 and ns > 0, "record")
                    if m == "dense":
                        need(hit and abs(mass-1)<1e-10 and mse < 1e-20, "dense")
                    if m == "top":
                        need(hit, "top")
                    k = round(f*n/100)
                    keys = n if m in ("dense","top") else 0 if m == "proxy" else k
                    values = n if m == "dense" else k
                    if m in ATT[6:]:
                        need(mid-1 <= cut <= mid+1 and (m != "fixed" or cut == mid), "cut")
                        routing = 2**cut + (0 if m=="fixed" else depth*33)
                    else:
                        need(cut == 0, "cut")
                        routing = 2**mid if m in ("cluster","lloyd") else 0
                    saving = 1-(keys+values+routing)/(2*n)
                    obs[uid] = [mse, hit, best, mass, ns/1e6, cut, saving]
            result[key] = {"build": list(map(mean,zip(*(c["build_ms"] for c in cases))))}
            for f in (5,10,20):
                table = result[key][str(f)] = {}
                for m in ATT:
                    trials = [[obs[s,j,f,m] for j in range(24)] for s in range(701,706)]
                    a = [x for trial in trials for x in trial]
                    for s in range(701,706):
                        for j in range(24):
                            v = obs[s,j,f,m]
                            need(v[2] == obs[s,j,f,"dense"][2], "pairing")
                            need(v[3] <= obs[s,j,f,"top"][3]+1e-10 or m == "dense", "mass")
                            if m in ("proxy","selected"):
                                need(v[1:4] == obs[s,j,f,"prefix"][1:4], "shared support")
                    mse, hit, best, mass, ms, cut, saving = zip(*a)
                    table[m] = dict(mse=mean(mse), hit=mean(hit), mass=mean(mass),
                                    topmass=sum(x*y for x,y in zip(hit,best))/sum(best),
                                    ms=mean(ms), median=median(ms), saving=mean(saving),
                                    depth=mean(cut), seeds=[mean(x[0] for x in t) for t in trials])
                baseline = table["prefix"]["seeds"]
                for r in table.values():
                    r["paired"] = interval([x-y for x,y in zip(baseline,r["seeds"])])
    need(len(controls) == 10, "support controls")
    for kind in ("hier","flat"):
        cases = [r for r in controls if r["kind"] == kind]
        need(all(ids(r["seed"]) for r in cases) and [r["seed"] for r in cases] == list(range(901,906)), "control seeds")
        need(all(len(r["errors"]) == 24 and all(len(a)==3 and min(a)>=0 for a in r["errors"])
                 for r in cases), "control records")
        result[kind+"Control"] = [list(map(mean,zip(*r["errors"]))) for r in cases]
    return result


def tables(a, lm=None):
    out = {}
    def emit(name, rows):
        out[name] = "\n".join(" & ".join(row) + r" \\" for row in rows)
    for n in (1024,4096):
        for kind in ("hier","flat"):
            key = kind+str(n)
            data = a[key]
            rows = []
            for m in ATT:
                v = data["10"][m]
                err = [f'{data[f][m]["mse"]:.6f}' for f in ("5","10","20")]
                rows.append([m]+err+[f'{100*v[x]:.1f}' for x in ("hit","topmass","mass")]
                            + [f'{v["ms"]:.3f}',f'{100*v["saving"]:.1f}'])
            emit(key,rows)
    emit("build", [[k]+[f"{x:.3f}" for x in a[k]["build"]]
                   for k in ("hier1024","flat1024","hier4096","flat4096")])
    emit("controls", [[kind]+[f"{mean(col):.6f}" for col in zip(*a[kind+"Control"])]
                      for kind in ("hier","flat")])
    emit("uncertainty", [[kind,m]+[f"{x:.6f}" for x in a[kind+"4096"]["10"][m]["paired"]]
                          for kind in ("hier","flat") for m in ("top","stride","lloyd","fixed","median")])
    emit("latency", [[m]+[f'{a[k+"4096"][f][m]["median"]:.4f}' for k in ("hier","flat")
                          for f in ("5","10","20")] for m in ATT])
    return out


def quantile(xs, p):
    return sorted(xs)[math.ceil(len(xs)*p)-1]


def outcome(r, final, full_validation=False):
    need(ids(r["config"], r["seed"]) and all(ids(i) for i,_ in r["trace"]), "training IDs")
    steps = STEPS if final or full_validation else PILOT
    batches = 128 if final else 16
    need(len(r["losses"]) == batches and all(math.isfinite(x) and x>0 for x in r["losses"]), "loss")
    need(r["parameters"]==268128 and r["seconds"]>0 and r["eval_s"]>0, "run")
    need([i for i,x in r["trace"]]==list(range(1,steps,32))+[steps] and
         all(math.isfinite(x) and x>0 for i,x in r["trace"]), "invalid training trace")
    need(len(r["batches"])==batches and len(r["load"])==4, "batches")
    for batch in r["batches"]:
        need(len(batch)==4 and all(len(row)==8 and sum(row)==1024 and
             all(type(x)==int and 0<=x<=512 for x in row) for row in batch), "batch load")
    need(len(r["churn"])==steps//32 and all(len(row)==4 and
         all(type(x)==int and 0<=x<=512 for x in row) for row in r["churn"]), "probe")
    layers = []
    for j,load in enumerate(r["load"]):
        rows = [b[j] for b in r["batches"]]
        need(load==list(map(sum,zip(*rows))) and all(type(x)==int for x in load), "dispatch")
        p = [x/sum(load) for x in load]
        pair = sum(sorted(load)[-2:])
        stats = dict(cv=math.sqrt(mean((8*x-1)**2 for x in p)),
                     entropy=-sum(x*math.log(x) for x in p if x),
                     tiny=sum(x<.01*128*batches for x in load),dead=load.count(0),
                     peak=pair/sum(load), severe=int(pair/sum(load)>=SEVERE),
                     together=max(0,pair-512*batches),p99=quantile([max(b)/128 for b in rows],.99),
                     churn=mean(c[j]/512 for c in r["churn"]))
        for factor in FACTORS:
            stats["excess"+str(factor)] = sum(max(0,x-factor*128) for b in rows for x in b)/sum(load)
        layers.append(stats)
    nll = mean(r["losses"])
    avg = {key:mean(l[key] for l in layers) for key in layers[0]}
    return dict(layers=layers, avg=dict(avg,nll=nll,ppl=math.exp(nll),train=r["seconds"],
                                        test=r["eval_s"]))


def language(pilot, final):
    need([ (r["seed"],r["config"],r["method"]) for r in pilot["rows"] ]==
         [(s,j,m) for s in PILOTS for j in range(len(GRID)) for m in METHODS], "pilot grid")
    need(ids(pilot["choice"]) and all(ids(r["seed"],r["config"]) for r in pilot["rows"]+final["rows"]), "fit IDs")
    lock,scores = select(pilot["rows"])
    need(lock==pilot["choice"] and scores==pilot["scores"], "pilot lock")
    need([(r["seed"],r["config"],r["method"]) for r in final["rows"]]==
         [(s,lock,m) for i,s in enumerate(SEEDS) for m in METHODS[i:]+METHODS[:i]], "test grid")
    result = dict(choice=lock, scores=scores,methods={},paired={})
    for data in (pilot,final):
        seen = {}
        for r in data["rows"]:
            pair = (r["initial"],r["order"])
            need(all(len(x)==64 and int(x,16)>0 for x in pair)
                 and seen.setdefault(r["seed"],pair)==pair, "unpaired parameters/order")
            need(r["lr"]==GRID[r["config"]][0], "learning rate")
            if data is pilot:
                outcome(r,False)
    for m in METHODS:
        trials = [outcome(r,True) for r in final["rows"] if r["method"]==m]
        avg = {key:mean(t["avg"][key] for t in trials) for key in trials[0]["avg"]}
        layers = [l for t in trials for l in t["layers"]]
        avg.update({k:sum(l[k] for l in layers) for k in ("dead","tiny","severe")})
        avg.update({k:max(l[k] for l in layers) for k in ("peak","together")})
        avg["layerCV"] = [mean(t["layers"][i]["cv"] for t in trials) for i in range(4)]
        avg["layerTail"] = [mean(t["layers"][i]["p99"] for t in trials) for i in range(4)]
        result["methods"][m] = dict(avg=avg,trials=trials)
    for m in ("guardBias","guard","guardSwitch"):
        for b in METHODS:
            pairs = list(zip(*[[t["avg"] for t in result["methods"][name]["trials"]]
                                for name in (m,b)]))
            d = {k:interval([x[k]-y[k] for x,y in pairs]) for k in ("ppl","cv","train","excess1.25")}
            d["relative"] = interval([x["ppl"]/y["ppl"]-1 for x,y in pairs])
            d["wins"] = [sum(x[k]<y[k] for x,y in pairs) for k in ("ppl","cv")]
            d["passes"] = d["relative"][2]<MARGIN and d["cv"][2]<0
            result["paired"][m+"-"+b] = d
    return result


def matched_controls(lm, final, validation, matched):
    """Keep original primary inference intact. Pair every extension with the originals."""
    lock = lm["choice"]
    need(lock == 7 and GRID[lock] == (.012, .01, .54), "matched configuration")
    rows = validation["rows"]
    need([(r["eta"], r["seed"]) for r in rows] ==
         [(e,s) for e in ETAS for s in PILOTS], "flat validation grid")
    seen = {}
    val = []
    for r in rows:
        pair = r["initial"], r["order"]
        need(r["method"] == "flatTune" and r["config"] == lock and r["lr"] == GRID[lock][0]
             and all(len(x)==64 and int(x,16)>0 for x in pair)
             and seen.setdefault(r["seed"],pair)==pair, "flat validation pairing")
        val.append(outcome(r,False,True)["avg"])
    eta, scores = flat_choice(rows)
    need(eta==validation["choice"] and scores==validation["scores"], "flat validation lock")
    lm["flat"] = dict(choice=eta, scores=scores, trials=val)
    refs = {(r["seed"],r["method"]):r for r in final["rows"]}
    rows = matched["rows"]
    need([(r["seed"],r["method"]) for r in rows]==
         [(s,m) for i,s in enumerate(SEEDS) for m in MATCHED[i:]+MATCHED[:i]], "matched grid")
    trials = {m:[] for m in MATCHED}
    for r in rows:
        m,s = r["method"],r["seed"]
        ref = refs[s,"guardBias"]
        need(all(r[k]==ref[k] for k in ("config","initial","order","lr","parameters"))
             and r["eta"]==(eta if m=="flatTune" else GRID[lock][1]), "matched pairing")
        if (s,m) in refs:
            ref = refs[s,m]
            need(all(r[k]==v for k,v in ref.items() if k not in ("seconds","eval_s")),
                 "reference refit")
        trials[m].append(outcome(r,True)["avg"])
    lm["extension"] = {}
    for m,values in trials.items():
        lm["extension"][m] = dict(trials=values,
            avg={k:mean(t[k] for t in values) for k in values[0]})
    for m,b in (("onceBias","guardBias"), ("gainBias","guardBias"), ("linearBias","onceBias"),
                ("linearBias","gainBias"), ("onceBias","bias"), ("onceBias","flatTune"),
                ("guardBias","flatTune"), ("flatTune","bias")):
        pairs = list(zip(trials[m],trials[b]))
        d = {k:interval([x[k]-y[k] for x,y in pairs]) for k in ("ppl","cv","excess1.25","p99","churn")}
        d["relative"] = interval([x["ppl"]/y["ppl"]-1 for x,y in pairs])
        d["wins"] = [sum(x[k]<y[k] for x,y in pairs) for k in ("ppl","cv")]
        d["passes"] = d["relative"][2]<MARGIN and d["cv"][2]<0
        lm["paired"][m+"-"+b] = d
    diffs = [a["cv"]-b["cv"] for a,b in zip(trials["guardBias"],trials["bias"])]
    lm["leaveOutCV"] = []
    for i in range(5):
        u = diffs[:i]+diffs[i+1:]
        w = 3.1824463053*stdev(u)/2
        lm["leaveOutCV"].append([mean(u)-w,mean(u)+w])


def calibration_ids(trials):
    expected = [(s,kind,d,q) for s in range(601,606) for kind in ("hier","flat","perm")
                for d in (5,6,7) for q in range(24)]
    need(len(trials)==len(expected), "calibration count")
    tops, values = {}, {}
    for row,uid in zip(trials,expected):
        need(len(row)==8, "calibration schema")
        s,kind,d,key,val,loss,top,q = row
        need(all(type(i) is int for i in (s,d,q)) and (s,kind,d,q)==uid, "calibration query ID")
        need(all(type(x) in (int,float) and math.isfinite(x) for x in row[3:7]) and
             0<=key<=1 and 0<=val<=1 and min(loss,top)>=0, "calibration range")
        need(tops.setdefault((s,kind,q),top)==top and values.setdefault((s,kind,d),val)==val,
             "calibration cross-depth or value mismatch")


def frontier(data,heads,shared):
    import itertools
    locks = data["locks"]
    result = dict(locks={},cells={},heads={},scale={},ordering=heads["rule"],validation=heads["val"])
    need(set(locks)=={"1024","4096"}, "calibration sizes")
    for n in ("1024","4096"):
        lock = locks[n]
        trials = lock["trials"]
        calibration_ids(trials)
        scores = [sum(r[5] for r in trials if r[2]==d and r[1]=="hier") for d in (5,6,7)]
        depth = 5+scores.index(min(scores))
        grid = (.35,.5,.65,.8)
        _,a,b = min((sum(r[5]-r[6] for r in trials if r[2]==depth and r[3]>=a and r[4]>=b),
                     -a,-b) for a in grid for b in grid)
        need(ids(lock["depth"]) and depth==lock["depth"] and lock["thresholds"]==[-a,-b], "wrong cut or threshold")
        result["locks"][n] = dict(depth=depth,thresholds=[-a,-b],error=[v/120 for v in scores])
    cross = {".".join(t) for t in itertools.product(("six","lock","hull"),
             ("minimax","proportional"),("bit","first","space","random"),("ratio","raw"))}
    names = set("dense top heap vector six tuned cluster ranked gate strict".split())
    need(len(data["rows"])==65,"frontier contexts")
    for n,kinds in ((1024,"hier flat perm shuffle"),(4096,"hier flat perm shuffle mixed irregular noisy shift"),
                    (16384,"hier")):
        for kind in kinds.split():
            rows = [r for r in data["rows"] if (r["kind"],r["n"])==(kind,n)]
            start = 701 if n<16384 and kind in ("hier","flat","perm","shuffle") else 801
            need([r["seed"] for r in rows]==list(range(start,start+5)), "frontier seeds")
            lock = locks[str(min(n,4096))]
            a,b = lock["thresholds"]
            qn = 8 if n==16384 else 24
            cell = result["cells"][kind+str(n)] = {}
            cell["build"] = {m:[median(r["build"][m][i] for r in rows) for i in (0,1)]
                             for m in ("vector","six","tuned","gate","cluster")}
            for row in rows:
                need(ids(row["seed"], row["n"]) and
                     all(ids(r["f"],r["q"],r["cut"]) and 1 <= r["cut"] < n.bit_length()-1
                         for r in row["records"]), "frontier query ID")
                need([(r["f"],r["q"]) for r in row["records"]]==
                     [(f,i) for f in (5,10,20) for i in range(qn)], "frontier query order")
                for r in row["records"]:
                    e,t,c = r["err"],r["ns"],r["cross"]
                    need(0<=r["key"]<=1 and 0<=row["value"]<=1, "detector fractions")
                    ok = r["key"]>=a and row["value"]>=b
                    need(set(e)==names and set(t)==names|{"detect"} and min(t.values())>0 and
                         set(c)==(cross if n<16384 else set()) and all(math.isfinite(x) and x>=0
                         for x in itertools.chain(c.values(),e.values())), "frontier schema")
                    need(r["accepted"] is ok and e["dense"]==0 and e["gate"]==(e["tuned"] if ok else 0)
                         and e["strict"]==e["tuned" if ok else "ranked"] and
                         abs(e["vector"]-e["heap"])<1e-12, "fallback or heap")
                    if c:
                        for key,label in (("six","six.proportional.first.ratio"),
                                          ("tuned","lock.proportional.first.ratio"),
                                          ("vector","hull.minimax.bit.ratio")):
                            need(abs(e[key]-c[label])<1e-11,"factorial link")
            for f in (5,10,20):
                trials = [[r for r in row["records"] if r["f"]==f] for row in rows]
                obs = sum(trials,[])
                e = [r["err"] for r in obs]
                means = {m:mean(x[m] for x in e) for m in names}
                ts = {m:[quantile([r["ns"][m] for r in obs],p)/1000 for p in (.5,.95,.99)]
                      for m in names|{"detect"}}
                dif = [mean(r["err"]["vector"]-r["err"]["six"] for r in trial) for trial in trials]
                contrasts = {}
                if n < 16384:
                    for label,left,right in (
                        ("profile","hull.proportional.bit.ratio","six.proportional.bit.ratio"),
                        ("allocation","hull.minimax.bit.ratio","hull.proportional.bit.ratio"),
                        ("offset","six.proportional.bit.ratio","six.proportional.first.ratio"),
                        ("correction","hull.minimax.bit.ratio","hull.minimax.bit.raw")):
                        per_seed = [mean(r["cross"][left]-r["cross"][right] for r in trial)
                                    for trial in trials]
                        contrasts[label] = dict(seeds=per_seed,ci=interval(per_seed),
                                                wins=sum(x<0 for x in per_seed))
                cuts = [r["cut"] for r in obs]
                cell[str(f)] = dict(mse=means,us=ts,matched=contrasts,delta=dif,ci=interval(dif),n=len(obs),
                    accepted=sum(r["accepted"] for r in obs),cuts={str(l):cuts.count(l) for l in set(cuts)},
                    key=mean(r["key"] for r in obs),value=mean(r["value"] for r in rows),
                    falseWins=sum(r["accepted"] and x["tuned"]>x["top"] for r,x in zip(obs,e)),
                    always=means["gate"]-means["tuned"],
                    strictRegret=mean(x["strict"]-min(x["tuned"],x["ranked"]) for x in e),
                    topRegret=mean((x["tuned"] if r["accepted"] else x["top"])-min(x["tuned"],x["top"])
                                   for r,x in zip(obs,e)),
                    cross={k:mean(r["cross"][k] for r in obs) for k in obs[0]["cross"]})
    need(heads["rule"]==min(heads["val"],key=heads["val"].get), "ordering")
    a,b = locks["4096"]["thresholds"]
    for kind in ("visible","perm","shuffle","layer4"):
        rows = heads["rows"][kind]
        need(all(ids(*r[:3]) for r in rows), "frozen query ID")
        need([r[:3] for r in rows]==[[i,h,k] for i in range(64) for h in range(4)
                                      for k in (3,6,13)], "frozen queries")
        for i,h,k,key,val,ok,e,t,build in rows:
            need(0<=key<=1 and 0<=val<=1 and ok is (key>=a and val>=b) and min(t.values())>0 and build>0 and min(e.values())>=0
                 and e["dense"]==0 and e["gate"]==(e["one"] if ok else 0), "frozen gate")
        for k in (3,6,13):
            obs = [r for r in rows if r[2]==k]
            result["heads"][kind+str(k)] = dict(key=mean(r[3] for r in obs),value=mean(r[4] for r in obs),
                accepted=sum(r[5] for r in obs), build=median(r[8] for r in obs)/1000,
                mse={m:mean(r[6][m] for r in obs) for m in obs[0][6]},
                us={m:median(r[7][m] for r in obs)/1000 for m in obs[0][7]})
    need(set(shared)=={m+str(e) for m in ("flat","guard") for e in (8,32,128)} and
         all(len(v)==50 and min(v)>0 for v in shared.values()),"shared scaling")
    result["shared"] = {k:median(t)/1000 for k,t in shared.items()}
    need(set(heads["scale"])=={m+str(e) for m in ("flat","guard","once","three")
                               for e in (8,32,128)},"serial scale grid")
    for key,times in heads["scale"].items():
        need(len(times)==50 and min(times)>0,"scaling")
        result["scale"][key] = median(times)/1000
    return result


def report(a,lm,s):
    out = {k:v for k,v in tables(a).items() if k in ("hier4096","flat4096","controls")}
    def rows(name, data):
        out[name] = "\n".join(" & ".join(map(str,row)) + r" \\" for row in data)
    def fmt(d, keys, f=".4f"):
        return [format(d[k], f) for k in keys.split()]
    cells = s["cells"]
    base = cells["hier4096"]["10"]
    rows("validation", [[n]+[f"{v:.6f}" for v in z["error"]]+[z["depth"]]+z["thresholds"]
                        for n,z in s["locks"].items()])
    rows("budgets", [[kind,n,f]+fmt(cells[kind+str(n)][str(f)]["mse"],
          "top vector six tuned cluster gate",".6f") for n in (1024,4096)
          for kind in ("hier","flat") for f in (5,10,20)])
    rows("crossed", [[cut,alloc,o]+[f'{cells[name]["10"]["cross"][cut+"."+alloc+"."+o+"."+b]:.6f}'
         for name,b in (("hier4096","ratio"),("hier4096","raw"),("mixed4096","ratio"),
                         ("irregular4096","ratio"))]
         for cut in ("six","hull") for alloc in ("minimax","proportional")
         for o in ("bit","first","space","random")])
    rows("depth", [[kind, alloc, f]+fmt(z, "six seven trace hull", ".6f")+
          [f"{x:.7f}" for x in z["vsTrace"]]
          for kind, group in s["depth"].items() for alloc in ("proportional","minimax")
          for f in ((5,10,20) if kind=="mixed" else (10,))
          for z in [group[alloc][str(f)]]])
    rows("deltas",[[name]+[f'{x:.6f}' for x in cells[name]["10"]["delta"]]
         for name in ("hier1024","hier4096","mixed4096","irregular4096","flat4096")])
    ks = [k for k in cells if k.endswith("4096")]
    rows("shift", [[k[:-4]]+fmt(z,"key value",".3f")+[z["accepted"],z["falseWins"]]+
          fmt(z["mse"],"top tuned gate",".6f") for k in ks for z in [cells[k]["10"]]])
    rows("regret", [[k[:-4]]+fmt(z["mse"],"ranked strict",".6f")+
          fmt(z,"always topRegret strictRegret",".6f") for k in ks for z in [cells[k]["10"]]])
    rows("time", [[m]+[f'{x:.1f}' for k in ("hier4096","flat4096") for x in cells[k]["10"]["us"][m]]
         for m in "dense top heap vector six tuned cluster ranked detect gate strict".split()])
    rows("cost", [[n,f,m,f'{z["mse"][m]:.6f}',f'{z["us"][m][0]:.1f}',
                   f'{build/1e6:.2f}',f'{size/1024:.1f}']+
                  [f'{z["us"][m][0]+build/1000/u:.1f}' for u in (32,1024)]
          for n in (4096,16384) for f in (5,10,20)
          for m in ("dense","top","six","vector","gate")
          for c in [cells["hier"+str(n)]] for z in [c[str(f)]]
          for build,size in [c["build"].get(m,(0,0))]])
    rows("heads", [[name,k]+fmt(z,"key value",".3f")+[z["accepted"]]+
          fmt(z["mse"],"top one gate",".6f")+fmt(z["us"],"dense gate",".1f")
          for name in ("visible","shuffle","perm","layer4") for k in (3,6,13)
          for z in [s["heads"][name+str(k)]]])
    rows("pilot", [[j,*cfg,f'{lm["scores"][j]:.6f}'] for j,cfg in enumerate(GRID)])
    methods = lm["methods"]
    rows("lm", [[m]+fmt(r,"nll ppl cv entropy")+[r["dead"],r["tiny"],r["severe"]]+
                fmt(r,"peak",".3f") for m in METHODS for r in [methods[m]["avg"]]])
    rows("tails", [[m]+fmt(r,"p99 churn excess1 excess1.25 excess1.5 excess2",".3f")+
                   fmt(r,"train test",".2f") for m in METHODS for r in [methods[m]["avg"]]])
    rows("layers", [[m]+[f"{x:.3f}" for x in r["layerCV"]+r["layerTail"]]
         for m in ("plain","switch","bias","tree","guard","treeBias","guardBias","guardSwitch")
         for r in [methods[m]["avg"]]])
    rows("seeds", [[seed]+[f'{methods[m]["trials"][i]["avg"][k]:.4f}'
         for m in ("bias","guard","treeBias","guardBias") for k in ("ppl","cv")]
         for i,seed in enumerate(SEEDS)])
    rows("paired", [[p]+[f'{x:.4f}' for k in ("relative","cv") for x in d[k]]+d["wins"]
          for p in ("guardBias-bias","guardBias-treeBias","guardBias-guard","guard-tree",
                    "guard-cap","guard-gain","guard-once","guard-clock","guardSwitch-switch")
          for d in [lm["paired"][p]]])
    rows("veto", [[name,z["old"],z["accepted"],z["worse"]]+fmt(z,"before after top",".6f")+
                fmt(z,"us build",".2f") for name in
                ("hier","flat","perm","shuffle","mixed","irregular","noisy","shift")
                for z in [s["veto"][name+"10"]]])
    rows("scale", [[e]+[f'{src[m+str(e)]:.1f}' for src,names in
         ((s["shared"],("flat","guard")),(s["scale"],("flat","guard","once","three")))
         for m in names] for e in (8,32,128)])
    rows("effects", [[kind,label]+[f"{v:.6f}" for v in d["ci"]]+[d["wins"]]
          for kind in ("hier","mixed","irregular","perm")
          for label,d in cells[kind+"4096"]["10"]["matched"].items()])
    rows("flatval", [[eta]+[f'{mean(t[k] for t in lm["flat"]["trials"][2*i:2*i+2]):.5f}'
          for k in ("nll","cv")]+[f'{lm["flat"]["scores"][i]:.6f}']
          for i,eta in enumerate(ETAS)])
    ext = lm["extension"]
    rows("matched", [[m]+fmt(ext[m]["avg"],"ppl cv excess1.25 p99 churn",".5f")
          for m in MATCHED])
    rows("matchseed", [[seed]+[f'{ext[m]["trials"][i][k]:.5f}'
          for m in ("onceBias","guardBias","flatTune") for k in ("ppl","cv","excess1.25")]
          for i,seed in enumerate(SEEDS)])
    rows("matchci", [[p]+[f'{x:.5f}' for k in ("relative","cv") for x in d[k]]+d["wins"]
          for p,d in lm["paired"].items() if p.split("-")[0] in ("onceBias","linearBias","gainBias","flatTune")
          or p=="guardBias-flatTune"])
    return out


def residual_control(rows):
    result = {}
    need(len(rows)==40, "veto contexts")
    for kind in ("hier","flat","perm","shuffle","mixed","irregular","noisy","shift"):
        trials = [x for x in rows if x["kind"]==kind]
        need([x["seed"] for x in trials]==list(range(1001,1006)),"veto seeds")
        for x in trials:
            need(ids(x["seed"]) and all(ids(*r[:2]) for r in x["obs"]), "veto query ID")
            need([r[:2] for r in x["obs"]]==[[f,i] for f in (5,10,20) for i in range(24)]
                 and x["build"]>0 and x["maxResidual"]>=0,"veto grid")
            for f,i,key,old,new,before,after,top,ns in x["obs"]:
                need(0<=key<=1 and 0<=x["value"]<=1, "veto fractions")
                need(old is (key>=.65 and x["value"]>=.8) and new is (old and x["maxResidual"]<=.5)
                     and (old or before==0) and after==(before if new else 0.) and
                     min(before,after,top)>=0 and ns>0,"residual veto")
        for f in (5,10,20):
            obs=[r for x in trials for r in x["obs"] if r[0]==f]
            result[kind+str(f)] = dict(old=sum(r[3] for r in obs),accepted=sum(r[4] for r in obs),
                before=mean(r[5] for r in obs),after=mean(r[6] for r in obs),top=mean(r[7] for r in obs),
                worse=sum(r[6]>r[7] for r in obs),us=median(r[8] for r in obs)/1000,
                build=median(x["build"] for x in trials)/1e6)
    return result


def depth_controls(data, study, profile, choose_cut):
    """Select with validation only. Pair by query, then summarize by context."""
    names = ("hier","mixed","irregular")
    allocs = ("proportional","minimax")
    sources = {(c["kind"],c["seed"]):c["records"] for c in study["rows"] if c["n"]==4096}
    need(set(data)=={"validation","test"}, "depth splits")
    for split, contexts in data.items():
        val = split=="validation"
        grid = [(name,(601 if val else 701 if name=="hier" else 801)+i)
                for name in names for i in range(5)]
        need([(c["kind"],c["seed"]) for c in contexts]==grid, "depth contexts")
        expected = [(f,i) for f in ((10,) if val else (5,10,20)) for i in range(24)]
        for c in contexts:
            need(ids(c["seed"]) and len(c["rises"])==12 and
                 all(type(v) is float and math.isfinite(v) and v>=0 for v in c["rises"]),
                 "trace profile")
            need([(f,i) for f,i,_ in c["records"]]==expected, "depth order")
            for f,i,e in c["records"]:
                need(ids(f,i) and set(e)==set(allocs[:1] if val else allocs), "depth query ID")
                need(all(len(a)==3 and all(type(x) is float and math.isfinite(x) and x>=0
                         for x in a) for a in e.values()), "depth errors")
    out = {}
    for name in names:
        val = [e["proportional"] for c in data["validation"] if c["kind"]==name
               for _,_,e in c["records"]]
        scores = list(map(mean,zip(*val)))
        lock = 5+scores.index(min(scores))
        test = [c for c in data["test"] if c["kind"]==name]
        trace = [choose_cut(profile(c["rises"])) for c in test]
        group = out[name] = dict(scores=scores, lock=lock, trace=trace)
        for a in allocs:
            results = group[a] = {}
            for f in (5,10,20):
                pairs = []
                for c,d in zip(test,trace):
                    ref = sources[name,c["seed"]]
                    obs = []
                    for (budget,i,err), row in zip(c["records"], ref, strict=True):
                        if budget!=f:
                            continue
                        need((budget,i)==(row["f"],row["q"]), "depth pairing")
                        losses = err[a]
                        hull = row["cross"]["hull."+a+".bit.ratio"]
                        need(losses[1]==row["cross"]["six."+a+".bit.ratio"] and
                             5<=row["cut"]<=7 and losses[row["cut"]-5]==hull, "depth link")
                        obs.append((losses[1],losses[2],losses[d-5],losses[lock-5],hull))
                    pairs.append(list(map(mean,zip(*obs))))
                z = results[str(f)] = dict(zip(("six","seven","trace","fixed","hull"),
                                              map(mean,zip(*pairs))))
                z["vsTrace"] = interval([p[4]-p[2] for p in pairs])
                z["vsFixed"] = interval([p[4]-p[3] for p in pairs])
    return out
