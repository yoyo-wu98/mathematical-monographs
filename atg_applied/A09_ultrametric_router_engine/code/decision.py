"""Study locks and reductions; standard library only."""
from hashlib import sha256
from statistics import mean, stdev, median
import math
from metrics import need, outcome, ids

ARMS = ("flatTune", "onceBias", "guardBias", "guardSwitch")
LEVELS = (.003, .01, .03, .1, .3)
VALID, TEST = (6101,6102), range(7101,7121)


def commitment(folder):
    digest = sha256((folder/"PREREG.md").read_bytes()).hexdigest()
    need(digest == "ccd373de3d7b87b9c82d4a3f40a882e619d2864c0b49f51999499825adee8e11", "protocol")
    return digest


def choose(rows):
    scores = {}
    for m in ARMS:
        scores[m] = []
        for x in LEVELS:
            fits = [outcome(r, False, True)["avg"] for r in rows
                    if (r["method"],r["strength"]) == (m,x)]
            need(len(fits)==len(VALID), "validation size")
            scores[m].append(mean(r["nll"] for r in fits) + .05*mean(r["cv"] for r in fits))
    return {m:LEVELS[s.index(min(s))] for m,s in scores.items()}, scores


def chunks(folder,name,n):
    b = (folder/(name+".txt")).read_bytes()
    return b[:(len(b)//(n+16) if name=="train" else 24)*(n+16)]


def schedules(n):
    paths = {"dense":("dense",n,False)}
    for k in (n//8,n//4):
        for method in ("fixed","trace","query"):
            for gated in (False,True):
                paths[method+str(k)+("g" if gated else "")] = (method,k,gated)
    return paths


def paired(values):
    n = len(values)
    center = mean(values)
    half = {20:2.093024054408263,24:2.068657610419041}[n]*stdev(values)/math.sqrt(n)
    result = dict(mean=center,low=center-half,high=center+half,
                  wins=sum(x<0 for x in values),ties=values.count(0))
    if n==20:
        x = sorted(values)
        result.update(median=median(x),lo=x[5],hi=x[14],values=values)
    return result


def controllers(lock, final):
    winners,scores = choose(lock["rows"])
    need(winners==lock["winners"] and scores==lock["scores"],"search objective")
    seen = set()
    for data,grid in ((lock,[(s,m,x) for s in VALID for x in LEVELS for m in ARMS]),
                      (final,[(s,m,winners[m]) for s in TEST for m in ARMS])):
        signatures = {}
        need(len(data["rows"])==len(grid),"controller count")
        results = {m:[] for m in ARMS}
        for r,(seed,m,x) in zip(data["rows"],grid):
            switch = m=="guardSwitch"
            need((r["seed"],r["method"],r["strength"])==(seed,m,x)
                 and r["config"]==7 and r["lr"]==.012
                 and r["step"]==(0 if switch else x) and r["aux"]==(x if switch else 0),
                 "controller grid")
            sig = r["initial"],r["order"]
            need(all(len(v)==64 for v in sig) and sig==signatures.setdefault(seed,sig),
                 "seed pairing")
            a = outcome(r, data is final, True)["avg"]
            results[m].append({k:a[k] for k in ("cv","ppl","nll","excess1.25","train","test")})
        for sig in signatures.values():
            need(not seen.intersection(sig),"seed reuse")
            seen.update(sig)
    means = {m:{k:mean(a[k] for a in rows) for k in rows[0]} for m,rows in results.items()}
    contrasts = {}
    for i,j in ((2,1),(1,0),(2,0),(3,0),(3,2)):
        left,right = ARMS[i], ARMS[j]
        pairs = list(zip(results[left],results[right]))
        cv = paired([a["cv"]-b["cv"] for a,b in pairs])
        ppl = paired([a["ppl"]/b["ppl"]-1 for a,b in pairs])
        equivalent = -.03<cv["low"] and cv["high"]<.03 and -.02<ppl["low"] and ppl["high"]<.02
        contrasts[left+"-"+right] = dict(cv=cv,ppl=ppl,equivalent=equivalent,
            promote=cv["high"]<-.03 and ppl["high"]<.02)
    return dict(winners=winners,scores=scores,seeds=results,means=means,contrasts=contrasts)


def nonneg(xs,n):
    return len(xs)==n and all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in xs)


def check_case(c,n,profile,choose_cut):
    rows = c["rows"]
    paths = schedules(n)
    need(set(rows)==set(paths)|{"native"} and sorted(c["order"])==sorted(rows),"LM paths")
    need(len(c["heads"])==4,"head count")
    mid = (n.bit_length()-1)//2
    cuts = {m:[] for m in ("fixed","trace","query")}
    fractions = []
    for head in c["heads"]:
        need(nonneg(head["trace"],n.bit_length()-1) and len(head["rises"])==16
             and len(head["fractions"])==16,"head profile")
        trace = choose_cut(profile(head["trace"]))
        for rises,fr in zip(head["rises"],head["fractions"]):
            need(nonneg(rises,n.bit_length()-1) and len(fr)==3 and
                 all(nonneg(z,2) and max(z)<=1 for z in fr),"query profile")
            cuts["fixed"].append(mid+1)
            cuts["trace"].append(trace)
            cuts["query"].append(choose_cut(profile(rises)))
            fractions.append(fr)
    for name,r in rows.items():
        need(nonneg(r["losses"],16),"LM losses")
        for field in (["full"] if name=="native" else ["full","build","calls"]):
            t = r[field]
            need(len(t)==2 and ids(*t) and min(t)>=0 and (field=="build" or min(t)>0),"timing")
        if name=="native":
            continue
        need(all(a+b<=f for a,b,f in zip(r["build"],r["calls"],r["full"])),"build inclusion")
        if name=="dense":
            continue
        m,k,gated = paths[name]
        need(ids(*r["cuts"]) and r["cuts"]==cuts[m],"learned cut")
        expected = []
        for z,d in zip(fractions,cuts[m]):
            key,value = z[d-mid+1]
            expected.append(not gated or (key>=.65 and value>=.8))
        need(len(r["use"])==64 and all(type(b) is bool for b in r["use"]) and
             r["use"]==expected,"gate coverage")
        strict = rows[m+str(k)]
        for metric in ("prefix","mse"):
            need(nonneg(r[metric],64),"attention errors")
            need(all(y==(v if ok else 0.) for y,v,ok in
                     zip(r[metric],strict[metric],expected)),"gate error")
        if not any(expected):
            need(r["losses"]==rows["dense"]["losses"],"dense fallback")
        if all(expected):
            need(r["losses"]==strict["losses"],"strict linkage")
        for other in ("fixed","trace","query"):
            alt = rows[other+str(k)]
            if not gated:
                for metric in ("prefix","mse"):
                    need(all(d!=e or x==y for d,e,x,y in
                         zip(r["cuts"],alt["cuts"],r[metric],alt[metric])),"equal cut errors")


def learned(data,folder,profile,choose_cut):
    need(data["release"]=="0.4.0","learned version")
    fits = data["results"]
    need([(a["n"],a["seed"]) for a in fits]==[(n,s) for n in (128,256) for s in (8101,8102)],
         "long fits")
    for a in fits:
        n,r = a["n"],a["fit"]
        need(ids(n,a["seed"],r["seed"],r["config"]) and r["method"]=="plain" and
             r["seed"]==a["seed"] and r["lr"]==.012 and r["config"]==7 and
             r["parameters"]==268128+48*(n+15-64) and len(r["losses"])==3 and
             nonneg(r["losses"],3) and [v[0] for v in r["trace"]]==[1,33,65,97,129,161,192]
             and all(ids(i) and math.isfinite(x) and x>0 for i,x in r["trace"]),"long fit")
        for key in ("train","test"):
            need(a[key]==sha256(chunks(folder,key,n)).hexdigest(),"long split")
        need([(c["layer"],c["chunk"]) for c in a["cases"]]==
             [(l,i) for l in (1,4) for i in range(24)],"chunk order")
        for c in a["cases"]:
            need(ids(c["layer"],c["chunk"]),"chunk ID")
            check_case(c,n,profile,choose_cut)
    result = {}
    for n in (128,256):
        for layer in (1,4):
            cases = [c["rows"] for a in fits if a["n"]==n for c in a["cases"] if c["layer"]==layer]
            panel,changes,choice = {},{},{}
            for name in ["native",*schedules(n)]:
                group = [r[name] for r in cases]
                loss = mean(mean(r["losses"]) for r in group)
                stats = dict(nll=loss,ppl=math.exp(loss),
                    delta=loss-mean(mean(r["dense"]["losses"]) for r in cases))
                stats["ms"] = [mean(r["full"][j] for r in group)/1e6 for j in range(2)]
                if name!="native":
                    for field in ("build","calls"):
                        stats[field] = [mean(r[field][j] for r in group)/64000 for j in range(2)]
                    stats["us"] = [a+b for a,b in zip(stats["build"],stats["calls"])]
                if name not in ("native","dense"):
                    for field in ("prefix","mse"):
                        stats[field] = mean(mean(r[field]) for r in group)
                    stats["accepted"] = sum(sum(r["use"]) for r in group)
                    stats["depths"] = {str(d):sum(r["cuts"].count(d) for r in group)
                                       for d in range(1,n.bit_length()-1)}
                    stats["quality"] = (stats["mse"]<=.01 and stats["delta"]<=.02 and
                                         stats["accepted"]>=1536)
                    stats["faster"] = all(x<y for x,y in zip(stats["ms"],panel["dense"]["ms"]))
                panel[name] = stats
            for k in (n//8,n//4):
                strict = [m+str(k) for m in ("fixed","trace","query")]
                options = [x for s in strict for x in (s,s+"g")]
                def best(seq,default):
                    return min(seq,default=default,key=lambda x:panel[x]["ms"][0])
                choice[str(k)] = dict(strict=best([s for s in strict if panel[s]["quality"]],"none"),
                    service=best([s for s in options if panel[s]["quality"] and panel[s]["faster"]],"dense"))
                for ref in strict[:2]:
                    group = {}
                    for field in ("mse","losses"):
                        diff = [mean(r[strict[2]][field])-mean(r[ref][field]) for r in cases]
                        group[field] = paired([(diff[i]+diff[i+24])/2 for i in range(24)])
                    group["disagree"] = sum(a!=b for r in cases for a,b in
                                          zip(r[strict[2]]["cuts"],r[ref]["cuts"]))
                    changes[ref] = group
            # Descriptive decomposition after applying the locked decision.
            diagnostic = {}
            mid = (n.bit_length()-1)//2
            chunks_here = [c for a in fits if a["n"]==n for c in a["cases"] if c["layer"]==layer]
            for m in ("fixed","trace","query"):
                short,long = m+str(n//8), m+str(n//4)
                fs = [c["heads"][i//16]["fractions"][i%16][cut-mid+1]
                      for c in chunks_here for i,cut in enumerate(c["rows"][short]["cuts"])]
                diagnostic[m] = dict(key=sum(x>=.65 for x,y in fs),value=sum(y>=.8 for x,y in fs),
                                     vmax=max(y for x,y in fs),
                                     online=[panel[z]["calls"][1] for z in ("dense",short,long)])
            result[str(n)+"/"+str(layer)] = dict(panel=panel,contrasts=changes,choice=choice,
                                                diagnostic=diagnostic)
    return result


def tables(extra):
    """Plain data rows for both manuscripts; insertion order fixed, not JSON order."""
    rows = {}
    def add(tag,*items):
        rows.setdefault(tag,[]).append(" & ".join(map(str,items))+r" \\")
    def fmt(x,p=5):
        return f"{x:.{p}f}"
    def pair(values,p=2):
        return "/".join(fmt(x,p) for x in values)
    labels = {"query":"Q","fixed":"F","trace":"T","dense":"D","native":"N"}
    for n in (128,256):
        for level in (1,4):
            key = str(n)+"/"+str(level)
            a = extra["A"][key]
            panel = a["panel"]
            d = panel["dense"]
            native = panel["native"]
            add("longbase",key,fmt(d["nll"]),fmt(d["ppl"],3),fmt(native["nll"]),
                pair(d["us"],1),pair(d["ms"]),pair(native["ms"]))
            for m in ("fixed","trace","query"):
                u = a["diagnostic"][m]
                add("diagnose",key,labels[m],u["key"],u["value"],fmt(u["vmax"],4),
                    *(fmt(x,2) for x in u["online"]))
            for k in (n//8,n//4):
                opts = a["choice"][str(k)]
                add("screen",key,k,opts["strict"],opts["service"])
                for m in ("fixed","trace","query"):
                    name = m+str(k)
                    r,g = panel[name],panel[name+"g"]
                    add("quality",key,k,labels[m],fmt(r["prefix"]),fmt(r["mse"]),
                        fmt(r["delta"]),fmt(r["ppl"],3),g["accepted"],fmt(g["mse"]),
                        fmt(g["delta"]),fmt(g["ppl"],3))
                    add("amort"+str(n),level,k,labels[m],pair(r["build"],1),pair(r["us"],1),
                        pair(r["ms"]),pair(g["build"],1),pair(g["us"],1),pair(g["ms"]))
                    if m!="query":
                        c = a["contrasts"][name]
                        add("depthpairs",key,k,labels[m],c["disagree"],
                            *(fmt(c[f][z],6 if f=="mse" else 5) for f in ("mse","losses")
                              for z in ("mean","low","high")))
    b = extra["B"]
    for i,x in enumerate(LEVELS):
        add("grid",x,*(fmt(b["scores"][arm][i],6) for arm in ARMS))
    for arm in ARMS:
        a = b["means"][arm]
        add("balanced",arm,b["winners"][arm],*(fmt(a[k]) for k in
            ("nll","ppl","cv","excess1.25")),fmt(a["train"],2),fmt(a["test"],2))
    for i,s in enumerate(TEST):
        add("newseeds",s,*(fmt(b["seeds"][m][i][v],4) for m in ARMS for v in ("ppl","cv")))
    for name in ("guardBias-onceBias","onceBias-flatTune","guardBias-flatTune",
                 "guardSwitch-flatTune","guardSwitch-guardBias"):
        for metric in ("cv","ppl"):
            r = b["contrasts"][name][metric]
            add("intervals",name,metric,*(fmt(r[k],5) for k in ("mean","low","high",
                                                 "median","lo","hi")),r["wins"],r["ties"])
    return {k:"\n".join(v) for k,v in rows.items()}
