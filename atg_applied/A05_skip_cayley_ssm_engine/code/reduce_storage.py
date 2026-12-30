"""Second reductions: representation, bounded attention, and forecast baselines."""
import math
import random
from itertools import product
from statistics import mean, quantiles
from reduce_a05 import NEW, check, interval

SEEDS = range(611,621)
LENGTHS = {64:16,128:32,256:64,512:16}
MODES = ("write","pack","read","rebuild","packed_read")


def storage(raw,old,row):
    base = {(r["seed"],r["load"],r["delay"],r["arrival"],r["arm"]):r for r in old["frontier"]}
    table = {}
    for z in raw["rows"]:
        s,n,t,p,f,d,c,a = (z[k] for k in "seed load delay arrival family width codec policy".split())
        m = (1288-32*d)//(65+{"raw":32,"index":1,"q8":8}[c])
        b = 32*d+m*{"raw":97,"index":66,"q8":73}[c]
        check(z["slots"]==m and b==z["bytes"]<=1288 and z["n"]==64*n,"slot cost")
        h = 64*min(n,m) if not t or (p=="early")== (a=="prefix") else 0
        check(z["hits"]==h and min(z["hit_sse"],z["miss_sse"])>=0 and
              abs(z["mse"]*z["n"]-z["hit_sse"]-z["miss_sse"])<1e-9,"lookup loss")
        check(z["hit_sse"]<=h*(8/254**2+1e-8 if c=="q8" else 0),"codec distortion")
        if d==0:
            check(abs(z["miss_sse"]-(z["n"]-h))<1.e-6*z["n"],"KV fallback")
        if f=="simplex" and c=="raw" and a!="fifo":
            ref = base[s,n,t,p,{0:"KV13",16:"H8",28:"H4",40:"D40"}[d]]
            check(abs(z["mse"]-ref["mse"])<2e-12 and h==ref["hits"],"physical replay")
        key = s,n,t,p,f,d,c,a
        check(key not in table,"duplicate storage")
        table[key] = z
    out = {}
    for n,t,p,f in product((16,24,48),(0,64,512),("early","late"),("simplex","sphere")):
        if not t and p=="late":
            continue
        alt = "index" if f=="simplex" else "q8"
        vals,report = {},{}
        for d,c,a in [(40,"raw","none"),*product((28,16,0),("raw",alt),("prefix","fifo"))]:
            rs = [table.pop((s,n,t,p,f,d,c,a)) for s in SEEDS]
            tag = "D40" if d==40 else ("P" if a=="prefix" else "F")+("R" if c=="raw" else "C")+str(d)
            vals[tag] = [z["mse"] for z in rs]
            report[tag] = dict(mse=mean(vals[tag]),bytes=rs[0]["bytes"],slots=rs[0]["slots"],
                               hits=rs[0]["hits"],n=rs[0]["n"],
                               hit_sse=mean(z["hit_sse"] for z in rs),miss_sse=mean(z["miss_sse"] for z in rs))
        paired = {}
        for a,u in vals.items():
            for b,v in vals.items():
                if a!=b and (b in ("D40","PC0","FC0","FR0") or (a[0]==b[0] and a[2:]==b[2:])):
                    paired[a+"-"+b] = interval([x-y for x,y in zip(u,v)])
        out[f"{f}/{n}/{t}/{p}"] = dict(arms=report,paired=paired)
        if f=="simplex":
            cols = ["FR28","FR16","FR0","PC28","PC16","PC0","FC28","FC16","FC0"]
        else:
            active = "P" if p=="early" else "F"
            cols = ["D40"]+[active+c+str(d) for c in "RC" for d in (28,16,0)]
        row(f,n,t,p[0].upper(),*["%.5f"%report[k]["mse"] for k in cols])
    check(not table,"extra storage rows")
    return out


def profiles(data,runs,grid,row):
    by = grid(data["profiles"],"seed length",NEW,LENGTHS)
    out = {}
    for t,n in LENGTHS.items():
        times = {m:[] for m in MODES}
        peak = {}
        for s in NEW:
            q = by[s,t]
            check(q["checkpoint"]==runs[s,"Full"]["checkpoint"] and set(q["peak"])==set(MODES),"profile")
            for m in MODES:
                peak[m] = max(peak.get(m,0),q["peak"][m])
                check(q["peak"][m]>=dict(write=97*(t-n),pack=994,read=n*8*4,
                      rebuild=97*(t-n),packed_read=97*(t-n)+n*8*4)[m],"peak bytes")
            ts = grid(q["times"],"rep mode",range(9),MODES)
            g = random.Random(451000+s+t*100)
            for rep in range(-2,9):
                order = list(MODES)
                g.shuffle(order)
                if rep<0:
                    continue
                for index,m in enumerate(order):
                    z = ts[rep,m]
                    check(z["order"]==index and z["calls"]==10 and z["ns"]>0,"timing schedule")
                    times[m].append(z["ns"]/10000)
        quart = {k:quantiles(v,n=4,method="inclusive") for k,v in times.items()}
        out[str(t)] = dict(us=quart,peak=peak)
        row("resources",t,97*(t-n),*[f"{quart[k][1]:.1f}" for k in MODES],
            *[peak[k] for k in MODES[2:]])
    return out


def packed(data,old,grid,row):
    arms = ("Full","KV13","All","Mute","Decay","Freeze")
    trained = {(r["seed"],r["arm"]):r for r in old["runs"]}
    runs = grid(data["runs"],"seed arm",NEW,arms)
    check(all(r==trained[k] for k,r in runs.items()) and data["cpu"]==old["cpu"],"trained weights")
    base = {(z["seed"],z["arm"],z["length"]):z for z in old["D"]}
    out = {"profiles":profiles(data,runs,grid,row)}
    check(len(data["rows"])==264,"packed rows")
    for fill in (False,True):
        subset = [z for z in data["rows"] if z["fill"] is fill]
        names = arms[1:] if fill else arms
        tab = grid(subset,"seed arm length",NEW,names,LENGTHS)
        for a in names:
            hybrid = a not in ("Full","KV13")
            cap = (387 if fill else 8) if hybrid else (13 if a=="KV13" and not fill else 496)
            nb = 512*hybrid+2*cap+2
            cols = []
            for t,n in LENGTHS.items():
                rs = [tab[s,a,t] for s in NEW]
                for z in rs:
                    ref = base[z["seed"],a,t]
                    check(z["bytes"]==nb<=1288 and z["kept"]==min(t-n,cap) and z["n"]==128*n
                          and z["logits"]==2*8*128*n and z["changed"]==ref["changed"]
                          and 0<=z["both"]<=z["changed"] and 0<=z["correct"]<=128*n,"bank")
                    if not fill:
                        check(z["diff"]==[[0,0.],[0,0.]] and abs(z["nll"]-ref["nll"])<1.e-8
                              and z["correct"]==ref["correct"] and z["both"]==ref["both"],"packed equality")
                nll = mean(z["nll"] for z in rs)/(128*n)
                acc = 100*mean(z["correct"] for z in rs)/(128*n)
                out[("fill/" if fill else "same/")+a+"/"+str(t)] = dict(
                    nll=nll,acc=acc,bytes=nb,both=sum(z["both"] for z in rs),
                    correct=sum(z["correct"] for z in rs),logits=sum(z["logits"] for z in rs),
                    delta=interval([(z["nll"]-base[z["seed"],a,t]["nll"])/(128*n) for z in rs]))
                cols.extend([f"{nll:.3f}",f"{acc:.1f}"])
            if fill or a=="Full":
                row("expanded",a,nb,*cols)
    return out


def sensitivity(data,row):
    """Paired means: keep the same episodes under each decision rule."""
    samples = {s:[] for s in range(901,911)}
    by = {(z["seed"],z["load"],z["slots"],z["regime"],z["policy"],z["delay"]):z
          for z in data["forecast"]}
    for (s,n,m,r,p,t),z in by.items():
        check(len(z["plugin"])==64 and z["plugin"]==by[s,n,m,"fresh" if r=="drift" else r,p,t]["plugin"],
              "mean transport")
        if r=="drift":
            continue
        for j,(f,u,a,b,c) in enumerate(zip(z["freeze"],z["mute"],z["pred"],z["plugin"],z["myopic"])):
            avg = mean(by[s,n,m,r,p,k]["pred"][j] for k in (4,12,24))
            gap = u-f
            samples[s].append((n-m,f,gap,*(gap if v<0 else 0. for v in (c,b,avg,a)),
                               (a<0)!=(b<0)))
    def ci(fn):
        return interval([mean(fn(*v) for v in vs) for vs in samples.values()])
    out = dict(reads=sum(z[0] for vs in samples.values() for z in vs),
               disagree=sum(z[7] for vs in samples.values() for z in vs),
               freeze=ci(lambda *x:x[1]),micro=interval([sum(z[0]*z[6] for z in vs)/sum(z[0] for z in vs)
                                                       for vs in samples.values()]))
    for label,idx in (("Mute",2),("Myopic",3),("Mean product",4),("Mixture",5),("Exact",6)):
        diff = ci(lambda *x:x[idx])
        inc = ci(lambda *x:x[6]-x[idx])
        out[label] = [diff,inc]
        row("baselines",label,*["%+.6f"%x for x in diff+inc])
    return out


def additional(raw,grid):
    blocks = {}
    def row(k,*args):
        blocks.setdefault(k,[]).append(" & ".join(map(str,args))+r" \\")
    metrics = dict(storage=storage(raw["storage"],raw["interventions"],row),
                   packed=packed(raw["packed"],raw["learned"],grid,row),
                   sensitivity=sensitivity(raw["horizon"],row))
    return metrics,{k:"\n".join(v) for k,v in blocks.items()}
