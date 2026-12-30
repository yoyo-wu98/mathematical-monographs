"""Independent reduction of seed rows and forecasting trials, stdlib only."""
import math
from statistics import mean, median, stdev, quantiles
from itertools import product

PLAN = ("Local","KV13","D40","All","Mute","Decay","Freeze","Full")
DIMS = ("Frame","Sphere","Token","Synthetic-Zipf-KV")
A = ("GLA","GDN","AllD","AllC","SkipD","SkipC")
S = (17,41,83)
NEW = tuple(range(307,313))


def check(ok,key):
    if not ok:
        raise ValueError(key)


def interval(d):
    t = {3:4.30265273,6:2.57058184,10:2.26215716}[len(d)]
    h = t*stdev(d)/math.sqrt(len(d))
    return [mean(d),mean(d)-h,mean(d)+h]


def reduce(x,i,h,l,grid):
    blocks,metrics = {},{}
    def row(key,*v):
        blocks.setdefault(key,[]).append(" & ".join(map(str,v))+r" \\")
    def avg(rows,k):
        return mean(z[k] for z in rows)
    def fmt(d):
        return ["%.4f"%u for u in d]
    seeds = S+(109,127,151,179,197,223,251)
    def armset(kind):
        return ("All","Mute","Decay","Freeze","HalfAll","HalfFreeze")+(("Adjacent",) if kind=="cayley" else ())
    check(len(i["controls"])==520,"edits")
    aa = {(z["design"],z["seed"],z["arm"]):z for z in x["A"]}
    for kind,letter in (("delta","D"),("cayley","C")):
        ed = grid([z for z in i["controls"] if z["kind"]==kind],"design seed edit",DIMS,seeds,armset(kind))
        for d in DIMS:
            means = {}
            for edit in armset(kind):
                rs = [ed[d,s,edit] for s in seeds]
                for z in rs:
                    check(len(z["episodes"])==64 and abs(mean(z["episodes"])-z["raw"])<1e-8,"episode")
                    ref = aa[d,z["seed"],("All" if edit=="All" else "Skip")+letter]
                    check(z["hits"]==ref["hits"],"paired hits")
                    if edit in ("All","Freeze"):
                        check(abs(ref["mse"]-z["mse"])<1e-6 and
                              abs(ref["raw_mse"]-z["raw"])<1e-6,"frozen replay")
                means[edit] = avg(rs,"raw")
            for k in ("raw","mse"):
                u = [ed[d,s,"Mute"][k]-ed[d,s,"Freeze"][k] for s in seeds]
                metrics["mute/"+letter+"/"+d+"/"+k] = [interval(u),sum(v>0 for v in u)]
            rev = sum(a<b for s in seeds for a,b in zip(ed[d,s,"Mute"]["episodes"],ed[d,s,"Freeze"]["episodes"]))
            row("edits",d.split("-")[-2] if "-" in d else d,letter,*fmt(means.values()),
                *([] if letter=="C" else ["---"]),rev)
    for d in DIMS+("B",):
        kv = grid([r for r in i["kv"] if r["design"]==d],"seed m",S if d=="B" else seeds,(8,13))
        for m in (8,13):
            rs = [z for (_,j),z in kv.items() if j==m]
            for z in rs:
                check(z["correct"]==z["hits"]+z["miss_correct"] and
                      abs(z["mse"]+z["hits"]/z["n"]-1)<1.e-6,"KV loss")
            metrics[f"KV/{d}/{m}"] = [sum(z["hits"] for z in rs),sum(z["correct"] for z in rs),avg(rs,"mse")]
    alloc = {"D40":(0,1280),"H4":(4,1284),"H8":(8,1288),"KV13":(13,1261)}
    fr = grid(i["frontier"],"seed load delay arrival arm",range(611,621),(16,24,48),
              (0,64,512),("early","late"),alloc)
    for n,t,arr in product((16,24,48),(0,64,512),("early","late")):
        allr = {}
        for arm,(m,nb) in alloc.items():
            rs = [fr[s,n,t,arr,arm] for s in range(611,621)]
            hits = 0 if arr=="late" and t else 64*m
            for z in rs:
                check(z["bytes"]==nb and z["n"]==64*n and z["hits"]==hits and
                      z["miss_correct"]==z["correct"]-hits and
                      z["common_n"]==64*n-(832 if hits or not t or arr=="early" else 0),"budget")
            allr[arm] = dict(mse=avg(rs,"mse"),coverage=hits/(64*n),miss=avg(rs,"mse")*64*n/(64*n-hits),
                             common=avg(rs,"common"),acc=avg(rs,"correct")/(64*n),
                             miss_acc=avg(rs,"miss_correct")/(64*n-hits),
                             common_acc=avg(rs,"common_correct")/avg(rs,"common_n"))
        key = f"front/{n}/{t}/{arr}"
        metrics[key] = allr
        for arm in ("D40","KV13"):
            metrics[key+"/"+arm] = interval([fr[s,n,t,arr,"H8"]["mse"]-fr[s,n,t,arr,arm]["mse"]
                                            for s in range(611,621)])
        if arr=="early" or t:
            row("budget",n,t,"E" if arr=="early" else "L",*fmt(u["mse"] for u in allr.values()),
                *fmt(allr[a]["common"] for a in ("D40","H8")), "%.1f"%(100*allr["H8"]["miss_acc"]))
    for data,base,times in ((i,611,(0,12)),(h,901,(4,12,24))):
        reg = ("fresh","repeat","drift")
        pol = ("prefix","random")
        runs = range(base,base+10)
        fs = grid(data["forecast"],"seed load slots regime policy delay",runs,(18,36),(3,9),reg,pol,times)
        for (s,n,m,r,p,t),z in fs.items():
            check(all(len(z[k])==64 for k in ("pred","mute","freeze")),"trial count")
            check(z["pred"]==fs[s,n,m,"fresh" if r=="drift" else r,p,t if base==901 else 0]["pred"],"forecast causality")
            if t==0 and r!="drift":
                check(max(abs(a-b+c) for a,b,c in zip(z["pred"],z["mute"],z["freeze"]))<1e-10,"moments")
        def summary(select):
            pairs = [(a,b-c,u,z["seed"]) for z in fs.values() if select(z)
                     for a,b,c,u in zip(z["pred"],z["mute"],z["freeze"],z.get("myopic",z["pred"]))]
            check(len(pairs)%640==0,"replicates")
            byseed = [[(a,b,u) for a,b,u,j in pairs if j==s] for s in runs]
            def ci(fn):
                return interval([mean(fn(*x) for x in rows) for rows in byseed])
            return dict(n=len(pairs),actual=mean(b for a,b,u,s in pairs),pred=mean(a for a,b,u,s in pairs),
                        positive=sum(b>0 for a,b,u,s in pairs),ok=sum((a>=0)==(b>=0) for a,b,u,s in pairs),
                        vsFreeze=ci(lambda a,b,u:b if a<0 else 0.),
                        vsMute=ci(lambda a,b,u:-b if a>=0 else 0.),
                        myopic=ci(lambda a,b,u:b if u<0 else 0.),
                        regret=ci(lambda a,b,u:max(0.,b) if a<0 else max(0.,-b)))
        for r,t in product(reg,times):
            v = summary(lambda z:z["regime"]==r and z["delay"]==t)
            metrics[f"risk/{base}/{r}/{t}"] = v
            if t:
                row("risk","M" if base==611 else "H",r,t,v["positive"],v["ok"],
                    *["%+.5f"%q for q in (v["pred"],v["actual"],v["vsFreeze"][0],v["vsMute"][0])])
        if base==901:
            metrics["primary"] = summary(lambda z:z["regime"]!="drift")
            for p in pol:
                metrics[p] = summary(lambda z:z["regime"]!="drift" and z["policy"]==p)
    for z in grid(i["impulse"],"a beta w age",(.9,1.),(0.,.75),(0.,.1),(1,8,32)).values():
        a,b,w,r = [z[k] for k in ("a","beta","w","age")]
        t = 2*math.atan(w)
        c,s = math.cos(t),math.sin(t)
        u,v = 1.,0.
        for _ in range(r):
            u,v = a*(1-b)*(c*u-s*v),a*(s*u+c*v)
        check(abs(z["fixed"]-u)<1.e-11 and abs(z["aligned"]-u*math.cos(r*t)-v*math.sin(r*t))<1.e-11,"impulse")
    check(len(i["precision"])==28,"precision grid")
    for z in i["precision"]:
        if z["kind"]=="delta":
            check(abs(z["reference"]-z["steps"]*math.log10(.45))<1e-8,"direct product")
        if z["chunk"]==1:
            check(abs(z["reference"]-z["panel"])<1.e-5,"serial log")
        if z["steps"]==64 and z["chunk"] in (1,64):
            row("precision",z["kind"],z["bits"],z["chunk"],"%.5f"%z["reference"],"%.5f"%z["panel"])
    lm = grid(x["C"]+x["local"],"seed arm length",S,(*A,"Bigram"),(128,256,512,1024,2048))
    en = grid(l["E"],"seed arm",S,(*A,"Bigram"))
    for (s,a,t),z in lm.items():
        check(z["tokens"]==32*t and z["n"]==256 and z["changed"]==lm[s,"Bigram",t]["changed"]
              and 0<=z["both"]<=z["changed"]<=32 and
              abs(z["nll"]-z["answer"]-z["other"]-z["filler"])<z["tokens"]*1e-6,"split C")
    for a in (*A,"Bigram"):
        for t in (128,256,512,1024,2048):
            rs = [lm[s,a,t] for s in S]
            metrics[f"C/{a}/{t}"] = [math.exp(avg(rs,"nll")/(32*t)),avg(rs,"answer")/256,
                avg(rs,"filler")/(32*(t-56)),avg(rs,"other")/1536,avg(rs,"shift")/avg(rs,"changed"),
                sum(r["both"] for r in rs),sum(r["changed"] for r in rs),sum(r["correct"] for r in rs)]
        e = [en[s,a] for s in S]
        check(all(z["n"]==159*128 and (a=="Bigram" or len(z["losses"])==160) for z in e),"chronology")
        vals = metrics[f"C/{a}/2048"]
        ce = interval([(lm[s,a,2048]["answer"]-lm[s,"SkipD",2048]["answer"])/256 for s in S])
        ee = interval([(en[s,a]["nll"]-en[s,"SkipD"]["nll"])/en[s,a]["n"] for s in S])
        metrics["contrasts/"+a] = [ce,ee]
        row("split",a,*fmt(vals[:5]),vals[5],vals[7],"%.4f"%(avg(e,"nll")/avg(e,"n")))
        row("paired",a,*fmt(ce+ee))
    dr = grid(l["D"],"seed arm length",NEW,PLAN,(64,128,256,512))
    runs = grid(l["runs"],"seed arm",NEW,PLAN)
    for a in PLAN:
        vals = []
        swaps = []
        for t,n in ((64,16),(128,32),(256,64),(512,16)):
            rs = [dr[s,a,t] for s in NEW]
            nb = dict(zip(PLAN,(0,1261,1280,1288,1288,1288,1288,(t-n)*97)))[a]
            for z in rs:
                check(z["n"]==128*n and 0<=z["correct"]<=128*n and z["bytes"]==nb and
                      len(runs[z["seed"],a]["losses"])==160 and abs(z["nll"]-z["rest"]-z["pinned"])<1.e-8
                      and z["changed"]==dr[z["seed"],"Local",t]["changed"] and
                      0<=z["both"]<=z["changed"]<=128,"D")
            loss = avg(rs,"nll")/(128*n)
            ci = interval([(dr[s,a,t]["nll"]-dr[s,"Freeze",t]["nll"])/(128*n) for s in NEW])
            acc = 100*avg(rs,"correct")/(128*n)
            shift = avg(rs,"shift")/avg(rs,"changed")
            both = 100*avg(rs,"both")/avg(rs,"changed")
            metrics[f"D/{a}/{t}"] = dict(interval=ci,answer=loss,acc=acc,both=both,shift=shift,
                changed=sum(z["changed"] for z in rs),rest=avg(rs,"rest")/(128*(n-8)))
            vals.extend(["%.3f"%loss,"%.1f"%acc])
            swaps.append("%.1f"%both)
        row("dense",a,*vals)
        r = metrics[f"D/{a}/128"]
        row("swap",a,*swaps,"%.2f"%r["shift"],"%.3f"%r["rest"],*fmt(r["interval"]))
    for data,ss,arms,tag in ((x,S,A,"C"),(l,NEW,PLAN,"D")):
        check(data["cpu"]=="Apple M4 Pro","host")
        ts = grid(data["inter"],"seed rep arm mode",ss,range(7),arms,("step","prefill","batch"))
        weights = grid(data["runs"],"seed arm",ss,arms)
        for s,j in product(ss,range(7)):
            check(sorted(z["order"] for z in ts.values() if z["seed"]==s and z["rep"]==j)
                  ==list(range(3*len(arms))),"run order")
        for a in arms:
            out = []
            for mode in ("step","prefill","batch"):
                rs = [z for z in ts.values() if z["arm"]==a and z["mode"]==mode]
                check(all(z["events"]==(1024 if mode=="batch" else 128) and z["ns"]>0 and
                          weights[z["seed"],a]["checkpoint"]==z["checkpoint"] for z in rs),"clock")
                times = [z["ns"]/1.e6/z["events"] for z in rs]
                lo,med,hi = quantiles(times,n=4,method="inclusive")
                metrics[tag+"/clock/"+a+"/"+mode] = [lo,med,hi,1000/med]
                out.extend(["%.4f"%v for v in ([lo,med,hi] if mode=="step" else [med])])
                if mode!="prefill":
                    out.append("%.0f"%(1000/med))
            row("clock",tag,a,*out)
    return metrics,{k:"\n".join(v) for k,v in blocks.items()}
