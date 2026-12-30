"""Numerical and standard-library checks for the separate open study."""
import base64
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import fmean as mean, median, stdev
import sys
import struct
import random
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"benchmarks" if (HERE/"benchmarks/open_plan.py").exists() else HERE))
from serial_cost import plan as serial_plan
from open_plan import TEST, FILES, design, select, eta_decay

O = "code/benchmarks/open/"
WHEEL = "code/geom_stabilizer-0.3.0-py3-none-any.whl"
PINS = ["e498dad1263de8fcdbcacce3aec78e04a539861f570166f318ee24377994815a",
        "211a8be4ca344dc2e5dd4d73e91bf07136bad23d6494d6a6fd919311afc9ace5",
        "d431c562f7e2168866f1765f468df9e76a1620146eaa1912a61daf141257c2b4"]

def need(ok, label):
    if not ok:
        raise ValueError("open: "+label)

def envelope(z):
    """Check normalized central and local headers, including hidden fields."""
    need(not z.comment and z.testzip() is None,"archive comment/CRC")
    offset = 0
    for m in z.infolist():
        need(m.date_time==(2000,1,1,0,0,0) and m.create_system==3 and
             not m.comment and not m.extra and m.external_attr>>16==0o100644
             and m.header_offset==offset and not m.flag_bits,"archive member metadata")
        z.fp.seek(offset)
        sig,ver,flag,method,tm,dt,crc,size,raw,n,e = struct.unpack("<4s5H3I2H",z.fp.read(30))
        need(sig==b"PK\x03\x04" and not flag and method==m.compress_type==zipfile.ZIP_DEFLATED
             and (tm,dt)==(0,10273) and (crc,size,raw)==(m.CRC,m.compress_size,m.file_size)
             and not e and z.fp.read(n)==m.filename.encode("ascii"),"archive local header")
        offset += 30+n+size
    need(offset==z.start_dir,"archive offsets")
    z.fp.seek(-22,2)
    sig,disk,start,a,b,size,at,comment = struct.unpack("<4s4H2IH",z.fp.read(22))
    need(sig==b"PK\x05\x06" and not (disk or start or comment) and a==b==len(z.infolist())
         and at==offset and at+size+22==z.fp.tell(),"archive trailer")


def wheel(path):
    with zipfile.ZipFile(path(WHEEL)) as z:
        envelope(z)
        names = z.namelist()
        info = "geom_stabilizer-0.3.0.dist-info/"
        modules = ["geom_stabilizer/"+s+".py" for s in
                   ("__init__","attention_guard","depth_polar","eos_damping","telemetry")]
        need(sorted(names)==sorted(modules+[info+s for s in ("WHEEL","METADATA","RECORD")]),"wheel members")
        metadata = z.read(info+"METADATA").decode("ascii").splitlines()
        need([s for s in metadata if s.startswith(("Name:", "Version:"))]==
             ["Name: geom-stabilizer","Version: 0.3.0"] and
             not any(s.lower().startswith(("author","maintainer")) for s in metadata),"wheel metadata")
        need(b"Tag: py3-none-any\n" in z.read(info+"WHEEL"),"wheel tag")
        for name in modules:
            need(z.read(name)==path("code/"+name).read_bytes(),"wheel source")
        rows = list(csv.reader(io.StringIO(z.read(info+"RECORD").decode())))
        need(sorted(x[0] for x in rows)==sorted(names),"wheel RECORD")
        for name,digest,size in rows:
            data = z.read(name)
            need(z.getinfo(name).date_time==(2000,1,1,0,0,0),"wheel date")
            if name==info+"RECORD":
                need(not digest and not size,"wheel self RECORD")
            else:
                code = base64.urlsafe_b64encode(sha256(data).digest()).decode().strip("=")
                need((digest,size)==("sha256="+code,str(len(data))),"wheel digest")

def regimes(xs):
    return [sum(x<=.08 for x in xs),sum(.08<x<.10 for x in xs),sum(x>=.10 for x in xs)]

def clock_valid(c):
    points = c["cumulative"]
    return (len(points)==8 and c["train"]==points[-1] and 0<c["cold8"]<points[0]
            and all(y>x for x,y in zip(points,points[1:]))
            and all(math.isfinite(x) and x>=0 for key,x in c.items() if key!="cumulative")
            and c["rss_mib"]>0 and c["wall"]>=sum(c[n] for n in ("setup","train","eval","probe","transport"))
            and c["cross"]+c["same"]<c["train"])


def audit(path):
    for name,pin in zip(FILES,PINS):
        need(sha256(path(O+name).read_bytes()).hexdigest()==pin,name)
    def rows(file):
        return list(map(json.loads,path(O+file).read_text().splitlines()))
    dev,hh = rows("dev.jsonl"),rows("test.jsonl")
    rates = select(dev)
    for records,grid in ((dev,design()),(hh,design(rates))):
        order = list(grid)
        random.Random(2741).shuffle(order)
        need([tuple(r["spec"]) for r in records]==order,"shuffled grid")
    need(rates==json.loads(path(O+"selection.json").read_bytes()),"selection")
    need(sorted(tuple(r["spec"]) for r in hh)==sorted(design(rates)),"test grid")
    init, windows, probes, spans, first = {},{},{},{},{}
    for r in dev+hh:
        json.dumps(r,allow_nan=False)
        k,a,x,s = spec = r["spec"]
        depth = 12 if k=="D" and a!="Ref" else 6
        need(r["status"]=="ok" and r["threads"]==[1,1] and r["device"]=="cpu" and
             r["torch"]=="2.16.0" and r["deterministic"],"fit status")
        need(r["width"]==48 and r["params"]==24672+18624*depth+12*(k=="A"),"capacity")
        for db,key,field in [(init,(depth,s),"init"),(windows,s,"windows"),(probes,s,"probe_id")]:
            need(db.setdefault(key,r[field])==r[field],"pairing "+field)
        roles = {"val","test","oz"} if s in TEST else {"val"}
        need(set(r["spans"])==roles,"span roles")
        for role,d in r["spans"].items():
            need(spans.setdefault(role,d)==d,"span mismatch")
        need(len(r["curve"])==len(r["probe"])==8 and len(r["train"])==512,"horizon")
        for pt in r["curve"]:
            need(set(pt)&{"val","test","oz"}==roles and all(pt[t]>0 for t in roles),"score routing")
            if "train_gate" in pt:
                need(sum(pt["train_gate"])==756,"training gate")
            if k=="A" and s in TEST:
                for t in ("test","oz"):
                    need(0<=pt[t+"_count"]<=6144 and 0<pt[t+"_mass"]<=1,"attention")
        eta,wd = eta_decay(spec)
        need((r["eta"],r["decay"])==(eta,wd),"update")
        if k=="D":
            need(min(r["transport"])>0,"transport")
        if a in ("Fold","MidFold","Fold1") and s in TEST:
            need(sum(r["gates"])==768 and r["chunk_error"]<1e-4,"chunk")
        c = r["cost"]
        need(clock_valid(c),"resources")
        active = k=="E" and a!="Raw"
        need(len(r["controller"])==512*active,"controller length")
        if active:
            start = r["controller"][0][:2]
            need(start[0]==start[1] and first.setdefault(s,start)==start,"bootstrap")
            for j,(same,cross,lam,tau) in enumerate(r["controller"]):
                m = same if a.startswith("Same") else cross
                ema = m if not j else ema+.05*(m-ema)
                t = 1. if a.endswith("Full") else min(1.,max(0.,(eta*ema-.08)/.02))
                want = 1.1*eta*ema/(2-.01*eta)*t*t*(3-2*t)
                need(min(same,cross)>=0 and math.isclose(ema,lam,rel_tol=1e-10)
                     and math.isclose(want,tau,rel_tol=1e-9,abs_tol=1e-12),"factorial EMA/tau")
    need(len(set(spans.values()))==3,"split independence")
    by = {tuple(r["spec"]):r for r in hh}
    for (k,a,x,s),r in by.items():
        if a.endswith("Gate"):
            full = by[k,a[:-4]+"Full",x,s]
            if all(x*v[2]>=.1 for v in r["controller"]):
                need(full["train"]==r["train"] and full["final"]==r["final"],"saturation identity")
            if all(x*v[2]<=.08 for v in r["controller"]) and (k,"Raw",x,s) in by:
                need(by[k,"Raw",x,s]["final"]==r["final"],"inactive identity")
    for s in TEST:
        fold = by["A","Fold",rates["A"],s]
        hard = by["A","Hard",rates["A"],s]
        need(all(z["train_gate"]==[0,0,756] for z in fold["curve"]) and fold["gates"]==[0,0,768]
             and hard["train"]==fold["train"] and hard["final"]==fold["final"],"hard/fold exposure")
    return dev,by,rates

def numeric(path,t):
    import open_fit as f
    dev,by,rates = audit(path)
    samples = {}
    prev = f.b.WIDTH
    try:
        for r in dev+list(by.values()):
            s = r["spec"][-1]
            if s not in samples:
                train,spans = f.inputs(s in TEST)
                windows = f.b.batches(train,64,512,s)
                probe = f.b.batches(train,64,1,s+98765)
                samples[s] = (f.digest(windows),f.digest(probe),{k:f.digest([v]) for k,v in spans.items()})
            need(samples[s]==(r["windows"],r["probe_id"],r["spans"]),"input reconstruction")
            model,_,_ = f.make(r["spec"])
            need(f.digest(model.parameters())==r["full_init"] and f.digest(model.matrices())==r["init"],"init")
        for key in (("A","Fold",rates["A"],TEST[0]),("D","RMS",rates["D"],TEST[0]),
                    ("E","SameGate",.64,TEST[0])):
            r = f.fit(key,steps=2)
            need(r["train"]==by[key]["train"][:2] and r["controller"]==by[key]["controller"][:2],
                 "two-step prefix")
        print("Open: rebuilt all inputs, probes, initial states and three two-step prefixes.")
    finally:
        f.b.WIDTH = prev

def report(path):
    dev,by,rates = audit(path)
    repeats = list(map(json.loads,path(O+"serial.jsonl").read_text().splitlines()))
    need(sorted(tuple(r["spec"]) for r in repeats)==sorted(serial_plan(rates)),"serial panel")
    serial = {}
    for r in repeats:
        key = tuple(r["spec"])
        c = r["cost"]
        need(r["match"] is True and by[key]["final"]==r["final"],"serial replay")
        need(c["process"]>0 and clock_valid(c),"serial cost")
        serial[key] = dict(by[key],cost=c)
    blocks,summary = {},{}
    def add(name,*cells):
        blocks.setdefault(name,[]).append(" & ".join(map(str,cells))+r" \\")
    def triple(k,a,x):
        return [by[k,a,x,s] for s in TEST]
    def affordable(r,grid):
        k,a,x,s = r["spec"]
        if a=="Ref":
            return 7
        cap = min(v["cost"]["train"] for (m,b,lr,seed),v in grid.items() if m==k and seed==s and b!="Ref")
        return max((i for i,t in enumerate(r["cost"]["cumulative"]) if t<=cap),default=-1)
    def outcomes(runs,grid):
        result = []
        for r in runs:
            i = affordable(r,grid)
            result.append(dict(steps=(i+1)*64,elapsed=r["cost"]["cumulative"][i] if i>=0 else 0,
                               scores=r["curve"][i] if i>=0 else None))
        return result
    def pretty(x):
        return f"{x:.4f}"
    for k,a,x,seed in design(rates):
        if seed!=TEST[0]:
            continue
        runs = triple(k,a,x)
        def avg(fn):
            return mean(fn(r) for r in runs)
        def ms(field):
            return avg(lambda r:r["cost"][field])*1000
        ctrl = dict(A="Q1" if a.endswith("1") else "MidNone" if a.startswith("Mid") else "Q8",
                    D="Muon",E=a.replace("Gate","Full") if a.endswith("Gate") else "Raw")[k]
        ref = triple(k,ctrl,rates[k] if ctrl=="Raw" else x)
        score = [r["curve"][-1]["test"] for r in runs]
        delta = [v-q["curve"][-1]["test"] for v,q in zip(score,ref)]
        oz = avg(lambda r:r["curve"][-1]["oz"])
        prefixes = [affordable(r,by) for r in runs]
        same = [r["curve"][i]["test"] if i>=0 else None for r,i in zip(runs,prefixes)]
        matched = pretty(mean(same)) if None not in same and a!="Ref" else "--"
        hits = [(r["cost"]["cumulative"][i],(i+1)*16384) for r in runs
                for i in [next((i for i,v in enumerate(r["curve"]) if v["val"]<=2.60),-1)] if i>=0]
        resp = dict(test=score,oz=oz,control=ctrl,deltas=delta,sd=stdev(delta),hits=hits,
                    matched=same,updates=[(i+1)*64 for i in prefixes],drift=avg(lambda r:r["drift"]))
        resp["budget_detail"] = outcomes(runs,by) if a!="Ref" else []
        resp["oz_values"] = [r["curve"][-1]["oz"] for r in runs]
        resp["mean_train_seconds"] = ms("train")/1000
        summary[f"{k}/{a}/{x}"] = resp
        common = (pretty(mean(score)),f"{mean(delta):+.4f}",pretty(stdev(delta)),pretty(oz))
        tail = (f"{ms('train')/1000:.2f}",matched)
        if k=="A":
            counts = [sum(r["curve"][-1][role+"_count"] for r in runs) for role in ("test","oz")]
            resp.update(counts=counts,observed_ms=ms("observed"),plain_ms=ms("plain"))
            add("openA",a,*common,*counts,*tail)
        if k=="D":
            tr = avg(lambda r:math.sqrt(r["transport"][1]))
            ratio = avg(lambda r:r["transport"][1]/r["transport"][0])
            resp.update(transport=tr,ratio=ratio)
            add("openD",a,*common,f"{resp['drift']:.2f}",f"{tr:.3f}",f"{ratio:.2f}",*tail)
        if k=="E":
            occ = regimes([x*v[2] for r in runs for v in r["controller"]])
            resp.update(occupancy=occ)
            add("openE",x,a,*common,"/".join(map(str,occ)) if a!="Raw" else "--",*tail)
        if (k,a,x,seed) in serial:
            runs = [serial[k,a,x,s] for s in TEST]
            budgets = outcomes(runs,serial)
            resp["serial"] = budgets
            resp["serial_train"] = ms("train")/1000
            budgets_ce = [o["scores"]["test"] for o in budgets if o["scores"] is not None]
            cap = pretty(mean(budgets_ce)) if len(budgets_ce)==3 else "--"
            hits = [(r["cost"]["cumulative"][i],(i+1)*16384) for r in runs
                    for i in [next((i for i,v in enumerate(r["curve"]) if v["val"]<=2.60),-1)] if i>=0]
            resp["serial_hits"] = hits
            warm = (ms("train")-ms("cold8"))/504
            hit = f"{mean(v[0] for v in hits):.2f}" if hits else "--"
            targets = f"{mean(v[1] for v in hits)/1024:.1f}" if hits else "--"
            add("cost",a if k!="E" else f"{a} {x}",f"{warm:.2f}",round(256000/warm),
                f"{ms('wall')/1000:.2f}",round(max(r["cost"]["rss_mib"] for r in runs)),len(hits),hit,targets,
                f"{ms('probe')/8:.1f}",f"{ms('eval')/8000:.2f}",cap)
    # Do not count the excluded depth reference as censored. Each eligible
    # row needs all three seeds; no interpolation or extrapolation.
    eligible = [r for r in summary.values() if r["budget_detail"]]
    serial_rows = [r["serial"] for r in eligible if "serial" in r]
    coverage = dict(eligible_rows=len(eligible), runs=sum(len(r["updates"]) for r in eligible),
                    censored_rows=sum(0 in r["updates"] for r in eligible),
                    missing=sum(r["updates"].count(0) for r in eligible),
                    serial_rows=len(serial_rows),serial_missing=sum(o["steps"]==0 for row in serial_rows for o in row))
    need(tuple(coverage.values())==(32,96,15,20,10,0),"budget coverage")
    inference = {}
    for arm in ("Fold","Q8"):
        medians = [serial["A",arm,rates["A"],s]["cost"] for s in TEST]
        fields = ["plain","observed"]+(["dense","chunk"] if arm=="Fold" else [])
        need(all(c[k]>0 for k in fields for c in medians),"serial medians")
        inference[arm] = {k:1000*mean(c[k] for c in medians) for k in fields}
    comparisons = {}
    for k,x,a,b in [("A",rates["A"],a,b) for a,b in
            [("Fold","Q8"),("Clip","Q8"),("Fold","Clip"),("Fold","Matched"),("Fold","Fixed"),
             ("MidFold","MidHard"),("MidFold","MidNone")]]+[
            ("D",rates["D"],a,"Muon") for a in ("RMS","P25","Shrink","Exact")]+[
            ("E",x,e+"Gate",e+"Full") for x in (rates["E"],.64) for e in ("Same","Cross")]:
        contrast = {}
        for field in ("test","oz"):
            left,right = ([r["curve"][-1] for r in triple(k,arm,x)] for arm in (a,b))
            ds = [l[field]-u[field] for l,u in zip(left,right)]
            item = dict(delta=ds,mean=mean(ds),sd=stdev(ds),wins=sum(d<0 for d in ds),
                        loo=[mean(ds[:i]+ds[i+1:]) for i in range(3)])
            if b=="Q8":
                item["pass_hurdle"] = (mean(ds)<=.02 and
                    2*sum(pt[field+"_count"] for pt in left)<=sum(pt[field+"_count"] for pt in right))
            contrast[field] = item
        comparisons[f"{a}-{b}-{x}"] = contrast
    return {k:"\n".join(v) for k,v in blocks.items()},dict(rates=rates,development=len(dev),heldout=len(by),contrasts=comparisons,
            serial_replays=len(repeats),coverage=coverage,inference_ms=inference,summaries=summary,validation=[(r["spec"],r["curve"][-1]["val"]) for r in dev])
