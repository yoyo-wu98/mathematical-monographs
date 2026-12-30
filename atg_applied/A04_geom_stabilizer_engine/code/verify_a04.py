"""A04: legacy trace audit plus open byte-model reconstruction."""
import argparse
import ast
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import shutil
import re
import zlib
from statistics import fmean as mean, median, pvariance, stdev
import sys
import tempfile

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0",
                  PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import open_audit as oa
G = "code/geom_stabilizer/"
B = "code/benchmarks/"
D = B+"r2/"
V, H = "validation", "heldout"
SEEDS = {V:(17,29,43), H:(101,137,173)}
DEP = (6,12,24,36)
M = ("adamw","muon","polar","depth","branch_ns","branch_exact")
NAMES = dict(zip(M, ("AdamW","Muon","Polar","Old","NS","Exact")))
RATE = (.01,.04,.16,.64)
EOS = (*RATE,1.28,2.56)
E = ("polar","damped","trigger")
REC = ("vanilla","qknorm","gemma30","safe","fold","reentry","dynamic_fold","guard","learned")
ST = ("qknorm","learned","qknorm_high","learned_high")
LABEL = dict(zip(REC,("Dot","QK","Cap30","Low","Fold","Return","Dynamic","Fixed","Learned")),
             qknorm_high="QK-8", learned_high="Learned-8")
STAGE = ("control","transfer","context","stress","eos")
FILES = [(r,s) for r,s in product(SEEDS,STAGE) if (r,s)!=(H,"control")]
DATA = [D+r+"-"+s+".jsonl" for r,s in FILES]+[D+"frozen.json",D+"PROTOCOL.md"]
SRC = [G+n+".py" for n in ("__init__","attention_guard","depth_polar","eos_damping","telemetry")]
SRC += [B+"run_benchmarks.py",B+"r2.py","code/tests/test_geom_stabilizer.py"]
CERT = "evidence/a04_certificate.json"
PAPER = ["blind/paper.tex","blind/paper.pdf"]
SRC += ["code/open_audit.py", "code/tests/conftest.py"]+[B+s+".py" for s in ("open_plan","open_fit","replay_open","serial_cost")]
OPEN = [oa.O+s for s in (*oa.FILES,"serial.jsonl")]
PUBLIC = SRC+DATA+OPEN+PAPER+[oa.WHEEL]+["code/verify_a04.py","README.md"]
PIN = "d82e917b52938558a43dc61fd511443b958c97c47e4ffe535d1b60454caf7f33"

def need(ok, why):
    if not ok:
        raise ValueError(why)

def path(key):
    if key=="code/verify_a04.py":
        return Path(__file__).resolve()
    # Never ascend from an isolated flat directory, even one named code.
    root = HERE.parent if (HERE/"benchmarks/r2/frozen.json").is_file() and (HERE.parent/"blind/paper.tex").is_file() else HERE
    choices = [root/key, HERE/key.removeprefix("code/"), HERE/Path(key).name]
    for f in choices:
        if f.is_file():
            return f
    raise FileNotFoundError(key)

def digest(key):
    return sha256(path(key).read_bytes()).hexdigest()

def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":"))

def rates(m):
    return (.0025,.01,.04,.16) if m=="adamw" else RATE

def design(stage,role,f):
    if stage in ("stress","context"):
        for a in (ST if stage=="stress" else REC):
            yield ("context",6,"adamw",.004,a,True)
    elif stage=="eos":
        for m,x in product(E,EOS):
            yield ("eos",6,m,x,"vanilla",True)
    elif role==H:
        for sc,d,m in product((True,False),DEP,M):
            yield ("depth",d,m,f[str(sc)][m],"vanilla",sc)
    elif stage=="control":
        for d,m in product((6,8,12,24,36),M[:4]):
            for x in rates(m):
                yield ("depth",d,m,x,"vanilla",True)
    else:
        for sc,m in product((True,False),M):
            if sc and m in M[:4]:
                continue
            for x in rates(m):
                yield ("depth",6,m,x,"vanilla",sc)

def close(x,y):
    return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-13)

def edge(eta,lam):
    t = min(1.,max(0.,(eta*lam-.08)/.02))
    return 1.1*eta*lam/(2-.01*eta)*t*t*(3-2*t)

def gather():
    need(not set(SEEDS[V]) & set(SEEDS[H]),"seeds")
    frozen = json.loads(path(D+"frozen.json").read_bytes())
    records, init, batch, cohort = {}, {}, {}, {}
    for role,stage in FILES:
        rs = [json.loads(s) for s in path(D+role+"-"+stage+".jsonl").read_text().splitlines()]
        want = [spec+(seed,) for spec in design(stage,role,frozen) for seed in SEEDS[role]]
        got = [tuple(r[k] for k in ("suite","depth","method","lr","recipe","scaled","seed")) for r in rs]
        need(got==want and len(set(got))==len(want),role+" "+stage+" design")
        for r,(suite,d,m,x,a,sc,seed) in zip(rs,got):
            canonical(r)
            n = dict(depth=60,eos=100,context=240)[suite]
            need(r["status"]=="ok" and r["role"]==role and r["val"]>0,"status")
            need(("test" in r)==(role==H and suite!="context"),"evaluation role")
            need(r["device"]=="cpu" and r["threads"]==r["interop"]==1 and
                 r["deterministic"] is True and r["torch"]=="2.16.0","CPU profile")
            need(len(r["train"])==r["steps"]==n and r["train_tokens"]==n*(512 if suite=="context" else 256),"budget")
            need(r["params"]==16448+8320*d+2*d*a.startswith(("learned","qknorm")),"model size")
            for db,k,field in ((init,(d,seed),"init_sha"),(batch,(stage=="stress",suite,seed),"batch_sha"),(cohort,0,"corpus")):
                need(db.setdefault(k,r[field])==r[field],"pairing "+field)
            eta = x
            if m=="depth":
                eta *= math.sqrt(6/d) if sc else 6/d
            if m.startswith("branch") and not sc:
                eta *= math.sqrt(6/d)
            need(close(eta,r["eta"]) and close(r["alpha"],1/math.sqrt(2*d) if sc else 1),"rate")
            if suite=="context":
                lens = [128,512,2048]+([4096] if stage=="stress" else [])
                need(list(r["lengths"])==list(map(str,lens)),"context grid")
                for l,z in r["lengths"].items():
                    need(close(math.exp(z["loss"]),z["ppl"]),"PPL")
                    need(0<=z["sink_fraction"]<=z["peak_fraction"]<=1 and
                         0<=z["entropy_fraction"]<=1 and 0<=z["participation"]<=1 and
                         z["max_logit"]<=z["max_raw"]+1e-5,"attention")
                    for k in ("sink_fraction","peak_fraction"):
                        count = z[k]*(18432 if stage=="stress" else 9216)
                        need(abs(round(count)-count)<.01,"fraction")
                    if a.startswith(("learned","qknorm")):
                        need(len(r["gains"])==len(r["effective_gains"][l])==12,"heads")
                        if a.startswith("qknorm"):
                            need(r["gains"]==r["effective_gains"][l],"QK scale")
                        else:
                            need(z["fold_margin"]>0,"margin")
            if suite=="eos":
                need(len(r["probe_loss"])==len(r["grad_norm"])==100 and len(r["oscillation"])==99,"probe")
                if m=="trigger":
                    need(len(r["secants"])==len(r["curvature"])==len(r["tau"])==100 and r["tau0"]==.04,"controller")
                    lam = r["secants"][0]
                    for s,b,t in zip(r["secants"],r["curvature"],r["tau"]):
                        lam += .05*(s-lam)
                        need(s>=0 and close(lam,b) and close(t,edge(x,b)) and (t>0)==(x*b>.08),"EMA or damping")
                    need(r["tau_median"]==r["tau"][-1],"last damping")
        records[role,stage] = rs
    need(len(cohort[0])==3 and len(set(cohort[0]))==3,"corpus")
    for sc,m in product((True,False),M):
        choices=[]
        for rate in rates(m):
            vals=[r["val"] for r in records[V,"control"]+records[V,"transfer"]
                  if (r["scaled"],r["depth"],r["method"],r["lr"])==(sc,6,m,rate)]
            need(len(vals)==3,"validation")
            choices.append((mean(vals),rate))
        need(min(choices)[1]==frozen[str(sc)][m],"freeze")
    parity=off=0
    for role in SEEDS:
        ds=records.get((role,"control"),[])+records[role,"transfer"]
        for r in ds:
            if r["method"]=="branch_ns" and (r["scaled"] or r["depth"]==6):
                q,=[u for u in ds if u["method"]=="muon" and all(u[k]==r[k] for k in ("depth","lr","scaled","seed"))]
                need(all(canonical(q.get(k))==canonical(r.get(k)) for k in ("train","val","test","drift")),"Muon parity")
                parity+=1
        er=records[role,"eos"]
        for r in er:
            if r["method"]=="trigger" and r["lr"]<=.16:
                q,=[u for u in er if u["method"]=="polar" and (u["seed"],u["lr"])==(r["seed"],r["lr"])]
                need(not any(r["tau"]) and all(r.get(k)==q.get(k) for k in
                     ("train","probe_loss","grad_norm","oscillation","drift","val","test")),"inactive equality")
                off+=1
    counts={r+"-"+s:len(rs) for (r,s),rs in records.items()}
    need(sum(counts.values())==666 and sum(len(records[H,s]) for s in STAGE[1:])==237 and off==18,"denominators")
    need(sha256("".join(digest(k) for k in DATA).encode()).hexdigest()==PIN,"archive pin")
    return records,dict(counts=counts,off_pairs=off,muon_pairs=parity,corpus=cohort[0],frozen=frozen,
                        failures=0,validation=429,heldout=237,tests_required=112)

def tables(rs):
    """Generate the actual TeX data rows, including leave-one-seed-out contrasts."""
    tab, stats = {}, {}
    def add(key,*cells):
        tab.setdefault(key,[]).append(" & ".join(map(str,cells))+r" \\")
    def select(role,s,**kw):
        a=[r for r in rs[role,s] if all(r[k]==x for k,x in kw.items())]
        need(tuple(r["seed"] for r in a)==SEEDS[role],"unpaired "+s)
        return a
    def avg(xs,n=4):
        return f"{mean(xs):.{n}f}"
    def pm(xs):
        return f"{mean(xs):.4f} $\\pm$ {stdev(xs):.4f}"
    def contrast(label,x,y):
        ds=[u-v for u,v in zip(x,y)]
        loo=[mean(ds[:i]+ds[i+1:]) for i in range(3)]
        wins=sum(d<0 for d in ds)
        stats[label]=dict(values=x,ref=y,differences=ds,mean=mean(ds),sd=stdev(ds),wins=wins,loo=loo)
        add("pairs",label,*(f"{d:+.4f}" for d in ds),f"{mean(ds):+.4f}",f"{stdev(ds):.4f}",
            f"{min(loo):+.4f}",f"{max(loo):+.4f}",wins)
    for role,s in FILES:
        group=rs[role,s]
        add("ledger","Dev" if role==V else "Test",s,len(group),sum(r["status"]!="ok" for r in group),
            group[0]["train_tokens"],12288 if s=="stress" else 6144)
    for s,lens,recipes,total in (("context",(128,512,2048),REC,9216),("stress",(128,512,2048,4096),ST,18432)):
        for n in lens:
            data={}
            for a in recipes:
                rr=select(H,s,recipe=a)
                z=[r["lengths"][str(n)] for r in rr]
                val=[r["lengths"][str(n)]["ppl"] for r in select(V,s,recipe=a)]
                data[a]=x=[w["ppl"] for w in z]
                def col(k):
                    return avg([w[k] for w in z])
                def count(k):
                    return sum(round(w[k+"_fraction"]*total) for w in z)
                add(s,n,LABEL[a],avg(val),pm(x),col("entropy_fraction"),col("participation"),
                    col("sink_ratio"),count("sink"),count("peak"))
                if n==lens[-1]:
                    gain=avg([mean(map(abs,r["effective_gains"][str(n)])) for r in rr]) if "gains" in rr[0] else "--"
                    add("attseed",n,LABEL[a],*(f"{v:.4f}" for v in x),gain,col("max_logit"),
                        avg([100*w["peak_fraction"] for w in z]))
                    if a.endswith("_high"):
                        stats[a]=dict(peak=count("peak"),sink=count("sink"),rows=3*total,ppl=mean(x))
            if n==lens[-1]:
                if s=="context":
                    contrast("Learned / Fixed",data["learned"],data["guard"])
                    contrast("Learned / QK",data["learned"],data["qknorm"])
                else:
                    contrast("Normal / QK",data["learned"],data["qknorm"])
                    contrast("High / QK-8",data["learned_high"],data["qknorm_high"])
    for sc in (True,False):
        key="scaled" if sc else "unscaled"
        for d in DEP:
            ce={}
            for m in M:
                rows=select(H,"transfer",depth=d,scaled=sc,method=m)
                ce[m]=x=[r["test"] for r in rows]
                dt=[r["drift"] for r in rows]
                stats[f"{key}-{d}-{m}"]=dict(ce=mean(x),drift=mean(dt),sd=stdev(x))
                add(key,d,NAMES[m],f"{rows[0]['eta']:.5f}",pm(x),avg(dt,3),*(f"{v:.4f}" for v in x))
            if d==36:
                for m in ("branch_ns","branch_exact"):
                    for b in ("depth","muon"):
                        contrast(("S" if sc else "U")+" "+NAMES[m]+" / "+NAMES[b],ce[m],ce[b])
        for d in ((6,8,12,24,36) if sc else (6,)):
            for m in (M if d==6 else M[:4]):
                s="control" if sc and m in M[:4] else "transfer"
                xs=[avg([r["val"] for r in select(V,s,scaled=sc,method=m,depth=d,lr=x)]) for x in rates(m)]
                add("grid","S" if sc else "U",d,NAMES[m],*xs)
    def active(r):
        if r["method"]=="trigger":
            return sum(t>0 for t in r["tau"])
        return 100 if r["method"]=="damped" else 0
    for lr in EOS:
        scores={}
        for m,label in zip(E,("Raw","Always","Soft")):
            val=select(V,"eos",method=m,lr=lr)
            hh=select(H,"eos",method=m,lr=lr)
            scores[m]=x=[r["test"] for r in hh]
            norm=[max(r["grad_norm"][-50:])/median(r["grad_norm"][-50:]) for r in hh]
            idx=[mean(r["oscillation"][-50:]) for r in hh]
            var=[pvariance(r["probe_loss"][-50:]) for r in hh]
            spikes=sum(z>.5 for r in hh for z in r["oscillation"][-50:])
            stats[f"{lr}-{m}"]=dict(active=sum(map(active,hh)),spikes=spikes,ce=mean(x),
                                    index=mean(idx),norm=mean(norm),variance=mean(var))
            add("eos",lr,label,pm([r["val"] for r in val]),pm(x),sum(map(active,hh)),avg(norm,2),avg(idx,6),avg(var,6))
            add("probe",lr,label,*(f"{v:.4f}" for v in x),
                avg([max(r["oscillation"][-50:]) for r in hh]),spikes,
                avg([pvariance(r["train"][-50:]) for r in hh],6),avg([r.get("tau_median",0) for r in hh],6))
        groups = [[lr*b for r in rr for b in r["curvature"]] for rr in (val,hh)]
        reg = [oa.regimes(v) for v in groups]
        stats[str(lr)+"-regime"] = dict(counts=reg,minima=list(map(min,groups)))
        if lr==2.56:
            need(reg==[[0,0,300]]*2 and min(map(min,groups))>.10846,"legacy saturation")
        add("activations",lr,*reg[0],*reg[1])
        if lr>=.16:
            for m,label in (("polar","Raw"),("damped","Always")):
                contrast(f"{lr} / {label}",scores["trigger"],scores[m])
    # Plot points use equal horizontal spacing for the four tested depths.
    for key in ("scaled","unscaled"):
        plot=[]
        for m,mark in zip(("muon","branch_ns","branch_exact","depth","polar"),
                          ("circle{6}","circle*{3}","makebox(0,0){$\\times$}","makebox(0,0){$+$}","makebox(0,0){$\\triangle$}")):
            last=None
            for i,d in enumerate(DEP):
                x=22+43*i
                y=10+6*stats[f"{key}-{d}-{m}"]["drift"]
                plot.append(f"\\put({x},{y:.2f}){{\\{mark}}}")
                if last:
                    a,b=last
                    plot.append(f"\\qbezier({a},{b:.2f})({(x+a)/2},{(b+y)/2:.2f})({x},{y:.2f})")
                last=x,y
        tab["plot"+key]=plot
    extra,stats["open"] = oa.report(path)
    return {**{k:"\n".join(v) for k,v in tab.items()},**extra},stats

def pdf_metadata(data):
    """Check the specific Tectonic release format, not a general PDF reader."""
    need(data.startswith(b"%PDF-1.5") and data.rstrip().endswith(b"%%EOF"),"PDF format")
    parts = [data]
    for buf in re.findall(rb"\bstream\r?\n(.*?)\r?\nendstream",data,re.S):
        try:
            parts.append(zlib.decompress(buf))
        except zlib.error:
            continue
    body = b"\n".join(parts)
    need(re.findall(rb"/CreationDate\s*\(([^)]*)\)",body)==[b"D:20000101000000-00'00'"]
         and not re.search(rb"/(?:ModDate|Author|Metadata|EmbeddedFiles|OpenAction|JavaScript|Annots)\b|D:2026\d{4}",body),
         "PDF date or metadata")


def check_paper(blocks,study):
    tex=path(PAPER[0]).read_text(encoding="ascii")
    need(tex.splitlines()[0]==r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi","engine")
    need(tex.count(r"\author{Anonymous submission}")==1,"byline")
    for k,v in blocks.items():
        need(tex.count("% data:"+k+"\n"+v+"\n% end:"+k+"\n")==1,"printed "+k)
    pdf_metadata(path(PAPER[1]).read_bytes())
    # Compare prose to the serial medians directly, with exactly one rounding.
    text = " ".join(tex.split())
    need("2026" not in text and text.count(r"\author{")==1,"byline/date")
    serial = study["inference_ms"]
    fold,q8 = serial["Fold"],serial["Q8"]
    section = text.split(r"\topic{Separate inference costs.}")[-1].split(r"\pg")[0]
    for phrase in ("In the serial panel",
                   f"takes {fold['plain']:.0f}/{fold['observed']:.0f} ms",
                   f"Q8 takes {q8['plain']:.0f}/{q8['observed']:.0f} ms",
                   f"{fold['dense']:.2f} versus {fold['chunk']:.2f} ms"):
        need(section.count(phrase)==1,"serial inference prose: "+phrase)
    c = study["coverage"]
    for phrase in (f"{c['missing']} of {c['runs']} eligible runs miss the first checkpoint",
                   f"{c['censored_rows']} of {c['eligible_rows']} eligible Budget rows are incomplete",
                   "Ref is excluded", "the task gradient stays zero", "FP16 leaf gradients can overflow",
                   "nonfinite gains after casting", "the CE hurdle on both books",
                   "The archived Fixed switch was hard", "neither beats tuned Raw"):
        need(phrase in text,"qualification: "+phrase)

def claims(rs,s):
    """Recompute prose endpoints in addition to the full precision data rows."""
    def check4(vals,want):
        need([format(x,".4f") for x in vals]==want.split(),"endpoint "+want)
    q,f=s["Learned / QK"],s["Learned / Fixed"]
    check4([mean(f["ref"]),mean(f["values"]),mean(q["ref"])],"23.6273 23.3749 23.3636")
    need(f["wins"]==3 and q["wins"]==1 and min(s["High / QK-8"]["loo"])>0,"context signs")
    u,v=s["qknorm_high"],s["learned_high"]
    check4([u["ppl"],v["ppl"],100*u["peak"]/u["rows"],100*v["peak"]/v["rows"]],
           "26.2730 27.6175 26.9296 0.6149")
    need((u["peak"],v["peak"],u["sink"],v["sink"],v["rows"])==(14891,340,2,0,55296),"majorities")
    check4([s[k+"-36-"+m]["ce"] for k,m in (("scaled","depth"),("scaled","branch_exact"),
        ("unscaled","depth"),("unscaled","branch_ns"))],"3.3211 3.2801 3.3689 3.3565")
    drift=s["unscaled-36-muon"]["drift"]/s["unscaled-36-branch_ns"]["drift"]
    need(round(drift,1)==7.2 and s["scaled-36-branch_exact"]["drift"]>s["scaled-36-depth"]["drift"],"Gram")
    val=mean(r["val"] for r in rs[V,"eos"] if r["method"]=="trigger" and r["lr"]==.16)
    check4([val,s["0.16-damped"]["ce"]]+[s[str(x)+"-trigger"]["ce"] for x in EOS[2:]],
           "3.1942 3.3033 3.2025 3.2889 3.3278 3.3371")
    wins={b:sum(s[f"{x} / {b}"]["wins"] for x in EOS[-3:]) for b in ("Raw","Always")}
    need(wins=={"Raw":9,"Always":7},"aggressive pairs")
    for x in EOS[-3:]:
        a,b=s[f"{x}-trigger"],s[f"{x}-polar"]
        need(a["variance"]>b["variance"] and
             all((a[k]>b[k])==(x==.64) for k in ("index","norm")),"probe tradeoffs")
    need(not any(s[f"{x}-{m}"]["spikes"] for x,m in product(EOS,E)),"spikes")
    return dict(peak_ratio=u["peak"]/v["peak"],drift_ratio=drift,aggressive_wins=wins,
                validation_016=val,training_bytes=[sum((65497,60819,54208))-6*n for n in (2049,4097)])

def certificate():
    rs,meta=gather()
    tab,stats=tables(rs)
    meta['endpoints']=claims(rs,stats)
    oa.wheel(path)
    check_paper(tab,stats["open"])
    manifest={k:dict(sha256=digest(k),bytes=path(k).stat().st_size) for k in PUBLIC}
    for k in SRC:
        ast.parse(path(k).read_text())
    return dict(version="0.3.0",audit=meta,statistics=stats,files=manifest,
                rows={k:sha256(v.encode()).hexdigest() for k,v in tab.items()},
                scope="Legacy traces only; separate open data, grid, selection, cost, intervention and prefix checks.")

def oracle(module,which,t):
    """Independent scalar references; no file hashes enter the verdict."""
    if which=="telemetry":
        try:
            module.GeometryTelemetry(every=True)
        except ValueError:
            return True
        return False
    if which=="open_fit":
        # At this count the old hard switch returned raw. The reference
        # uses the scalar map, not the implementation's scales or scores.
        end = .95*math.sqrt(2*math.log(128))
        k,w = .86*end,.14*end
        e = 2.65-k
        h = k+w*e/math.hypot(w,e)
        u = (h-k)/(.13*end)
        b = u*u*(3-2*u)
        cap = 6*math.log(128)
        want = (1-b)*2.5*h+b*cap*math.tanh(2.5*h/cap)
        z = t.full((1,2,1,128),2.5,dtype=t.double)
        mask = t.ones_like(z,dtype=t.bool)
        a = module.Intervention("Fixed",2.65).double()
        a.gain.data.fill_(2.65)
        _,scores = a._scores(z,mask)
        clip = module.Intervention("Clip",8.).double()
        _,y = clip._scores(z,mask)
        grad, = t.autograd.grad(y.sum(),clip.gain)
        return bool(0<b<.5 and close(scores.flatten()[0].item(),want) and not grad.count_nonzero())
    if which=="attention_guard":
        a = module.LearnedSafeQKNormGuard(1).double().eval()
        x = t.eye(2)[None]
        try:
            a.chunked(x,x,x,chunk_size=True)
        except ValueError:
            pass
        else:
            return False
        a.gain.data.fill_(1e40)
        try:
            a(x,x,x)
        except ValueError:
            pass
        else:
            return False
        half = module.standardized_cosine(t.zeros_like(x).half(),x.half())
        if half.dtype!=t.float32 or not half.isfinite().all():
            return False
        lo,hi=1.,1.7
        for _ in range(80):
            x=(lo+hi)/2
            if x/math.cosh(x/3)**2<1:
                lo=x
            else:
                hi=x
        u=math.sqrt(2*math.log(128))
        w=.95*lo*u-.86*u
        z=t.tensor([[[1.,-1.,.25]]],dtype=t.float64)
        for mult in (.5,.94,2.,-2.):
            a=module.LearnedSafeQKNormGuard(1).double()
            with t.no_grad():
                a.gain.fill_(mult*u)
            g=abs(mult)*u
            e=max(0.,g-.86*u)
            h=math.copysign(g if not e else .86*u+w*e/math.hypot(e,w),mult)
            q=min(1.,max(0.,(abs(h)/u-.86)/.13))
            cap=6*math.log(128)
            b=q*q*(3-2*q)
            y=h*(1-b)+b*cap*math.tanh(h/cap)
            # Use 128 visible keys; read the first transformed score.
            raw,s=a._scores(z[:,:,:1].expand(1,1,128),None)
            if not (close(raw[0,0,0].item(),h) and close(s[0,0,0].item(),y)):
                return False
        return True
    if which=="depth_polar":
        for mode,d in product(("scaled","unscaled"),DEP):
            p=t.nn.Parameter(t.ones(2,1,dtype=t.double))
            opt=module.DepthScaledMuon([p],d,lr=.04,residual=mode,backend="exact",weight_decay=.01)
            p.grad=t.tensor([[3.],[4.]],dtype=t.double)
            eta=.04*(math.sqrt(6/d) if mode=="unscaled" else 1)
            ref=p.detach()*(1-.01*eta)-eta*math.sqrt(2)*p.grad/5
            opt.step()
            if not t.allclose(ref,p,atol=1e-13,rtol=0):
                return False
        return True
    ratio = module.polar_direction(t.tensor([[2.5e38]]),2.5e38).item()
    if not math.isclose(ratio,math.sqrt(.5),rel_tol=1e-6):
        return False
    for lam in (.25,.5,.53,.625,2.):
        p=t.nn.Parameter(t.ones(1,1,dtype=t.double))
        opt=module.SoftTriggeredPolar([p],lr=.16,curvature=lam,cosine_trigger=False,weight_decay=.01)
        p.grad=t.full_like(p,.3)
        opt.step()
        tau=edge(.16,lam)
        if not (close(opt.state[p]["tau"],tau) and close(p.item(),1-.0016-.048/math.hypot(.3,tau))):
            return False
    return True

def mutations(t):
    import types
    from geom_stabilizer import attention_guard,depth_polar,eos_damping,telemetry
    import open_fit
    killed=[]
    for mod,fn,old,new in (
        (attention_guard,"_scales",".86 * end",".76 * end"),
        (attention_guard,"_scales","t.square() * (3 - 2*t)","t"),
        (attention_guard,"chunked","type(chunk_size) is not int","not isinstance(chunk_size,int)"),
        (attention_guard,"_scales","not torch.isfinite(gain).all()","False"),
        (attention_guard,"standardized_cosine","q.dtype in (torch.bfloat16, torch.float16)","False"),
        (telemetry,"__init__","type(every) is not int","not isinstance(every,int)"),
        (open_fit,"_scores","super()._scores(z, mask)","super()._scores(z, mask)[:1]*2"),
        (open_fit,"_scores","g.clamp(-lim,lim)","g"),
        (eos_damping,"polar_direction","peak > info.max / 2","False"),
        (depth_polar,"branch_lr","reference_depth / depth","depth / reference_depth"),
        (depth_polar,"_direction","p.size(0) / p.size(1)","p.size(1) / p.size(0)"),
        (eos_damping,"_tau","eta * lam - 2 * group['tau0']","eta * lam - group['tau0']"),
        (eos_damping,"critical_damping","2 - lr * weight_decay","2 + lr * weight_decay")):
        name=mod.__name__.split(".")[-1]
        need(oracle(mod,name,t),"baseline oracle "+name)
        tree=ast.parse(Path(mod.__file__).read_text())
        nodes=[x for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==fn
               for x in ast.walk(f) if ast.dump(x)==ast.dump(ast.parse(old,mode="eval").body)]
        need(len(nodes)==1,"AST target "+old)
        class Replace(ast.NodeTransformer):
            def visit(self,node):
                if node is nodes[0]:
                    return ast.copy_location(ast.parse(new,mode="eval").body,node)
                return super().visit(node)
        mutant=types.ModuleType(mod.__name__)
        mutant.__package__=mod.__package__
        mutant.__file__=mod.__file__
        exec(compile(ast.fix_missing_locations(Replace().visit(tree)),"<variant>","exec"),vars(mutant))
        need(oracle(mutant,name,t) is False,"survivor "+old)
        killed.append(fn+": "+old+" -> "+new)
    print("Runtime oracle kills:",len(killed),*killed,sep="\n")

def numeric():
    with tempfile.TemporaryDirectory(prefix="a04_cpu_") as tmp:
        # Exercise the actual source or offline installation when structured.
        # Only basename-only extractions need a staged pytest package.
        root=HERE
        if not (root/"geom_stabilizer/__init__.py").is_file():
            root=Path(tmp)/"code"
            for k in SRC+DATA+OPEN:
                dst=Path(tmp)/k
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path(k),dst)
        sys.path.insert(0,str(root))
        import torch as t
        t.set_num_threads(1)
        t.set_num_interop_threads(1)
        t.use_deterministic_algorithms(True)
        need(t.get_default_device().type=="cpu","CPU required")
        import geom_stabilizer as gs
        need(gs.__version__=="0.3.0" and Path(gs.__file__).parent==root/"geom_stabilizer","package")
        from benchmarks.run_benchmarks import LM
        rs,_=gather()
        inits={}
        for rr in rs.values():
            for r in rr:
                d,s=r["depth"],r["seed"]
                if (d,s) not in inits:
                    t.random.default_generator.manual_seed(s)
                    model=LM(d)
                    inits[d,s]=sha256(b"".join(p.detach().numpy().tobytes() for p in model.matrices())).hexdigest()
                need(inits[d,s]==r["init_sha"],"reconstructed initialization")
                if r["recipe"].startswith("learned"):
                    a=gs.LearnedSafeQKNormGuard(12)
                    with t.no_grad():
                        a.gain.copy_(t.tensor(r["gains"]))
                    for n,v in r["effective_gains"].items():
                        need(a.effective_gain(int(n)).tolist()==v,"effective gains")
        sys.path.insert(0,str(root/"benchmarks"))
        mutations(t)
        oa.numeric(path,t)
        import pytest
        class Outcomes:
            def __init__(self):
                self.passed=0
            def pytest_runtest_logreport(self,report):
                if report.when=="call" and report.passed:
                    self.passed+=1
        status=Outcomes()
        rc=pytest.main(["-p","no:cacheprovider","-q","--noconftest","--rootdir="+str(root),
                        str(root/"tests/test_geom_stabilizer.py")],plugins=[status])
        need(rc==0 and status.passed==112,"expected 112 passing tests")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="recompute ledger, paper rows and manifest")
    parser.add_argument("--check-numeric",action="store_true",help="also run CPU tests and mutant oracles")
    args=parser.parse_args()
    if args.check_numeric:
        numeric()
    result=certificate()
    need(canonical(result)==canonical(json.loads(path(CERT).read_bytes())),"certificate mismatch")
    print("PASS: legacy 429+237; open 14+99; 0 failed; 17 TeX blocks; certificate exact.")

if __name__=="__main__":
    main()
