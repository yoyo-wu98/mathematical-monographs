"""Offline audit for structured or basename-flat bundles. Standard library only."""
import argparse
import ast
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path
from statistics import mean, stdev, median
import zipfile
import base64
import csv
import io
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit_study as study

HERE = Path(__file__).resolve().parent
FLAT = (HERE/"paper.tex").is_file()
BASE = HERE if FLAT else HERE.parent
FILES = ["README.md","pyproject.toml","blind/paper.tex","blind/paper.pdf",
         "code/verify_a07.py","code/witness.py","code/benchmark.py",
         "tests/test_dyadic_muon.py","dist/dyadic_muon-0.3.0-py3-none-any.whl"]
FILES += ["dyadic_muon/"+k+".py" for k in ("__init__","formats","polar_lowprec","optimizer")]
FILES += ["evidence/"+k for k in ("train.txt","val.txt","test.txt","witness.json")]
FILES += ["evidence/runs/"+k+".json" for k in ("pilot","held","selected","matrix")]
FILES += ["code/study.py","code/probes.py","code/null_probe.py","code/audit_study.py","tests/conftest.py",
          "tests/test_protocol.py"]
FILES += ["evidence/austen_"+k+".txt" for k in ("train","val","test")]
FILES += ["evidence/r2/"+k+".json" for k in ("offsets","design","validation","frozen",
          "confirmation","clock","stress","directions","center","nulls")]
FILES += ["code/controls.py","tests/test_controls.py"]
FILES += ["evidence/r3/"+k+".json" for k in ("mix","refinement","choices","austen_ranks")]
CERT = "evidence/a07_certificate.json"
GRID = [.001,.004,.016,.064]
TYPES = ["BF16","E4M3","E5M2","MXFP4"]
MODES = ["Raw","SR","EF","Dyadic"]
ARMS = ["FP32","Adam"]+[a+"-"+f for f in TYPES[:2] for a in ("Raw","SR","EF","Scale","Dyadic")]


def file(name):
    return BASE/(Path(name).name if FLAT else name)


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def _unique(pairs):
    d = dict(pairs)
    ensure(len(d)==len(pairs),"duplicate JSON key")
    return d


def read(name):
    return json.loads(file(name).read_bytes(),object_pairs_hook=_unique)


def load(name):
    return read("evidence/runs/"+name+".json")


def descriptor(path):
    data = file(path).read_bytes()
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def rne(x,p,emin,limit):
    x = F(x)
    if x < 0:
        return -rne(-x,p,emin,limit)
    if x >= limit:
        return F(limit)
    if not x:
        return x
    b = x.numerator.bit_length()-x.denominator.bit_length()
    b -= int(x < F(2)**b)
    h = F(2)**(max(b,emin)-p)
    return round(x/h)*h


def witnesses():
    data = read("evidence/witness.json")
    for f,p,emin,high,gd,damped,prefix in (
            ("BF16",7,-126,255*2**120,F(19,16),F(7,8),(11,3)),
            ("E4M3",3,-6,448,F(51,32),F(77,64),(2,2))):
        def rn(x):
            return rne(x,p,emin,high)
        row = data[f]
        for tau,lr,pre in [(0,gd,prefix[0]),(.5,damped,prefix[1])]:
            x = F(1,4)
            path = [x]
            for _ in range(40):
                g = x*(x*x-1)
                d = g if not tau else g/(abs(g)+F(tau))
                x = rn(x-lr*d)
                path.append(x)
            index = int(bool(tau))
            for mode,ends in {
                "EF":{"BF16":(47/64,51/64),"E4M3":(1,1)},
                "SR":{"BF16":(187/256,103/128),"E4M3":(-5/16,1)}}.items():
                seq = row[f"cycle:{tau}:{mode}"]
                ensure(len(seq)==41 and seq[0]==.25 and seq[-1]==ends[f][index]
                       and all(rn(v)==v for v in seq),f+" "+mode+" trace")
            ensure(path==row[f"cycle:{tau}:RN"],f+" itinerary")
            ensure(len(set(path[:pre+4]))==pre+4 and path[pre]==path[pre+4],"period")
        for site in ("gradient","weight"):
            ensure(row[site+":RN"]==[1]*33,"stall")
            seq = row[site+":separate+EF"]
            at = 1 if site=="gradient" else 3
            end = 17/16 if site=="weight" and f=="BF16" else 2
            ensure(len(seq)==33 and seq[:at]==[1]*at and seq[at]>1 and seq[-1]==end,"escape")
        ensure(rn(F(2)**(emin-p-1))==0 and rn(1+F(2)**(-p-2))==1,"cells")
        a = F(1)
        ensure(len(row["unit:False"])==12,"raw unit budget count")
        for obs in row["unit:False"]:
            a = rn(a*(F("3.4445")-F("4.775")*a*a+F("2.0315")*a**4))
            ensure(a==obs,"unit quintic")
        ensure(row["unit:True"]==[1]*12,"unit retention")
    return 4


def get_expr(tree, target, index=0):
    choices = [n for n in ast.walk(tree) if isinstance(n,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id==target for t in n.targets)]
    return sorted(choices,key=lambda n:n.lineno)[index].value


def probes():
    """Interpret small scalar slices of actual kernel ASTs, never import the package."""
    def tree(name):
        return ast.parse(file("dyadic_muon/"+name+".py").read_bytes())
    fmt, pol, opt = map(tree, ("formats","polar_lowprec","optimizer"))
    import operator
    ops = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
           ast.MatMult:operator.mul, ast.Pow:operator.pow, ast.Div:operator.truediv}
    def calc(node, env):
        if isinstance(node,ast.Constant):
            return node.value
        if isinstance(node,ast.Name):
            return env[node.id]
        if isinstance(node,ast.Attribute):
            return env[ast.unparse(node)]
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            return -calc(node.operand,env)
        if isinstance(node,ast.BinOp):
            return ops[type(node.op)](calc(node.left,env),calc(node.right,env))
        if isinstance(node,ast.Call):
            fn = {"np.frexp":math.frexp,"np.maximum":max,"np.minimum":min,
                  "np.abs":abs,"np.rint":round,"np.floor":math.floor,
                  "int":int, "Format":lambda *args:args}[ast.unparse(node.func)]
            return fn(*(calc(s,env) for s in node.args))
        if isinstance(node,ast.Subscript):
            return calc(node.value,env)[calc(node.slice,env)]
        raise ValueError("unsupported expression")
    killed = []
    def check(label, expr, env, expected, before, after):
        ensure(calc(expr,env)==expected,label+" original")
        orig = ast.unparse(expr)
        ensure(before in orig, label+" mutation site")
        mutant = ast.parse(orig.replace(before,after,1),mode="eval").body
        ensure(calc(mutant,env)!=expected,label+" mutant survived")
        killed.append(label)
    for name,p,e,limit in (("E4M3",3,-6,448),("E5M2",2,-14,57344),
                           ("BF16",7,-126,255*2**120),("FP16",10,-14,65504),
                           ("E2M1",1,0,6)):
        check(name,get_expr(fmt,name),{},(p,e,limit),"("+str(p)+",","(0,")
    check("subnormal",get_expr(fmt,"shift"),{"a":2.**-20,"f.emin":-6,"f.p":3,"e":0},
          -9,"np.maximum","np.minimum")
    check("even",get_expr(fmt,"q").body,{"u":3.5},4,"np.rint","np.floor")
    check("mx-scale",get_expr(fmt,"e",0),{"peak":6.},0,"- 3","- 2")
    check("separate",get_expr(pol,"e",0).body,{"peak":.03125},-5,"- 1","- 2")
    check("quintic",get_expr(pol,"z",1),{"w":1,"gram":1},
          3.4445+(-4.775+2.0315),"3.4445","3.4")
    expr = get_expr(opt,"delta",1)
    ensure(isinstance(expr.right,ast.Call) and ast.unparse(expr.right.func)=="_array","residual read")
    expr.right = ast.Name(id="residual",ctx=ast.Load())
    check("feedback",expr,{"delta":2,"residual":1},3,"+","-")
    def has(t,s):
        return any(ast.dump(n)==ast.dump(ast.parse(s,mode="eval").body) for n in ast.walk(t))
    ensure(has(fmt,"rng.random(u.shape) < prob") and
           has(fmt,"(draw & (d - 1)) < n % d"),"strict SR comparisons")
    ensure(has(pol,"s > s[0] * max(shape) * np.finfo(np.float32).eps"),"strict cutoff")
    ensure(any(isinstance(n,ast.If) and ast.unparse(n.test) in
               ("r != rx or info['escaped']", 'r != rx or info["escaped"]')
               and any(isinstance(y,ast.Assign) and ast.unparse(y.value)=="True"
                       for y in n.body) for n in ast.walk(pol)),"rank fallback")
    driver = ast.parse(file("code/benchmark.py").read_bytes())
    ensure(has(driver,'arm != "EF"') and any(isinstance(n,ast.keyword)
           and n.arg=="exponent_separation" and has(n.value,'arm != "EF"')
           for n in ast.walk(driver)),"scale factory")
    for src,func in [(driver,"language"),(ast.parse(file("code/study.py").read_bytes()),"fit")]:
        fn = next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name==func)
        tests = [n for n in ast.walk(fn) if isinstance(n,ast.Call)
                 and any(isinstance(c,ast.Constant) and c.value=="test" for c in ast.walk(n))]
        guards = [n for n in ast.walk(fn) if isinstance(n,ast.If) and ast.unparse(n.test)=="not pilot"]
        ensure(tests and len(guards)==1 and not guards[0].orelse and
               all(n in set(ast.walk(guards[0])) for n in tests),"pilot evaluation guard")
    return killed


def cart(rows,keys,axes):
    expected = set(itertools.product(*axes))
    ensure(len(rows)==len(expected) and {tuple(r[k] for k in keys) for r in rows}==expected,
           "incomplete or repeated cells: "+str(keys))


def audit():
    data = [file("evidence/"+s+".txt").read_bytes() for s in ("train","val","test")]
    spans = [{b[i:i+49] for i in range(len(b)-48)} for b in data]
    ensure(all(not (a&b) for a,b in itertools.combinations(spans,2)),"split overlap")
    pilot, held, pick, matrix = map(load,("pilot","held","selected","matrix"))
    cart(pilot,["arm","seed","lr"],[ARMS,[101,102],GRID])
    cart(held,["arm","seed"],[ARMS,range(301,306)])
    cart(matrix,["task","fmt","kappa","seed","arm"],
         [["tied","bilinear"],TYPES,[10,100,1000],range(201,211),MODES])
    def costs(r,n,tensors,arm,fmt,steps):
        ensure(r["n"]==n and r["steps"]==steps and r["total"]==n*steps,"denominator")
        ensure(0<=r["stalled"]<=r["total"] and r["ns"]>0 and r["median_ns"]>0,"timing/stalls")
        ensure(r["polar_calls"]==(0 if arm=="Adam" else tensors*steps),"calls")
        ensure(0<=r["fallbacks"]<=(r["polar_calls"] if arm=="Dyadic" else 0),"fallbacks")
        b = {"BF16":2,"FP32":4,"E4M3":1,"E5M2":1,"MXFP4":17/32}[fmt]
        extra = arm in ("Adam","Dyadic","EF")
        size = n*(2*b+2*extra)+2*tensors*(arm in ("Dyadic","Scale"))
        ensure(r["packed"]==size and r["decoded"]==n*(8+4*extra),"payload")
    offsets = read("evidence/r2/offsets.json")
    seen = {}
    for r in pilot+held:
        a,_,f = r["arm"].partition("-")
        ispilot = r["seed"]<200
        ensure(r["pilot"]==ispilot and ("test" in r)!=ispilot,"test access")
        ensure(seen.setdefault(r["seed"],r["batches"])==r["batches"],"pairing")
        ensure(all(0<r[k]<math.inf for k in (["initial_val","val"]+([] if ispilot else ["test"]))),"CE")
        costs(r,16384,26,a,f or ("BF16" if a=="Adam" else "FP32"),48 if ispilot else 144)
    ensure(len(set(seen.values()))==7,"seed reuse")
    for seed,d in seen.items():
        ensure(study.digest(data[0],offsets[str(seed)],48 if seed<200 else 144)==d,"regenerated batches")
    for r in pilot:
        if r["lr"]==.001 and r["arm"] in ("Raw-E4M3","Scale-E4M3","Dyadic-E4M3"):
            moved = [10652,10345][r["seed"]-101] if r["arm"]=="Dyadic-E4M3" else 0
            ensure(r["total"]-r["stalled"]==moved and (moved or r["val"]==r["initial_val"]),"pilot stalls")
    for a in ARMS:
        best = min(GRID,key=lambda l:mean(r["val"] for r in pilot if r["arm"]==a and r["lr"]==l))
        ensure(pick[a]==best and all(r["lr"]==best for r in held if r["arm"]==a),"selection")
    initial = {}
    for r in matrix:
        q = 1 if r["task"]=="tied" else 2
        if r["loss"] is None:
            ensure(r["failure"] and 0<=r["failed_at"]<=48 and r["elapsed_ns"]>0,"failure")
        else:
            costs(r,q*64,q,r["arm"],r["fmt"],48)
        k = tuple(r[x] for x in ("task","kappa","seed","fmt"))
        ensure(r["lr"]==.004 and (r["loss"] is None or 0<=r["loss"]<math.inf) and
               initial.setdefault(k,r["initial"])==r["initial"],"matrix pair")
    def reason(r):
        msg = r["failure"]
        ensure((r["fmt"],r["arm"])==("MXFP4","SR"),"failure arm")
        if r["failed_at"]==48:
            ensure(msg=="FloatingPointError: nonfinite endpoint","endpoint")
            return "endpoint"
        if msg=="FloatingPointError: nonfinite gradient":
            return "gradient"
        ensure(msg=="FloatingPointError: "+str(r["failed_at"]),"loss exception index")
        return "loss"
    counts = Counter(reason(r) for r in matrix if r["loss"] is None)
    ensure(counts=={"gradient":16,"loss":8,"endpoint":1},"failure categories")
    return {"categories":dict(counts),"r2":study.audit(read,file,matrix),"split_bytes":list(map(len,data)),"rows":[len(pilot),len(held),len(matrix)],
            "failed_fits":sum(r["loss"] is None for r in matrix),
            "cycles":witnesses(),"mutations":probes()}


def tables():
    pilot,held,pick,matrix = map(load,("pilot","held","selected","matrix"))
    result = {}
    def add(key, cells):
        result.setdefault(key,[]).append(" & ".join(map(str,cells))+r" \\")
    def avg(rows,key):
        return mean(r[key] for r in rows)
    def perf(rows):
        if not rows:
            return ["--"]*3
        return [f'{100*sum(r["stalled"] for r in rows)/sum(r["total"] for r in rows):.2f}',
                f'{mean(r["ns"]/r["steps"] for r in rows)/1e6:.2f}',
                f'{100*sum(r["fallbacks"] for r in rows)/max(1,sum(r["polar_calls"] for r in rows)):.2f}']
    for a in ARMS:
        rows = sorted([r for r in held if r["arm"]==a],key=lambda r:r["seed"])
        add("grid",[a]+[f'{avg([r for r in pilot if r["arm"]==a and r["lr"]==lr],"val"):.4f}'
                        for lr in GRID]+[pick[a]])
        add("held",[a,f'{avg(rows,"val"):.4f}',f'{avg(rows,"test"):.4f}',
                    f'{stdev(r["test"] for r in rows):.4f}']+perf(rows))
        add("seeds",[a]+[f'{r["test"]:.4f}' for r in rows])
        add("mem",[a,rows[0]["packed"],f'{rows[0]["packed"]/rows[0]["n"]:.5f}',
                   rows[0]["decoded"]//rows[0]["n"]])
    for f in TYPES[:2]:
        for a in ("Raw","SR","EF","Scale","FP32","Adam"):
            c = a if a in ("FP32","Adam") else a+"-"+f
            def vals(name):
                return {r["seed"]:r["test"] for r in held if r["arm"]==name}
            x,y = vals("Dyadic-"+f), vals(c)
            ds = [x[s]-y[s] for s in sorted(x)]
            m,h = mean(ds),2.776445105*stdev(ds)/math.sqrt(5)
            add("pairs",[f,c,f"{m:+.4f}",f"{m-h:+.4f}",f"{m+h:+.4f}",sum(d<0 for d in ds)])
    for t in ("tied","bilinear"):
        for f in TYPES:
            for a in MODES:
                rows = [r for r in matrix if (r["task"],r["fmt"],r["arm"])==(t,f,a)]
                ok = [r for r in rows if r["loss"] is not None]
                loss, ns = [], []
                for k in (10,100,1000):
                    g = [r for r in ok if r["kappa"]==k]
                    ns.append(len(g))
                    loss.append(f'{1000*avg(g,"loss"):.4g}' if g else "--")
                add(t,[f,a]+loss+perf(ok))
                if len(ok)!=30:
                    add("fails",[t,f,a]+ns+[30-len(ok)])
            def keyed(name):
                return {(r["seed"],r["kappa"]):r["loss"] for r in matrix
                        if r["task"]==t and r["fmt"]==f and r["arm"]==name and r["loss"] is not None}
            dy = keyed("Dyadic")
            compare = []
            for arm in ("Raw","SR","EF"):
                other = keyed(arm)
                keys = dy.keys() & other.keys()
                if keys:
                    diff = [dy[k]-other[k] for k in keys]
                    compare.extend([f"{sum(v<0 for v in diff)}/{len(diff)}",f"{1000*median(diff):+.3g}"])
                else:
                    compare.extend(["--","--"])
            add("robust",[t,f]+compare)
    result.update(study.tables(read))
    return {k:"\n".join(v) for k,v in result.items()}


def certificate():
    manifest = {name:descriptor(name) for name in FILES}
    return dict(schema=3,files=manifest,checks=audit(),tables=tables())


def check(numeric):
    c = read(CERT)
    ensure(c["schema"]==3 and c["files"]=={n:descriptor(n) for n in FILES},"manifest")
    tex = file("blind/paper.tex").read_bytes().decode("ascii")
    ensure(tex.startswith(r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"+"\n"),"preamble")
    ensure(r"\author{Anonymous}" in tex and tex.count(r"\author{")==1,"blind byline")
    ensure(file("blind/paper.pdf").read_bytes().startswith(b"%PDF"),"pdf")
    with zipfile.ZipFile(file(FILES[8])) as z:
        members = z.namelist()
        records = [k for k in members if k.endswith(".dist-info/RECORD")]
        ensure(len(records)==1 and len(set(members))==len(members)==8,"wheel entries")
        ensure(not z.comment and all(x.date_time==(2000,1,1,0,0,0) and not x.extra
               and not x.comment for x in z.infolist()),"wheel timestamps/metadata")
        prefix = "dyadic_muon-0.3.0.dist-info/"
        meta = z.read(prefix+"METADATA")
        ensure(b"\nName: dyadic_muon\n" in meta and b"\nVersion: 0.3.0\n" in meta and meta.split(b"\n\n",1)[1].rstrip()==
               file("README.md").read_bytes().rstrip(),"wheel metadata")
        ensure(b'version = "0.3.0"' in file("pyproject.toml").read_bytes() and
               b'__version__ = "0.3.0"' in z.read("dyadic_muon/__init__.py"),"release version")
        rows = list(csv.reader(io.StringIO(z.read(records[0]).decode())))
        ensure(len(rows)==len(members) and {r[0] for r in rows}==set(members),"RECORD entries")
        for n,h,size in rows:
            if n==records[0]:
                ensure(not h and not size,"RECORD self")
            else:
                u = z.read(n)
                code = base64.urlsafe_b64encode(hashlib.sha256(u).digest()).rstrip(b"=").decode()
                ensure(h=="sha256="+code and size==str(len(u)),"wheel hash")
        for name in FILES:
            if name.startswith("dyadic_muon/"):
                ensure(z.read(name)==file(name).read_bytes(),"wheel/source")
    if numeric:
        ensure(c==certificate(),"numerical certificate")
        for k,body in c["tables"].items():
            ensure(tex.count("% BEGIN "+k+"\n"+body+"\n% END "+k)==1,"table "+k)
        ensure(study.abstract(read) in tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0],
               "abstract CE")
        prose = " ".join(tex.split())
        for claim in ("MixOn already improved 60/60 with zero optimizer SVDs",
                      "All 35 finite raw MXFP4 SR endpoints exceeded initialization.",
                      "GSR replaced 250 of 4320 directions", "26 lower losses, 12 ties and 22 higher losses",
                      "All 130 first proposals have numerical rank 15; all 520 later proposals have rank 16",
                      "125/130 decreases", "refinement certifies 130/130",
                      "Alice, selected arms", "Adam rates & .001 & .004 & .008 & .016 & .032 & .064",
                      "Polar rates & .016 & .032 & .064 & .096 & .128 & .256"):
            ensure(prose.count(claim)==1,"manuscript claim: "+claim)
        print("numeric:",c["checks"])
    print("OK", "flat" if FLAT else "structured",len(FILES),"payloads")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-numeric",action="store_true")
    mode.add_argument("--write",action="store_true")
    flags = ap.parse_args()
    if flags.write:
        file(CERT).write_text(json.dumps(certificate(),indent=2,sort_keys=True,allow_nan=False)+"\n")
    check(flags.check_numeric or flags.write)
