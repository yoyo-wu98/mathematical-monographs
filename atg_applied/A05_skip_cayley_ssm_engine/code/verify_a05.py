#!/usr/bin/env python3
"""Offline verifier. Both check modes need only the Python standard library."""
import argparse
import ast
import hashlib
import itertools
import json
import math
import os
from fractions import Fraction as F
from pathlib import Path
from statistics import mean, median, stdev
import sys

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
sys.path.insert(0,str(HERE))
from reduce_a05 import reduce
from reduce_storage import additional
VERSION = "0.3.0"
WHEEL = "code/dist/skip_cayley_ssm-"+VERSION+"-py3-none-any.whl"
FLAT = (HERE/"a05_certificate.json").is_file()
ROOT = HERE if FLAT else HERE.parent
def locate(key):
    path = ROOT/(Path(key).name if FLAT else key)
    if not path.is_file():
        raise FileNotFoundError(key)
    return path
def src(key):
    return locate("code/"+key)
CERT = locate("evidence/a05_certificate.json")
SEEDS = (17, 41, 83, 109, 127, 151, 179, 197, 223, 251)
S = SEEDS[:3]
D = ("Frame", "Sphere", "Token", "Synthetic-Zipf-KV")
A = ("GLA", "GDN", "AllD", "AllC", "SkipD", "SkipC")
L = (128, 256, 512, 1024, 2048)
B = A + ("Asym",)
RAW = src("benchmarks/results.json")
CTL = src("benchmarks/controls.json")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path):
    def item(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate field")
        return dict(pairs)
    obj = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=item)
    json.dumps(obj, allow_nan=False)
    return obj


def equal(x, y, loc="", tol=2e-12):
    if isinstance(x, dict) and isinstance(y, dict):
        require(x.keys() == y.keys(), loc + " keys")
        for k in x:
            equal(x[k], y[k], loc + "/" + k, tol)
    elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        require(len(x) == len(y), loc + " length")
        for i, pair in enumerate(zip(x, y)):
            equal(*pair, loc + "/" + str(i), tol)
    elif type(x) is float and type(y) is float:
        require(math.isclose(x, y, rel_tol=tol, abs_tol=tol), f"{loc}: {x} != {y}")
    else:
        require(type(x) is type(y) and x == y, f"{loc}: {x} != {y}")


def grid(rows, keys, *axes):
    z = {tuple(row[k] for k in keys.split()): row for row in rows}
    require(len(z) == len(rows) and z.keys() == set(itertools.product(*axes)), keys)
    return z


def effect(diff):
    se = stdev(diff) / math.sqrt(len(diff))
    # Descriptive, two-sided Student interval, nine degrees of freedom.
    require(len(diff) == 10, "df")
    m = mean(diff)
    half = 2.2621571628540993 * se
    return dict(mean=m, se=se, lo=m-half, hi=m+half, wins=sum(v > 0 for v in diff),
                ties=diff.count(0), minimum=min(diff), maximum=max(diff))


def pooled(cells):
    tokens = sum(x["tokens"] for x in cells)
    nll = sum(x["nll"] for x in cells)
    return dict(ppl=math.exp(nll / tokens), nll=nll, tokens=tokens,
                right=sum(x["correct"] for x in cells), n=sum(x["n"] for x in cells))


def theory(raw):
    # Column-address convention. Check a direct rational scan against the
    # independent strictly upper Gram solve, including deleting the middle key.
    keys = [(F(3,5), F(4,5)), (F(1), F(0)), (F(4,5), F(3,5))]
    def dot(x, y):
        return sum(a*b for a, b in zip(x, y))
    losses = []
    parts = []
    for ids in ((0,1,2), (0,2)):
        rows = []
        for i in ids:
            k = keys[i]
            rows = [[a-dot(r,k)*b for a,b in zip(r,k)] for r in rows] + [k]
        residual = {}
        for j in (0,2):
            coeff = {}
            for i in reversed(ids):
                coeff[i] = dot(keys[i], keys[j]) - sum(
                    dot(keys[i],keys[z])*coeff[z] for z in ids if z>i)
                require(coeff[i] == dot(rows[ids.index(i)],keys[j]), "Gram solve")
                residual[i,j] = coeff[i] - int(i==j)
        parts.append(residual)
        losses.append(sum(v*v for v in residual.values()))
    require(losses == [F(634194,390625), F(691776,390625)], "counterexample")
    cached = sum(parts[0][1,j]**2 for j in (0,2))
    cross = sum(2*v*(parts[0][k]-v) for k,v in parts[1].items())
    change = sum((parts[0][k]-v)**2 for k,v in parts[1].items())
    gap = losses[0] - losses[1]
    require(cached+cross+change == gap < 0, "signed decomposition")
    for k in ("formula", "observed"):
        equal(list(map(float, losses)), raw["frame"][k])
    equal(float(gap/3), raw["frame"]["all_minus_skip_per_query"])
    # Plane rotation, rational Sherman-Morrison two-step and crossover checks.
    for w in (F(0), F(1,10), F(-1), F(3)):
        c = (1-w*w)/(1+w*w)
        s = 2*w/(1+w*w)
        require(c*c+s*s == 1, "rotation")
        for x,y in ((1,0),(0,1)):
            h = x - w*y
            z = h + w*w*h/(-1-w*w)
            b = y + w*z
            require((2*z-x,2*b-y) == (c*x-s*y, s*x+c*y), "inverse")
    for n in (1,2,8,32):
        r = F(9,10)**n
        for target in (F(0), r, (1+r)/2, F(1)):
            diff = (r-target)**2 - (1-target)**2
            require(diff == (1-r)*(2*target-1-r), "crossover")
    return dict(all=str(losses[0]), skip=str(losses[1]), per_query=float(gap/3),
                cached=float(cached), cross=float(cross), change=float(change))


def aggregate(x, z):
    require(x["device"] == "cpu" and x["threads"] == 1, "environment")
    require(z["parent"] == sha(RAW) and z["source"] == sha(src("benchmarks/controls.py")),
            "control provenance")
    for path,digest in x["sources"].items():
        require(sha(src(path)) == digest, path)
    a = grid(x["A"], "design seed arm", D,SEEDS,A)
    b = grid(x["B"], "length seed arm", L,S,B)
    c = grid(x["C"], "length seed arm", L,S,A)
    h = grid(x["stress"], "length arm", L,B)
    runs = grid(x["runs"], "seed arm", S,A)
    masks = grid(z["masks"], "design seed arm route", D,SEEDS,("AllC","SkipC"),("known","coherence"))
    fresh = grid(z["timing"], "seed arm", S,A)
    out = dict(frame=theory(x), A={}, pairs={}, B={}, C={}, stress={}, latency={}, route={})
    for tab in (a,b):
        for (task,s,n), row in tab.items():
            nt = (3072 if task == D[-1] else 1536) if tab is a else 384
            hits = tab[task,s,"AllD"]["hits"] if n in A[2:] else 0
            require(row["n"] == nt and row["hits"] == hits and
                    0 <= hits <= row["correct"] <= nt and row["mse"] >= 0 and
                    row["miss_correct"] == row["correct"]-hits, "recall row")
            if tab is a:
                require(row["slots"] == (tab[task,s,"AllD"]["slots"] if n in A[2:] else 0)
                        and row["slots"] <= 512 and row["raw_mse"] >= 0, "slots")
            else:
                require(row["max_norm"] >= 0, "norm")
    for (d,s,n,route),row in masks.items():
        require(row["n"] == a[d,s,n]["n"] and row["hits"] == masks[d,s,"AllC",route]["hits"],
                "mask pairing")
        if route == "coherence":
            require(row["hits"] == a[d,s,n]["hits"] and
                    abs(row["mse"]-a[d,s,n]["raw_mse"]) < 1e-6, "route replay")
    def recall(rows):
        total, correct, hits = (sum(r[k] for r in rows) for k in ("n","correct","hits"))
        return dict(n=total, right=correct, hits=hits, acc=100*correct/total,
                    miss=100*(correct-hits)/(total-hits), mse=mean(r["mse"] for r in rows))
    for d in D:
        out["A"][d] = {}
        for n in A:
            rows = [a[d,s,n] for s in SEEDS]
            out["A"][d][n] = dict(**recall(rows), slots=mean(r["slots"] for r in rows)/64)
        p = {}
        for label,u,v,key in (("C","AllC","SkipC","mse"),("D","AllD","SkipD","mse"),
                               ("rotation","SkipD","SkipC","mse"),("unit","AllC","SkipC","raw_mse")):
            diff = [a[d,s,u][key]-a[d,s,v][key] for s in SEEDS]
            p[label] = effect(diff)
            if label == "C":
                p["miss"] = effect([val*a[d,s,u]["n"]/(a[d,s,u]["n"]-a[d,s,u]["hits"])
                                    for val,s in zip(diff,SEEDS)])
        p["known"] = effect([masks[d,s,"AllC","known"]["mse"]-masks[d,s,"SkipC","known"]["mse"]
                             for s in SEEDS])
        for n in ("AllC","SkipC"):
            u,v = [[masks[d,s,n,r]["mse"] for s in SEEDS] for r in ("known","coherence")]
            p[n] = dict(prefix=mean(u), coherence=mean(v), **effect([i-j for i,j in zip(u,v)]))
        require(all(p[k]["wins"] == 10 for k in ("C","miss","unit","D","known"))
                and p["rotation"]["maximum"] < 0, "paired signs")
        out["pairs"][d] = p
    for t in L:
        k = str(t)
        out["B"][k],out["C"][k],out["stress"][k] = {},{},{}
        for n in B:
            rows = [b[t,s,n] for s in S]
            out["B"][k][n] = dict(**recall(rows), norm=max(r["max_norm"] for r in rows))
            v = h[t,n]["log10_norm"]
            require(abs(v - t*math.log10(1.5)) < 1e-9 if n=="Asym" else v <= 0, "shear")
            out["stress"][k][n] = v
        for n in A:
            rows = [c[t,s,n] for s in S]
            for r in rows:
                require(r["tokens"] == 32*t and r["n"] == 256 and 0<=r["correct"]<=256, "LM row")
                equal(pooled([r])["ppl"],r["ppl"])
            out["C"][k][n] = pooled(rows)
    for n in A:
        cache = n in A[2:]
        mem = dict(memory=2*12*12*4, keys=768*cache, values=768*cache, valid=16*cache)
        for s in S:
            r = runs[s,n]
            require(r["bytes"] == mem and len(r["losses"])==160 and r["parameters"]==5047, "LM run")
            for q,num in ((r,3),(fresh[s,n],6)):
                require(len(q["timings"])==num and min(q["timings"])>0 and
                        median(q["timings"])==q["ms"], "timing")
        u,v = [[tab[s,n]["ms"] for s in S] for tab in (runs,fresh)]
        out["latency"][n] = dict(trained=u, fresh=v, median=median(u), inter=median(v),
                                 rate=1000/median(v), payload=sum(mem.values()))
    for route in ("known","coherence"):
        times = x["route_ms"][route]
        require(len(times)==3 and min(times)>0, "router timer")
        out["route"][route] = median(times)
    return out


def replay(x,z):
    """Full optional dependency path: original experiment functions, never their writers."""
    sys.path[:0] = [str(HERE), str(HERE/"benchmarks")]
    import run_benchmarks as bench
    import controls
    torch = bench.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.empty(0).device.type == "cpu", "CPU required")
    print("CPU", torch.__version__, flush=True)
    equal(bench.adversarial_frame(), x["frame"])
    equal(bench.stress(), x["stress"])
    equal([r for s in SEEDS for d in D for r in bench.recall(s,d)],x["A"],"A")
    equal(controls.prefix_control(x),z["masks"],"controls")
    original = bench.update
    states = 0
    # Replay every SkipC panel as 32 individual steps as a finiteness check.
    def checked(arm, k, v, u, memory=None, cache=None):
        nonlocal states
        result = original(arm,k,v,u,memory,cache)
        if arm == "SkipC":
            _,keep,_,_ = bench.SkipRouter(8)(k,v,cache)
            tmp = memory
            for i in range(k.shape[2]):
                a,b,c = [t[:,:,i:i+1] for t in (k,v,u)]
                _,tmp = bench.scan(a,a,b,c,*bench.gates(a,"cayley"),state=tmp,
                                   skip=keep[:,:,i:i+1],chunk_size=1)
                require(torch.isfinite(tmp).all().item(),"nonfinite token state")
                states += tmp.shape[0]
            torch.testing.assert_close(tmp,result[0],atol=1e-10,rtol=1e-10)
        return result
    bench.update = checked
    try:
        equal([r for s in S for r in bench.long_recall(s)],x["B"],"B")
    finally:
        bench.update = original
    require(states == 3*16*2048,"state count")
    print("Finite SkipC token states:",states,"; all panel endpoints agree")
    print("A, masks, B, switching and rational witness reproduced",flush=True)
    for run in x["runs"]:
        s,n = run["seed"],run["arm"]
        rows,stats = bench.lm(s,n)
        equal(rows,[r for r in x["C"] if r["seed"]==s and r["arm"]==n],f"C/{s}/{n}")
        for key in ("losses","parameters","bytes","checkpoint"):
            equal(stats[key],run[key],f"{n}/{s}/{key}")
        print(s,n,"all steps and checkpoints matched",flush=True)
    equal([r for s in S for r in bench.bigram(s)],x["local"],"bigram")
    import learned, interventions, horizon
    equal(interventions.run(),extra("interventions"),"interventions")
    equal(horizon.run(),extra("horizon"),"horizon")
    l=extra("learned")
    l.pop("cpu")
    l["inter"]=[]
    equal(learned.run(clock=False),l,"D/E")
    import storage, packed
    equal(storage.run(),extra("storage"),"storage")
    expected=extra("packed")
    for r in expected["profiles"]:
        r["times"]=[]
    equal(packed.run(clock=False),expected,"packed")
    print("CPU replay PASS; wall clocks excluded")


def exhibits(x,o):
    """Render every data row and every point of the stability plot, in order."""
    blocks = {}
    def row(k,*args):
        blocks.setdefault(k,[]).append(" & ".join(map(str,args))+r" \\")
    def short(d):
        return "Zipf" if d==D[-1] else d
    for d in D:
        for n in A:
            r = o["A"][d][n]
            row("recall",short(d),n,r["n"],r["hits"],"%.2f"%r["slots"],
                "%.6f"%r["mse"],"%.2f"%r["acc"],"%.2f"%r["miss"])
        p = o["pairs"][d]
        for k,label in (("C","C fitted"),("miss","C misses"),("unit","C unit"),
                        ("known","C prefix"),("D","D fitted"),("rotation","Rotation")):
            r = p[k]
            row("effects",short(d),label,*["%+.6f"%r[a] for a in ("mean","se","lo","hi")],r["wins"])
        for n in ("AllC","SkipC"):
            r=p[n]
            row("policy",short(d),n,"%.6f"%r["prefix"],"%.6f"%r["coherence"],
                "%+.6f"%r["mean"],"%.6f"%r["se"],r["wins"])
        for s in SEEDS:
            rows={r["arm"]:r for r in x["A"] if r["design"]==d and r["seed"]==s}
            row("seed"+short(d),s,rows["AllC"]["hits"],*["%.6f"%rows[n]["mse"] for n in A])
            row("right"+short(d),s,"",*[rows[n]["correct"] for n in A])
    for t in L:
        k=str(t)
        for n in B:
            r=o["B"][k][n]
            if t in (128,512,2048):
                row("long",t,n,r["hits"],r["right"],"%.2f"%r["acc"],"%.2f"%r["miss"],
                    "%.5g"%r["mse"],"%.5g"%r["norm"])
        row("stress",t,*["%.3f"%o["stress"][k][n] for n in ("GLA","GDN","AllC","SkipD","SkipC","Asym")])
        row("ppl",t,*["%.4f"%o["C"][k][n]["ppl"] for n in A])
        row("query",t,*[o["C"][k][n]["right"] for n in A])
    for s in S:
        rows={r["arm"]:r for r in x["C"] if r["length"]==2048 and r["seed"]==s}
        row("perseed",s,*["%.4f"%rows[n]["ppl"] for n in A])
    for n in A:
        q=o["latency"][n]
        row("latency",n,q["payload"],*["%.4f"%v for v in q["trained"]+[q["median"]]])
        row("fresh",n,*["%.4f"%v for v in q["fresh"]+[q["inter"]]],"%.1f"%q["rate"])
    chart=[]
    for n,color in (("Asym","rust"),("SkipC","teal"),("GLA","dark")):
        pts=[(34+71*i,14+7*math.log10(o["B"][str(t)][n]["norm"])) for i,t in enumerate(L)]
        chart.append(r"{\color{"+color+r"}\linethickness{1pt}")
        for (a,b),(c,d) in zip(pts,pts[1:]):
            chart.append(r"\qbezier(%d,%.3f)(%.1f,%.3f)(%d,%.3f)"%(a,b,(a+c)/2,(b+d)/2,c,d))
        for a,b in pts:
            chart.append(r"\put(%d,%.3f){\makebox(0,0){\rule{3pt}{3pt}}}"%(a,b))
        chart.append("}")
    blocks["chart"]=chart
    return {k:"\n".join(v) for k,v in blocks.items()}


def files():
    keys = [WHEEL,"code/reduce_storage.py","README.txt","blind/paper.tex","blind/paper.pdf","code/verify_a05.py","code/reduce_a05.py"]
    for folder,names in (
        ("benchmarks","storage.py storage.json packed.py packed.json results.json controls.json interventions.json learned.json horizon.json provenance.json protocol.txt alice.txt run_benchmarks.py controls.py interventions.py horizon.py timing.py learned.py"),
        ("skip_cayley_ssm","__init__.py cayley_state.py hybrid_layer.py skip_router.py diagnostics.py"),
        ("tests","conftest.py test_mechanisms.py test_storage.py test_skip_cayley_ssm.py")):
        keys.extend("code/"+folder+"/"+name for name in names.split())
    return {k:locate(k) for k in keys}


def extra(name):
    return read(src("benchmarks/"+name+".json"))


def collect():
    raw = {n:extra(n) for n in ("results","controls","interventions","horizon","learned","storage","packed")}
    prov = extra("provenance")
    require(set(raw)==set(prov),"provenance keys")
    for k,z in raw.items():
        release = prov[k]["release_equals_measurement"]
        require(prov[k]["sha256"]==sha(src("benchmarks/"+k+".json")),k)
        require(release==z.get("sources",{"benchmarks/controls.py":z.get("source")}),k+" source set")
        for path,digest in release.items():
            require("code/"+path in files() and sha(src(path))==digest,"measurement "+path)
    x,z = raw["results"],raw["controls"]
    o = aggregate(x,z)
    rows = exhibits(x,o)
    rows = {k:v for k,v in rows.items() if not k.startswith(("seed","right")) and k not in ("latency","fresh")}
    metrics,blocks = reduce(x,raw["interventions"],raw["horizon"],raw["learned"],grid)
    rows.update(blocks)
    more,blocks=additional(raw,grid)
    rows.update(blocks)
    metrics.update(more)
    return o,metrics,rows


def compute():
    o,metrics,rows = collect()
    tex=locate("blind/paper.tex").read_bytes().decode("ascii")
    require(tex.count("% begin ")==len(rows),"unexpected exhibits")
    for key,body in rows.items():
        require(tex.count("% begin "+key+"\n"+body+"\n% end "+key+"\n")==1,"exhibit "+key)
    return dict(schema=3,version=VERSION,files={key:sha(p) for key,p in files().items()},
                metrics=o,analysis=metrics,exhibits=list(rows))


def factor_probe(mutating=False):
    # Execute the production rank-two factor algebra on each coordinate
    # separately. Only stacking and construction of the test plane are stubbed.
    from types import SimpleNamespace
    path = src("skip_cayley_ssm/cayley_state.py")
    tree = ast.parse(path.read_bytes())
    fn = next(n for n in tree.body if getattr(n,"name",None)=="_factors")
    def check(node):
        ns = {"torch":SimpleNamespace(stack=lambda rows,axis: tuple(rows)),
              "_plane":lambda e,u,w:(u,-2*w*w/(1+w*w),2*w/(1+w*w))}
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<factor>","exec"),ns)
        for w,beta in itertools.product((F(1,10),F(-2),F(0)),(F(0),F(3,4),F(2))):
            c,s = (1-w*w)/(1+w*w),2*w/(1+w*w)
            expected = (((1-beta)*c,-(1-beta)*s),(s,c))
            for j in (0,1):
                basis,change = ns["_factors"]("cayley",1-j,j,beta,w)
                require(basis==(1-j,j),"basis")
                for i in (0,1):
                    require(int(i==j)+change[i]==expected[i][j],"rank-two coefficient")
    check(fn)
    if mutating:
        import copy
        for name in ("r0","stack"):
            bad=copy.deepcopy(fn)
            if name=="r0":
                assign=next(n for n in bad.body if isinstance(n,ast.Assign)
                            and getattr(n.targets[0],"id",None)=="r0")
                require(isinstance(assign.value.op,ast.Sub),"factor AST")
                assign.value.op=ast.Add()
            else:
                second=bad.body[-1].value.elts[1].args[0].elts[1]
                require(isinstance(second.op,ast.Add),"stack AST")
                second.op=ast.Sub()
            try:
                check(bad)
            except ValueError as err:
                print("KILL _factors",name,err)
            else:
                raise ValueError("surviving factor mutant")


def mutants():
    # Compile only altered arithmetic functions, not main or file checks.
    # The baseline must pass before a mutant can count as killed.
    x,z=read(RAW),read(CTL)
    factor_probe(True)
    gold=read(CERT)["metrics"]
    equal(aggregate(x,z),gold)
    source=Path(__file__).read_text(encoding="ascii")
    for func,old,new in (
        ("pooled","nll / tokens","nll / (tokens + 1)"),
        ("effect","stdev(diff)","stdev(diff) * 2"),
        ("effect","v > 0","v < 0"),
        ("aggregate",'r["max_norm"] for r in rows','r["mse"] for r in rows'),
        ("aggregate",'100*(correct-hits)','100*correct'),
        ("aggregate","1000/median(v)","1000/median(u)"),
        ("theory","a-dot(r,k)*b","a+dot(r,k)*b"),
        ("theory","2*w/(1+w*w)","w/(1+w*w)"),
        ("theory","2*target-1-r","2*target-1+r"),
        ("theory","2*v*(parts","-2*v*(parts")):
        tree=ast.parse(source)
        node=next(a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name==func)
        block=ast.get_source_segment(source,node)
        require(block.count(old)==1,"mutation target "+old)
        edited=ast.parse(block.replace(old,new))
        require(ast.dump(node)!=ast.dump(edited.body[0]),"no AST change")
        ns=dict(globals())
        exec(compile(edited,"<mutant>","exec"),ns)
        if func!="aggregate":
            body=next(a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name=="aggregate")
            exec(compile(ast.Module(body=[body],type_ignores=[]),"<caller>","exec"),ns)
        try:
            equal(ns["aggregate"](x,z),gold)
        except ValueError as err:
            print("KILL",func,old,str(err)[:88])
        else:
            raise ValueError("survived: "+old)


def inventory():
    # A full author checkout has explicitly separate non-distribution roles.
    # An extraction must have exactly the listed files, including the certificate.
    expected = set(files().values()) | {CERT}
    local = ROOT/"evidence/local_inventory.json"
    checkout = not FLAT and local.is_file() and sha(local)=="474b506afd50576691859d38044d07d6571dc1901bda7500791861e1bf4046d7"
    if checkout:
        expected.update(ROOT/k for k in read(local))
    parents = {p for f in expected for p in f.parents if p!=ROOT and p.is_relative_to(ROOT)}
    actual = set()
    for path in ROOT.rglob("*"):
        if checkout and path!=CERT and path.is_relative_to(ROOT/"evidence"):
            continue
        require(not path.is_symlink(),"symlink "+path.name)
        if path.is_dir():
            require(path in parents,"unexpected directory "+path.name)
        else:
            actual.add(path)
    require(actual==expected,"unexpected/missing files "+str(sorted(str(p.relative_to(ROOT))
            for p in actual^expected)))


def wheel():
    from base64 import urlsafe_b64encode
    import zipfile
    prefix = "skip_cayley_ssm-"+VERSION+".dist-info/"
    modules = {k[5:]:p for k,p in files().items() if k.startswith("code/skip_cayley_ssm/")}
    with zipfile.ZipFile(locate(WHEEL)) as z:
        names = set(modules)|{prefix+k for k in ("METADATA","WHEEL","RECORD")}
        require(not z.comment and set(z.namelist())==names and len(z.namelist())==len(names),"wheel inventory")
        records = []
        for i in z.infolist():
            require(not i.extra and not i.comment and i.date_time==(1980,1,1,0,0,0),"wheel metadata")
            f = i.filename
            data = z.read(f)
            if f in modules:
                require(data==modules[f].read_bytes(),"wheel module "+f)
            if f!=prefix+"RECORD":
                val = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                records.append(f+",sha256="+val+","+str(len(data)))
        require(z.read(prefix+"RECORD").decode().splitlines()==records+[prefix+"RECORD,,"],"wheel RECORD")
        require("Version: "+VERSION in z.read(prefix+"METADATA").decode().splitlines(),"wheel version")


def numeric_sensitivity(v):
    m=v["sensitivity"]
    equal(m["Exact"][0],v["primary"]["vsFreeze"],"episode average")
    require(m["reads"]==645120 and m["disagree"]==2479 and m["Mean product"][1][2]<0 and
            m["micro"][0]<m["Exact"][0][0] and m["Mixture"][0][2]<0,"forecast sensitivity")
    a=v["storage"]
    for n,sign in ((16,1),(24,1),(48,-1)):
        ci=a[f"simplex/{n}/0/early"]["paired"]["PC16-PC0"]
        require(all(x*sign>0 for x in ci),"index comparison")
    require(a["sphere/24/0/early"]["paired"]["PC16-PC0"][2]<0,"continuous reversal")
    q=[v["packed"][f"same/Full/{t}"] for t in (64,128,256,512)]
    require(sum(z["correct"] for z in q)==98304 and sum(z["logits"] for z in q)==1572864
            and all(z["bytes"]==994 for z in q),"bounded Full")


def sensitivity_mutants():
    raw={n:extra(n) for n in ("storage","interventions","packed","learned","horizon")}
    gold=read(CERT)["analysis"]
    def baseline():
        vals,_=additional(raw,grid)
        for key,v in vals.items():
            equal(v,gold[key],key)
    baseline()
    for z,key,bad in ((raw["storage"]["rows"][1],"bytes",0),
                      (raw["storage"]["rows"][3],"hits",1),
                      (raw["packed"]["rows"][0],"diff",[[1,1.],[0,0.]]),
                      (raw["packed"]["profiles"][0]["peak"],"packed_read",1),
                      (raw["horizon"]["forecast"][0],"plugin",[0.]*64)):
        old=z[key]
        require(old!=bad,"ineffective mutant")
        z[key]=bad
        try:
            baseline()
        except ValueError as err:
            print("KILL sensitivity",key,str(err)[:88])
        else:
            raise ValueError("survived: "+key)
        finally:
            z[key]=old


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("check","check-numeric","mutations","replay"):
        p.add_argument("--"+k,action="store_true")
    args=p.parse_args()
    if not any(vars(args).values()):
        p.error("choose --check, --check-numeric, --mutations or --replay")
    inventory()
    wheel()
    cert=read(CERT)
    require(sha(src("benchmarks/provenance.json"))=="d2f6914602cd59d0df14f7d4b8115787e9628262356136c1fc71b191f39491b1","raw digest root")
    for key,f in files().items():
        require(not f.is_symlink() and f.resolve().is_relative_to(ROOT), "nonlocal file")
        require(cert["files"][key] == sha(f),"digest "+key)
        if f.suffix==".py":
            ast.parse(f.read_text(encoding="utf8"))
    factor_probe()
    equal(compute(),cert,"certificate")
    print("PASS: file digests, 240 A / 160 control / 105 B / 35 switching / 90 C rows,",
          len(cert["exhibits"]),"exhibits, exact frame and plane checks")
    if args.check_numeric:
        # More than a manifest check: independent quadrature identity for integration of the
        # t(9) density and consistency of the stored crossover and pooled ranks.
        t=2.2621571628540993
        u=math.atan(t/3)
        def integral(n):
            return u if n==0 else (math.sin(u)*math.cos(u)**(n-1)+(n-1)*integral(n-2))/n
        require(abs(integral(8)/(35*math.pi/256)-.95)<1e-10,"interval critical value")
        r=cert["metrics"]
        require(min(A,key=lambda n:r["C"]["2048"][n]["ppl"])=="SkipD","PPL")
        require(r["B"]["2048"]["SkipC"]["right"]==484,"retrieval")
        v=cert["analysis"]
        require(v["primary"]["n"]==30720 and v["primary"]["vsFreeze"][2]<0 and
                v["primary"]["myopic"][1]>0 and v["risk/901/drift/4"]["vsMute"][0]>0,"forecast")
        require(v["KV/B/13"][:2]==[624,690] and v["D/D40/128"]["answer"]<v["D/Freeze/128"]["answer"]
                and v["C/Bigram/2048"][0]<r["C"]["2048"]["SkipD"]["ppl"],"budget controls")
        numeric_sensitivity(v)
        print("PASS numeric: 3900 storage, 264 packed, 24 profiles; 645120 stationary reads")
        print("PASS numeric: 720 allocation rows; 1200 forecast cells; 192 dense and 21 character rows")
        print("PASS numeric: 40 design-seed pairs; 95% t multiplier; endpoint ranks and counts")
    if args.mutations:
        mutants()
        sensitivity_mutants()
    if args.replay:
        replay(read(RAW),read(CTL))


if __name__=="__main__":
    main()
