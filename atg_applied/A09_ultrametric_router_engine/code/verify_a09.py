"""Offline evidence audit. Uses only the Python 3.10+ standard library."""
import argparse
import base64
import csv
import io
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy
import re
import zlib
import sys
from types import SimpleNamespace
import zipfile

HERE = Path(__file__).resolve().parent
FLAT = (HERE / "a09_certificate.json").is_file()
ROOT = HERE if FLAT else HERE.parent
sys.path.insert(0, str(HERE))
from protocol import blocks
PACKAGE = ["ultrametric_router/" + x + ".py" for x in
           ("__init__", "geometry", "prefix_attention", "moe_router")]
WHEEL = "dist/ultrametric_router-0.4.0-py3-none-any.whl"
CERT = "evidence/a09_certificate.json"
FILES = (PACKAGE + ["tests/test_ultrametric_router.py", "pyproject.toml", "README.md", WHEEL,
                    "blind/paper.tex", "blind/paper.pdf", "evidence/SOURCES.md"]
         + ["code/"+x+".py" for x in ("verify_a09","metrics","bench_attention","ablate",
                                       "bench_lm","protocol","study","heads","veto","replay","matched","depth_control","learned","symmetric","decision")]
         + ["evidence/"+x+".json" for x in ("attention","controls","pilot","final","study","heads","veto",
                                         "matched","flat_validation","scale_shared","depth","learned","controller_lock","controllers")]
         + ["corpus/"+x+".txt" for x in ("train","validation","test")] + ["evidence/DESIGN.md","evidence/PREREG.md"])


def path(name):
    return ROOT / (Path(name).name if FLAT else name)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    def parse(v):
        raise ValueError("nonfinite number "+v)
    def object_pairs(items):
        require(len(dict(items))==len(items), "duplicate JSON key")
        return dict(items)
    return json.loads(path(name).read_bytes(), parse_constant=parse, object_pairs_hook=object_pairs)


def manifest():
    observed = {}
    for name in FILES:
        data = path(name).read_bytes()
        observed[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    return observed


def scalar_semantics(tree, gate):
    env = {}
    exec(compile(tree, "geometry.py", "exec"), env)
    # A lower-precision scalar with the same hash and equality as 1.0.
    class Rounded(float):
        def __rtruediv__(self, other):
            return 0.875 * other / float(self)
    net = env["network"]
    net.cache_clear()
    net((Rounded(1), Rounded(1)))
    require(net((1.,1.))[0][1] == .5, "cache precision")
    try:
        net((True,1.))
    except ValueError:
        pass
    else:
        raise ValueError("cache validation")
    # An independent farthest-chord oracle for hull vertices.
    for v in itertools.product((0,1,3), repeat=5):
        i, knots = 0, []
        while i < len(v):
            _, i = max((sum(v[i:j])/(j-i),j) for j in range(i+1,len(v)+1))
            knots.append(i)
        p = env["profile"](v)
        require(p["knots"] == knots, "pooling")
        require(all(abs(p["R"][i]-min(p["S"][i:])) < 1e-10 for i in range(6)), "suffix")
    p = env["profile"]([0,6])
    require(math.isclose(p["theta"][0], math.sqrt(2*math.log(2)/3)) and abs(p["S"][2]) < 1e-10 and abs(p["S"][1]-math.log(2)) < 1e-10, "clock")
    require(env["choose_cut"](env["profile"]([8,7,6,5,4,3])) == 4, "cut")
    require(env["profile"]([6e307]*2+[5e307]*2)["knots"]==[2,4] and
            env["profile"]([1.7e308]*4)["knots"]==[4], "large rises")
    tiny = env["profile"]([1e-310],1e155)
    require(math.isclose(tiny["theta"][0],1.17741002251548e155) and
            math.isclose(tiny["S"][1],math.log(2)-.5) and
            math.isinf(env["profile"]([0])["theta"][0]),"subnormal")
    g = env["conductance"]((1,2,4))
    require(all(math.isclose(x,y) for x,y in zip(g,(0,1/7,1/4,5/17,1/3))), "network")
    require(env["balanced_offsets"](3)==[0,4,2,6,1,5,3,7], "prefix order")
    w = [0.56,0.30,0.14]
    for k in range(13):
        r = env["minimax_counts"](w,k,(1,2,4))
        def gain(counts):
            return sum(x*x*g[j] for x,j in zip(w, counts))
        best = max(gain(c) for c in itertools.product(range(5),repeat=3) if sum(c)==k)
        require(sum(r)==k and math.isclose(gain(r),best), "allocation")
        z = env["minimax_coefficients"](w,r,(1,2,4))
        offsets = env["balanced_offsets"](2)
        require(len(z)==k, "support")
        for i,j in enumerate(r):
            co = z[sum(r[:i]):sum(r[:i+1])]
            for a in offsets[:j]:
                b = sum(x*(1+2*(a//2==h//2)+4*(a==h)) for h,x in zip(offsets,co))
                require(math.isclose(b,3*w[i]), "normal equations")
    require(env["minimax_counts"]([.5,.5],6,(1e16,1.,1.))==[3,3] and
            env["minimax_counts"]([1-1e-10,1e-10],2,(1.,1e-16))==[2,0], "allocation")
    # Extract just the two actual scalar kernels. No tensor runtime or source-line offsets.
    funcs = [n for n in ast.walk(gate) if isinstance(n,ast.FunctionDef)
             and n.name in ("guarded_gain","contrasts")]
    scope = {"math":math, "real":env["real"], "torch":SimpleNamespace(is_tensor=lambda _:False,zeros_like=lambda _:0, tanh=math.tanh)}
    exec(compile(ast.Module(body=funcs,type_ignores=[]),"gate","exec"),scope)
    try:
        scope["guarded_gain"](1,1,1,2**-55)
    except ValueError:
        pass
    else:
        raise ValueError("rounded margin")
    for c,a in itertools.product((0.2,1.25,5), repeat=2):
        gamma = scope["guarded_gain"](c,a)
        ref = min(1,0.9/a,0.9*math.sqrt(2*math.log(2))/c)
        require(math.isclose(gamma,ref), "gain")
        obj = SimpleNamespace(steps=3,feedback=a,cap=c,gamma=gamma,guarded=True,capped=True)
        for b in (-2,0,0.4):
            t = 0
            for _ in range(3):
                t = ref*c*math.tanh((b+a*math.tanh(t))/c)
            require(math.isclose(t,scope["contrasts"](obj,b),abs_tol=1e-13), "feedback")


def probes():
    src = [path(p).read_text() for p in (PACKAGE[1],PACKAGE[3])]
    def check(pair):
        scalar_semantics(*(ast.parse(x) for x in pair))
    check(src)
    changes = [(0,"_network(resistance_tuple(resistances))","_network(tuple(resistances))"),
               (0,"u * j > w * i","u * j >= w * i"),
               (0,"u * j > w * i","u / (1 << 1074) * j > w / (1 << 1074) * i"),
               (0,"math.sqrt(2 * h * width) / root","math.sqrt(2 * h * width / (root*root))"),
               (0,"0.5 * (math.sqrt(v) * min(t, beta))**2","0.5 * v * min(t, beta)**2"),
               (1,"0 < safe * feedback < 1","0 < safe * feedback <= 1"),
               (0,"min(s[i], r[i+1])","max(s[i], r[i+1])"),
               (0,"2 * h * width","3 * h * width"),
               (0,"max(near, default=mid)","min(near, default=mid)"),
               (0,"1 + v * parallel","2 + v * parallel"),
               (0,"-float(w)**2","-float(w)**1"),
               (0,"w*c*g[n]","w*g[n]"),
               (1,"(1 - margin) / feedback","1 / feedback"),
               (1,"math.sqrt(2 * math.log(2))","math.sqrt(math.log(2))"),
               (1,"b + self.feedback * x","b - self.feedback * x"),
               (1,"self.cap * torch.tanh(z / self.cap)","2 * self.cap * torch.tanh(z / self.cap)")]
    for i, old, new in changes:
        # Structural replacement in a freshly parsed AST, no ast.unparse or bytecode fixtures.
        before = ast.dump(ast.parse(old,mode="eval").body)
        class Mutate(ast.NodeTransformer):
            changed = False
            def generic_visit(self, node):
                if isinstance(node,ast.expr) and ast.dump(node)==before:
                    self.changed = True
                    return ast.copy_location(ast.parse(new,mode="eval").body,node)
                return super().generic_visit(node)
        pair = [ast.parse(x) for x in src]
        transform = Mutate()
        pair[i] = ast.fix_missing_locations(transform.visit(pair[i]))
        require(transform.changed, "missing mutation site "+old)
        try:
            scalar_semantics(*pair)
        except ValueError as ex:
            if old=="(1 - margin) / feedback" and str(ex)=="guard not representable in binary64":
                continue
            require(str(ex) in ("cache precision","pooling","suffix","clock","cut","network","allocation",
                                "normal equations","gain","feedback","rounded margin","subnormal","large rises","unrepresentable clock"), "unexpected error")
            continue
        raise ValueError("surviving mutation "+old)
    return len(changes) + path_probes()


def path_probes():
    """Execute the actual helpers and call sites with tiny scalar stand-ins."""
    from contextlib import nullcontext
    src = path(PACKAGE[2]).read_text()
    gate = path(PACKAGE[3]).read_text()

    def run(src,gate):
        tree = ast.parse(src)
        router = ast.parse(gate)
        def fun(t,name):
            fn, = [f for f in ast.walk(t) if isinstance(f,ast.FunctionDef) and f.name==name]
            return fn
        def expr(node,**env):
            return eval(compile(ast.Expression(node),"probe","eval"),env)
        mock = SimpleNamespace(errstate=lambda **kw:nullcontext(),max=lambda x:x,
                               asarray=lambda a,**kw:a, float64=float, log=math.log)
        torch = SimpleNamespace(is_tensor=lambda x:hasattr(x,"device"),
                                isfinite=lambda x:SimpleNamespace(all=lambda:True))
        env = dict(np=mock,torch=torch,math=math)
        funcs = [fun(tree,n) for n in ("_expanded","_fraction","_array")]
        for f in funcs:
            f.decorator_list = []
        exec(compile(ast.Module(body=funcs,type_ignores=[]),"helpers","exec"),env)
        require(env["_fraction"](1e-32,.1,1e-25)==0, "between floor")
        require(env["_fraction"](.25,.5,1e-25)==.5, "resolved fraction")
        try:
            env["_array"](SimpleNamespace(dtype=SimpleNamespace(kind="c")))
        except ValueError:
            pass
        else:
            raise ValueError("complex array")
        for name in ("attend","_sparse"):
            calls = [x for x in ast.walk(fun(tree,name)) if isinstance(x,ast.Call)
                     and isinstance(x.func,ast.Name) and x.func.id=="_expanded"]
            require(len(calls)==1,"ratio site")
            logit = 2.**53
            val = expr(calls[0],**env,logits=logit,p=dict(correction=math.log(2)),
                       _scores=lambda x,t:logit,self=SimpleNamespace(x=[0]),ids=0,t=0,correction=2)
            require(val==math.log(2),"ratio sign")
        ids, = [x.value for x in ast.walk(tree) if isinstance(x,ast.keyword) and x.arg=="indices"]
        require(expr(ids,idx=1,self=SimpleNamespace(ids=[2,0,1]))==0,"original rows")
        branch, = [x.args[0] for x in ast.walk(router) if isinstance(x,ast.Call)
                   and isinstance(x.func,ast.Attribute) and x.func.attr=="stack"
                   and isinstance(x.args[0],ast.Tuple)]
        require(expr(branch,z=.25)==(.25,-.25),"path sign")
        condition, = [x.test for x in ast.walk(fun(router,"forward"))
                      if isinstance(x,ast.If) and isinstance(x.test,ast.BoolOp)]
        b = SimpleNamespace(is_floating_point=lambda:False,shape=(8,),device="cpu",detach=lambda:0)
        require(expr(condition,bias=b,torch=torch,logp=SimpleNamespace(size=lambda i:8,device="cpu")),
                "bias dtype")
        guard, = [x.test for x in ast.walk(fun(router,"contrasts")) if isinstance(x,ast.If)
                  and isinstance(x.test,ast.UnaryOp)]
        require(expr(guard,g=Scalar(),f=1),"rounded guard")

    class Scalar:
        def __mul__(self,other):
            return self
        def item(self):
            return 1.
    run(src,gate)
    edits = [('centered + correction','centered - correction',"ratio sign"),
             ('centered + correction','centered + 0',"ratio sign"),
             ('logits - np.max(logits)','logits',"ratio sign"),
             ('_expanded(logits, p["correction"])','logits + p["correction"]',"ratio site"),
             ('_expanded(_scores(self.x[ids], t), np.log(correction))','t',"ratio site"),
             ('between <= floor','between < 0',"between floor"),
             ('not in "iuf"','not in "iufc"',"complex array"),
             ('not bias.is_floating_point()','False',"bias dtype"),
             ('(g * f).item() < 1','(g * f).item() <= 1',"rounded guard"),
             ("indices=self.ids[idx]","indices=idx","original rows"),
             ("(z, -z)","(-z, z)","path sign")]
    for old,new,reason in edits:
        require(src.count(old)+gate.count(old)==1,"missing path mutation "+old)
        try:
            run(src.replace(old,new),gate.replace(old,new))
        except ValueError as ex:
            require(str(ex)==reason, "unexpected mutation failure")
        else:
            raise ValueError("surviving implementation mutation")
    return len(edits)


def wheel():
    with zipfile.ZipFile(path(WHEEL)) as z:
        prefix = "ultrametric_router-0.4.0.dist-info/"
        require(b"\nVersion: 0.4.0\n" in z.read(prefix+"METADATA") and
                b'version = "0.4.0"' in path("pyproject.toml").read_bytes() and
                b'__version__ = "0.4.0"' in path(PACKAGE[0]).read_bytes(), "version")
        record = prefix+"RECORD"
        expected = set(PACKAGE)|{prefix+k for k in ("RECORD","WHEEL","METADATA","top_level.txt")}
        require(not z.testzip() and not z.comment and set(z.namelist())==expected
                and len(z.namelist())==len(expected), "wheel inventory")
        for item in z.infolist():
            require(not item.extra and not item.comment and item.date_time==(2000,1,1,0,0,0),
                    "wheel date or extras")
        for name in PACKAGE:
            require(z.read(name)==path(name).read_bytes(), "wheel mismatch")
        rows = list(csv.reader(io.StringIO(z.read(record).decode())))
        require(len(rows)==len(expected) and {r[0] for r in rows}==expected, "wheel record")
        for name,h,size in rows:
            raw = z.read(name)
            digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            require((h,size)==(("", "") if name==record else ("sha256="+digest,str(len(raw)))),
                    "wheel digest")


def pdf_dates(data):
    payloads = [data]
    for match in re.finditer(rb"(?<!end)stream\r?\n",data):
        try:
            payloads.append(zlib.decompress(data[match.end():]))
        except zlib.error:
            continue
    return re.findall(rb"/(?:CreationDate|ModDate)\s*\(D:(\d{14})",b"\n".join(payloads))


def reduce_data(check_paper=True):
    metrics = runpy.run_path(str(path("code/metrics.py")))
    a = metrics["attention"](read("evidence/attention.json"), read("evidence/controls.json"))
    pilot, final = read("evidence/pilot.json"), read("evidence/final.json")
    require(final["pilot_sha"]==hashlib.sha256(path("evidence/pilot.json").read_bytes()).hexdigest(),
            "pilot commitment")
    for data,flag in ((pilot,False),(final,True)):
        _,info = blocks(path("corpus/train.txt").parent,flag)
        require(data["info"]==info, "raw corpus or block mismatch")
    lm = metrics["language"](pilot, final)
    validation = read("evidence/flat_validation.json")
    matched = read("evidence/matched.json")
    require(validation["info"]==pilot["info"] and matched["info"]==final["info"] and
            matched["torch"]==final["torch"], "matched corpus or runtime")
    for field,name in (("lock_sha","flat_validation"), ("final_sha","final")):
        require(matched[field]==hashlib.sha256(path("evidence/"+name+".json").read_bytes()).hexdigest(),
                "matched commitment "+name)
    metrics["matched_controls"](lm, final, validation, matched)
    # Includes the exact ordered (seed, kind, depth, query ID) grid at both sizes.
    study = read("evidence/study.json")
    s = metrics["frontier"](study,read("evidence/heads.json"),
                            read("evidence/scale_shared.json"))
    scalar = runpy.run_path(str(path(PACKAGE[1])))
    s["depth"] = metrics["depth_controls"](read("evidence/depth.json"), study,
                                          scalar["profile"], scalar["choose_cut"])
    s["veto"] = metrics["residual_control"](read("evidence/veto.json"))
    import decision
    protocol = decision.commitment(path("evidence/PREREG.md").parent)
    lock, fresh, learned = [read("evidence/"+x+".json") for x in
                            ("controller_lock","controllers","learned")]
    require(all(x["protocol"]==protocol and x["torch"]==final["torch"]
                for x in (lock,fresh,learned)), "study commitment")
    require(lock["info"]==pilot["info"] and fresh["info"]==final["info"] and
            fresh["lock"]==hashlib.sha256(path("evidence/controller_lock.json").read_bytes()).hexdigest(),
            "selection commitment")
    extra = dict(A=decision.learned(learned,path("corpus/train.txt").parent,
                                  scalar["profile"],scalar["choose_cut"]),
                 B=decision.controllers(lock,fresh))
    if check_paper:
        tex = path("blind/paper.tex").read_bytes().decode("ascii")
        require(tex.splitlines()[0]==r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi", "TeX header")
        require(tex.count(r"\author{Anonymous}")==1, "anonymous heading")
        pdf = path("blind/paper.pdf").read_bytes()
        require(pdf.startswith(b"%PDF-") and set(pdf_dates(pdf))=={b"20000101000000"}, "PDF")
        tables = metrics["report"](a,lm,s) | decision.tables(extra)
        require(tex.count("% DATA ")==len(tables),"table inventory")
        for key,rows in tables.items():
            require(tex.count("% DATA "+key+"\n"+rows+"\n% END")==1, "table "+key)
        wheel()
    return dict(attention=a, language=lm, frontier=s, decision=extra, killed=probes())


def canonical(data):
    if isinstance(data, dict):
        return {k:canonical(v) for k,v in data.items()}
    if isinstance(data, list):
        return [canonical(x) for x in data]
    if isinstance(data,float):
        require(math.isfinite(data), "nonfinite result")
        return round(data,9)
    return data


def compare(a,b,tol):
    require(type(a)==type(b), "schema")
    if isinstance(a, dict):
        require(a.keys()==b.keys(), "fields")
        for k in a:
            compare(a[k],b[k],tol)
    elif isinstance(a,list):
        require(len(a)==len(b), "length")
        for x,y in zip(a,b):
            compare(x,y,tol)
    elif isinstance(a,float):
        require(math.isclose(a,b,rel_tol=tol,abs_tol=tol), "numeric mismatch")
    else:
        require(a==b, "value mismatch")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--check-numeric",action="store_true")
    args = parser.parse_args()
    cert = read(CERT)
    require(set(cert)=={"format","files","results"} and cert["format"]=="routing-v4", "format")
    require(manifest()==cert["files"], "byte manifest mismatch")
    actual = canonical(reduce_data())
    compare(actual,cert["results"],1e-7 if args.check_numeric else 0)
    print("PASS", "numeric" if args.check_numeric else "strict",
          "flat" if FLAT else "structured", len(FILES), "files;",
          actual["killed"], "AST mutants killed; 15840 base records; 65 frontier + 40 veto contexts; 2160 calibration IDs; 1440 depth controls; 208+65 original, 10+30 matched fits; A: 4 fits / 192 chunk-layer cases; B: 40+80 fits; corpus verified")


if __name__=="__main__":
    main()
