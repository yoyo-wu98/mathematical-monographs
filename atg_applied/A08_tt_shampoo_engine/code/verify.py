"""Portable, offline certificate verification. Requires Python 3.10+ only."""
import argparse
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy
import zipfile

HERE = Path(__file__).resolve().parent
STRUCT = (HERE.parent/"evidence/net_test.json").is_file() and HERE.name=="code"
BASE = HERE.parent if STRUCT else HERE
FILES = """pyproject.toml README.md tt_shampoo/__init__.py tt_shampoo/codec.py tt_shampoo/spectrum.py
tt_shampoo/optimizer.py tt_shampoo/tt_precond.py tt_shampoo/diagnostics.py
tests/test_tt_shampoo.py tests/conftest.py code/bench.py code/quadratics.py code/report.py
code/probes.py code/audit_layers.py evidence/layers.json code/verify.py data/alice.bin evidence/quad_pilot.json
evidence/quad_test.json evidence/net_pilot.json evidence/net_test.json
evidence/probes.json blind/paper.tex blind/paper.pdf
tt_shampoo/normal.py tests/test_release.py code/archive.py code/study.py
code/cross.py code/decisions.py code/attention.py code/mutate.py
code/matched.py evidence/matched_pilot.json evidence/matched_test.json
code/capped.py evidence/cap_plan.json evidence/cap_test.json
data/book1342.bin data/book1661.bin evidence/cross_pilot.json evidence/cross_test.json
evidence/study_pilot.json evidence/study_test.json evidence/decisions.json
evidence/attention.json evidence/terminal.json
code/scale_probe.py evidence/scale_probe.json code/rates.py code/phase.py code/replay_windows.py code/replay_controls.py code/protocol.py
evidence/rates_pilot.json evidence/rates_test.json evidence/phase_plan.json evidence/phase_test.json
dist/tt_shampoo-0.3.3-py3-none-any.whl""".split()
CERT = "evidence/certificate.json"


def path(name):
    return BASE/(name if STRUCT else Path(name).name)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(name):
    return json.loads(path("evidence/"+name+".json").read_bytes())


def canonical(d):
    return (json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def digest():
    result = {}
    for f in FILES:
        b = path(f).read_bytes()
        need(b and not path(f).is_symlink(), f)
        result[f] = dict(bytes=len(b),sha256=sha(b))
    return result


def audit(suite, tasks, methods, grid):
    p = load(suite+"_pilot")
    t = load(suite+"_test")
    need(t["pilot_sha"]==sha(path("evidence/"+suite+"_pilot.json").read_bytes()),"pilot link")
    pil = p["records"]
    test = t["records"]
    def keys(rows):
        a = [(r["task"],r["method"],r["seed"],r["lr"]) for r in rows]
        need(len(a)==len(set(a)),"duplicate")
        return set(a)
    need(keys(pil)==set(itertools.product(tasks, methods, (17,29), grid)),"pilot coverage")
    expected = set()
    for task,method in itertools.product(tasks,methods):
        def score(lr):
            a = [r["loss"] for r in pil if (r["task"],r["method"],r["lr"])==(task,method,lr)]
            return sum(1e100 if x is None else x for x in a)/2,lr
        best = min(grid,key=score)
        need(best == p["chosen"][task][method],"validation selection")
        expected.update((task,method,i,best) for i in range(101,111))
    need(keys(test)==expected,"test separation, coverage or lr")
    for r in test:
        need(r["loss"] is not None and 0<=r["loss"]<1e20 and r["us"]>0 and r["bytes"]>=0,
             "test measurement")
        if suite=="quad":
            near(r["loss"],r["final"]/r["initial"])
            need(r["hit"] is None or 1<=r["hit"]<=100,"first passage")
            need((r["condition"] is not None)==(r["method"] in ("TT2","SGD","Shampoo")),
                 "linear conditions only")
            if r["task"]!="circulant" and r["method"]=="TT2":
                need(r["hit"]==1 and r["loss"] < 1e-20,"oracle step")
        else:
            need(0 < r["opt_us"] <= r["us"],"time")
            for d in r["diag"].values():
                need(0<=d["ratio"]<=1+1e-8 and 0<=d["shrink"]<=1 and d["proxy"]>0,"probe")
            if r["method"] in ("TT1","TT2","Gate"):
                need(len(r["counts"])==len(r["diag"]),"layer coverage")
                for c in r["counts"]:
                    need(sum(c)==120 and min(c)>=0,"route count")
                    if r["method"]!="Gate":
                        need(c[int(r["method"][-1])-1]==120,"forced bond")
    return test, sum(r["loss"] is None for r in pil)


def near(a,b):
    need(math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-10),"numeric discrepancy")


def evidence(hashes):
    r = runpy.run_path(str(path("code/report.py")))
    q, fq = audit("quad",r["QUAD"],r["QM"],(.0001,.001,.003,.01,.02,.05,.1,.3,.5,1.))
    n, fn = audit("net",r["NET"],r["NM"],(.0003,.001,.003,.01,.03,.1,.3))
    tables = r["tables"](q,n,load("probes"))
    layers = load("layers")
    need(len(layers)==70 and len({(a["task"],a["seed"],a["layer"]) for a in layers})==70,
         "audit coverage")
    for a in layers:
        src = next(x for x in n if x["seed"]==a["seed"] and x["task"]==a["task"]
                   and x["method"]=="TT2")["diag"][a["layer"]]
        near(src["ratio"],a["projected"])
        near(src["proxy"],a["proxy"])
        need(0<=a["exact"]<=1.0000001 and a["KT"]>0,"audit range")
    tables["audit"] = r["audit_rows"](layers)
    need(sum((a["projected"]>=.5)!=(a["exact"]>=.5) for a in layers)==30,"ratio audit")
    need(sum((a["proxy"]>1.05)!=(a["KT"]>1.05) for a in layers)==60,"proxy audit")
    upgrade_checks()
    tables.update(r["upgrade"](load))
    tables.update(r["interventions"](load))
    paper = path("blind/paper.tex").read_text(encoding="ascii")
    need(r"\author{Anonymous submission\\Affiliation withheld}" in paper,"byline")
    for k,v in tables.items():
        need(r["tex"](v) in paper, "table mismatch: "+k)
    with zipfile.ZipFile(path(FILES[-1])) as z:
        wheel_check(z)
        for f in FILES:
            if f.startswith("tt_shampoo/"):
                need(z.read(f)==path(f).read_bytes(),"wheel drift")
    tokens = path("data/alice.bin").read_bytes()
    need(len(tokens)==134962 and max(tokens)==26,"corpus")
    return dict(schema=3, files=hashes, pilot_failures=[fq,fn],
                test_runs=[len(q),len(n)], tables=tables)


class Scalar(float):
    def __getitem__(self,index):
        return float(self)


def mutations():
    """Compile only selected functions, with scalar adapters and no ML imports."""
    cases = [
        ("tt_precond","denominator",ast.Add,ast.Sub,
         lambda f: abs(f(Scalar(.4),Scalar(.5),True)-.8)<1e-10),
        ("optimizer","route",ast.GtE,ast.Lt,
         lambda f: f(dict(ratio=.5,inflation=1),"auto",.5,None,1.05)==2),
        ("optimizer","route",ast.Gt,ast.Lt,
         lambda f: f(dict(ratio=.6,inflation=1.1),"auto",.5,"muon",1.05)=="muon"),
        ("diagnostics","inflation",ast.Div,ast.Mult,
         lambda f: f(4,6,2)==(1.5,3.)),
        ("codec","layout",ast.Gt,ast.Lt,
         lambda f: f((1,7/16,3/16,1/16),.125)==((8,4,2,1),4,6)),
        ("codec","shared",ast.Sub,ast.Add,
         lambda f: f([.125,.9],2,2,0)==(0.,.75)),
        ("codec","decode",ast.Sub,ast.Add,
         lambda f: f(2,(1,1),.5)==(.5,-.5))]
    for module,name,old,new,predicate in cases:
        root = ast.parse(path("tt_shampoo/"+module+".py").read_text(encoding="utf8"))
        fn = next(t for t in root.body if isinstance(t,ast.FunctionDef) and t.name==name)
        def execute():
            scope = dict(np=math, math=math)
            deps = [n for n in root.body if name=="decode" and getattr(n,"name",None)=="layout"]
            exec(compile(ast.Module(body=deps+[fn],type_ignores=[]),"<probe>","exec"),scope)
            return predicate(scope[name])
        need(execute(),"unmodified probe: "+name)
        class Change(ast.NodeTransformer):
            count = 0
            def generic_visit(self,node):
                if isinstance(node,old):
                    self.count += 1
                    return new()
                return super().generic_visit(node)
        change = Change()
        change.visit(fn)
        try:
            survived = execute()
        except ValueError as exc:
            # A mutated cell count or midpoint can trip the independent
            # representation guard before reaching the numerical oracle.
            if (name,str(exc)) not in {
                    ("layout","cell count outside binary64 midpoint range"),
                    ("decode","unrepresentable midpoint")}:
                raise
            survived = False
        need(change.count and not survived,"surviving mutant: "+name)
        print("KILL",name,old.__name__,new.__name__)
    return len(cases)


def numeric():
    probe = load("probes")
    need(len(probe["cases"])==2,"two witnesses required")
    need([a["n"] for a in probe["sweep"]]==[8,16,32,64],"sweep coverage")
    for s,case in enumerate(probe["cases"]):
        for key in ("x","fit"):
            need(len(case[key])==2 and all(len(row)==2 for row in case[key]),"2x2 witness")
        need(case["info"]["skew"] is bool(s),"sector order")
        near(case["info"]["shrink"],1.)
        near(case["info"]["proxy"],1.)
        g = [1,2,3,-4]
        def C(x):
            a,b,c,d = x
            return [d,-c,-b,a] if s else [a,-b,-c,d]
        x = sum(case["x"],[])
        for i,z in enumerate(sum(case["fit"],[])):
            near(x[i]+.8*C(x)[i],g[i])
            near(z,1.21*g[i]+.8*C(g)[i])
        near(case["info"]["ratio"],.8)
        need(case["info"]["skew"]==bool(s),"sector")
    for a in probe["sweep"]:
        need(a["fit_us"]>0 and a["solve_us"]>0 and a["float64"]["bytes"]==32*a["n"]**2,
             "kernel witness")
        need(all(math.isfinite(a[k]["residual"]) and a[k]["residual"]>=0
                 for k in ("float64","fp16","int8")),"residual")
        need(a["float64"]["residual"]<1e-10,"solve residual")
        for k,b in (("fp16",2),("int8",1)):
            need(a[k]["bytes"]==4*b*a["n"]**2+8,"payload")
    rows = [[9,1,1,6,6],[1,9,2,2,9]]
    l,r = [sum(x*x for x in a)+5 for a in rows]
    near(l,160)
    near(r,176)
    f = lambda t:(1+t)**2/(2*(81*t*t+1))
    need(f(math.sqrt(r/l))<f(1),"line search")
    for row in load("quad_test")["records"]+load("quad_pilot")["records"]:
        if row["loss"] is None:
            need(1<=row["failed_at"]<=100,"failure step")
            continue
        col={"SGD":"raw","Shampoo":"marginal","TT2":"oracle"}.get(row["method"])
        if col:
            near(row["condition"],row["spec"][col])
        else:
            need(row["condition"] is None,"no fixed metric")
        spec = row["spec"]
        if row["task"]=="circulant":
            near(spec["marginal"],81*math.sqrt(r/l))
            near(spec["oracle"],81*(r-5)/(l-5))
        elif row["task"] in ("parity16","skew"):
            rho = 15/17 if row["task"]=="parity16" else .8
            near(spec["ratio"],rho)
            near(spec["raw"],(1+rho)/(1-rho))
            near(spec["marginal"],spec["raw"])
            near(spec["oracle"],1.)
            if row["method"]=="SGD" and row["lr"]==1:
                near(row["loss"]/rho**200,1.)
                need(row["hit"]==math.ceil(math.log(1e-6)/(2*math.log(rho))),"analytic first hit")
        if row["task"]!="circulant" and row["method"]=="TT2":
            hit=next((t for t in range(1,101) if (1-row["lr"])**(2*t)<=1e-6),None)
            need(row["hit"]==hit,"supplied hit")
    need(mutations()==7,"probe coverage")
    # Re-test the semantic path without relying on any file digest.
    decision=runpy.run_path(str(path("code/protocol.py")))["decision"]
    limit=load("matched_pilot")["limit"]
    for name,book,seed,step,count in (("matched_test",1342,801,33,1),
                                      ("phase_test",1661,903,65,6)):
        events=[e for r in load(name)["records"] if (r["book"],r["seed"])==(book,seed)
                and r["method"] in ("Gate","Paid") for e in r["events"] if e["step"]==step]
        need(len(events)==count,"screen controls")
        for e in events:
            need(e["screen"] and not decision(e,limit,need),"negative control")
            for upper in (limit+1,limit-1e-7):
                try:
                    decision(dict(e,bounds=[e["bounds"][0],upper]),limit,need)
                except ValueError as exc:
                    need(str(exc)=="indecisive screen","wrong screen rejection")
                else:
                    raise ValueError("surviving upper-endpoint fault")
        print("KILL",name,"negative screen: straddle and guard",count)


def main():
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    for flag in ("check","check-numeric","write"):
        modes.add_argument("--"+flag,action="store_true")
    args = p.parse_args()
    hashes = digest()
    if not args.write:
        need(load("certificate")["files"]==hashes,"file digest mismatch")
    payload = canonical(evidence(hashes))
    if args.write or args.check_numeric:
        numeric()
    if args.write:
        with path(CERT).open("xb") as f:
            f.write(payload)
    need(path(CERT).read_bytes()==payload,"certificate mismatch")
    print("PASS", "structured" if STRUCT else "flat",len(hashes),"files",
          len(payload),sha(payload))



def wheel_check(z):
    import csv,base64
    prefix='tt_shampoo-0.3.3.dist-info/'
    record=prefix+'RECORD'
    files={f for f in FILES if f.startswith('tt_shampoo/')} | {
        prefix+n for n in ('WHEEL','METADATA','top_level.txt','RECORD')}
    need(set(z.namelist())==files and len(z.namelist())==len(files) and not z.testzip(),
         'wheel members')
    need(not z.comment and all(i.date_time==(2000,1,1,0,0,0) and not i.extra and not i.comment
                               for i in z.infolist()),'wheel metadata')
    need(b"Version: 0.3.3" in z.read(prefix+'METADATA') and
         b'__version__ = "0.3.3"' in z.read('tt_shampoo/__init__.py')
         and b'version = "0.3.3"' in path("pyproject.toml").read_bytes(),'version')
    rows=list(csv.reader(z.read(record).decode().splitlines()))
    need(len(rows)==len(files) and {r[0] for r in rows}==files,'RECORD coverage')
    for n,h,k in rows:
        if n==record:
            need(not h and not k,'RECORD self')
        else:
            b=z.read(n)
            expected=base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip('=')
            need(h=='sha256='+expected and str(len(b))==k,'RECORD digest')


def upgrade_checks():
    from statistics import median
    import random
    tools=runpy.run_path(str(path('code/protocol.py')))
    def digest(name):
        return sha(path('evidence/'+name+'.json').read_bytes())
    def grid(rows,expected,fields):
        keys=[tuple(r[k] for k in fields.split()) for r in rows]
        need(len(keys)==len(set(keys)) and set(keys)==set(expected),'coverage '+fields)
    for n,h in [(1342,'ceb57e374295fa4936ab4f3fdb32a32bc8371765688ed76468693ef390e4d3c7'),
                (1661,'6372fc3adc9d0d2ff8c827e7815a8e20a863c25145362c50ee2e8bfd20f4d047')]:
        need(sha(path(f'data/book{n}.bin').read_bytes())==h,'book')
    for name,expected in [('decisions',120),('attention',160),('terminal',70)]:
        rows=load(name)
        need(len(rows)==expected,'window count')
        if name!='terminal':
            fields='book seed step'
            axes=[(1342,1661),range(301,307) if name=='decisions' else (501,502),range(1,161,16)]
            if name=='attention':
                fields+=' layer'
                axes.append(('qkv','out','up','down'))
            grid(rows,itertools.product(*axes),fields)
        else:
            def key(r):
                return r['task'],r['seed'],r['layer']
            references={key(a):a for a in load('layers')}
            need({key(r) for r in rows}==set(references),'terminal layers')
            for r in rows:
                a=references[key(r)]
                need(abs(a['projected']-r['legacy'])<1e-10,'terminal link')
                near(r['Q'],a['KT'])
                near(r['r'],a['exact'])
                near(r['legacy'],a['projected'])
        for r in rows:
            need(0<=r['r']<=1 and 0<=r['rhat']<=1 and r['Q']>0 and r['I']>0,'window')
            need(r['above']==(r['I']>12) and r['qabove']==(r['Q']>1.05),'screen')
            need(r['choice']==('muon' if r['above'] else 2 if r['rhat']>=.5 else 1),'route')
            if name!='terminal':
                near(r['I'],r['dense1'])
                near(r['Q'],r['denseQ'])
                near(r['T'],r['raw'])
                need(r['dense2']>0 and r.get('rejects',0)==0,'decoded audit')
                # The relative correction radius also bounds the condition ratio.
                need(1/19-1e-8<=r['dense2']/r['dense1']<=19+1e-8,'condition envelope')
        if name!='terminal':
            joint=[sum((r['r']>=.5)==x and (r['dense2']<r['dense1'])==y for r in rows)
                   for x,y in ((1,1),(1,0),(0,1),(0,0))]
            need(joint==([72,48,0,0] if name=='decisions' else [81,41,31,7]),
                 'joint Better confusion')
            branch=[r for r in rows if not r['above']]
            used=[sum((r['choice']==2)==x and (r['dense2']<r['dense1'])==y for r in branch)
                  for x,y in ((1,1),(1,0),(0,1),(0,0))]
            need(used==([58,37,0,0] if name=='decisions' else [49,21,20,4]),
                 'nonpolar Better confusion')
            need(joint[1]+joint[2]==(48 if name=='decisions' else 72),'joint disagreement')
            need(all((r['r']>=.5)==(r['rhat']>=.5) and r['above']==(r['dense1']>12)
                     and r['qabove']==(r['denseQ']>1.05) for r in rows),'online labels')
    for suite in ('study','cross'):
        p,t=load(suite+'_pilot'),load(suite+'_test')
        need(t['pilot_sha']==digest(suite+'_pilot'),'new pilot link')
        if suite=='study':
            groups=[(k,m) for k in (1342,1661) for m in
                'AdamW AdamRMS Polar SOAP Shampoo TT1 Long Sym Power TT2 Clip Ratio Inflate Gate Shuffle'.split()]
            rates=(.003,.01,.03)
            seeds=range(301,307)
            field='book'
        else:
            groups=[(k,m) for k in ('parity16','skew','circulant','bilinear')
                    for m in ('Known','KnownRMS','Fit','FitRMS','Scaled')
                    if m!='Scaled' or k in ('parity16','skew')]
            rates=(.0001,.001,.003,.01,.02,.05,.1,.3,.5,1.)
            seeds=range(401,411)
            field='task'
        grid(p['records'],((k,m,s,x) for k,m in groups for s in (211,223) for x in rates),
             field+' method seed lr')
        grid(t['records'],((k,m,s,p['chosen'][str(k)][m]) for k,m in groups for s in seeds),
             field+' method seed lr')
        for k,m in groups:
            def score(lr):
                return sum(1e100 if r['loss'] is None else r['loss'] for r in p['records']
                           if (r[field],r['method'],r['lr'])==(k,m,lr))
            need(min(rates,key=score)==p['chosen'][str(k)][m],'new selection')
        if suite=='cross':
            for r in t['records']:
                need(r['loss'] is not None and [c['step'] for c in r['checks']]==[1,9,49,97],
                     'frozen checkpoints')
                need((r['clock'] is None)==(r['hit'] is None),'censor')
                if r['method']=='Scaled':
                    need(r['hit']==(56 if r['task']=='parity16' else 31),'scaled rate')
                if r['method']=='Known' and r['task']!='circulant':
                    need(r['hit']==1,'known hit')
                    for c in r['checks']:
                        near(c['K'],1.)
    p=load('study_pilot')
    need(.8*min(r['seconds'] for r in p['records'])==p['budget'],'time freeze')
    plan=load('cap_plan')
    gate=[e for r in p['records'] if r['method']=='Gate' for e in r['events']]
    need(plan['pilot_sha']==digest('study_pilot') and plan['limit']==median(e['bounds'][0] for e in gate)
         and plan['threshold']==median(e['ratio'] for e in gate) and plan['cap']==622592
         and plan['budget']==p['budget'],'cap plan')
    need(load('cap_test')['plan_sha']==digest('cap_plan'),'cap link')
    grid(load('cap_test')['records'],itertools.product((1342,1661),range(601,607),
         ('TT1','Long','TT2','Sym','Gate','Shuffle'),(.003,)),'book seed method lr')
    mp=load('matched_pilot')
    w=mp['windows']
    grid(w,itertools.product((1342,1661),(701,702),range(1,161,16)),'book seed step')
    near(mp['limit'],median(r['I'] for r in w))
    near(mp['threshold'],median(r['ratio'] for r in w))
    mt=load('matched_test')
    need(mt['pilot_sha']==digest('matched_pilot'),'same-window link')
    grid(mt['records'],itertools.product((1342,1661),range(801,807),('Gate','Shuffle'),(.003,)),
         'book seed method lr')
    for name in ('study_pilot','study_test','cap_test','matched_test'):
        rows=load(name)['records']
        pilot=name=='study_pilot'
        cap=name in ('cap_test','matched_test')
        if name=='matched_test':
            plan=mp
        for r in rows:
            c=r['curve']
            need(c[0][:2]==[0,0.] and all(a[1]<b[1] for a,b in zip(c,c[1:])) and
                 all(z[0]==16*i and z[2]>0 and (z[3] is None if pilot else z[3]>0)
                     for i,z in enumerate(c)),'curve')
            near(c[10][2 if pilot else 3],r['loss'])
            near(c[10][1],r['seconds'])
            need(r['hit']==next((z[1] for z in c[:11] if z[2]<=2.25),None),'quality')
            if not pilot and name!='matched_test':
                need(c[-1][1]>=p['budget'] and r['timed']==[z for z in c if z[1]<=p['budget']][-1],
                     'deadline')
            need(r['peak']>0 and (not cap or r['peak']<=622592),'memory cap')
            if r['method'] in ('Gate','Shuffle','Ratio','Inflate','TT2','Long','TT1','Power','Clip','Sym'):
                need([e['step'] for e in r['events']]==list(range(1,c[-1][0]+1,16)),'refresh')
            width=((12 if cap else 15) if r['method']=='Long' else (5 if cap else 8))
            need(r['peak']==tools['peak'](r,width),'reconstructed peak')
            if r['method'] in ('Gate','Inflate'):
                for e in r['events']:
                    limit=plan['limit'] if cap else 12
                    threshold=plan['threshold'] if cap else .5
                    above=tools['decision'](e,limit,need)
                    two=r['method']=='Inflate' or e['ratio']>=threshold
                    need(e['choice']==('muon' if above else 2 if two else 1),'online choice')
            if r['method']=='Shuffle':
                ref=next(a for a in rows if a['method']=='Gate' and a['book']==r['book']
                         and a['seed']==r['seed'] and (not pilot or a['lr']==r['lr']))
                expected=[e['choice'] for e in ref['events'][:10]]
                random.Random(r['seed']+99).shuffle(expected)
                need(all(e['choice']==expected[i%10] for i,e in enumerate(r['events'])),
                     'seeded permutation')
    tools['check'](load,digest,need)


if __name__=='__main__':
    main()
