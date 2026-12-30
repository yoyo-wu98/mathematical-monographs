"""Offline verifier: no checkpoint or fixed working directory."""
import argparse
import ast
import base64
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile
import unicodedata

sys.dont_write_bytecode=True
os.environ["TZ"]="UTC"
for name,value in dict(OMP_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="",PYTORCH_ENABLE_MPS_FALLBACK="0",
        MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1").items():
    os.environ[name]=value
sys.path.insert(0,str(Path(__file__).resolve().parent))
from a06_layout import ROOT, FILES, WHEEL, PKG, MEMBERS
from report import summary,fragment,require,read,FMTS,real_summary,PINS,valid_shift
from reductions import collect,empirical,finite,keys,validate_primary

CERT=ROOT/'evidence/a06_certificate.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return list(map(rounded,obj))
    return float(format(obj,".14g")) if isinstance(obj,float) else obj


def wheel():
    base='tri_quant-0.2.1.dist-info/'
    names=set(PKG+[base+k for k in ('METADATA','WHEEL','top_level.txt','RECORD')])
    with zipfile.ZipFile(ROOT/WHEEL) as z:
        require(set(z.namelist())==names and len(z.namelist())==len(names)
                and not z.testzip() and not z.comment,'wheel inventory')
        for i in z.infolist():
            require(i.date_time==(2020,1,1,0,0,0) and not i.extra and not i.comment,'wheel dates')
        for f in PKG:
            require(z.read(f)==(ROOT/f).read_bytes(),'wheel source: '+f)
        rows=list(csv.reader(z.read(base+'RECORD').decode().splitlines()))
        require(len(rows)==len(names) and {x[0] for x in rows}==names,'RECORD census')
        for f,h,n in rows:
            if f==base+'RECORD':
                require(not h and not n,'self hash')
                continue
            data=z.read(f)
            code=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
            require(h=='sha256='+code and str(len(data))==n,'wheel digest')
        require(b'Version: 0.2.1' in z.read(base+'METADATA'),'wheel version')


def inputs():
    meta=read('inputs')
    require(digest(ROOT/'evidence/inputs.json')=='a90bba86d81eec99367d771bd3186a21901719958d2fc4eb5dfe6c0e4183328c','protocol input digest')
    require(meta['protocol']==digest(ROOT/'evidence/protocol.md'),'protocol changed')
    require(digest(ROOT/'evidence/confirmation.md')=='90acf1bffadd4495f98bd67ab45a233e1b29da9e0e183001828d318c666318f5','confirmation plan')
    tx=read('transfer')
    require(tx['plan']==digest(ROOT/'evidence/extension.md') and
            digest(ROOT/'evidence/transfer.json')=='e64de469cd33afe695e94c6e5fefe1a62f6dfba8bcf2e4d4b49b731b00378f91','transfer binding')
    d=read('real')
    require(d['model']==meta['model']==PINS['model'] and
            all(re.fullmatch('[0-9a-f]{64}',v) for v in d['model'].values()),'model hashes')
    for key in ('train','test'):
        keys(d[key],'parquet count tokens')
        require(d[key]==PINS[key] and d[key]['parquet']==meta['splits'][key]['parquet'],'input hashes')
    for row in d['rows']:
        require(len(row['shifts'])==48,'tuple count')
        for i,t in enumerate(row['shifts']):
            valid_shift(t,i%2==0,row['method']=='aligned')
    real_summary(d,read('clean'))
    ctrl=read('controlled')
    keys(ctrl,'trials headers sweep')
    keys(ctrl['sweep'],'rtn had lr rl joint')
    finite(ctrl)
    require(len(ctrl['headers'])==3 and len(ctrl['trials'])==16,'controlled rows')
    for a in ctrl['sweep'].values():
        keys(a,'theory empirical se')
    for h in ctrl['headers']:
        keys(h,'theory empirical se total first bits')
        require(len(h['first'])==h['bits'] and not set(h['first'])-set('01'),'wire layout')
    for a in ctrl['trials']:
        keys(a,['seed','condition','risk','dither',*FMTS])
        require(len(a['condition'])==3 and min(a['condition'])>=1,'chain dimensions')
        for k in ('risk','dither'):
            keys(a[k],ctrl['sweep'])
        for f in FMTS:
            keys(a[f],'chain gated')
            keys(a[f]['chain'],ctrl['sweep'])
            keys(a[f]['gated'],'rtn smooth had lr rl joint aligned')
    
    validate_primary(read('primary'))


def observations():
    inputs()
    res=summary()
    res['interventions']=collect()
    return res


def narrative(data,tex,pdf):
    """Match contextual claims, not bare values that might occur in a table."""
    from reductions import ppl,paired
    r=data['interventions']
    c=r['confirm']
    a=r['controls']
    s=r['primary_census']
    u=r['parity']
    v=a['validation']
    dv,se,_=paired(v['rtn'],v['smooth'])
    joint,err,_=a['delta']['joint']
    def sci(x):
        m,e=format(x,'.2e').split('e')
        return f'{m}×10{int(e)}'
    def norm(raw):
        t=unicodedata.normalize('NFKC',raw)
        t=re.sub(r'(?<=[a-z])-\s*\n\s*(?=[a-z])','',t)
        t=t.replace('−','-').replace('–','--').replace(r'\times','×')
        return ''.join(x for x in t if not x.isspace() and x not in '$^{}')
    claims=[
        f"raises perplexity from {ppl(c['rtn']):.2f} to {ppl(c['joint_vo']):.2f}.",
        f"query and key gives {ppl(c['joint_qk']):.2f}.",
        f"The full policy scores {ppl(c['joint']):.2f}.",
        f"reverting the value pair reduces {ppl(a['loss']['pulled']):.2f} to {ppl(c['repair_all']):.2f}.",
        f"fixed value metric gives {ppl(r['test']['orient']):.2f}.",
        f"scores {ppl(r['test']['safe']):.2f} in the original short test, against {ppl(r['test']['smooth']):.2f}",
        "approximately %s for attention, %s for the MLP and %s for logits."%tuple(map(sci,data['clean'])),
        f"Dense Joint minus None is {joint:+.6f} nats (SE {err:.6f}).",
        f"Joint and Reverse used {s['minimum']}--{s['maximum']} iterations; {s['caps']} of {s['count']} head or MLP fits",
        f"maximum relative metric discrepancy {sci(u['metric'])}",
        f"approximate maxima of {sci(u['local'])} relative layer error, {sci(u['logits'])} relative final logit error and {sci(u['nll'])} absolute mean NLL change.",
        f"peaks at approximately {sci(u['explicit'])} relative error.",
        f"all {len(r['test'])-1} suffix tests give zero measured relative prefix difference",
        f"Safe and Bounded now score {ppl(a['loss']['safe']):.4f} and {ppl(a['loss']['bounded']):.4f} PPL.",
        f"RTN, Smooth and Safe score {ppl(v['rtn']):.3f}, {ppl(v['smooth']):.3f} and {ppl(v['safe']):.3f}.",
        f"RTN minus Smooth is {dv:+.4f} nats (SE {se:.4f}).",
        f"It wins {r['chunk_wins']} of 585 contexts."
    ]
    require(u['prefix']==0,'nonzero prefix')
    for kind,source in [('TeX',tex),('PDF',pdf)]:
        text=norm(source)
        for claim in claims:
            require(text.count(norm(claim))==1,kind+' prose: '+claim)
    print('PASS:',len(claims),'contextual prose checks in TeX and rendered PDF')


def tables(data):
    tex=(ROOT/'blind/paper.tex').read_text(encoding='ascii')
    require(tex.splitlines()[0]==r'\ifx\XeTeXversion\undefined\pdfoutput=1\fi' and
            'Anonymous submission' in tex,'manuscript')
    pdf=ROOT/'blind/paper.pdf'
    info=subprocess.check_output(['pdfinfo',str(pdf)]).decode()
    require(18<=int(re.search(r'Pages:\s*(\d+)',info)[1])<=24 and
            re.search(r'CreationDate:.*Jan\s+1 00:00:00 2020 UTC',info) and
            'Author:' not in info and b'/ID[<'+b'0'*32+b'><'+b'0'*32+b'>]' in pdf.read_bytes(),
            'normalized PDF')
    raw=subprocess.check_output(['pdftotext','-layout',str(pdf),'-']).decode()
    def line(x):
        return ''.join(unicodedata.normalize('NFKC',x).replace('−','-').split())
    narrative(data,tex,raw)
    text=[line(x) for x in raw.splitlines()]
    bodies=[fragment(data,k) for k in (*FMTS,'paired','comm','sweep','header','chain','gated')]
    bodies+=list(empirical(data['interventions']).values())
    for body in bodies:
        require(tex.count(body)==1,'TeX rows: '+body[:65])
        wanted=[line(x.replace('&','').replace(chr(92),'')) for x in body.splitlines()]
        require(any(text[i:i+len(wanted)]==wanted for i in range(len(text))),
                'PDF rows: '+str(wanted[:1]))
    print('PASS:',len(bodies),'numeric tables in TeX and rendered PDF')


def check():
    cert=json.loads(CERT.read_text())
    keys(cert,'schema sha256 observations')
    require(cert['schema']==3 and set(cert['sha256'])==set(FILES),'file manifest')
    archive=ROOT/'A06_blind.zip'
    if archive.is_file() and not archive.is_symlink():
        # Distribution with an attached archive: require an exact mirror.
        with zipfile.ZipFile(archive) as z:
            require(sorted(z.namelist())==sorted(MEMBERS) and not z.comment,'ZIP inventory')
            for item in z.infolist():
                require(item.date_time==(2020,1,1,0,0,0) and not item.extra and not item.comment
                        and z.read(item)==(ROOT/item.filename).read_bytes(),'ZIP member: '+item.filename)
    else:
        actual=set()
        for p in ROOT.rglob('*'):
            require(not p.is_symlink(),'unexpected link')
            rel=p.relative_to(ROOT).as_posix()
            if p.is_dir():
                require(any(f.startswith(rel+'/') for f in FILES),'unexpected directory')
            else:
                actual.add(rel)
        require(actual==set(MEMBERS),'unexpected or missing member')
    for f in FILES:
        require(digest(ROOT/f)==cert['sha256'][f],'file changed: '+f)
    wheel()
    data=observations()
    require(rounded(data)==cert['observations'],'observation mismatch')
    tables(data)
    print('PASS: inventory, RECORD, schemas, inputs, solver traces, grids, paired losses and certificate')


def mutate(fn, expression, replacement):
    """One structural substitution; no byte offsets or source line numbers."""
    tree = ast.parse(inspect.getsource(fn))
    src = ast.dump(ast.parse(expression, mode="eval").body, include_attributes=False)
    class Edit(ast.NodeTransformer):
        hits = 0
        def visit(self, node):
            if isinstance(node, ast.expr) and ast.dump(node, include_attributes=False) == src:
                self.hits += 1
                return ast.copy_location(ast.parse(replacement, mode="eval").body, node)
            return super().visit(node)
    edit = Edit()
    tree = ast.fix_missing_locations(edit.visit(tree))
    require(edit.hits == 1, "mutation site not unique: "+expression)
    scope = dict(fn.__globals__)
    exec(compile(tree, "<structural test>", "exec"), scope)
    return scope[fn.__name__]


def numeric():
    import numpy as np
    import torch
    from benchmarks.controlled import witness, variants, dither
    from tri_quant import gauge_3way as g, dyadic_align as dy, modules as mod
    torch.set_num_threads(1)
    fs, v = witness()
    obs = read("controlled")
    for name, factors in variants(fs, v).items():
        got = g.risk(factors, v)
        require(math.isclose(got, obs["sweep"][name]["theory"], rel_tol=1e-10), name)
        require(np.allclose(factors[0]@factors[1]@factors[2], np.diag([27, 2]), atol=1e-9), "orbit")
        sample = dither(factors, v, np.random.default_rng(721), 65536)
        require(abs(float(sample.mean())-got) <= 6*sample.std()/256, "dither")
    s = g.balance(fs, v)
    require(s.converged and abs(g.risk(s.factors, v)-15025/27) < 1e-7, "stationarity")
    scalar = [np.array([[1.2]])]*3
    for j, groups in enumerate((((0, 1, 2),), ((0, 1), (2,)), ((0,), (1,), (2,)))):
        p = dy.align(scalar, groups=groups)
        require(sum(p.exponents) == j+1 and p.bits == 22+7*j and p.kkt < 1e-9, "carry")
        rng = np.random.default_rng(722)
        samples = []
        for i in range(8192):
            bits, out = dy.encode_decode(scalar, p, rng)
            if i == 0:
                require(bits == obs["headers"][j]["first"], "wire bits")
            samples.append((float(out.item())-1.2**3)**2)
        require(math.isclose(p.risk, obs["headers"][j]["theory"], rel_tol=1e-10)
                and math.isclose(float(np.mean(samples)), obs["headers"][j]["empirical"],
                                 rel_tol=1e-9), "wire replay")
    unit = np.eye(2)*8.
    mx = torch.tensor([6., -6., 2.5, 5., 0.5]+[0.]*27)
    def close(a,b,tol):
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(close(a[k],b[k],tol) for k in a)
        if isinstance(a,(list,tuple)):
            return len(a)==len(b) and all(close(x,y,tol) for x,y in zip(a,b))
        if isinstance(a,str):
            return a==b
        return math.isclose(a,b,rel_tol=1e-6,abs_tol=tol)
    from benchmarks.controlled import suite
    from benchmarks.cross import suite as crossed
    require(close(suite(),obs['trials'],4e-9),'controlled suite')
    require(close(crossed(),read('cross'),1e-9),'crossed suite')
    def midpoint(fn):
        x=torch.tensor([6.,1.625,-1.625]+[0.]*29)
        return fn(x)[:3].tolist()==[6.,1.5,-1.5]
    tests = [
        (mod.quantize,'t < 2','t < 1.6',midpoint),
        (g.terms,'x*z*sq(b)','2*x*z*sq(b)',lambda f:
             math.isclose(sum(f(s.factors,v).values()),15025/27,rel_tol=1e-9)),
        (g.terms, "x*y*z*n*p", "x*y*z*n", lambda f:
            math.isclose(sum(f(s.factors, v).values()), 15025/27, rel_tol=1e-9)),
        (g._gram, "2*j", "j", lambda f:
            np.allclose(np.ldexp(*f(unit, None, 1.)), np.eye(2)*32)),
        (dy._split, "j < rem", "j <= rem", lambda f: f(1, 3) == [1, 0, 0]),
        (dy._ceil_log_product, "p.bit_length()-q.bit_length()", "p.bit_length()+q.bit_length()",
             lambda f: f([1.2]*3) == 1),
        (mod.quantize, '6 if fmt == "mxfp4" else 7', "4",
             lambda f: f(mx)[:5].tolist() == [6., -6., 2., 4., 0.5])]
    for fn, before, after, oracle in tests:
        require(oracle(fn), "original fails: "+fn.__name__)
        require(not oracle(mutate(fn, before, after)), "surviving mutant: "+fn.__name__)
    print("PASS: chain, dither, packed replay, 7/7 semantic AST mutants killed")
    print("No external model inference performed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--check-numeric", action="store_true")
    args = cli.parse_args()
    check() if args.check else numeric()
