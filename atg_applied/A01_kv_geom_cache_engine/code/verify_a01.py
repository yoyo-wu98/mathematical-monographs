"""A01: offline audit of records, numerical claims and executable cache semantics."""
import ast
import base64
import csv
import io
import zipfile
import sys
import math
import json
import hashlib
import os
from pathlib import Path
import argparse
import tempfile
import subprocess
import shutil
from statistics import mean, median
from collections import Counter

if not __debug__:
    raise SystemExit('Run with assertions enabled')
os.environ.update(OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTORCH_ENABLE_MPS_FALLBACK='0',
                  PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', HF_HUB_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
root = here.parent if here.name == 'code' and (here.parent/'evidence/records/selection.json').is_file() and not (here/'a01_certificate.json').is_file() else here
N = (512, 2048, 4096, 8192)
F, A, K, H, C, G, S = MAIN = ('FP16','Naive4','KIVI4','H2O','KIVI4+CPU','Geom4','Geom+SafeEvict')
OLD = 'Geom+evict'
PAIR = (K,C,G)
short = {F:F, A:A, K:K, H:H, C:'K+CPU', G:G, S:'Safe', OLD:'Old'}
modules = '__init__ batch build_cpu calibration controls diagnostics eviction gauge hf_cache native packed quant'.split()
sources = ['code/kv_geom_cache/'+m+'.py' for m in modules]+['code/kv_geom_cache/decode.c']
test = 'code/tests/test_kv_geom_cache.py'
records = ('model layers pilot_model pilot_layers holdout r2_model r2_base r2_folded r2_paired '
           'r2_validation r2_test selection failed_selection failed_r2_model failed_r2_paired '
           'failed_r2_test failed_r2_validation runners protocols diagnostics_a01 legacy_source probe pages windows cohort serial').split()
inputs = sources + [test, 'code/diagnose_a01.py', 'evidence/records/BENCHMARK_REPORT.md'] + [
    'evidence/records/'+s+'.json' for s in records]
version='0.4.0'
wheel=f'code/kv_geom_cache-{version}-py3-none-any.whl'
design_sources='code/design_v03.json'
inputs += [design_sources, 'code/tests/pytest.ini']
scripts=['code/'+x+'.py' for x in ('study','page_bench','cohort','serial','make_wheel')]
inputs+=scripts+[wheel,'evidence/records/design.sha256','evidence/records/probe.bin']
extra = ['code/verify_a01.py','blind/paper.tex','blind/paper.pdf','REVIEW.md']
cert = 'evidence/a01_certificate.json'


def find(name):
    path = Path(name)
    options = [root/path, here/path, here/path.name]
    if path.parts[0]=='code':
        options.extend((here/Path(*path.parts[1:]), here/path.name))
    if path.parts[0]=='evidence':
        options.append(here/Path(*path.parts[1:]))
    for p in options:
        if p.is_file() and not p.is_symlink():
            return p
    raise FileNotFoundError(name)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def content(name):
    return find(name).read_bytes()


def load(name):
    def unique(items):
        assert len(items)==len(dict(items))
        return dict(items)
    def finite(x):
        v=float(x)
        assert math.isfinite(v)
        return v
    return json.loads(content('evidence/records/'+name+'.json'),object_pairs_hook=unique,
                      parse_float=finite,parse_constant=finite)


def by(d):
    a = {r['method']:r for r in d['rows']}
    assert len(a)==len(d['rows'])
    return a


def storage(x):
    assert all(type(a) is int and a >= 0 for a in x.values())
    assert sum(x.values())==2*x['total']
    return x['total']


def timings(t):
    assert all(math.isfinite(v) and v>0 for v in t)
    return [mean(t), median(t), sorted(t)[math.ceil(.95*len(t))-1], max(t)]


def passage(r, split):
    a = r[split]
    assert [x['offset'] for x in a] == ([0,2048] if split=='wiki' else [16384,18432])
    for x in a:
        assert x['targets']==256 and len(x['decode_ms'])==16 and 0<x['nll']<10000
        for b in ('bytes_prefill','bytes_final'):
            assert storage(x[b])==storage(a[0][b])
    p = math.exp(sum(x['nll'] for x in a)/512)
    assert math.isclose(p,r['ppl' if split=='wiki' else 'cold_ppl'],rel_tol=1e-13)
    return dict(ppl=p, nll=[x['nll'] for x in a], ms=timings(sum([x['decode_ms'] for x in a],[])),
                prefill=mean(x['prefill_ms_tok'] for x in a), start=storage(a[0]['bytes_prefill']),
                end=storage(a[0]['bytes_final']))


def hits(rows, n):
    assert len(rows)==len(set(x['key'] for x in rows))==n
    for r in rows:
        assert len(r['key'])==4 and r['key'].isdigit() and r['correct'] is (r['key']==r['response'])
    return str(sum(x['correct'] for x in rows))+'/'+str(n) if n else '--'


def pair(d):
    rows = d['rows']
    assert len(rows)==384
    groups = {}
    for idx, r in enumerate(rows):
        step = idx//3%64
        order = list(PAIR[step%3:]+PAIR[:step%3])
        if idx>=192:
            order.reverse()
        assert (r['offset'],r['step'],r['rank'],r['method'])==(
            2048*(idx//192),step+1,idx%3,order[idx%3])
        groups.setdefault(r['method'],[]).append(r)
    out = {}
    for m, a in groups.items():
        t = [r['ms'] for r in a]
        edge = [r['ms'] for r in a if r['step']%32==0]
        other = [r['ms'] for r in a if r['step']%32]
        assert len(edge)==4 and len(other)==124
        out[m] = dict(ms=timings(t), cpu=timings([r['cpu_ms'] for r in a]),
                      boundary=mean(edge),other=mean(other), stalls=sum(v>1000 for v in t),
                      tail_share=100*sum(v for v in t if v>1000)/sum(t),
                      by_offset=[mean(t[:64]),mean(t[64:])])
    return out


def budget(n):
    base = 160*(n-32)+512*32
    cap = 32+32*((base-32*532)//(32*180))
    return base,cap


def layers(d, current):
    out = {}
    methods = MAIN if current else (F,A,K,H,G,OLD)
    if current:
        assert len(d['rows'])==84
    for m in methods:
        out[m] = {}
        for n in N:
            a = [r for r in d['rows'] if r['method']==m and r['n']==n]
            assert [r['layer'] for r in a]==[0,11,23]
            base, cap = budget(n)
            for r in a:
                assert 0<=r['lost_mass']<=1 and 0<=r['mse'] and r['energy']>0
                assert math.isclose(r['mse']/r['energy'],r['relative']**2,rel_tol=1e-7)
                assert len(r['step_ms'])==16
                b = storage(r['storage'])
                assert b==a[0]['storage']['total']
                if current:
                    after = storage(r['after'])
                    assert after==a[0]['after']['total']
                    if m in (C,G):
                        assert b==base+16388 and after==b+(n+32)*1024
                        assert r['fused_max_abs']==0
                    if m==S:
                        assert r['kept']==cap and r['storage']['policy']==20*cap
                        assert b==32*532+(cap-32)*180<=base and after==(cap-64)*180+48*532
                if m==K:
                    assert b==base
                if m==F:
                    assert b==512*n
            out[m][str(n)] = dict(mse=mean(x['mse'] for x in a), per=[x['mse'] for x in a],
                ms=timings(sum([x['step_ms'] for x in a],[])), mass=mean(x['lost_mass'] for x in a),
                kept=a[0]['kept'], start=b, end=after if current else None, ratio=n*512/b)
    if current:
        assert all(out[K][n]['per']==out[C][n]['per'] for n in out[K])
        for n in N:
            eta=[x['lost_mass'] for x in d['rows'] if x['method']==S and x['n']==n]
            out[S][str(n)]['kl_floor']=mean(-math.log1p(-u) for u in eta)
    return out


def diagnostics(d, model, val):
    ladder = {}
    assert len(d['ladder'])==84
    for name in ['base','sinks','refine','gain','phase_gain','all','omit_gain']:
        ladder[name] = []
        for n in N:
            a = [x for x in d['ladder'] if x['name']==name and x['n']==n]
            assert [x['layer'] for x in a]==[0,11,23]
            w = [x['mse'] for x in a]
            if name in ('all','base'):
                ref = val[G if name=='all' else K][str(n)]['per']
                assert all(math.isclose(u,v,rel_tol=1e-10) for u,v in zip(w,ref))
            ladder[name].append(mean(w))
    needles = d['needles']
    assert len(needles)==18
    rows = []
    for x,y in zip(needles,model[S]['legacy']+model[S]['retrieval']):
        assert all(x[k]==y[k] for k in ('key','insertion','length','depth','offset','legacy'))
        assert x['cap']==budget(x['length'])[1]
        assert len(x['starts'])==2 and x['insertion']<min(x['starts'])<max(x['starts'])<=x['length']-4
        stats = {}
        for policy, masks in x['masks'].items():
            assert len(masks)==48 and all(type(t) is int and 0<=t<256 for t in masks)
            stats[policy] = [sum(t%16==15 or t//16==15 for t in masks),
                             sum(t==255 for t in masks), sum(t==0 for t in masks)]
        rows.append(stats)
    return ladder, rows


def components(m,kept,bridge=False,*,hot=32,slack=0,workspace=0,mult=1):
    # Closed forms, including the rank-16 codec and auxiliary bit allocations.
    cold=kept-hot
    if m in (F,H):
        hot,cold=kept,0
    code={'HybridH':32,'KIVI2':64,'Mixed':96}.get(m,128)
    meta={A:8,'HybridH':12}.get(m,32)
    state=20 if m==S else 16 if m in (OLD,H,'Geom@Naive') else 0
    d=dict(codes=(cold+slack)*code,metadata=(cold+slack)*meta,
           fp16=(64 if bridge else hot)*512,policy=state*kept,pending=0,
           maps={'HybridH':32768,'RawOwn4':131072}.get(m,0),workspace=4*bridge)
    d={k:v*mult for k,v in d.items()}
    d['workspace']+=workspace
    d['total']=sum(d.values())
    return d


def exact_bytes(b,expected):
    storage(b)
    assert {'workspace':0,**b}==expected,(b,expected)


def census():
    out={}
    fp={}
    for file in ('layers','pilot_layers','holdout','failed_r2_test','failed_r2_validation','r2_test','r2_validation'):
        obj=load(file)
        early=file in ('layers','pilot_layers','holdout')
        methods=(A,K,G,OLD,'Geom@Naive') if file=='holdout' else (
            (F,A,K,H,G,OLD,'KIVI2','Mixed','RawOwn4','HybridH') if early else MAIN)
        rows=obj['rows']
        assert len(rows)==len(methods)*12
        assert obj['env']['model']==load('selection')['model']
        if 'split' in obj:
            assert obj['split']==file.split('_')[-1]
            assert obj['source']==load('r2_model')['test'] if obj['split']=='test' else obj['source']==load('holdout')['validation']
        if file=='holdout':
            assert obj['validation']==load('r2_validation')['source']
        dest=out[file]={}
        for m in methods:
            dest[m]=[]
            for n in N:
                block=[r for r in rows if (r['method'],r['n'])==(m,n)]
                assert sorted(r['layer'] for r in block)==[0,11,23]
                base,cap=budget(n)
                target=136*(n-32)+512*32 if m=='Geom@Naive' else base
                old=32+32*((target-32*528)//(32*176))
                kept={S:cap,H:base//528,OLD:old,'Geom@Naive':old}.get(m,n)
                bridge=not early and m in (C,G)
                expect=components(m,kept,bridge)
                for r in block:
                    assert r['kept']==kept
                    assert r['energy']>0 and r['mse']>=0 and r['relative']>=0 and r['max_logit']>=0
                    assert 0<=r['lost_mass']<=1
                    assert math.isclose(r['mse']/r['energy'],r['relative']**2,rel_tol=1e-7)
                    if file=='holdout':
                        assert r['total']==expect['total'] and r['policy_bytes']==expect['policy']
                    else:
                        exact_bytes(r['storage'],expect)
                        assert len(r['step_ms'])==16 and r['ingest_ms_tok']>0
                        timings(r['step_ms'])
                    if file.startswith('r2_'):
                        after=kept+(-16 if m==S else 0 if m==H else 16)
                        exact_bytes(r['after'],components(m,after,bridge,hot=48,workspace=1024*(n+32)*bridge))
                    fp[file,m,n,r['layer']]=tuple(r[k] for k in ('mse','energy','relative','max_logit','lost_mass'))
                dest[m].append(dict(n=n,kept=kept,bytes=expect['total'],
                    **{field:mean(r[field] for r in block) for field in ('mse','relative','lost_mass','energy','max_logit')}))
    for one,two in [('holdout','failed_r2_validation'),('failed_r2_test','r2_test'),('layers','pilot_layers')]:
        for m in (A,K,G):
            for n in N:
                for i in (0,11,23):
                    assert fp[one,m,n,i]==fp[two,m,n,i]
    for file,wins in [('r2_test',9),('holdout',10),('r2_validation',12)]:
        assert sum(fp[file,G,n,i][0]<fp[file,K,n,i][0] for n in N for i in (0,11,23))==wins
    assert out['holdout'][G][-1]['mse']>out['holdout'][K][-1]['mse']
    for file in ('model','pilot_model','failed_r2_model','r2_model'):
        data=load(file)
        assert tuple(by(data))==(MAIN if 'r2_' in file else (F,A,K,H,G,OLD))
        for m,r in by(data).items():
            for x in r['wiki']+r.get('cold',[]):
                bridge=m in (C,G) and 'r2_' in file
                for end,field in enumerate(('bytes_prefill','bytes_final')):
                    kept={S:448,OLD:448,H:176}.get(m,512+end*256)
                    pilot=file.startswith('failed')
                    expect=components(m,kept,bridge,mult=24,slack=224*end*bridge*pilot,
                        workspace=(2180 if pilot else 557056)*end*bridge)
                    exact_bytes(x[field],expect)
    return out


def bounds(values):
    # Exact percentile bootstrap for three independent launches; fixed MC
    # for the longer paired window vectors. No resampling of tokens.
    import random,itertools
    g=random.Random(7245)
    n=len(values)
    draws=itertools.product(values,repeat=n) if n<=3 else (g.choices(values,k=n) for _ in range(10000))
    b=sorted(sum(x)/n for x in draws)
    return [b[int(len(b)*p)] for p in (.025,.975)]


def check_design():
    """Keep the original design lock, even for files refactored after data collection."""
    lock = content('evidence/records/design.sha256')
    assert sha(lock) == '316fd1bfddf75552bff6d9e14f381cf612e3f53a2dd1316b32fe988d64c36f7e'
    frozen = dict(x.split('  ')[::-1] for x in lock.decode('ascii').splitlines())
    batch = 'code/kv_geom_cache/batch.py'
    init = 'code/kv_geom_cache/__init__.py'
    driver = 'code/cohort.py'
    originals = json.loads(content(design_sources))
    assert set(originals) == {init, driver}
    assert set(frozen) == (set(sources) - {batch}) | {'code/study.py', driver}
    for path, digest in frozen.items():
        raw = originals[path].encode() if path in originals else content(path)
        assert sha(raw) == digest, path
    assert originals[init].replace('"0.3.0"', f'"{version}"').encode() == content(init)
    # Compare settings, offsets, prompt code and the actual moved methods,
    # ignoring the new sizes() docstring and the separate gauge report.
    def parts(src):
        out = {}
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign):
                out[node.targets[0].id] = ast.dump(node)
            elif isinstance(node, ast.ClassDef) and node.name == 'Batch':
                for fn in node.body:
                    if isinstance(fn, ast.FunctionDef):
                        if fn.name == 'sizes' and ast.get_docstring(fn):
                            fn.body.pop(0)
                        out['Batch.'+fn.name] = ast.dump(fn)
            elif isinstance(node, ast.FunctionDef):
                if node.name == 'run':
                    for loop in node.body:
                        if isinstance(loop, ast.For):
                            loop.body = [n for n in loop.body if not (
                                isinstance(n, ast.If) and ast.unparse(n.test) == 'off == OFFSETS[0]'
                                and not n.orelse and len(n.body) == 1
                                and ast.unparse(n.body[0]).startswith("print('Fixed gauge bytes per layer:'"))]
                out[node.name] = ast.dump(node)
        return out
    current = parts(content(driver)) | parts(content(batch))
    del current['Batch.gauge_bytes']
    assert current == parts(originals[driver]), 'cohort logic differs from the original design'


def validate_study():
    import itertools
    check_design()
    d=load('windows')
    meta=d['meta']
    assert meta['threads']==1 and meta['device']=='cpu' and meta['layers']==24 and meta['width']==64
    assert meta['assets']['model.safetensors']==load('selection')['model']
    assert len(meta['assets'])==5 and all(len(x)==64 for x in meta['assets'].values())
    for s,n,source in zip(('train','validation','test'),(1024,62000,130000),
                          (load('selection')['train'],load('holdout')['validation'],load('r2_model')['test'])):
        a,b,c=meta['streams'][s]
        assert (a,b)==(source,n) and len(c)==64
    starts=[0,9216,18432,26640,34848,43056,51264]
    common=['0000','1100','1123','1133']
    factorial=[''.join(map(str,x)) for x in itertools.product(range(2),range(2),range(4),range(4))]
    rows={}
    for r in d['rows']:
        a,i,n,c=(r[k] for k in ('start','layer','n','cell'))
        assert (a,i,n,c) not in rows and a in starts and n in N and i in range(24)
        assert c in (factorial if (a,n)==(18432,8192) else common)
        assert r['bytes']==budget(n)[0] and r['energy']>0 and r['out']>=0 and r['relative']>=0
        assert len(r['query'])==16 and min(r['query'])>=0 and math.isclose(mean(r['query']),r['mse'],rel_tol=1e-10)
        assert math.isclose(r['relative']**2,r['mse']/r['energy'])
        rows[a,i,n,c]=r
    assert len(rows)==4128
    windows=[]
    for a,n in itertools.product(starts,N):
        cells={}
        for c in factorial if (a,n)==(18432,8192) else common:
            arr=[rows[a,i,n,c] for i in range(24)]
            assert all(r['energy']==rows[a,i,n,'0000']['energy'] for i,r in enumerate(arr))
            cells[c]={k:mean(r[k] for r in arr) for k in ('mse','relative','out')}
            cells[c]['wins']=sum(r['mse']<rows[a,i,n,'0000']['mse'] for i,r in enumerate(arr))
        windows.append(dict(start=a,n=n,cells=cells))
    z=load('cohort')
    assert z['meta']['fit_s']>0 and meta['fit_s']>0
    assert all(v==z['meta'][k] for k,v in meta.items() if k!='fit_s')
    names=('FP K Split Refine Scalar Phase Gain Full Unit Had Balance NoSplit NoRefine NoPhase NoValue '
           'Off Front Mass Peak Guard Safe Stream Snap Pyramid Quest').split()
    cases=[[4096,52000,10,'7062'],[4096,57000,50,'0493'],[4096,62000,80,'3810'],
           [4096,67000,30,'9526'],[8192,72000,20,'5081'],[8192,82000,70,'1654']]
    assert [u['offset'] for u in z['passages']]==list(range(32768,49152,2048))
    assert [u['case'] for u in z['secrets']]==cases
    def charge(m,n,end=False):
        cap=budget(n)[1]
        if m=='FP':
            return 24*512*(n+256*end)
        if m=='Quest':
            return 24*(budget(n)[0]+end*256*512)
        if m in names[15:-1]:
            state=20 if m in ('Peak','Guard','Safe') else 16
            return 24*(budget(cap)[0]+cap*state)
        return 24*budget(n+256*end)[0]
    assert len(set(x['ids'] for x in z['passages']+z['secrets']))==14
    cohort={}
    for m in names:
        vec=[]
        for x in z['passages']:
            assert list(x['rows'])==names and len(x['ids'])==64
            r=x['rows'][m]
            assert (r['start'],r['end'])==(charge(m,512),charge(m,512,True))
            assert len(r['nll'])==256 and 0<=min(r['nll'])<=max(r['nll'])<1000
            vec.append(mean(r['nll']))
        hits=[]
        intact=[0]*10
        for x in z['secrets']:
            n,off,depth,key=x['case']
            assert list(x['rows'])==names and 8<x['position']<n-68
            r=x['rows'][m]
            assert r['correct'] is (key==r['answer']) and len(r['tokens'])==6
            assert r['start']==charge(m,n)
            hits.append(r['correct'])
            assert len(r['masks'])==10
            prev=[15]*48
            for j,mask in enumerate(r['masks']):
                assert len(mask)==48 and all(type(v)==int and 0<=v<=15 and v|w==w for v,w in zip(mask,prev))
                if m not in names[15:-1]:
                    assert mask==[15]*48
                prev=mask
                intact[j]+=mask.count(15)
        ref='K' if m not in names[15:-1] else 'Off'
        delta=[v-mean(x['rows'][ref]['nll']) for v,x in zip(vec,z['passages'])]
        cohort[m]=dict(ppl=math.exp(mean(vec)),loss=vec,start=charge(m,512),end=charge(m,512,True),
                       hits=hits,intact=intact,ref=ref,delta=delta,ci=bounds(delta))
    probe=load('probe')
    assert probe['meta']['assets']==meta['assets'] and probe['meta']['streams']==meta['streams']
    assert probe['layer']==11 and probe['offset']==104448 and len(probe['ids'])==64
    raw=content('evidence/records/probe.bin')
    assert len(raw)==18*2176*64*2 and sha(raw)==probe['sha']
    p=load('pages')
    pages={}
    for r in p['rows']:
        n,m,key=r['n'],r['mode'],r['regime']
        bits=2 if key=='low2' else 4
        limit=int((.75 if key.startswith('low') else 1)*budget(n)[0])
        assert n in (512,2048) and key in ('row','byte','low','low2')
        assert m in names[15:23]+['Quest'] and (key,m) not in [('low','Quest'),('low2','Safe')]
        assert r['bits']==bits and r['budget']==limit and r['build_ms']>0
        cold=32*bits+32
        state=20 if m in ('Peak','Guard','Safe') else 16
        cost=20 if key=='row' or m=='Quest' else state
        live=min(n,32+32*((limit-32*(512+cost))//(32*(cold+cost))))
        assert r['live']==live
        b=r['storage']
        if m=='Quest':
            assert b==dict(total=cold*(n-32)+16384,index=16*(n-32),tail=16384,
                           inspected=16*(n-32)+16384+(cold-16)*(live-32))
        else:
            expect=components(S if state==20 else OLD,live)
            if bits==2:
                expect['codes']//=2
                expect['total']-=expect['codes']
            exact_bytes(b,expect)
        assert b['total']<=limit and len(r['queries'])==16
        for q in r['queries']:
            assert q['ms']>0 and 0<=q['lost']<=1 and min(q.values())>=0
        k=f'{n}:{key}:{m}'
        assert k not in pages
        pages[k]=dict(live=live,bytes=b['total'],build=r['build_ms'],
                      **{f:mean(q[f] for q in r['queries']) for f in ('delete','distort','mse','ms','lost')})
    assert len(pages)==68 and len(p['endpoint'])==2
    assert all(0<r['float']<r['half'] for r in p['endpoint'])
    return dict(windows=windows,cohort=cohort,pages=pages,endpoints=p['endpoint'],meta=meta)


def serial_results(file):
    s=load(file)
    methods=['FP','K','Bridge','Exact','Slim','Safe','Mass','Off']
    assert len(s['rows'])==24
    result={}
    for rep in range(3):
        order=methods[3*rep:]+methods[:3*rep]
        if rep==1:
            order.reverse()
        for j,m in enumerate(order):
            r=s['rows'][rep*8+j]
            assert (r['rep'],r['method'],r['threads'],r['n'])==(rep,m,1,2048)
            assert r['full']==(file=='model_serial') and len(r['steps'])==128
            assert len(r['load'])==3 and r['peak']>=r['before']>0
            for t in [r['prefill']]+r['steps']:
                assert min(t['ms'],t['cpu'],t['live'],t['retained'],t['rss'])>0
                assert t['retained']<=r['peak']
            assert r['prefill']['live']==(1792 if m in ('Safe','Mass','Off') else 2048)
    for m in methods:
        runs=[r for r in s['rows'] if r['method']==m]
        arr=sum([r['steps'] for r in runs],[])
        av=[mean(t['ms'] for t in r['steps']) for r in runs]
        event=1 if m in ('Off','Mass','Safe') else 0
        result[m]=dict(ms=timings([t['ms'] for t in arr]),cpu=timings([t['cpu'] for t in arr]),
              pre=mean(r['prefill']['ms'] for r in runs),peak=max(r['peak'] for r in runs),
              max_live=max(t['retained'] for t in arr),runs=av,ci=bounds(av),
              event=mean(t['ms'] for i,t in enumerate(arr,1) if i%32==event),
              load=[r['load'][0] for r in runs],stalls=sum(t['ms']>1000 for t in arr))
    for m,d in result.items():
        d['paired']=bounds([a-b for a,b in zip(d['runs'],result['Bridge']['runs'])])
    return result


def add_rows(o,row):
    z=o['study']
    for u in z['windows']:
        if u['n']==8192:
            c=u['cells']
            row('sweep',u['start'],*(f"{c[m]['mse']*1e6:.2f}" for m in ('0000','1100','1123','1133')),
                f"{c['1123']['relative']:.4f}",f"{c['1123']['out']*1e6:.3f}",c['1123']['wins'])
    for start in sorted({u['start'] for u in z['windows']}):
        cells=[u['cells'] for u in z['windows'] if u['start']==start]
        row('contrast',start,*(f"{100*(c[x]['mse']/c[y]['mse']-1):+.2f}"
            for x,y in [('1123','1100'),('1133','1123')] for c in cells))
    for m,d in z['cohort'].items():
        row('cohort',m,f"{d['ppl']:.4f}",f"{mean(d['delta']):+.5f}",*(f'{a:+.5f}' for a in d['ci']),
            d['start'],d['end'],sum(d['hits'][:4]),sum(d['hits'][4:]))
        if m in ('Off','Front','Mass','Peak','Guard','Safe','Stream','Snap','Pyramid','Quest'):
            row('survive',m,*[d['intact'][i] for i in (0,1,2,3,4,9)],
                ''.join('1' if t else '0' for t in d['hits']))
    for k,r in z['pages'].items():
        n,regime,m=k.split(':')
        if n=='2048' and regime=='byte':
            row('pages',m,r['live'],r['bytes'],f"{100*r['lost']:.3f}",
                *(f"{r[t]*1000:.4f}" for t in ('delete','distort','mse')),
                f"{r['build']:.2f}",f"{r['ms']:.3f}")
    for m,r in o['serial'].items():
        row('serial',m,f"{r['pre']:.1f}",*(f'{x:.3f}' for x in r['ms']),
            f"{r['cpu'][0]:.3f}",f"{r['event']:.3f}",r['max_live'],f"{r['peak']/1e6:.1f}")
        row('repeat',m,*(f'{x:.3f}' for x in r['runs']+r['paired']),*(f'{x:.1f}' for x in r['load']))


def compute():
    m, p, v, t, lock = map(load,['r2_model','r2_paired','r2_validation','r2_test','selection'])
    env = m['env']
    assert env['threads']==env['interop']==1 and env['device']=='cpu'
    assert env['omp']=='1' and env['cuda_visible']==''
    b, f = load('r2_base'),load('r2_folded')
    assert all(x['env']==env for x in (p,v,t,b,f)) and m['rows']==b['rows']+f['rows']
    assert t['offset']==0 and v['offset']==9216 and (v['split'],t['split'])==('validation','test')
    assert m['test']==p['test']==t['source']==b['test']==f['test']
    assert len({m['test'],v['source'],env['train']})==3
    assert lock['train']==env['train'] and lock['model']==env['model']
    assert env['selection']==sha(content('evidence/records/selection.json'))
    runners = load('runners')
    protocols=load('protocols')
    assert set(runners)==set('inputs.py select.py r2.py replay.py paired.py __init__.py'.split())
    assert set(protocols)=={'v1','pilot','pilot_select'}
    for name,src in {**runners,**protocols}.items():
        tree=ast.parse(src)
        funcs={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
        if name!='__init__.py':
            assert ('load' if name=='inputs.py' else 'main') in funcs,name
        if name in ('v1','pilot','pilot_select'):
            assert {'v1':'full_model','pilot':'passage','pilot_select':'frozen'}[name] in funcs
    assert sha(protocols['pilot_select'].encode())==load('failed_selection')['source']['benchmarks/select.py']
    legacy=load('legacy_source')
    assert sha(content('evidence/records/legacy_source.json'))=='1d8f68f581ac52b86ea49ef362aa38de198d3e4ae3ae0c244176d147e564249f'
    for name, checksum in lock['source'].items():
        if Path(name).name not in ('inputs.py','eviction.py','quant.py'):  # editorial scrub
            raw = runners[Path(name).name].encode() if name.startswith('benchmarks/') else legacy[Path(name).name].encode()
            assert sha(raw)==checksum, name
    assert lock['fit']==[0,1024] and lock['selection']==[1024,2305]
    pilot = load('failed_selection')
    assert len(lock['trials'])==len(pilot['trials'])==4
    for u,w in zip(lock['trials'],pilot['trials']):
        assert u['mix']==w['mix'] and u['natural_nll']==w['nll']
        assert u['nll']==u['natural_nll']+u['replay_nll'] and u['targets']==512
        assert math.isclose(math.exp(u['nll']/512),u['ppl'])
    for obj in [lock,pilot]:
        assert obj['mix']==min(obj['trials'],key=lambda x:x['nll'])['mix']
    assert lock['mix']==env['mix']==[8,64,.5,.0625] and pilot['mix']==[16,256,1.,.0625]
    final = by(m)
    assert tuple(final)==MAIN and len(m['value'])==24
    old, first, failed = map(load,['model','pilot_model','failed_r2_model'])
    assert old['env']['test']==first['env']['test']==failed['test']==m['test']
    assert failed['env']['selection']==sha(content('evidence/records/failed_selection.json'))
    assert all(x['env']['model']==env['model'] for x in (old,first,failed))
    out = dict(census=census(),env=env,modes=dict(Counter(sum(m['value'].values(),[]))),fold=m['prefill_logit_change'],
               test_sha=m['test'], validation_sha=v['source'], trials=lock['trials'])
    for tag, data in [('first',first),('old',old),('failed',failed),('final',m)]:
        results = {}
        for method,r in by(data).items():
            entry = passage(r,'wiki')
            if tag in ('final','failed'):
                entry['legacy'] = hits(r['legacy'],6 if method in (G,S) else 0)
                if tag=='final':
                    entry['cold'] = passage(r,'cold')
                    for x in r['wiki']+r['cold']:
                        assert x['fused_calls']==384*int(method in (G,C))
                    for j,x in enumerate(r['retrieval']):
                        assert all(x[k]==final[F]['retrieval'][j][k] for k in ('key','length','depth','offset','insertion'))
                        assert x['offset']==20480+min(j,6)*512+max(j-6,0)*1024
                        assert x['length']==(512 if j<6 else 1024) and not x['legacy']
                        assert x['depth']==(.1,.3,.5,.7,.9,.5)[j%6]
            count = 6 if tag in ('first','old') else (0 if method==C else 12)
            entry['keys'] = hits(r['retrieval'],count)
            assert r['hits']==sum(x['correct'] for x in r['retrieval'])
            results[method] = entry
        out[tag] = results
    legacy = by(old)[OLD]['retrieval']
    for i,x in enumerate(final[S]['legacy']):
        assert x['legacy'] and x['offset']==4096+512*i and x['length']==512
        assert x['depth']==legacy[i]['depth'] and x['key']==legacy[i]['key']
    for fld in ('keys','legacy'):
        assert out['final'][S][fld]==out['final'][G][fld]
    out.update(pair=pair(p),low=pair(load('failed_r2_paired')),test=layers(t,True),val=layers(v,True),
               before=layers(load('layers'),False),pre=layers(load('pilot_layers'),False))
    for split, expected in [('val',[4,3]),('test',[4,1])]:
        x = out[split]
        assert [sum(x[z][n]['mse']<x[K][n]['mse'] for n in x[K]) for z in (G,S)]==expected
    diag = load('diagnostics_a01')
    assert diag['selection']==env['selection'] and diag['test']==m['test'] and diag['validation']==v['source']
    out['ladder'],out['masks'] = diagnostics(diag,final,out['val'])
    out['study']=validate_study()
    out['serial']=serial_results('serial')
    return out

def tables(o):
    """All manuscript body rows in fixed order, independent of PDF extraction."""
    data = {}
    def row(table,*cells):
        data.setdefault(table,[]).append(' & '.join(map(str,cells))+r' \\')
    def ms(x):
        return ' / '.join(f'{v:.2f}' for v in x['ms'][:2])
    for r in o['trials']:
        row('choose',*r['mix'],*(f"{r[k]:.4f}" for k in ('natural_nll','replay_nll','nll')))
    for m in MAIN:
        u = o['old'].get(OLD if m==S else m)
        w = o['final'][m]
        c = w['cold']
        row('ppl',short[m], f"{u['ppl']:.5f}" if u else '--', f"{w['ppl']:.5f}",
            f"{c['ppl']:.5f}",u['keys'] if u else '--',w['legacy'],w['keys'])
        row('loss',short[m],*(f'{z:.4f}' for z in w['nll']+c['nll']))
        row('memory',short[m],c['start'],c['end'],f"{c['prefill']:.3f}", ms(c))
        row('stall',short[m],ms(u) if u else '--',ms(w),f"{w['ms'][3]:.2f}",f"{c['ms'][3]:.2f}")
    for k, m, label in [('first',OLD,'No frontier'),('old',OLD,'Frontier'),
                        ('failed',S,'Natural only'),('final',S,'Natural + copy')]:
        r = o[k][m]
        row('history',label,f"{r['ppl']:.5f}",*(f'{z:.3f}' for z in r['nll']),
            r.get('legacy',r['keys']),r['keys'] if m==S else '--')
    for split in ['test','val']:
        x = o[split]
        for n in x[K]:
            row(split,n,*(f"{x[m][n]['mse']:.7g}" for m in MAIN if m!=C))
            row('lost'+split,n,*(f"{x[m][n]['mass']*100:.4f}" for m in (H,S)),
                *(f"{w:.6g}" for w in x[S][n]['per']))
            if split=='val':
                row('layer_ms',n,*((' / '.join(f'{t:.4f}' for t in x[m][n]['ms'][:2])) for m in (K,C,G,S)))
    for n in o['test'][K]:
        for m in (K,G,S):
            a = o['before'][OLD if m==S else m][n]
            b = o['test'][m][n]
            row('bytes',n,short[m],a['kept'],b['kept'],a['start'],b['start'],
                f"{a['ratio']:.2f}",f"{b['ratio']:.2f}",b['end'])
        row('ablate',n,*(f"{x:.6g}" for x in (o['pre'][OLD][n]['mse'],
            o['before'][OLD][n]['mse'],o['test'][S][n]['mse'],o['before'][G][n]['mse'],
            o['test'][G][n]['mse'])))
    for (k,arr),label in zip(o['ladder'].items(),
            ['KIVI4','+ sink split','+ refinement','+ gain','+ phase','+ value map','Full without gain']):
        row('ladder',label,*(f'{x:.7g}' for x in arr))
    for m in PAIR:
        a = o['pair'][m]
        row('speed',short[m],*(f'{v:.2f}' for v in a['ms']+[a['boundary'],a['other']]),ms({'ms':a['cpu']}))
        row('tails',short[m],*(f'{v:.2f}' for v in a['by_offset']),a['stalls'],f"{a['tail_share']:.2f}",ms(o['low'][m]))
    d = by(load('r2_model'))[S]
    old = by(load('model'))[OLD]['retrieval']
    for i,(x,y) in enumerate(zip(d['legacy']+d['retrieval'],o['masks'])):
        if i<6:
            row('oldkey',int(100*x['depth']),x['key'],old[i]['response'],x['response'],
                *(y[z][0] for z in ('old0','old64','mass','peak','safe')))
        else:
            row('newkey',x['length'],int(100*x['depth']),x['key'],x['response'],
                y['mass'][0],y['peak'][0],*y['safe'])
    for n in N:
        row('kl',n,*(f"{o[split][S][str(n)]['kl_floor']:.6f}" for split in ('test','val')))
    for j,n in enumerate(N):
        d=o['census']
        h=d['holdout']
        row('earlier',n,*(f"{a:.7g}" for a in (h[K][j]['mse'],h[G][j]['mse'],
          h[OLD][j]['mse'],h['Geom@Naive'][j]['mse'],d['failed_r2_test'][S][j]['mse'],
          d['failed_r2_validation'][S][j]['mse'])))
    for m in ('KIVI2','Mixed','RawOwn4','HybridH'):
        a=o['census']['layers'][m]
        row('rates',m,*(f"{r['mse']:.6g}" for r in a),a[-1]['bytes'])
    add_rows(o,row)
    return data


def prose(study):
    """Derive comparisons from unrounded layer means, never from formatted TeX."""
    cells = {(u['start'], u['n']): u['cells'] for u in study['windows']}
    starts = sorted({a for a, _ in cells})[2:]  # omit both diagnostic windows
    pairs = [cells[a, n] for a in starts for n in N]
    assert len(starts) == 5 and len(pairs) == 20

    def wins(x, y):
        return f"{sum(c[x]['mse'] < c[y]['mse'] for c in pairs)}/{len(pairs)}"

    def avg(n, key):
        return f"{mean(cells[a, n][key]['mse'] for a in starts)*1e6:.2f}"

    words = 'zero one two three four five'.split()
    losses = sum(cells[a, 8192]['1123']['mse'] > cells[a, 8192]['1100']['mse'] for a in starts)
    k, scalar, unit, full = (avg(8192, x) for x in ('0000', '1100', '1123', '1133'))
    factorial = cells[18432, 8192]

    def value(key, metric='mse'):
        return f"{factorial[key][metric]*1e6:.2f}"

    pages = study['pages']
    methods = ('Safe', 'Mass', 'Front')
    safe, mass, front = (pages['2048:byte:'+m] for m in methods)
    row, other = (pages['2048:row:'+m] for m in methods[:2])
    assert safe['mse'] > max(mass['mse'], front['mse'])
    assert safe['distort'] < min(mass['distort'], front['distort'])
    assert row['live'] == other['live'] and row['mse'] < other['mse']

    def score(r, metric='mse'):
        return f"{r[metric]*1000:.4f}"

    return {
        'sweep': (f'At 8192 on the five new windows, K, Scalar, Unit and Full average '
                  f'{k}, {scalar}, {unit} and {full} in these units. Unit loses to Scalar on '
                  f'{words[losses]} of {words[len(starts)]}. At 4096 their means are '
                  f"{avg(4096, '1123')} and {avg(4096, '1100')}: the direction reverses."),
        'contrast': ('On the five new windows Unit improves over Scalar in '
                     f"{wins('1123', '1100')} cells, and adding gain improves Unit in "
                     f"{wins('1133', '1123')}."),
        'factorial': (f"Under split and refinement, identity V gives {value('1100')} with neither key "
                      f"factor, {value('1110')} with gain alone, {value('1120')} with phase alone and "
                      f"{value('1130')} with both. With both, the remaining V choices score "
                      f"{value('1131')}, {value('1132')} and {value('1133')}. Hadamard beats selection "
                      f"on this window. Split alone has worse coordinate error but better projected "
                      f"error than Scalar ({value('1000','out')} versus {value('1100','out')})."),
        'pages': ('At 2048 Safe loses to Mass and Front on total MSE under the byte ceiling '
                  f"({score(safe)} versus {score(mass)} and {score(front)} in thousandths), despite "
                  f"lower Distort ({score(safe,'distort')} versus {score(mass,'distort')} and "
                  f"{score(front,'distort')}). At equal rows ({row['live']}), Safe narrowly beats "
                  f"Mass on total MSE ({score(row)} versus {score(other)}).")
    }


def check_prose(tex, claims):
    for name, claim in claims.items():
        table = 'contrast' if name == 'factorial' else name
        body = tex.split('% END '+table+'\n', 1)[1].split(r'\subsection', 1)[0].split(r'\tab{', 1)[0]
        visible = ' '.join(line.split('%', 1)[0] for line in body.splitlines() if not line.startswith('%'))
        assert ' '.join(visible.split()).count(claim) == 1, (name, claim)


def numerical():
    import torch
    import kv_geom_cache.gauge as g
    import kv_geom_cache.eviction as e
    import kv_geom_cache.quant as q
    from kv_geom_cache import KVGeomCache
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(904)
    assert torch.empty(1).device.type=='cpu'
    a = torch.diag(torch.tensor([1.,9.,1.,9.],dtype=torch.double))
    b = a.flip(0,1)
    t = g.pair_lift(a,b)
    m = g.transport(a,b)
    close = torch.testing.assert_close
    close(m@a@m,b)
    close(t.T@t,m)
    ratio = torch.trace(t@a@t.T)*torch.trace(torch.linalg.solve(t.T@t,b))/(a.trace()*b.trace())
    assert abs(float(ratio)-.36)<1e-12
    close(g.pair_lift(a,a),torch.eye(4,dtype=a.dtype))
    # Anisotropic, nonzero distortion, exactly homogeneous channel scaling.
    k = (torch.arange(32,dtype=torch.float32).view(1,1,32,1)%17)*torch.tensor([1.,3.,1.,3.])
    def err(x):
        return q.quantize(x,channel=True).decode()-x
    r = err(k)
    gain = torch.tensor([2.,.5,2.,.5])
    assert r.norm()>0 and torch.equal(err(k*gain)/gain,r)
    # Exact tilted conditional KL, TV equality witness, and deletion error.
    z = torch.tensor([-.6,.6,.2],dtype=torch.double)
    p = z.softmax(0)
    u = p[:2]/p[:2].sum()
    delta = torch.tensor([1.2,-1.2],dtype=z.dtype)
    v = (z[:2]+delta).softmax(0)
    assert abs(float((v-u).abs().sum()/2)-math.tanh(.6))<1e-12
    close(v@torch.log(v/p[:2]), -torch.log(1-p[2])+v@delta-torch.log(u@delta.exp()))
    values = torch.tensor([0.,1.,4.],dtype=z.dtype)
    close(p@values-u@values[:2],p[2]*(values[2]-u@values[:2]))
    for n in N:
        c = KVGeomCache(sinks=4,residual=28,refine=True)
        k0 = torch.zeros(1,2,n,64)
        c.update(k0,k0,0)
        assert c.storage()['total']==budget(n)[0]+16388
        ar = c.layers[0].arena
        first = ar.codes.clone()
        for j in range(32):
            c.update(k0[:,:,:1],k0[:,:,:1],0)
            assert ar.encoded_rows==n-32+32*(j==31)
        assert torch.equal(first,ar.codes[..., :n-32, :])
    # Each mutant is a valid executable function. Kill by a wrong answer,
    # not by file hashes, parse errors, exceptions or a timeout.
    def trial(module,name,before,after,probe):
        ns = vars(module).copy()
        tree = ast.parse(Path(module.__file__).read_text())
        fn = next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        needle = ast.dump(ast.parse(before,mode='eval').body)
        class Mutant(ast.NodeTransformer):
            changes = 0
            def visit(self,node):
                if isinstance(node,ast.expr) and ast.dump(node)==needle:
                    self.changes += 1
                    return ast.copy_location(ast.parse(after,mode='eval').body,node)
                return super().visit(node)
        edit = Mutant()
        fn = edit.visit(fn)
        assert edit.changes==1
        code = ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
        exec(compile(code,'<mutation>','exec'),ns)
        assert probe(getattr(module,name)), 'original failed: '+name
        assert not probe(ns[name]), 'mutant survived: '+before
        print('KILL',name,before,'->',after)
    trial(g,'pair_lift','(qb / ka).pow(.25)','(qb / ka).pow(.5)',
          lambda f: torch.allclose(f(a,b).T@f(a,b),m))
    trial(q,'pack','x[1] << 4','x[1] << 3',
          lambda f: int(f(torch.tensor([[3,9]],dtype=torch.uint8),4).item())==147)
    query = torch.zeros(1,2,3,4)
    keys = torch.zeros(1,1,3,4)
    trial(e,'peak_mass','prob.amax(-2)','prob.mean(-2)',
          lambda f: f(query,keys)[1][0,0,0].item()==1.)
    def guard_probe(f):
        mass = torch.arange(8.).view(1,1,8)
        high = torch.zeros_like(mass)
        k = torch.ones(1,1,8,4)
        v = k.clone()
        v[:,:,1] *= 100
        k[:,:,2] *= 3
        high[:,:,3] = 1
        ids = f((mass,high),k,v,4,sinks=1,recent=1,reps=1,peak_weight=8.,guard=.25)
        return ids.flatten().tolist()==[0,1,3,7]
    trial(e,'safe_survivors','torch.maximum(leverage(k), leverage(v))','leverage(k)',guard_probe)
    trial(e,'safe_survivors','peak.float()*peak_weight','peak.float()*0',guard_probe)
    trial(e,'survivors','n-recent','n',
          lambda f: f(torch.tensor([4.,3.,2.,1.]),2,1,sinks=1).tolist()==[0,3])
    x=torch.tensor([-1.,0.]+[-.9333407282829285]*30).view(1,1,1,32)
    def rounded(f):
        return torch.equal(f(x,refine=True).decode(),f(x).decode())
    trial(q,'quantize','(a < b) & (sse(trial,a,b) < sse(c,lo,hi))','a < b',rounded)
    trial(q,'quantize','sse(trial,a,b) < sse(c,lo,hi)','sse(trial,a,b) > sse(c,lo,hi)',rounded)
    trial(q,'_probs','torch.arange(n)[None,:] > torch.arange(n-m,n)[:,None]',
          'torch.arange(n)[None,:] > torch.arange(n-m,n)[:,None]+1',
          lambda f: f(query,keys)[0,0,0,0].item()==1.)
    trial(g,'pair_lift','qb / ka','ka / qb',lambda f: torch.allclose(f(a,b).T@f(a,b),m))
    trial(e,'survivors','priority.topk(keep, sorted=False)','priority.topk(keep, sorted=False, largest=False)',
          lambda f: f(torch.arange(5.),2,1,sinks=1).tolist()==[0,4])
    # Compile a real C corruption and observe the wrong decoded result.
    from kv_geom_cache import native
    src=Path(native.__file__).with_name('decode.c').read_text()
    assert src.count('(x>>4)')==1
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)
        x=torch.randn(1,2,129,64)
        ref=KVGeomCache()
        ref.update(x[:,:,:128],x[:,:,:128],0)
        expected=ref.sdpa(*(x[:,:,128:],)*3)
        for i,body in enumerate([src,src.replace('(x>>4)','(x>>3)')]):
            f=p/f'c{i}.c'
            f.write_text(body)
            lib=f.with_suffix('.so')
            subprocess.run(['cc','-std=c11','-ffp-contract=off','-O3','-shared','-fPIC',f,'-o',lib,'-lm'],check=True)
            c=KVGeomCache(kernel=lib,preallocate=True,exact=True)
            c.update(x[:,:,:128],x[:,:,:128],0)
            assert torch.equal(c.sdpa(*(x[:,:,128:],)*3),expected)==(i==0)
    print('KILL decode.c high nibble; 12/12 output kills')


def compare_replay(folder):
    folder = Path(folder)/'benchmarks'
    def read(n):
        return json.loads((folder/(n+'.json')).read_bytes())
    def stable(x):
        if isinstance(x,dict):
            omit = {'env','rss','peak_rss','fit_seconds','decode_ms','step_ms','prefill_ms_tok','ingest_ms_tok'}
            return {k:stable(v) for k,v in x.items() if k not in omit}
        if isinstance(x,list):
            return [stable(z) for z in x]
        return x
    pick = read('selection')
    ref = load('selection')
    for x in [pick,ref]:
        for k in ('benchmarks/inputs.py','kv_geom_cache/eviction.py','kv_geom_cache/quant.py'):
            del x['source'][k]
    assert pick==ref
    for n in ('r2_model','r2_validation','r2_test','diagnostics_a01'):
        x,y = read(n),load(n)
        if n=='diagnostics_a01':
            assert x.pop('selection')==sha((folder/'selection.json').read_bytes())
            y.pop('selection')
        else:
            assert x['env']['model']==y['env']['model'] and x['env']['device']=='cpu'
        assert stable(x)==stable(y), n
        print(n,'exact equality of non-timing payload excluding run environment and RSS')


def staged(action, target=None):
    with tempfile.TemporaryDirectory(prefix='a01-') as tmp:
        wd = Path(tmp)
        env = {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','PYTEST_ADDOPTS')}
        def run(*args):
            cmd = [sys.executable,'-B',*args]
            print('RUN',*args,flush=True)
            subprocess.run(cmd,cwd=wd,check=True,env=env)
        local = [] if target else sources
        for x in local+[test,'code/verify_a01.py','code/diagnose_a01.py']:
            p = wd/x.removeprefix('code/')
            p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(find(x),p)
        if action=='numeric':
            for x in ['code/page_bench.py','code/study.py','evidence/records/probe.bin','evidence/records/pages.json']:
                shutil.copyfile(find(x),wd/Path(x).name)
            run('verify_a01.py','--witness','--tests', *(['--wheel-target', str(target)] if target else []))
        else:
            for key in ('QWEN_DIR','WIKI_DIR'):
                env[key] = str(Path(os.environ[key]).resolve(strict=True))
            for module in ('controls.py', 'batch.py'):
                (wd/'kv_geom_cache'/module).unlink()
            for name,src in load('legacy_source').items():
                assert Path(name).name==name
                (wd/'kv_geom_cache'/name).write_text(src)
            (wd/'benchmarks').mkdir()
            (wd/'.work').mkdir()
            for k,v in load('runners').items():
                assert Path(k).name==k
                (wd/'benchmarks'/k).write_text(v)
            run('-m','kv_geom_cache.build_cpu','.work/r2.so')
            run('-m','benchmarks.select')
            run('-m','benchmarks.r2')
            for split in ('test','validation'):
                run('-m','benchmarks.replay','--split',split)
            run('diagnose_a01.py')
            compare_replay(wd)


def seal(o):
    def fmt(x):
        if isinstance(x,dict):
            return {k:fmt(v) for k,v in x.items()}
        if isinstance(x,list):
            return [fmt(y) for y in x]
        return float(f'{x:.12g}') if isinstance(x,float) else x
    assets = {}
    for name in inputs+extra:
        raw = content(name)
        assets[name] = dict(bytes=len(raw),sha256=sha(raw))
    return dict(schema='A01-4', scope='CPU records; timings are observations, not thresholds',
                assets=assets, results=fmt(o), tex_rows=tables(o), prose=prose(o['study']))


def semantic_mutations():
    # Bypass the digest layer on purpose: test the independent semantic checks.
    from unittest.mock import patch
    for file,method in [('holdout',G),('failed_r2_test',G),('failed_r2_validation',G),
                        ('pilot_layers','Mixed'),('layers','KIVI2'),('r2_test',F)]:
        obj=load(file)
        r=next(r for r in obj['rows'] if r['method']==method and r['n']==8192)
        if method==F:
            r['storage']['codes']+=262143
            r['storage']['fp16']-=262143
        else:
            r['mse']=-1
        original=load
        with patch.dict(globals(),load=lambda n:obj if n==file else original(n)):
            try:
                census()
            except AssertionError:
                print('REJECT',file,method)
            else:
                raise AssertionError('semantic mutation survived')
    print('6/6 record tamper checks')

def check_wheel(target):
    dist = f'kv_geom_cache-{version}.dist-info/'
    files = {path.removeprefix('code/'): content(path) for path in sources}
    names = set(files) | {dist+x for x in ('METADATA', 'WHEEL', 'RECORD')}
    with zipfile.ZipFile(io.BytesIO(content(wheel))) as w:
        assert w.testzip() is None and not w.comment
        assert set(w.namelist()) == names and len(w.namelist()) == len(names)
        for info in w.infolist():
            assert info.date_time == (1980,1,1,0,0,0) and not info.extra and not info.comment
        assert f'Version: {version}' in w.read(dist+'METADATA').decode().splitlines()
        assert 'Tag: py3-none-any' in w.read(dist+'WHEEL').decode().splitlines()
        rows = list(csv.reader(io.StringIO(w.read(dist+'RECORD').decode())))
        assert len(rows) == len(names) and {r[0] for r in rows} == names
        for name, digest, length in rows:
            data = w.read(name)
            if name == dist+'RECORD':
                assert not digest and not length
            else:
                key = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=')
                assert digest == 'sha256='+key.decode() and length == str(len(data)), name
            if name in files:
                assert data == files[name], name
                if target:
                    assert (target/name).read_bytes() == data, name
    print('Wheel RECORD and module parity:', len(rows), 'entries;', len(files), 'sources',
          'including installed target' if target else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--check-numeric',action='store_true')
    parser.add_argument('--replay-cpu',action='store_true')
    parser.add_argument('--tests',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--witness',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--wheel-target',type=Path,help='check an offline pip target and run numeric tests against it')
    args = parser.parse_args()
    target = args.wheel_target.resolve(strict=True) if args.wheel_target else None
    if target and args.replay_cpu:
        parser.error('historical replay uses its own archived engine')
    if args.witness:
        if target:
            sys.path.insert(0,str(target))
        numerical()
        if args.tests:
            from page_bench import bench
            import pytest
            got=bench(here)
            ref=load('pages')
            assert got['endpoint']==ref['endpoint']
            for a,b in zip(got['rows'],ref['rows'],strict=True):
                for r in (a,b):
                    del r['build_ms']
                    for x in r['queries']:
                        del x['ms']
                assert a==b
            print('68 offline comparisons reproduced, including every query (timings excluded)')
            assert pytest.main(['-q','-p','no:cacheprovider','tests/test_kv_geom_cache.py'])==0
            if target:
                loaded = [Path(m.__file__).resolve() for k,m in sys.modules.items()
                          if k == 'kv_geom_cache' or k.startswith('kv_geom_cache.')]
                assert loaded and all(path.is_relative_to(target/'kv_geom_cache') for path in loaded)
                assert 'cohort' not in sys.modules
                print('Installed wheel only:', len(loaded), 'modules under', target)
        return
    check_wheel(target)
    o = compute()
    expected = seal(o)
    actual = json.loads(content(cert))
    tex = content('blind/paper.tex').decode('ascii')
    check_prose(tex, expected['prose'])
    print('Derived prose:', expected['prose']['contrast'], 'and factorial, sweep, page contrasts')
    assert actual==expected, 'certificate/asset mismatch'
    assert tex.startswith(r'\ifx\XeTeXversion\undefined\pdfoutput=1\fi'+'\n')
    assert tex.count(r'\author{Anonymous submission}')==1
    assert content('blind/paper.pdf').startswith(b'%PDF-')
    for key,rows in tables(o).items():
        assert tex.count('% BEGIN '+key+'\n'+'\n'.join(rows)+'\n% END '+key+'\n')==1, key
    print('PASS: frozen inputs, 24-layer NLL, retrieval, storage, MSE, timings, diagnostics,',
          sum(map(len,tables(o).values())), 'TeX rows, certificate and blind assets',flush=True)
    if args.check_numeric:
        semantic_mutations()
        for before, after in [('11/20','10/20'), ('9/20','8/20'), ('282.44','282.45'),
                              ('on total MSE under the byte ceiling','on this local distortion metric')]:
            assert tex.count(before) == 1, before
            try:
                check_prose(tex.replace(before, after), expected['prose'])
            except AssertionError:
                print('REJECT prose drift:', after)
            else:
                raise AssertionError('prose drift survived: '+after)
        staged('numeric', target)
    if args.replay_cpu:
        staged('replay')


if __name__=='__main__':
    main()
