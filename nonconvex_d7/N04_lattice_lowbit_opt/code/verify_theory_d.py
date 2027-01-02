"""Independent finite enumeration, algebra and table audit. --write never edits TeX."""
import zipfile
import argparse, hashlib, json, math, re, statistics, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from lattice_opt import formats as model
from lattice_opt import LatticeSGD, polar

def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def exact_scale(f,j):
    if f=="mxfp4":
        return F(2)**(j-127)
    return F(j,512) if j<8 else F(8+j%8,8)*F(2)**(j//8-7)

levels=list(map(F,("0","1/2","1","3/2","2","3","4","6")))
def nearest(x,s):
    return min(enumerate(levels),key=lambda p:(abs(p[1]*s-x),p[0]%2))[1]*s

def scalar():
    counts={}
    for f,b,m,n in [('bf16',127,7,32640),('fp8',7,3,127)]:
        vals=[]
        for code in range(n):
            e,r=divmod(code,2**m)
            vals.append(math.ldexp(r+(2**m if e else 0),max(1,e)-b-m))
        a=np.array(vals)
        assert a[1]==2.**(1-b-m)
        assert a[-1]==(255*2.**120 if f=='bf16' else 448)
        np.testing.assert_array_equal(model.decode(np.arange(n),f),a)
        np.testing.assert_array_equal(model.spacing(a,f,-1),np.r_[a[1],np.diff(a)])
        np.testing.assert_array_equal(model.spacing(a,f,1),np.r_[np.diff(a),np.inf])
        mid=(a[1:]+a[:-1])/2
        np.testing.assert_array_equal(model.quantize(mid,f),a[2*((np.arange(n-1)+1)//2)])
        counts[f]=dict(positive_with_zero=n,unit=a[1],largest=a[-1])
    return counts

def blocks():
    report={}
    for f,g,n in [('mxfp4',32,255),('nvfp4',16,128)]:
        scales=[exact_scale(f,i) for i in range(n)]
        np.testing.assert_array_equal(model.decode_scale(np.arange(n),f),list(map(float,scales)))
        start=int(f=='nvfp4')
        ratios=[v/u for u,v in zip(scales[start:],scales[start+1:])]
        if start:
            assert max(ratios)==2 and max(ratios[7:])==F(9,8)
        else:
            assert set(ratios)=={2}
        gaps=[(v-u)/2 for u,v in zip(levels,levels[1:])]
        assert gaps==[F(1,4)]*4+[F(1,2)]*2+[F(1)]
        for idx,s in enumerate(scales):
            if not s:
                continue
            peak=6*s
            x=np.zeros(g)
            x[0]=float(peak)
            x[1:8]=[float((u+v)*s/2) for u,v in zip(levels,levels[1:])]
            assert model.scale_code(x,f).item()==idx
            ref=[float(nearest(F(float(z)),s)) for z in x[:8]]
            np.testing.assert_array_equal(model.quantize(x,f)[:8],ref)
            if idx+1<n:
                x[0]=np.nextafter(x[0],np.inf)
                assert model.scale_code(x,f).item()==idx+1
            if idx>start:
                assert 6*(s-scales[idx-1])>=s/4
        # Maximal right-hand discontinuity on the old product grid at scale one.
        i=scales.index(F(1))
        r=scales[i+1]
        errors=[abs(nearest(t,r)-t) for t in levels]
        jump=errors[-1]**2+(g-1)*max(errors)**2
        assert jump==(F(31,4) if g==32 else 9)
        w=[F(6)]+[levels[errors.index(max(errors))]]*(g-1)
        u=w.copy()
        u[0]+=F(1,1024)
        q=[nearest(v,r) for v in u]
        v=np.array(u,float)
        np.testing.assert_array_equal(model.quantize(v,f),np.array(q,float))
        old=sum((a-b)**2 for a,b in zip(w,u))
        new=sum((a-b)**2 for a,b in zip(q,u))
        assert new>old and sum((a-b)**2 for a,b in zip(q,w))==jump
        assert np.linalg.norm(model.quantize(v,f,adjacent=True)-v)**2<=float(old)
        # Exact projection over the UNION of scale grids for a hard family.
        for k,m in [(1,1),(3,3),(g-2,1)]:
            for t in (F(0),F(1,8),F(1,4)):
                d2=min(k*(nearest(F(6),s)-6)**2+m*(nearest(t,s)-t)**2 for s in scales)
                assert d2==m*t*t
                assert sum([d2]*3)==3*m*t*t
        p=np.zeros(g)
        p[0]=6.
        d=np.zeros(g)
        d[1]=-1.
        for mode in ('rtn','ef'):
            opt=LatticeSGD([p],.125,fmt=f,mode=mode)
            for step in range(1,4):
                opt.step([d])
                if mode=='ef':
                    assert p[1]+opt.residual()[1]==step/8
            assert p[1]==(.5 if mode=='ef' else 0.)
        H=sp.Matrix(np.sign(model.matrix(g)).astype(int))
        assert H.T*H==sp.eye(g)*g
        assert max(abs(z) for z in H[:,0])**2==1
        assert max(abs(z) for z in H*sp.ones(g,1))==g
        report[f]=dict(scale_count=n,max_positive_ratio=str(max(ratios)),
                       right_jump_squared=str(jump),old_loss_x2=str(old),new_loss_x2=str(new))
    return report

def algebra():
    a,b,p=sp.symbols('a b p',real=True)
    u=a+p*(b-a)
    assert sp.expand((1-p)*a+p*b-u)==0
    var=sp.expand((1-p)*(a-u)**2+p*(b-u)**2)
    assert sp.expand(var-(b-u)*(u-a))==0
    assert sp.expand((b-a)**2/4-var-(b-a)**2*(p-sp.Rational(1,2))**2)==0
    h,d,t,L=sp.symbols('h d t L',positive=True)
    assert sp.expand(-t*h*d+L*t*t*d*d/2-
        (-t*h*h/2-t*(1-L*t)*d*d/2+t*(h-d)**2/2))==0
    top,tail,s,B=sp.symbols('top tail s B',positive=True)
    assert sp.cancel((B/(s/4))/((B/top)/(s/(4*tail))))==top/tail
    for g in (16,32):
        D=np.zeros((2,g))
        D[0,0]=64.
        D[1,1]=1.
        P=polar(D)
        np.testing.assert_array_equal(P@P.T,np.eye(2))
        w=np.zeros_like(D)
        w[:,-1]=6.
        f='mxfp4' if g==32 else 'nvfp4'
        assert model.quantize(w-6/64*D,f)[1,1]==0.
        assert model.quantize(w-.5*P,f)[1,1]==-.5
    return dict(sr='exact',virtual_descent='identity',window_ratio='top/tail')


def drift():
    # Bound each continuous interval by its endpoints, then exercise the code.
    s=[exact_scale('nvfp4',i) for i in range(128)]
    for j in range(8,128):
        assert 6*s[j-1]<F(23,4)*s[j]
        if j<127:
            assert 5*s[j+1]<F(23,4)*s[j] and 6*s[j+1]>F(25,4)*s[j]
        for k in range(1,17):
            p=1-F(1,2**k)
            if j<127:
                m=(127-j)/p
                assert m==1+(1-p)*m+p*(126-j)/p
            a=np.full((2,16),4.)
            a[:,:k]=6.
            a[0,:k]-=.249
            a[1,0]+=.249
            y,c=model.quantize(a*float(s[j]),'nvfp4',return_scales=True)
            np.testing.assert_equal(c[:,0],[j,min(j+1,127)])
            mask=np.abs(y)==6*model.decode_scale(c,'nvfp4')
            np.testing.assert_equal(mask.sum(axis=1),[k,k])
    return dict(normal_bytes=120,extreme_counts=list(range(1,17)))

SEEDS=[11,29,47]
FIXED={'lm':.03,'factor':.1,'spikes':.3}
GRIDS={
    'factor':([.005,.03,.1,.2,.3,.5,.75,.9,1.05],[.001,.005,.01,.015,.02,.03,.05,.08,.1]),
    'spikes':([.01,.04,.07,.1,.15,.2,.3,.5,.7],[.01,.03,.1,.15,.2,.25,.3,.4,.6]),
    'lm':([.001,.003,.01,.017,.03,.06,.09,.18,.5],[.01,.02,.03,.04,.05,.06,.08,.12,.36])
}
TAGS={'fp32':'FP32','bf16':'BF16','fp8':'E4M3FN','mxfp4':'MX','nvfp4':'NV'}
METHODS={'fp32':'AdamW','polar_fp32':'Polar','rtn':'RTN','sr':'SR','ef':'EF32',
         'ef_bf16':'EF16','ef_adjacent':'A-EF','ef_rotation':'R-EF',
         'ef_hadamard':'H-EF','polar_ef_hadamard':'P-H-EF'}
TASKS={'lm':'LM','factor':'Factor','spikes':'Spiked'}

def keys(task):
    for f in TAGS:
        for m in METHODS:
            if (f=='fp32')!=(m in ('fp32','polar_fp32')):
                continue
            if m in ('ef_adjacent','ef_rotation') and f not in model.GROUP:
                continue
            if task!='lm' and m=='ef_bf16':
                continue
            yield task,f,m

def provenance(meta):
    sources={'benchmarks/run_benchmarks_d.py','lattice_opt/__init__.py',
             'lattice_opt/formats.py','lattice_opt/diagnostics.py','lattice_opt/cli.py',
             'lattice_opt/optimizers.py'}
    assert set(meta['sources'])==sources
    current={name:hashfile(ROOT/name) for name in sources}
    # The published fits were made by 0.2.0. Never relabel them as a new run.
    if hashfile(ROOT/'evidence/benchmarks_d.json')=='2bd45232cdd5f6c3c201c3f9706a826b9f46517e5b3add2c531160f4486b82b7':
        manifest=(ROOT/'evidence/payload.sha256').read_text().splitlines()
        release={s[66:]:s[:64] for s in manifest}
        archive=ROOT/'evidence/round2.zip'
        assert hashfile(archive)==release['evidence/round2.zip']
        with zipfile.ZipFile(archive) as z:
            assert hashlib.sha256(z.read('evidence/payload.sha256')).hexdigest()=='0581cff8d40cd155144d16f3aa18ccb19690c9fb8ec67486ffef42b6deb4aa65'
            original={s[66:]:s[:64] for s in z.read('evidence/payload.sha256').decode().splitlines()}
            for name in sources:
                assert hashlib.sha256(z.read(name)).hexdigest()==original[name]==meta['sources'][name],name
                assert current[name]==release[name],name
    else:
        assert current==meta['sources'],'fresh fits must bind the live sources'
    assert meta['seeds']==SEEDS and meta['tune']==7103
    assert meta['steps']=={'lm':192,'factor':96,'spikes':96} and meta['fixed']==FIXED
    assert meta['cpu_threads']==1 and isinstance(meta['override'],bool)
    pin=ROOT/'evidence/input-checks.jsonl'
    assert hashfile(pin)=='e9a63b9b41bf06deec2b3225af3349076f30bc3f5aa4abf087f51375a1ddd46a'
    assert meta['revision']=='b08601e04326c79dfdd32d625aee71d232d685c3'
    expected={}
    for line in pin.read_text().splitlines():
        p=json.loads(line)
        path=Path(p['path'])
        assert path.parent.name==meta['revision']
        split=path.stem.split('-')[-1]
        expected[split]={**p['used'],**{k:p[k] for k in ('rows','source_bytes','source_sha256')}}
    assert set(expected)=={'train','validation','test'} and expected==meta['corpus']

def best(t,score):
    return min(range(len(t)),key=lambda i:(t[i][score],i in (0,len(t)-1),t[i]['lr']))

def validate(data):
    meta=data['meta']
    provenance(meta)
    records={}
    for r in data['records']:
        key=(r['task'],r['fmt'],r['method'])
        assert key not in records
        records[key]=r
    assert set(records)=={key for task in TASKS for key in keys(task)}
    for task in TASKS:
        batch=[records[k] for k in keys(task)]
        score='nll' if task=='lm' else 'grad'
        nlr=len(batch[0]['tuning'])
        assert nlr in (9,11,13)
        for extra in range((nlr-9)//2):
            # A strict boundary selection on the previous grid is required
            # before extending ALL methods on this task.
            cut=(nlr-9)//2-extra
            stage=[r['tuning'][cut:-cut] for r in batch]
            assert any(best(t,score) in (0,len(t)-1) for t in stage)
        for r in batch:
            f,m=r['fmt'],r['method']
            polar=m.startswith('polar')
            tune=r['tuning']
            grid=GRIDS[task][int(polar)]
            rates=list(grid)
            for level in range(1,(nlr-9)//2+1):
                rates.extend([grid[0]/2**level,grid[-1]*1.25**level])
            assert [x['lr'] for x in tune]==sorted(rates)
            i=best(tune,score)
            assert all(x['seed']==7103 for x in tune)
            assert r['lr']==tune[i]['lr']
            assert r['boundary'] is (i in (0,nlr-1))
            assert not r['boundary'] or nlr==13
            assert r['endpoint_tie'] is any(tune[j][score]==tune[i][score] for j in (0,nlr-1) if j!=i)
            for kind,lr in [('',r['lr']),('fixed_',FIXED[task])]:
                runs=r[kind+'runs']
                assert [x['seed'] for x in runs]==SEEDS and all(x['lr']==lr for x in runs)
                summary=r[kind+'summary']
                expected={'dead_pct','flip_pct','flips','state_B','array_B','ms',score}
                if task=='lm':
                    expected.add('ppl')
                assert set(summary)==expected
                for label,pair in summary.items():
                    vals=[x[label] for x in runs]
                    if None in vals:
                        assert label=='ppl' and pair is None
                    else:
                        assert pair==[statistics.mean(vals),statistics.stdev(vals)]
            for x in tune+r['runs']+r['fixed_runs']:
                assert math.isfinite(x[score]) and x[score]>=0
                if task=='lm':
                    assert x['split']==('validation' if x['seed']==7103 else 'test')
                    if x['nll']>709.78:
                        assert x['ppl'] is None
                    else:
                        assert math.isclose(math.exp(x['nll']),x['ppl'],rel_tol=1e-13)
                total=(20480 if task=='lm' else 1024)*meta['steps'][task]
                group={'nvfp4':16,'mxfp4':32}.get(f)
                assert x['trials']==(total//group if group else 0)
                assert all(type(x[k]) is int for k in ('dead','active','flips','trials'))
                assert 0<=x['dead']<=x['active']<=total and 0<=x['flips']<=x['trials']
                assert (x['active']==0)==(f=='fp32')
                assert math.isfinite(x['ms']) and x['ms']>0
                for metric,num,den in [('dead_pct','dead','active'),('flip_pct','flips','trials')]:
                    assert math.isclose(x[metric],100*x[num]/max(1,x[den]),abs_tol=1e-12)
                base=4 if polar else 8 if task=='lm' else 0
                state=base+(2 if m=='ef_bf16' else 4 if 'ef' in m else 0)
                codes={'fp32':0,'bf16':2,'fp8':1,'mxfp4':1+1/32,'nvfp4':1+1/16}[f]
                assert x['state_B']==state and x['array_B']==4+state+codes
    return records

def evidence():
    path=ROOT/'evidence/benchmarks_d.json'
    return validate(json.loads(path.read_text())),hashfile(path)

def pm(pair,prec=3):
    if pair is None:
        return r'$\mathrm{overflow}$'
    x,s=pair
    if x>10000 or 0<x<.001:
        e=math.floor(math.log10(x))
        return r'$(%.1f\pm%.1f)10^{%d}$'%(x/10**e,s/10**e,e)
    if x>100:
        prec=1
    if .001<=x<.01:
        prec=4
    while s>0 and round(s,prec)==0:
        prec+=1
    return ('$%.*f'+r'\pm'+'%.*f$')%(prec,x,prec,s)

def paired(records,task,f,method,ref,kind='runs'):
    score='nll' if task=='lm' else 'grad'
    diffs=[x[score]-y[score] for x,y in zip(records[task,f,method][kind],
           records[task,'fp32',ref][kind],strict=True)]
    return statistics.mean(diffs),statistics.stdev(diffs)

def table_rows(records):
    tables=[]
    for task in ('lm','factor'):
        lines=[]
        for _,f,name in keys(task):
            r=records[task,f,name]
            x=r['summary']
            row=[TAGS[f],'GD' if name=='fp32' and task!='lm' else METHODS[name]]
            def pct(k,summary):
                return '--' if f=='fp32' or (k=='flip_pct' and f not in model.GROUP) else '%.1f'%summary[k][0]
            if task=='lm':
                row += ['%g'%r['lr'],pm(x['nll']),pm(x['ppl'],2),pct('dead_pct',x),
                        pct('flip_pct',x),'%.0f'%x['state_B'][0],'%.2f'%x['ms'][0]]
            else:
                for part in ('factor','spikes'):
                    b=records[part,f,name]
                    a=b['summary']
                    row += ['%g'%b['lr'],pm(a['grad']),pct('dead_pct',a),
                            '%.0f'%a['flips'][0] if f in model.GROUP else '--']
            lines.append(' & '.join(row)+r' \\')
        tables.append('\n'.join(lines))
    lines=[]
    for task,label in TASKS.items():
        score='nll' if task=='lm' else 'grad'
        for f in model.GROUP:
            for field,setting in [('fixed_summary','Fixed'),('summary','Tuned')]:
                row=[label,TAGS[f],setting]+[pm(records[task,f,n][field][score])
                    for n in ('ef','ef_adjacent','ef_rotation','ef_hadamard')]
                lines.append(' & '.join(row)+r' \\')
    tables.append('\n'.join(lines))
    lines=[]
    for task,label in TASKS.items():
        for f in TAGS:
            m='polar_fp32' if f=='fp32' else 'polar_ef_hadamard'
            row=[label,TAGS[f]]
            for kind in ('runs','fixed_runs'):
                for ref in ('fp32','polar_fp32'):
                    if f=='fp32' and ref=='polar_fp32':
                        row.append('--')
                        continue
                    d,sd=paired(records,task,f,m,ref,kind)
                    row.append(r'$%+.5f\pm%.5f$'%(d,sd))
            lines.append(' & '.join(row)+r' \\')
    tables.append('\n'.join(lines))
    return tables

def counts(records):
    return {key:sum(len(r[key]) for r in records.values()) for key in ('tuning','runs','fixed_runs')}

def protocol_text(records):
    nums=counts(records)
    widths=[len(records[t,'fp32','fp32']['tuning']) for t in TASKS]
    return (f"{len(records)} settings, {nums['tuning']} development fits, {nums['runs']} tuned and "
            f"{nums['fixed_runs']} fixed-rate evaluation fits ({sum(nums.values())} total). "
            "The final grids have %d, %d and %d rates for LM, factorization and regression; "%tuple(widths)
            +f"{sum(r['boundary'] for r in records.values())} selected rates are endpoints and "
            +f"{sum(r['endpoint_tie'] for r in records.values())} selections tie an endpoint.")

def check_tables(rows,tex):
    actual=re.findall(r'\\begin\{tabular\}\{[^\n]+\}\n(.*?)\\end\{tabular\}',tex,re.S)
    assert len(actual)==len(rows)==tex.count(r'\begin{table}')==tex.count(r'\begin{tabular}')
    headers=[
        '\\toprule\nGrid & Method & LR & NLL & PPL & $D$ & $F$ & $S$ & ms \\\\\n',
        '\\toprule\n& & \\multicolumn{4}{c}{Factorization} & \\multicolumn{4}{c}{Spiked regression}\\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\nGrid & Method & LR & $g$ & $D$ & $N$ & LR & $g$ & $D$ & $N$ \\\\\n',
        '\\toprule\nTask & Grid & Rate & EF32 & A-EF & R-EF & H-EF \\\\\n',
        '\\toprule\n& & \\multicolumn{2}{c}{Tuned} & \\multicolumn{2}{c}{Fixed}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nTask & Grid & vs.\\ Base & vs.\\ Polar & vs.\\ Base & vs.\\ Polar \\\\\n',
    ]
    for block,expected,header in zip(actual,rows,headers,strict=True):
        before,mid=block.split('\\midrule\n')
        assert before==header,'header mismatch'
        cells,after=mid.split('\n\\bottomrule')
        assert not after.strip() and cells==expected,'table mismatch: '+str(next(
            ((a,b) for a,b in zip(cells.splitlines(),expected.splitlines()) if a!=b),'row count'))

def main():
    if not __debug__:
        raise RuntimeError('do not use -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    ap.add_argument('--check',action='store_true')
    opt=ap.parse_args()
    result=dict(scalar=scalar(),block=blocks(),symbolic=algebra(),drift=drift())
    print(json.dumps(result,indent=2))
    if opt.check:
        records,digest=evidence()
        tex=(ROOT/'paper/paper.tex').read_text()
        rows=table_rows(records)
        check_tables(rows,tex)
        assert protocol_text(records) in tex
        repeats=sum(len(r['runs']) for r in records.values() if r['lr']==FIXED[r['task']])
        assert f'The {repeats} repeated evaluation fits' in tex
        refs=[('fp32','polar_fp32','fp32'),('mxfp4','polar_ef_hadamard','polar_fp32'),
              ('nvfp4','polar_ef_hadamard','polar_fp32')]
        gaps=[paired(records,'lm',f,m,ref)[0] for f,m,ref in refs]
        assert gaps[0]<0 and all(g>-gaps[0] for g in gaps[1:])
        assert ('lower by $%.5f$ nats/byte.'%(-gaps[0])) in tex
        assert ('trail FP32 Polar by $%.5f$ and $%.5f$'%tuple(gaps[1:])) in tex
        try:
            check_tables(rows,tex.replace(rows[0],rows[0].replace('0.', '9.',1)))
        except AssertionError:
            pass
        else:
            raise AssertionError('table mutation was not detected')
        totals=counts(records)
        nrows=[len(row.splitlines()) for row in rows]
        result.update(benchmarks_sha256=digest,table_rows=nrows,runs=sum(totals.values()),fits=totals)
        print(f'PASS: {protocol_text(records)} {sum(nrows)} rows; mutation rejected')
    if opt.write:
        (ROOT/'evidence/theory_d.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
