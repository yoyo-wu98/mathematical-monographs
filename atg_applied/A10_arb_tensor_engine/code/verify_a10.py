"""Verify the packaged release in structured or basename-only form (Python 3.10+)."""
import argparse
import csv
import zlib
import re
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
FLAT = (HERE/'a10_certificate.json').is_file()
MIXED = (HERE/'evidence/a10_certificate.json').is_file()
ROOT = HERE if FLAT or MIXED else HERE.parent
PKG = 'arb_tensor_engine'
WHEEL = 'dist/arb_tensor_engine-0.3.0-py3-none-any.whl'
CERT = 'evidence/a10_certificate.json'
FILES = ('pyproject.toml', WHEEL, 'blind/paper.tex','blind/paper.pdf',
         'code/verify_a10.py','code/calibrate.py','code/compare_lp.py','evidence/design.txt','evidence/extension.txt','code/mutation_checks.py',
         'tests/test_arb_tensor_engine.py') + tuple(PKG+'/'+n+'.py' for n in
           ('__init__','l2_execution','polytope_arb','strategies','placement','scenarios','legacy'))
ENV = dict(OMP_NUM_THREADS='1',PYTORCH_ENABLE_MPS_FALLBACK='0',BLIS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    p = ROOT/(Path(name).name if FLAT or (MIXED and name.startswith('code/')) else name)
    require(p.is_file() and not p.is_symlink(),'missing file: '+name)
    return p.read_bytes()


def digest(blob):
    return {'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest()}


def witness():
    from arb_tensor_engine.polytope_arb import Leg, metric, partition, placed
    from arb_tensor_engine.l2_execution import optimal_size, buffer
    d = metric(3,[(0,1,1),(0,2,1),(1,2,1)])
    key,certs = placed(partition(3,100),[Leg(i,i,1,30,1,2,1) for i in range(3)],d)
    sol = certs[key][1]
    proper = [v.value for s,(_,v) in certs.items() if len(s)<3]
    require(key==(0,1,2) and sol.value==5 and sol.amounts==(2,2,2) and
            len(proper)==6 and not any(proper),'strict three-way gap')
    q,g = optimal_size([[(1,5)]],5,5,[(0,.8),(6,.2)],(.8,5))
    threshold = buffer([(.5,2,4,1),(.5,0,2,3)],2,1)
    require(q==2 and g*5==28 and threshold==8,'cash identities')
    return dict(cluster=list(key),value=str(sol.value),proper_max=str(max(proper)),
                amounts=list(map(str,sol.amounts)),weights=list(map(str,sol.weights)),
                rents=list(map(str,sol.rent)),size=q,mean=str(g),buffer=str(threshold))


def numeric():
    from arb_tensor_engine.strategies import benchmark, CALIBRATION, TRAIN, TEST, BLOCK
    data = benchmark()
    require((TRAIN,TEST,BLOCK)==(256,1024,32),'protocol')
    for pol,row in data['sensitivity']['base'].items():
        by_kind = data['regimes'][pol]
        for key in ('n','pnl','orders','losses','ordered','filled','orphan','fees','adverse'):
            require(sum(r[key] for r in by_kind.values())==row[key],'regime totals')
        require(sum(data['blocks'][pol])==row['pnl'],'block totals')
        stress = data['sensitivity']['wipe'][pol]
        require(stress['pnl']<0 and stress['orders']==stress['losses'],'wipe test')
    from arb_tensor_engine import scenarios, placement
    d = scenarios.study()
    base = d['original']['base']
    ref = base['empirical']
    require((ref['pnl'],ref['sharpe'],ref['dd'],ref['orphan'],ref['losses'],
             ref['wins_vs_joint'])==(22594400,.503045,88850,122,51,18),'prefix replication')
    require(base['law']['pnl']==22877750 and base['cap4']['changed']==221,'controls')
    for treatment,summary in data['sensitivity'].items():
        for key in ('fee','joint'):
            check = d['original'][treatment][key]
            require(all(check[t]==x for t,x in summary[key].items()),'independent ledger')
    for name,item in d['fresh'].items():
        for key,z in item['summary'].items():
            lots,capital,stop = scenarios.FRONTIER[name.split('/')[-1]]
            require(z['n']==2048 and sum(item['by_seed'][key])==z['pnl'] and
                    z['peak_capital']<=capital*10**6,'frontier')
            if '/unprotected/' not in name:
                require(z['block_dd']<=stop and z['overrun']==0,'block drawdown')
            if '/facility/' not in name:
                require(z['orphan']==z['reverse_filled']+z['residual'],'inventory')
    pl = placement.benchmark()
    require(pl['totals']['width']==pl['totals']['lookup'] and
            pl['totals']['equal']['miss']==10,'placement')
    totals = pl['totals']
    require(totals['compose']==totals['width'] and totals['lex']['width']==1017.5
            and totals['lex']['regret']==122.5 and totals['lex']['miss']==2,'efficient tie')
    cycles = placement.cycles()
    require([z['wins'] for z in cycles.values()]==[12,0,9,0],'cycle gaps')
    diag = d['diagnostics']
    require(d['original']['surprise']['empirical']['changed_vs_announced']==205 and
            diag['worst']['summary']['empirical']['pnl']==-20029250 and
            diag['repriced']['summary']['empirical']['pnl']==-5399200,'exit diagnostics')
    for k in ('joint','empirical'):
        require(diag['reserved']['by_seed'][k]==d['fresh']['burst/reserved/full']['by_seed'][k],
                'frozen trajectory')
    return dict(scenarios=d,placement=pl,cycles=cycles,overlap=placement.strict_overlap(),split=[TRAIN,TEST,BLOCK],witness=witness(),benchmark=data,
                calibration=json.loads(json.dumps(CALIBRATION)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--check-numeric',action='store_true')
    args = p.parse_args()
    if not (args.check or args.check_numeric):
        p.error('select a mode')
    os.environ.update(ENV)
    sys.dont_write_bytecode = True
    cert = json.loads(read(CERT))
    require(set(cert)=={'version','files','results'} and cert['version']=='0.3.0','schema')
    blobs = {name:read(name) for name in FILES}
    require({k:digest(v) for k,v in blobs.items()}==cert['files'],'file digest mismatch')
    tex = blobs['blind/paper.tex'].decode('ascii')
    require(tex.startswith(r'\ifx\XeTeXversion\undefined\pdfoutput=1\fi'+'\n')
            and r'\newcommand{\byline}{Anonymous\\Blind review}' in tex,'cover')
    pdf = blobs['blind/paper.pdf']
    streams = [zlib.decompress(pdf[m.end():]) for m in
               re.finditer(rb'\bstream\r?\n(?=\x78)',pdf)]
    require(pdf.startswith(b'%PDF-') and
            any(b'CreationDate(D:20240101000000' in b for b in streams),'PDF timestamp')
    with zipfile.ZipFile(io.BytesIO(blobs[WHEEL])) as z:
        require(z.testzip() is None and not z.comment,'wheel CRC')
        names = z.namelist()
        require(len(names)==len(set(names)) and all(
                i.date_time==(2024,1,1,0,0,0) and not i.extra and not i.comment
                and '..' not in i.filename and not i.filename.startswith('/')
                for i in z.infolist()),'wheel metadata')
        meta, = [n for n in names if n.endswith('.dist-info/METADATA')]
        require(('Version: '+cert['version']+'\n').encode() in z.read(meta),'wheel version')
        rec, = [n for n in names if n.endswith('.dist-info/RECORD')]
        table = list(csv.reader(io.StringIO(z.read(rec).decode())))
        require(sorted(r[0] for r in table)==sorted(names),'RECORD coverage')
        for n,h,size in table:
            b = z.read(n)
            target = 'sha256='+base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip('=')
            require((h,size)==(('','') if n==rec else (target,str(len(b)))),'wheel hash')
        for name in FILES:
            if name.startswith(PKG+'/'):
                require(z.read(name)==blobs[name],'wheel differs: '+name)
    with tempfile.TemporaryDirectory(prefix='verify-') as td:
        root = Path(td)
        for name,blob in blobs.items():
            if name.startswith((PKG+'/','tests/')) or name=='code/calibrate.py':
                path = root/name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(blob)
        cmd = [sys.executable,'-I','-S','-B','-c',
               "import sys,unittest; sys.path.insert(0,'.'); "
               "unittest.main(module=None,argv=['u','discover','-s','tests'])"]
        subprocess.run(cmd,check=True,cwd=root)
        sys.path.insert(0,td)
        import arb_tensor_engine as pkg
        require(pkg.__version__==cert['version'],'module version')
        require(witness()==cert['results']['witness'],'witness')
        if args.check_numeric:
            require(numeric()==cert['results'],'numeric mismatch')
    print('PASS', 'flat' if FLAT else 'mixed' if MIXED else 'structured',len(FILES),'files',
          'full numeric replay' if args.check_numeric else 'integrity + identities')


if __name__=='__main__':
    main()
