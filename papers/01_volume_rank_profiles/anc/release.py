"""R5 release builder. Verification never writes or regenerates a reference."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import tempfile

P=Path(__file__).resolve().parent
BASE='paper1_intrinsic_probability'
FILE=P/'release_manifest.json'
LEDGER=P/'statement_ledger.json'
BUILD=['tectonic','-X','compile','--keep-logs',BASE+'.tex']
TRIO=tuple(BASE+'.'+ext for ext in ('tex','pdf','log'))
OTHER=('verify_paper1.py','release.py','statement_ledger.json','price_checks.py',
       'replay_all_covers.py','cover_contract.py','run_lean.py','inputs.sha256',
       'certificates.sha256','replay_all_covers.txt','lean_elaboration.txt',
       'lean/lean-toolchain','lean/lakefile.toml','lean/lake-manifest.json')
if not __debug__:
    raise RuntimeError('assertions required')


def stamp(data):
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def read(name):
    p=P/name
    assert p.resolve()==p and p.is_file() and P in p.parents,name
    return p.read_bytes()


def statements(source):
    """Keep signs, grouping, punctuation, domains and row order, normalizing whitespace only."""
    def norm(s):
        return ' '.join(s.split())
    pattern=r'\\begin\{(pI(?:thm|lem|prop|cor))\}.*?\\label\{(p1:\w+)\}.*?\\end\{\1\}'
    results={}
    for m in re.finditer(pattern,source,re.S):
        assert m[2] not in results
        results[m[2]]=norm(m[0])
    assert len(results)==source.count(r'\begin{pI')==26
    displays=r'\\\[.*?\\\]|\\begin\{((?:align|equation|gather)\*?|tabular)\}.*?\\end\{\1\}'
    blocks=[norm(m[0]) for m in re.finditer(displays,source,re.S)]
    return dict(order=list(results),results=results,displays=blocks)


def check_statements(source):
    agreed=json.loads(read(LEDGER.name))
    actual=statements(source)
    for key,statement in agreed['results'].items():
        assert actual['results'].get(key)==statement,'statement mismatch: '+key
    assert actual==agreed,'display, table or ordering mismatch'
    return len(actual['results']),len(actual['displays'])


def names():
    kit=[r.split('  ')[1] for r in read('certificates.sha256').decode().splitlines()]
    assert len(set(kit))==len(kit)==42
    assert all(x.startswith('certificates/') and '..' not in Path(x).parts for x in kit)
    return sorted((*TRIO,*OTHER,*kit))


def check_pair(trio,build):
    assert build['command']==BUILD
    assert set(trio)==set(TRIO)
    assert {k:stamp(v) for k,v in trio.items()}==build['pair'],'stale or substituted build'


def verify():
    release=json.loads(read(FILE.name))
    assert release['revision']=='R5' and sorted(release['files'])==names()
    for k,d in release['files'].items():
        assert stamp(read(k))==d,'release mismatch: '+k
    check_pair({k:read(k) for k in TRIO},release['build'])
    return release


def build():
    source=read(TRIO[0])
    check_statements(source.decode('ascii'))
    initial={k:stamp(read(k)) for k in names() if k not in TRIO[1:]}
    with tempfile.TemporaryDirectory(prefix='p1-clean-') as d:
        root=Path(d)
        print('clean build directory',root,flush=True)
        (root/TRIO[0]).write_bytes(source)
        version=subprocess.check_output(['tectonic','--version'],text=True).strip()
        proc=subprocess.run(BUILD,cwd=d,capture_output=True)
        print(BUILD,'exit',proc.returncode,'stdout',proc.stdout,'stderr',proc.stderr)
        proc.check_returncode()
        data={k:(root/k).read_bytes() for k in TRIO}
        assert data[TRIO[0]]==source and data[TRIO[1]].startswith(b'%PDF-')
        assert not re.search(rb'(?im)warning:|warning\s*\(|^!|error:|overfull|underfull|missing character|undefined references|badness \d+',
                             proc.stdout+proc.stderr+data[TRIO[2]]),'unclean build'
        pair={k:stamp(v) for k,v in data.items()}
        for k in TRIO[1:]:
            assert not (P/k).is_symlink()
            (P/k).write_bytes(data[k])
            assert read(k)==data[k]
            print(k,pair[k],read(k).splitlines()[0])
    assert all(stamp(read(k))==v for k,v in initial.items())
    release=dict(revision='R5',files={**initial,**pair},
                 build=dict(command=BUILD,engine=version,pair=pair,clean_directory=True))
    assert not FILE.is_symlink()
    FILE.write_text(json.dumps(release,sort_keys=True,indent=2)+'\n')
    assert verify()==release
    print(FILE.name,stamp(read(FILE.name)),read(FILE.name).splitlines()[0])


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build',action='store_true',help='maintainer only: replace PDF, log and release pins')
    if cli.parse_args().build:
        build()
    else:
        print('verified files',len(verify()['files']))
