#!/usr/bin/env python3
"""Fresh kernel check of pinned local modules; no Lake build, no research outputs."""
import argparse, os, re, hashlib, subprocess, tempfile, shlex
from pathlib import Path
P=Path(__file__).resolve().parent
if not __debug__: raise SystemExit("assertions required")
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--project',type=Path,default=P/'lean',help='prepared copy of the locked Lake project')
L=cli.parse_args().project.resolve()
for name in ('lean-toolchain','lakefile.toml','lake-manifest.json'):
    if (L/name).read_bytes()!=(P/'lean'/name).read_bytes():
        raise SystemExit('lock mismatch: '+name)
H=P/'certificates/heavy_uniqueness'
pins={n:k for k,n in (s.split('  ') for s in (P/'inputs.sha256').read_text().splitlines())}
targets=['ProgramD_'+s for s in ('Suffix','Selector','Root','FreeRaw')]
with tempfile.TemporaryDirectory() as tmp:
    env=dict(os.environ,TMPDIR=tmp,LEAN_PATH=tmp,CLANG_MODULE_CACHE_PATH=tmp)
    def run(*args):
        cmd=['lake','env','lean','-s65536',*map(str,args)]
        print('$',shlex.join(cmd),flush=True)
        r=subprocess.run(cmd,cwd=L,env=env,capture_output=True,text=True)
        print('stdout:',r.stdout,sep='\n')
        print('stderr:',repr(r.stderr),'exit',r.returncode,flush=True)
        r.check_returncode()
        return r.stdout
    print('Paper I | Lean kernel elaboration | cwd',L,'LEAN_PATH',tmp)
    assert 'Lean (version 4.38.0-rc2' in run('--version')
    done=set()
    def visit(m):
        if m in done:return
        f=(H if m.startswith('ProgramD_') else H/'suffix')/(m+'.lean')
        b=f.read_bytes()
        sha=hashlib.sha256(b).hexdigest()
        assert sha==pins[str(f.relative_to(P))]
        for dep in re.findall(r'^import (\w+)\s*$',b.decode(),re.M):
            visit(dep)
        print('INPUT',m,len(b),sha,flush=True)
        output=run('-R',f.parent,'-o',Path(tmp)/(m+'.olean'),f)
        assert f.read_bytes()==b
        names=re.findall(r'^#print axioms (\S+)',b.decode(),re.M)
        results=re.findall(r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",output)
        assert len(results)==len(names),(m,len(results),len(names))
        for (name,ax),short in zip(results,names):
            assert name==short or name.endswith('.'+short),(m,name,short)
            assert set(re.findall(r'[\w.]+',ax))<={'propext','Classical.choice','Quot.sound'},(name,ax)
        assert not re.search(r'(?i)\bsorry\b|(?:error|warning):',output) and (names or m not in targets)
        print('CHECKED',m,'#print axioms',len(names),flush=True)
        done.add(m)
    for m in targets:visit(m)
    assert len(done)==19
    print('PASS kernel',len(done),'modules including fresh local imports')
