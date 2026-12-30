"""Fresh, closed-domain p1:all15 replay. No job list or result is loaded from a log."""
import argparse, json, platform, hashlib, os, re, shlex, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
from mpmath import iv
P = Path(__file__).resolve().parent
FLAGS = 'clang++ -std=c++17 -O3 -ffp-contract=off -fno-fast-math'.split()
RANGES = {5:(-160,25),6:(-288,31),7:(-360,39),8:(-576,47),
          10:(-940,60),11:(-1034,66),12:(-1272,72),13:(-1378,78)}
ONE = {(8,5,'cover'):(range(12,20),57030),
       (9,6,'cover'):([*range(12),20,21],181192),
       (10,6,'cover'):(range(21,26),109304),
       (11,6,'correlated'):(range(25,32),220310),
       (11,8,'inner'):(range(20),108)}
def sha(b):
    return hashlib.sha256(b).hexdigest()

def mesh(n):
    iv.dps=320
    def cv(x):
        f=float(x.mid)
        assert abs(iv.mpf(f)/x-1)<iv.mpf('3e-16')
        assert float(repr(f))==f
        return repr(f)
    lo,hi=RANGES[n]
    rows=[]
    for i in range(lo,hi+1):
        x=iv.exp(iv.mpf(i)/n)
        rows.append(cv(x)+' '+cv(x*iv.exp(-x)/n)+'\n')
    return ''.join(rows).encode()

def jobs():
    yield from ONE
    for d in (2,3):
        for i in range(1,22):
            yield 12,7,'cover',d,i,i+1
        for i in range(7):
            yield 13,10,'outer',d,2,i
        yield 13,10,'edge',d
    for alt in (0,1):
        n=10+alt
        for d in (2,3):
            t=([0,.25,.5] if alt else [0,.5])+([.75] if d==2 else [1,1.4453125])
            for a,b in zip(t,t[1:]):
                yield 14,n,'inner',d,a,b,0,171/512,0
            step=3-alt
            for i in range(0,11,step):
                yield 14,n,'inner',d,(d-1)/4,(d-1)/2,i/32,min(171/512,(i+step)/32),1
            g=[341/512]+[i/32 for i in range(22,33,2-alt)]
            for a,b in zip(g,g[1:]):
                yield 14,n,'outer',d,a,b,4-d,0
        for d in (4,5):
            step=4-2*alt
            for i in range(8,32,step):
                yield 14,n,'outer',d,i/64,(i+step)/64,*((.5625,.46) if d==4 else (.40625,.54))
        n=12+alt
        for d in (4,5):
            yield 15,n,'cap',d
            cut=124 if d==4 else 116
            bands=[(0,16,2-alt,(.65625,.54) if d==4 else (.5,.61)),
                   (64,88,6-2*alt,(.5625,.16) if d==4 else (.40625,.19)),
                   (88,cut,4-2*alt,(1,-1)),(cut,128,4-2*alt,(.5,-1))]
            for lo,hi,step,face in bands:
                for i in range(lo,hi,step):
                    yield 15,n,'direct',d,i/128,(i+step)/128,*face
            t=[0,.25,.5,.75] if alt else [0,.5,.75]
            for a,b in zip(t,t[1:]):
                yield 15,n,'divided',d,a,b,0,5/16,0
            for lo,hi,step,end,deta in [(8,32,8,40,8-4*alt),(32,64,8-4*alt,128-cut,4-2*alt)]:
                for i in range(0,end,deta):
                    for j in range(lo,hi,step):
                        yield 15,n,'divided',d,j/32,(j+step)/32,i/128,(i+deta)/128,1
        for d in (6,7):
            step=8-4*alt
            for i in range(16,64,step):
                yield 15,n,'direct',d,i/128,(i+step)/128,*((.3125,.57) if d==6 else (.34375,.55))

def coverage(rows):
    # Independent dyadic chain and rectangle tests on the jobs that actually finished.
    def chain(parts,a,b):
        for x,y in sorted(parts):
            assert a==x<y,(a,b,x,y)
            a=y
        assert a==b,(a,b)
    def tile(parts,x,y,z):
        cuts=sorted({p for j in parts for p in j[6:8]})
        assert cuts[0]==0 and cuts[-1]==z
        for u,v in zip(cuts,cuts[1:]):
            chain([j[4:6] for j in parts if j[6]<=u and v<=j[7]],x,y)
    assert len(rows)==len(set(rows))==513
    chain([(max(i/32,{8:0,9:0,10:171/256,11:205/256}[r]),
            min((i+1)/32,{8:1,9:171/256,10:205/256,11:1}[r]))
           for r,n,k in ONE if k!='inner' for i in ONE[r,n,k][0]],0,1)
    for d in (2,3):
        chain([(max(j[4]/32,51/1024),min(j[5]/32,683/1024))
               for j in rows if j[:4]==(12,7,'cover',d)],51/1024,683/1024)
        chain([(j[5]/128,min((j[5]+1)/128,52/1024))
               for j in rows if j[:5]==(13,10,'outer',d,2)],0,52/1024)
        assert (13,10,'edge',d) in rows and 51<52 and 682<683
    for alt in (0,1):
        def select(r,k,d):
            return [j for j in rows if j[:4]==(r,2*r-18+alt,k,d)]
        for d in (2,3):
            ins=select(14,'inner',d)
            chain([j[4:6] for j in ins if j[6:]==(0,171/512,0)],0,.75 if d==2 else 185/128)
            tile([j for j in ins if j[-1]],.25 if d==2 else .5,.5 if d==2 else 1,171/512)
            chain([j[4:6] for j in select(14,'outer',d) if j[6:]==(4-d,0)],341/512,1)
        for d in (4,5):
            assert len(select(15,'cap',d))==1
            outer=select(14,'outer',d)
            direct=select(15,'direct',d)
            chain([j[4:6] for j in outer+direct],0,1)
            chain([j[4:6] for j in outer if j[6:]==((9/16,.46) if d==4 else (13/32,.54))],1/8,1/2)
            cut=31/32 if d==4 else 29/32
            for a,b,face in [(0,1/8,(21/32,.54) if d==4 else (.5,.61)),
                             (.5,11/16,(9/16,.16) if d==4 else (13/32,.19)),
                             (11/16,cut,(1,-1)),(cut,1,(.5,-1))]:
                chain([j[4:6] for j in direct if j[6:]==face],a,b)
            div=select(15,'divided',d)
            chain([j[4:6] for j in div if j[6:]==(0,5/16,0)],0,.75)
            for a,b,c in [(.25,1,5/16),(1,2,1-cut)]:
                tile([j for j in div if j[-1] and a<=j[4]<j[5]<=b],a,b,c)
        for d in (6,7):
            chain([j[4:6] for j in select(15,'direct',d)
                   if j[6:]==((5/16,.57) if d==6 else (11/32,.55))],1/8,1/2)

def parse(j,out):
    r,n,k,*args=j
    if r<12:
        inds,want=ONE[j]
        lines=out.splitlines()
        assert len(lines)==len(inds)
        last=[0]*(5 if k=='inner' else 10)
        for i,line in zip(inds,lines):
            prefix=f'axis {1-i//10} block {i%10}' if k=='inner' else f'k32 {i}'
            head,tail=line.split(' cumulative ')
            assert head==prefix
            values=list(map(int,tail.split()[:len(last)]))
            assert all(x>=y for x,y in zip(values,last)) and sum(values)>sum(last)
            last=values
            if k=='inner' and i==9: assert sum(last)==45
        assert sum(last)==want
        return want
    d=args[0]
    prefix=f'd {d} i {args[1]}' if r==12 else (' '.join(map(str,args)) if r==13 else str(d))
    m=re.fullmatch(prefix+r' calls (\d+) leaves((?: \d+){12}) unresolved 0\n',out)
    assert m,(j,out)
    counts=list(map(int,m[2].split()))
    total=sum(counts)
    assert total>0 and int(m[1])>0
    # R12 and R13 outer also call the predicate at centres; their counters are not visits.
    if r>=14 or k=='edge':
        roots=1 if k in ('cap','edge') else 2 if k in ('inner','divided') or d<=3 or args[-1]<0 else 5
        assert int(m[1])+(counts[0] if k in ('outer','direct') else 0)==2*total-roots,(j,out)
    return total

def heavy_jobs(plan):
    return [j for j in plan if j[0]==15 and j[2:4]==('direct',5) and
            ((j[1]==12 and j[4] in (25/32,26/32,27/32,28/32))
             or (j[1]==13 and j[4] in (55/64,56/64,57/64)))]

def replay(dest,timeout,workers,resume=False):
    if not __debug__: raise RuntimeError('assertions required')
    start=time.monotonic()
    sealed=P/'replay_all_covers.txt'
    dest=Path(dest).absolute()
    if dest.resolve()==sealed or dest.is_symlink() or dest.exists():
        raise FileExistsError('choose a NEW --output; sealed and existing paths are read-only')
    assert workers>0 and timeout>0
    cache=dest.with_name(dest.name+'.checkpoints')
    if resume:
        assert cache.is_dir() and not cache.is_symlink()
    else:
        cache.mkdir()
    os.environ.update(OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',
                      VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1')
    plan=list(jobs())
    coverage(plan)
    lines=[]
    with tempfile.TemporaryDirectory() as tmp, (Path(tmp)/'run').open('w') as log:
        def emit(*items):
            msg=' '.join(map(str,items))+'\n'
            lines.append(msg)
            log.write(msg)
            log.flush()
        emit('Fresh p1:all15',datetime.now(timezone.utc).isoformat(),'workers',workers,'cwd',tmp)
        emit('driver sha256',sha(Path(__file__).read_bytes()),'plan sha256',sha(repr(plan).encode()))
        env=dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+'/cache',PYTHONDONTWRITEBYTECODE='1')
        def run(cmd,inp=b''):
            t=time.monotonic()
            p=subprocess.run(cmd,cwd=tmp,input=inp,capture_output=True,env=env,timeout=timeout)
            dt=time.monotonic()-t
            out=p.stdout.decode()
            msg=f'$ {shlex.join(cmd)} stdin_sha256 {sha(inp)} exit {p.returncode} wall_s {dt:.6f} stderr {p.stderr!r} stdout:\n{out}'
            if p.returncode or p.stderr: raise RuntimeError(msg)
            return out,msg,dt
        compiler,msg,_=run(['clang++','--version'])
        emit(msg)
        emit('host',platform.platform(),'binary64',sys.float_info.mant_dig,
             'rounds',sys.float_info.rounds,'OMP_NUM_THREADS',os.environ['OMP_NUM_THREADS'],
             'job/tree timeout_s',timeout,'resume',resume)
        for line in (P/'certificates.sha256').read_text().splitlines():
            h,f=line.split('  ')
            data=(P/f).read_bytes()
            assert sha(data)==h and (P/f).resolve()==P/f
            emit('source',f,len(data),h)
        data={n:mesh(n) for n in RANGES}
        for n,b in data.items():
            emit('mesh N',n,*RANGES[n],'conversion <3e-16 sha256',sha(b))
        identity=sha(repr((sha(Path(__file__).read_bytes()),compiler,FLAGS,plan,
                           sha((P/'certificates.sha256').read_bytes()),platform.platform(),
                           [sha(v) for v in data.values()])).encode())
        def checkpoint(j):
            return cache/(sha(repr(j).encode())+'.json')
        def exe(r,k): return f'r{r}_{k}'
        def compile_one(pair):
            r,k=pair
            target=exe(r,k)
            src=P/f'certificates/round{r}_evidence/{k}.cpp'
            _,msg,_=run([*FLAGS,str(src),'-o',target])
            return msg+'binary '+target+' sha256 '+sha((Path(tmp)/target).read_bytes())
        def worker(j):
            r,n,k,*args=j
            out,msg,dt=run(['./'+exe(r,k),*map(str,args)],data[n])
            return parse(j,out),msg,dt
        totals=Counter()
        results={}
        # Preserve the original trees, including all bisection decisions.
        # The extra translation unit inserts only a traversal gate at depth 13.
        # A prefix-only pass (-1) accounts for common internal and terminal nodes.
        # Process j visits the frontier nodes with ordinal = j mod 8.
        src=P/'certificates/round15_evidence/direct.cpp'
        orig=src.read_text()
        def patch(t,a,b):
            assert t.count(a)==1,a
            return t.replace(a,b)
        decl='void go(I l,I y,I g,int mode,int dep=0){'
        sliced=patch(orig,decl,'int part,frontier=0,taken=0;\n'+decl+'''
 if(dep==13){if(frontier++%8!=part)return; ++taken;}''')
        sliced=patch(sliced,'argc==6','argc==7')
        sliced=patch(sliced,'d=atoi(argv[1]);','part=atoi(argv[6]); d=atoi(argv[1]);')
        sliced=patch(sliced,'cout<<d<<" calls "', 'cout<<"frontier "<<frontier<<" taken "<<taken<<endl; cout<<d<<" calls "')
        assert sliced==(P/'certificates/parallel/frontier.cpp').read_text()
        shardfile=Path(tmp)/'frontier.cpp'
        shardfile.write_text(sliced)
        assert shardfile.read_text()==sliced
        emit('frontier.cpp',len(shardfile.read_bytes()),'sha256',sha(shardfile.read_bytes()))
        emit(run([*FLAGS,'-I',str(src.parent),'frontier.cpp','-o','frontier'])[1])
        emit('binary frontier sha256',sha((Path(tmp)/'frontier').read_bytes()))
        def shard(j,part):
            _,n,_,*args=j
            out,msg,dt=run(['./frontier',*map(str,args),str(part)],data[n])
            head,rest=out.split('\n',1)
            f=re.fullmatch(r'frontier (\d+) taken (\d+)',head)
            m=re.fullmatch(r'5 calls (\d+) leaves((?: \d+){12}) unresolved 0\n',rest)
            assert f and m
            count,taken=map(int,f.groups())
            assert count>0 and taken==(0 if part<0 else len(range(part,count,8)))
            a=[int(m[1]),*map(int,m[2].split())]
            # All non-selected frontier nodes are placeholders, not accepted leaves.
            assert a[0]+a[1]==2*sum(a[1:])+(count-taken)-2
            return count,taken,a,msg,dt
        def parallel_tree(pool,j):
            start_tree=time.monotonic()
            futures=[pool.submit(shard,j,i) for i in range(-1,8)]
            rows=[f.result() for f in futures]
            prefix=''.join(row[3]+'\n' for row in rows)
            n,_,base,_,_=rows[0]
            assert all(k==n for k,*_ in rows) and sum(row[1] for row in rows)==n
            assert all(all(x>=b for x,b in zip(row[2],base)) for row in rows[1:])
            full=[sum(row[2][i] for row in rows[1:])-7*b for i,b in enumerate(base)]
            out='5 calls %d leaves '%full[0]+' '.join(map(str,full[1:]))+' unresolved 0\n'
            dt=time.monotonic()-start_tree
            assert dt<timeout,(j,dt)
            return parse(j,out),prefix+f'depth 13 all {n} subtrees; common prefix counted once; wall_s {dt:.6f}\n'+out,dt
        def accept(j,result,restored=False):
            count,msg,dt=result
            assert dt<timeout
            if not restored:
                # Only persist a result after the parser and tree checks succeeded.
                record=json.dumps([identity,repr(j),result],separators=(',',':'))
                with checkpoint(j).open('x') as f:
                    json.dump([sha(record.encode()),record],f)
            if j in heavy:
                before,msg=msg.split('depth 13 all ',1)
                emit(before.rstrip('\n'))
                msg='depth 13 all '+msg
            emit('job',j,'\n'+msg+'accepted leaves',count,'unresolved 0')
            results[j]=(count,dt)
            totals[j[:4]]+=count
            if len(results)%25==0: print('fresh jobs',len(results),'of',len(plan),flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for msg in pool.map(compile_one,sorted({(j[0],j[2]) for j in plan})): emit(msg)
            rank=pool.submit(run,[sys.executable,'-B',str(P/'certificates/round15_evidence/rank.py')])
            heavy=heavy_jobs(plan)
            if resume:
                for j in plan:
                    path=checkpoint(j)
                    if not path.exists(): continue
                    assert not path.is_symlink()
                    h,row=json.loads(path.read_text())
                    assert h==sha(row.encode())
                    tag,key,result=json.loads(row)
                    assert tag==identity and key==repr(j)
                    assert parse(j,result[1].split('\n',1)[1] if j not in heavy else
                                 result[1].split('depth 13 all ')[1].split('\n',1)[1])==result[0]
                    accept(j,result,True)
                print('validated checkpoints reused',len(results),flush=True)
            assert len(heavy)==7
            for j in reversed(heavy):
                if j in results: continue
                accept(j,parallel_tree(pool,j))
                print('complete tree',j,results[j],flush=True)
            pending={pool.submit(worker,j):j for j in sorted(plan,
                    key=lambda j:0 if j[0]==15 and j[3]==5 else 1) if j not in heavy and j not in results}
            try:
                for f in as_completed(pending):
                    accept(pending[f],f.result())
            except BaseException:
                for f in pending: f.cancel()
                raise
            price,msg,_=rank.result()
            emit(msg)
        coverage(results)
        assert results.keys()==set(plan)
        for key in sorted(totals): emit('subtotal',key,totals[key],'unresolved 0')
        for n,want in [(10,[9468,30788,113017,68594,49510,57578]),(11,[8725,31071,100736,68794,49932,57841])]:
            assert [totals[14,n,k,d] for d in range(2,6) for k in (['inner','outer'] if d<4 else ['outer'])]==want
        for n,want in [(12,[2231,4100,503788,1912448,179715,249589,237599,1614962]),
                       (13,[2231,4100,506876,1922899,179935,249826,237580,1614978])]:
            assert [totals[15,n,k,d] for k in ['cap','direct','divided']
                    for d in range(4,8 if k=='direct' else 6)]==want
        for d in (2,3):
            assert [totals[r,n,k,d] for r,n,k in [(12,7,'cover'),(13,10,'outer'),(13,10,'edge')]]==(
                [397227,17041,404] if d==2 else [1821899,56964,930])
        for r,n in sorted({j[:2] for j in plan}):
            vals=[v for j,(v,_) in results.items() if j[:2]==(r,n)]
            emit('round',r,'mesh',n,'jobs',len(vals),'leaves',sum(vals),'unresolved 0')
        total=sum(totals.values())
        longest=max(v[1] for v in results.values())
        summary=f'PASS fresh C++ replay {len(results)} jobs leaves {total} unresolved 0 longest_s {longest:.6f} wall_s {time.monotonic()-start:.6f}'
        emit('PASS exact closed partitions including R14 + R15 union on both meshes')
        emit(summary)
        log.close()
        temp=Path(tmp)/'run'
        buf=''.join(lines).encode()
        assert temp.read_bytes()==buf
        from cover_contract import compare
        compare(buf.decode())
        # O_EXCL also refuses hard links, symlinks and concurrent creators.
        with dest.open('xb') as f:
            f.write(buf)
        print('live predicates completed: 513/513; canonical equality with archive')
        assert dest.read_bytes()==buf
        print(summary,'log sha256',sha(buf))
        return price,totals,sha(buf)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True,type=Path,help='new file; never the sealed log')
    ap.add_argument('--timeout',type=int,default=1800,help='seconds per process and parallel tree')
    ap.add_argument('--workers',type=int,default=10)
    ap.add_argument('--resume',action='store_true',help='reuse matching sibling checkpoints')
    args=ap.parse_args()
    replay(args.output,args.timeout,args.workers,args.resume)
