"""Compare C++ evidence by predicates, not timestamps, paths or completion order."""
from collections import Counter
import re
from replay_all_covers import P, RANGES, jobs, heavy_jobs, sha, coverage, parse

SEALED = 'ee24cc7b4fe5c4ba3d70e562bdb47b139ac94df702371932e2f2dc2a59491fac'
HISTORICAL = 'e5f8c09e2841edee8ab421a5893a598008cc55123639abd4e2dd14a39bf6ad20'
if not __debug__:
    raise RuntimeError('assertions required')


def archive():
    path=P/'replay_all_covers.txt'
    data=path.read_bytes()
    assert path.resolve()==path and sha(data)==SEALED, 'sealed transcript changed'
    return data.decode()


def canonical(record,driver):
    plan=list(jobs())
    plan_id=sha(repr(plan).encode())
    lines=record.splitlines()
    assert lines[1]==f'driver sha256 {driver} plan sha256 {plan_id}'
    expected={f'source {s} {(P/s).stat().st_size} {h}' for h,s in
              (r.split('  ') for r in (P/'certificates.sha256').read_text().splitlines())}
    assert sorted(x for x in lines if x.startswith('source '))==sorted(expected)
    meshes={}
    for row in lines:
        if row.startswith('mesh '):
            n=int(row.split()[2])
            lo,hi=RANGES[n]
            assert n not in meshes
            meshes[n]=re.fullmatch(fr'mesh N {n} {lo} {hi} conversion <3e-16 sha256 ([a-f0-9]{{64}})',row)[1]
    assert meshes.keys()==RANGES.keys()
    assert all(v=='0' for v in re.findall(r'\bunresolved (\S+)',record))
    heavy=heavy_jobs(plan)
    command=r" stdin_sha256 ([a-f0-9]{64}) exit 0 wall_s [0-9.]+ stderr b'' stdout:"
    index={(' '.join(map(str,j[3:])),meshes[j[1]]):j for j in heavy}
    parts={j:{} for j in heavy}
    def vector(out):
        m=re.fullmatch(r'5 calls (\d+) leaves((?: \d+){12}) unresolved 0',out.strip())
        assert m
        return (int(m[1]),*map(int,m[2].split()))
    # Key by arguments AND mesh: the same geometric tree may occur on two grids.
    for i,line in enumerate(lines):
        if not line.startswith('$ ./frontier '): continue
        args,p,h=re.fullmatch(r'\$ \./frontier (.+) (-1|[0-7])'+command,line).groups()
        j=index[args,h]
        p=int(p)
        assert p not in parts[j]
        n,t=map(int,re.fullmatch(r'frontier (\d+) taken (\d+)',lines[i+1]).groups())
        assert n>0 and t==(0 if p<0 else len(range(p,n,8)))
        v=vector(lines[i+2])
        assert v[0]+v[1]==2*sum(v[1:])+n-t-2
        parts[j][p]=(n,t,v)
    pending={repr(j):j for j in plan}
    terminals={}
    totals=Counter()
    rounds=Counter()
    pattern=r'^job (\([^\n]+\)) *\n([^\n]*)\n(.*?)^accepted leaves (\d+) unresolved 0$'
    assert record.count('\njob ')==record.count('\naccepted leaves ')==513
    for key,header,out,size in re.findall(pattern,record,re.M|re.S):
        assert key in pending,key
        j=pending.pop(key)
        r,n,k,*args=j
        count=parse(j,out)
        assert count==int(size)
        totals[j[:4]]+=count
        rounds[r,n]+=count
        if j in parts:
            shards=parts[j]
            assert shards.keys()==set(range(-1,8)),j
            width,_,base=shards[-1]
            assert re.fullmatch(fr'depth 13 all {width} subtrees; common prefix counted once; wall_s [0-9.]+',header)
            assert all(a==width for a,_,_ in shards.values())
            assert sum(t for _,t,_ in shards.values())==width
            rows=[shards[p][2] for p in range(8)]
            assert all(all(a>=b for a,b in zip(v,base)) for v in rows)
            assert vector(out)==tuple(sum(col)-7*b for col,b in zip(zip(*rows),base))
        else:
            cmd=' '.join([f'$ ./r{r}_{k}',*map(str,args)])
            assert re.fullmatch(re.escape(cmd)+command,header)[1]==meshes[n]
        if r<12:
            # Retain every cumulative vector; a floating derivative minimum is diagnostic.
            signs=tuple(re.sub(r' min derivative \S+','',a) for a in out.splitlines())
        else:
            signs=out.strip()
        terminals[j]=(count,signs)
    assert not pending and sum(rounds.values())==12931320
    coverage(terminals)
    assert sorted(x for x in lines if x.startswith('subtotal '))==sorted(
        f'subtotal {j} {v} unresolved 0' for j,v in totals.items())
    freq=Counter(j[:2] for j in plan)
    assert sorted(x for x in lines if x.startswith('round '))==sorted(
        f'round {r} mesh {n} jobs {freq[r,n]} leaves {v} unresolved 0'
        for (r,n),v in rounds.items())
    assert lines[-2]=='PASS exact closed partitions including R14 + R15 union on both meshes'
    assert re.fullmatch(r'PASS fresh C\+\+ replay 513 jobs leaves 12931320 unresolved 0 longest_s [0-9.]+ wall_s [0-9.]+',lines[-1])
    return dict(plan=plan_id,meshes=meshes,terminals=terminals,shards=parts,rounds=dict(rounds))


def equal(a,b):
    assert a.keys()==b.keys()
    for k in a:
        assert a[k]==b[k], 'canonical mismatch: '+k


def compare(fresh):
    frozen=canonical(archive(),HISTORICAL)
    print('archived evidence verified: 513 jobs, 12931320 leaves, unresolved 0')
    equal(frozen,canonical(fresh,sha((P/'replay_all_covers.py').read_bytes())))
    return frozen


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('fresh',type=str)
    with open(cli.parse_args().fresh,encoding='utf8') as f:
        compare(f.read())
    print('fresh transcript matches archive (comparison only; no C++ execution)')
