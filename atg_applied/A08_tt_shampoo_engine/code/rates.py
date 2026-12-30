"""Ten candidates per cell. Compare terminal and first-passage selection."""
from cross import tasks,trial,problem,grid,PILOT,PATH,save,json,sys,math,hashlib

LENGTHS=(.002,.005,.01,.015,.02,.04,.08,.2,.5,1.)
ARMS=tuple(a+b for a in ('Known','Fit') for b in ('','Mom','Unit','RMS'))
SEEDS=range(411,421)


def run(pilot):
    rows=[]
    if pilot:
        chosen={}
    else:
        raw=(PATH/'rates_pilot.json').read_bytes()
        chosen=json.loads(raw)['chosen']
    for task in tasks:
        _,_,u,v,_,_=problem(task)
        if pilot:
            chosen[task]={}
        for arm in ARMS:
            normalized=arm.endswith(('RMS','Unit'))
            candidates=LENGTHS if normalized else grid
            series={}
            for x in candidates if pilot else sorted(set(chosen[task][arm].values())):
                series[x]=[]
                lr=x/math.sqrt(len(u)*len(v)) if normalized else x
                for seed in PILOT if pilot else SEEDS:
                    r=trial(task,seed,arm,lr,False)
                    row=dict(task=task,method=arm,x=x,lr=lr,seed=seed,loss=r['loss'],
                             hit=r['hit'],failed=r.get('failed_at'))
                    series[x].append(row)
                    rows.append(row)
            if pilot:
                chosen[task][arm]=dict(
                    final=min(candidates,key=lambda x:sum(1e100 if r['loss'] is None
                              else r['loss'] for r in series[x])),
                    first=min(candidates,key=lambda x:sum(r['hit'] or 101 for r in series[x])))
        print(task,len(rows),flush=True)
    if pilot:
        save('rates_pilot',dict(chosen=chosen,records=rows))
    else:
        save('rates_test',dict(pilot_sha=hashlib.sha256(raw).hexdigest(),records=rows))


if __name__=='__main__':
    run(sys.argv[1]=='pilot')
