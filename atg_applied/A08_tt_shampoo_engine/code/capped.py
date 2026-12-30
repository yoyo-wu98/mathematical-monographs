"""Separate secondary pilot-calibration and held-out common-cap test."""
from study import PATH,BOOKS,train,save,hashlib,json,sys,random
from statistics import median

ARMS=('TT1','Long','TT2','Sym','Gate','Shuffle')
SEEDS=range(601,607)


def run():
    raw=(PATH/'study_pilot.json').read_bytes()
    p=json.loads(raw)
    events=[e for r in p['records'] if r['method']=='Gate' for e in r['events']]
    plan=dict(pilot_sha=hashlib.sha256(raw).hexdigest(),threshold=median(e['ratio'] for e in events),
              limit=median(e['bounds'][0] for e in events),budget=p['budget'],lr=.003,
              cap=p['protocol']['cap'],arms=list(ARMS),seeds=list(SEEDS))
    if sys.argv[1]=='plan':
        print(plan)
        return save('cap_plan',plan)
    frozen=(PATH/'cap_plan.json').read_bytes()
    assert json.loads(frozen)==plan
    rows=[]
    for book in BOOKS:
        for seed in SEEDS:
            order=list(ARMS)
            random.Random(book+seed).shuffle(order)
            i,j=order.index('Gate'),order.index('Shuffle')
            if j<i:
                order[i],order[j]=order[j],order[i]
            schedule=None
            for name in order:
                r=train(book,seed,name,plan['lr'],False,plan['budget'],schedule,
                        width=12 if name=='Long' else 5,
                        limit=plan['limit'],threshold=plan['threshold'])
                if name=='Gate':
                    schedule=[e['choice'] for e in r['events'][:10]]
                    random.Random(seed+99).shuffle(schedule)
                    schedule*=100
                assert r['peak']<=plan['cap']
                rows.append(r)
            print(book,seed,len(rows),flush=True)
    save('cap_test',dict(plan_sha=hashlib.sha256(frozen).hexdigest(),records=rows))


if __name__=='__main__':
    run()
