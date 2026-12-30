"""Exploratory same-history calibration after two saturated fallback policies."""
from study import (PATH,BOOKS,train,save,hashlib,json,sys,random,score_inflation)
from statistics import median


def main():
    if sys.argv[1]=='pilot':
        windows=[]
        for book in BOOKS:
            for seed in (701,702):
                def observe(g,event):
                    windows.append(dict(book=book,seed=seed,step=event['step'],ratio=event['ratio'],
                                        I=score_inflation(g,alpha=1.)['ratios'][0]))
                train(book,seed,'Ratio',.003,True,width=5,audit=observe)
        return save('matched_pilot',dict(windows=windows,threshold=median(r['ratio'] for r in windows),
                    limit=median(r['I'] for r in windows)))
    raw=(PATH/'matched_pilot.json').read_bytes()
    p=json.loads(raw)
    rows=[]
    for book in BOOKS:
        for seed in range(801,807):
            schedule=None
            for name in ('Gate','Shuffle'):
                r=train(book,seed,name,.003,False,schedule=schedule,
                        width=5,limit=p['limit'],threshold=p['threshold'])
                if name=='Gate':
                    schedule=[e['choice'] for e in r['events']]
                    random.Random(seed+99).shuffle(schedule)
                rows.append(r)
            print(book,seed,len(rows),flush=True)
    save('matched_test',dict(pilot_sha=hashlib.sha256(raw).hexdigest(),records=rows))


if __name__=='__main__':
    main()
