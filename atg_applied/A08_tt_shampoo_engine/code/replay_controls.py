"""Read-only replay: deterministic policy endpoints or skew kernel sensitivity."""
import json
import sys
from statistics import mean, median
import phase
import quadratics
import cross


def read(name):
    return json.loads((phase.PATH/(name+'.json')).read_bytes())


def policy():
    pilot = read('phase_plan')
    plan = dict(pilot['plan'], budgets=[])
    rows = read('phase_test')['records']
    paths = []
    def compare(saved, current):
        assert phase.choices(saved) == phase.choices(current)
        assert saved['losses']['160'] == current['losses']['160']
        assert saved['peak'] == current['peak']
    for row in pilot['records']:
        if row['method']=='Gate':
            fresh = phase.steps(row['book'],row['seed'],'Gate',plan,pilot=True)
            compare(row,fresh)
            paths.append(phase.choices(fresh))
    frozen = [max(phase.ACTIONS,key=col.count) for col in zip(*paths)]
    assert len(paths)==4 and frozen==plan['schedule']
    print('pilot',len(paths),'schedule',frozen,flush=True)
    total = checked = 0
    for book in phase.BOOKS:
        for seed in phase.SEEDS:
            stream = [r for r in rows if (r['book'],r['seed'])==(book,seed)]
            gate = phase.steps(book,seed,'Gate',plan)
            seq = phase.choices(gate)
            schedules = dict(Replay=seq,Time=frozen,Paid=frozen,Polar=['muon']*10,
                             Sort=sorted(seq,key=phase.ACTIONS.index))
            for name in (*phase.ARMS,'Tail','Sort'):
                group = [r for r in stream if r['method']==name]
                variants = (list(phase.draws(seq,book,seed)) if name=='Tail'
                            else [schedules.get(name)])
                for i,s in enumerate(variants):
                    fresh = gate if name=='Gate' else phase.steps(book,seed,name,plan,s)
                    matches = [r for r in group if name!='Tail' or r['rep']==i]
                    assert len(matches)==(phase.REPS if name in phase.ARMS else 1)
                    for row in matches:
                        compare(row,fresh)
                    total += 1
                    checked += len(matches)
            print(book,seed,total,checked,flush=True)
    assert (total,checked)==(168,len(rows)) and checked==384
    print('PASS endpoint losses, actions and peaks; no clock comparison')


def skew():
    paper=(phase.ROOT/'blind/paper.tex').read_text(encoding='ascii')
    def compare(old,new,digits=8):
        row=' & '.join(f'{v:.{digits}f}'.lstrip('0') for v in (old,new))
        assert row in paper,('skew replay differs from reference platform',row)

    for method in ('Window','Fit','FitRMS'):
        prefix = 'quad' if method=='Window' else 'cross'
        def select(stage):
            return [r for r in read(prefix+'_'+stage)['records']
                    if (r['task'],r['method'])==('skew',method)]
        def replay(r,lr):
            args = ('skew',r['seed'],method,lr)
            return quadratics.trial(*args) if method=='Window' else cross.trial(*args,True)
        saved = select('test')
        assert len(saved)==10
        current = [replay(r,r['lr']) for r in saved]
        assert all(a['hit']==b['hit'] is None for a,b in zip(saved,current))
        def loss(rows):
            return mean(r['loss'] for r in rows)
        print(method,'saved rate',saved[0]['lr'],'test loss archived/current',
              loss(saved),loss(current),'hits 0/10 both')
        if method=='FitRMS':
            compare(loss(saved),loss(current))
        if method=='Fit':
            compare(*(median(r['checks'][1]['K'] for r in a) for a in (saved,current)),digits=5)
            for rows in (saved,current):
                print('median K9',median(r['checks'][1]['K'] for r in rows))
        if method=='Window':
            pilot = select('pilot')
            def score(lr):
                losses = [replay(r,lr)['loss'] for r in pilot if r['lr']==lr]
                assert len(losses)==2
                return mean(x if x is not None else 1e100 for x in losses)
            scores = {lr:score(lr) for lr in quadratics.grid}
            best = min(scores,key=lambda lr:(scores[lr],lr))
            rerun = [replay(r,best) for r in saved]
            assert best==.02 and not any(r['hit'] is not None for r in rerun)
            compare(loss(saved),loss(current))
            compare(loss(saved),loss(rerun))
            print('projected pilot means',scores,'new choice',best,'test loss',loss(rerun),
                  'hits',sum(r['hit'] is not None for r in rerun))


if __name__=='__main__':
    {'policy':policy,'skew':skew}[sys.argv[1]]()
