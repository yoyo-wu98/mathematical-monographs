"""Schedule vs feedback: pilot-locked epochs; single-thread paired timing blocks."""
from study import (torch, F, ROOT, PATH, BOOKS, PairNet, Layer, nbytes, json,
                   hashlib, random, save, sys, PROC, np)
import psutil
from time import perf_counter, thread_time
from statistics import median

SEEDS = range(901,907)
ARMS = ('Gate','Time','Paid','Polar','TT1','TT2','Long','SOAP','Replay')
REPS = 3
DRAWS = 4
ACTIONS = ('muon',1,2)
LR = .003


def steps(book,seed,name,plan,schedule=None,pilot=False):
    raw=(ROOT/f'data/book{book}.bin').read_bytes()
    train=torch.tensor(list(raw[:200000]))
    data=torch.tensor(list(raw[200000:208704] if pilot else raw[220000:237408])).view(-1,17)
    torch.random.default_generator.manual_seed(seed)
    net=PairNet(64)
    p=net.h.weight
    aux=torch.optim.AdamW([a for a in net.parameters() if a is not p],lr=.01,foreach=False)
    impl='Shuffle' if name in ('Replay','Time','Polar','Tail','Sort') else name
    layer=Layer(p,impl,LR,schedule,width=12 if name=='Long' else 5,
                threshold=plan['threshold'],limit=plan['limit'])
    gen=torch.Generator().manual_seed(seed+8000)
    def ce(b):
        return F.cross_entropy(net(b[:,:-1]).flatten(0,1),b[:,1:].reshape(-1))
    def snapshot():
        return [a.detach().clone() for a in net.parameters()]
    @torch.no_grad()
    def evaluate(s):
        for a,b in zip(net.parameters(),s):
            a.copy_(b)
        return sum(float(ce(x))*len(x) for x in data.split(128))/len(data)
    checkpoints=[snapshot()]
    wall=[0.]
    cpu=[0.]
    peak=0
    rss=PROC.memory_info().rss
    for t in range(160):
        start=perf_counter()
        c=thread_time()
        b=train[torch.randint(len(train)-16,(16,1),generator=gen)+torch.arange(17)]
        net.zero_grad(set_to_none=True)
        ce(b).backward()
        layer.step(t)
        aux.step()
        cost=thread_time()-c
        elapsed=perf_counter()-start
        wall.append(wall[-1]+elapsed)
        cpu.append(cpu[-1]+cost)
        if t%16==0:
            peak=max(peak,nbytes(layer.state)+nbytes(aux.state))
            rss=max(rss,PROC.memory_info().rss)
        if t%4==3:
            checkpoints.append(snapshot())
    assert peak<=622592
    cuts=[max(i for i in range(0,161,4) if wall[i]<=b) for b in plan.get('budgets',[])]
    losses={str(i):evaluate(checkpoints[i//4]) for i in sorted(set(cuts+[160]))}
    events=[{k:v for k,v in e.items() if k!='fit_s'} for e in layer.events]
    return dict(book=book,seed=seed,method=name,wall=wall[::4],cpu=cpu[::4],
                first=[wall[1],cpu[1]],peak=peak,rss=rss,cuts=cuts,losses=losses,events=events)


def choices(r):
    return [e['choice'] for e in r['events']]


def draws(seq,book,seed):
    for i in range(DRAWS):
        rng=random.Random(100000*book+10*seed+i)
        mid,end=seq[2:6],seq[6:]
        rng.shuffle(mid)
        rng.shuffle(end)
        yield seq[:2]+mid+end


def pilot():
    raw=(PATH/'matched_pilot.json').read_bytes()
    p=json.loads(raw)
    plan=dict(threshold=p['threshold'],limit=p['limit'],source=hashlib.sha256(raw).hexdigest(),
              arms=ARMS,seeds=list(SEEDS),books=BOOKS,lr=LR,cap=622592,draws=DRAWS,reps=REPS)
    cold=steps(1342,887,'Gate',plan,pilot=True)
    rows=[]
    for book in BOOKS:
        for seed in (891,892):
            for name in ('Gate','SOAP','Long','TT2','TT1','Polar'):
                rows.append(steps(book,seed,name,plan,['muon']*10,True))
            print('pilot',book,seed,len(rows),flush=True)
    paths=[choices(r) for r in rows if r['method']=='Gate']
    plan['schedule']=[max(ACTIONS,key=col.count) for col in zip(*paths)]
    # Budgets span early, middle, late within a common capped horizon.
    plan['budgets']=[q*median(r['wall'][-1] for r in rows) for q in (.4,.7,1.)]
    print(plan,flush=True)
    save('phase_plan',dict(plan=plan,cold=cold,records=rows))


def test():
    raw=(PATH/'phase_plan.json').read_bytes()
    p=json.loads(raw)['plan']
    temp={}
    for seed in SEEDS:
        for book in BOOKS:
            pre=steps(book,seed,'Gate',p,pilot=True)
            seq=choices(pre)
            temp[book,seed]=dict(Replay=seq,Time=p['schedule'],Paid=p['schedule'],
                 Polar=['muon']*10,Sort=sorted(seq,key=ACTIONS.index),Tail=list(draws(seq,book,seed)))
        print('schedule',seed,flush=True)
    # Warm each timed implementation. No warm-up row enters comparisons.
    for name in ARMS:
        steps(1342,889,name,p,temp[1342,901].get(name),True)
    rows=[]
    for rep in range(REPS):
        blocks=list(temp)
        random.Random(1700+rep).shuffle(blocks)
        for book,seed in blocks:
            schedules=temp[book,seed]
            order=list(ARMS)
            random.Random(book+10000*seed+rep).shuffle(order)
            load=psutil.cpu_percent(interval=.1)
            for name in order:
                row=steps(book,seed,name,p,schedules.get(name))
                if name=='Gate':
                    assert choices(row)==schedules['Replay']
                rows.append(dict(rep=rep,load=load,**row))
            print('block',rep,book,seed,load,len(rows),flush=True)
    for (book,seed),s in temp.items():
        for i,path in enumerate(s['Tail']+[s['Sort']]):
            rows.append(dict(rep=i if i<DRAWS else 0,**steps(book,seed,
                        'Tail' if i<DRAWS else 'Sort',p,path)))
        print('order controls',book,seed,len(rows),flush=True)
    save('phase_test',dict(plan_sha=hashlib.sha256(raw).hexdigest(),records=rows))


if __name__=='__main__':
    {'pilot':pilot,'test':test}[sys.argv[1]]()
