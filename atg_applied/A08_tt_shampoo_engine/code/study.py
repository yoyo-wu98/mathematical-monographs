"""Paired CPU experiment. Pilot/test are separate invocations; one hidden matrix."""
from bench import (torch, np, nn, F, Reference, nbytes, PATH, ROOT, json, hashlib,
                   perf_counter as time, random, math, sys)
from tt_shampoo.diagnostics import fit
from tt_shampoo.normal import unit
from tt_shampoo.optimizer import route
from tt_shampoo.spectrum import score_inflation
from tt_shampoo.tt_precond import factorize, cached
import psutil

BOOKS = (1342,1661)
PILOT = (211,223)
TEST = tuple(range(301,307))
RATES = (.003,.01,.03)
METHODS = ('AdamW','AdamRMS','Polar','SOAP','Shampoo','TT1','Long','Sym','Power',
           'TT2','Clip','Ratio','Inflate','Gate','Shuffle')
STEPS, REFRESH, LIMIT, TARGET = 160,16,12.,2.25
PROC = psutil.Process()


class PairNet(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.emb = nn.Embedding(27,d)
        self.h = nn.Linear(2*d,d,bias=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d,27,bias=False)

    def forward(self,x):
        z = self.emb(x)
        return self.head(self.norm(z+F.gelu(self.h(torch.cat(
            (z,F.pad(z[:,:-1],(0,0,1,0))),-1)))))


class Layer:
    def __init__(self,p,method,lr,schedule,width=None,limit=LIMIT,threshold=.5):
        self.width,self.limit,self.threshold=width,limit,threshold
        self.p,self.name,self.lr,self.schedule = p,method,lr,schedule
        self.state,self.events = {},[]
        self.fit_s = self.apply_s = self.bridge_s = 0.
        if method in ('SOAP','Shampoo','Polar'):
            self.ref = Reference([p],lr,'Muon' if method=='Polar' else method)
            self.state = self.ref.state
        elif method=='AdamW':
            self.ref = torch.optim.AdamW([p],lr=lr,foreach=False)
            self.state = self.ref.state

    @torch.no_grad()
    def step(self,t):
        if hasattr(self,'ref'):
            self.ref.step()
            return
        p,s,name = self.p,self.state,self.name
        g = p.grad
        if not t:
            s['buf'] = torch.zeros_like(p)
        v = s['buf'].mul_(.9).add_(g)
        if name=='AdamRMS':
            if not t:
                s['var'] = torch.zeros_like(p)
            w = s['var'].lerp_(g.square(),.001)
            y = v/(w.sqrt()/math.sqrt(1-.999**(t+1))+1e-8)
            p.mul_(1-.01*self.lr).add_(y,alpha=-self.lr*math.sqrt(p.numel())/max(float(y.norm()),1e-20))
            return
        width = self.width or (15 if name=='Long' else 8)
        if not t:
            s['ring'] = g.new_zeros((width,*g.shape))
        s['ring'][t%width].copy_(g)
        if t%REFRESH==0:
            start = time()
            history = s['ring'][:min(width,t+1)].numpy()
            kind = {'Sym':'sym','TT1':'anchor','Long':'anchor','Power':'power'}.get(name,'both')
            forced = self.schedule[t//REFRESH] if name in ('Shuffle','Paid') else None
            if name=='Shuffle' and forced=='muon':
                info,terms = {},()
            else:
                if name=='Shuffle' and forced==1:
                    kind='anchor'
                info,terms = fit(history,kind=kind,cap=.45 if name=='Clip' else .9,
                                 estimate=name in ('Ratio','Gate','Paid'))
            if name in ('Gate','Inflate','Paid'):
                info.update(score_inflation(history,alpha=1.,limit=self.limit))
            if name=='Gate':
                choice = route(info,'auto',self.threshold,'muon',self.limit)
            elif name=='Ratio':
                choice = route(info,'auto',.5,None,LIMIT)
            elif name=='Inflate':
                choice = 'muon' if info['above'] else 2
            elif forced is not None:
                choice = forced
            else:
                choice = len(terms)
            s['cache'] = None if choice=='muon' else factorize(terms[:choice])
            elapsed = time()-start
            self.fit_s += elapsed
            self.events.append(dict(step=t+1,choice=choice,fit_s=elapsed,**info))
        tick = time()
        x = v.double().numpy()
        self.bridge_s += time()-tick
        tick = time()
        if s['cache'] is None:
            u,z,h = np.linalg.svd(x,full_matrices=False)
            y = (u*(z>z.max()*1e-6))@h
        else:
            y = cached(s['cache'],x)
        self.apply_s += time()-tick
        tick = time()
        update = torch.from_numpy(unit(y,p.numel())).float()
        self.bridge_s += time()-tick
        p.mul_(1-.01*self.lr).add_(update,alpha=-self.lr)


def train(book,seed,name,lr,pilot,budget=0.,schedule=None,d=64,audit=None,**options):
    raw = (ROOT/f'data/book{book}.bin').read_bytes()
    assert len(raw)==240000 and max(raw)==26
    train = torch.tensor(list(raw[:200000]))
    val = torch.tensor(list(raw[200000:208704])).view(-1,17)
    test = None if pilot else torch.tensor(list(raw[220000:237408])).view(-1,17)
    torch.random.default_generator.manual_seed(seed)
    model = PairNet(d)
    p = model.h.weight
    aux = torch.optim.AdamW([a for a in model.parameters() if a is not p],lr=.01,foreach=False)
    layer = Layer(p,name,lr,schedule,**options)
    gen = torch.Generator().manual_seed(seed+8000)
    def ce(b):
        return F.cross_entropy(model(b[:,:-1]).flatten(0,1),b[:,1:].reshape(-1))
    @torch.no_grad()
    def loss(data):
        return sum(float(ce(b))*len(b) for b in data.split(128))/len(data)
    curve = []
    seconds = cold = opt = 0.
    rss0 = peak_rss = PROC.memory_info().rss
    peak = 0
    t = 0
    while True:
        valid = loss(val)
        value = None if pilot else loss(test)
        curve.append([t,seconds,valid,value])
        if not math.isfinite(valid) or (value is not None and not math.isfinite(value)):
            raise ArithmeticError('nonfinite evaluation')
        if t>=STEPS and seconds>=budget:
            break
        for j in range(REFRESH):
            tick = time()
            b = train[torch.randint(len(train)-16,(16,1),generator=gen)+torch.arange(17)]
            model.zero_grad(set_to_none=True)
            ce(b).backward()
            before = time()
            layer.step(t)
            aux.step()
            end = time()
            opt += end-before
            seconds += end-tick
            if t==0:
                cold = seconds
            if not j:
                peak = max(peak,nbytes(layer.state)+nbytes(aux.state))
                peak_rss = max(peak_rss,PROC.memory_info().rss)
                if audit:
                    audit(layer.state['ring'][:min(t+1,8)].numpy().copy(),layer.events[-1])
            t += 1
    select = curve[STEPS//REFRESH]
    timed = [r for r in curve if r[1]<=budget][-1]
    hit = next((r[1] for r in curve if r[0]<=STEPS and r[2]<=TARGET),None)
    return dict(book=book,seed=seed,method=name,lr=lr,curve=curve,loss=select[2 if pilot else 3],
                seconds=select[1],timed=timed,hit=hit,cold=cold,opt=opt,fit=layer.fit_s,
                apply=layer.apply_s,bridge=layer.bridge_s,peak=peak,rss=peak_rss,rss0=rss0,
                events=layer.events)


def save(name,payload):
    out=PATH/(name+'.json')
    with out.open('x') as f:
        json.dump(payload,f,sort_keys=True,separators=(',',':'),allow_nan=False)
        f.write('\n')
    b=out.read_bytes()
    print(out.name,len(b),hashlib.sha256(b).hexdigest(),b[:32],flush=True)


def run(pilot):
    records=[]
    chosen={}
    if not pilot:
        raw=(PATH/'study_pilot.json').read_bytes()
        plan=json.loads(raw)
        chosen=plan['chosen']
    for book in BOOKS:
        if pilot:
            chosen[str(book)]={}
        # Blind to outcomes: Gate must precede its exact histogram permutation.
        for seed in PILOT if pilot else TEST:
            methods=list(METHODS[:-1])
            random.Random(book+seed).shuffle(methods)
            methods.append('Shuffle')
            for name in methods:
                for lr in RATES if pilot else (chosen[str(book)][name],):
                    schedule=None
                    if name=='Shuffle':
                        gate=next(r for r in records if r['book']==book and r['seed']==seed
                              and r['method']=='Gate' and (not pilot or r['lr']==lr))
                        schedule=[e['choice'] for e in gate['events']][:STEPS//REFRESH]
                        random.Random(seed+99).shuffle(schedule)
                        schedule *= 100
                    r=train(book,seed,name,lr,pilot,0 if pilot else plan['budget'],schedule)
                    records.append(r)
            print('completed',book,seed,len(records),flush=True)
        if pilot:
            for name in METHODS:
                chosen[str(book)][name]=min(RATES,key=lambda lr:sum(
                    r['loss'] for r in records if (r['book'],r['method'],r['lr'])==(book,name,lr)))
            print(chosen,flush=True)
    if pilot:
        budget=.8*min(r['seconds'] for r in records)
        save('study_pilot',dict(records=records,chosen=chosen,budget=budget,
             protocol=dict(primary=['TT2-TT1','Gate-Shuffle'],margin=.005,target=TARGET,
                           threshold=.5,limit=LIMIT,cap=622592)))
    else:
        save('study_test',dict(records=records,pilot_sha=hashlib.sha256(raw).hexdigest()))


if __name__=='__main__':
    assert sys.argv[1] in ('pilot','test')
    run(sys.argv[1]=='pilot')
