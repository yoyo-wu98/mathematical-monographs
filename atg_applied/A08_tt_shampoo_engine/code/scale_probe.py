"""Single-thread layer replay on a larger real batch-gradient stream.
No training benefit or matched-cap inference: fixed gradients, not a feedback loop.
"""
from study import (PairNet,Layer,torch,ROOT,PATH,json,random,F,PROC,nbytes,save,hashlib)
from time import perf_counter,thread_time
import psutil

ARMS=['Gate','Replay','TT1','TT2','Long','SOAP']


def gradients():
    # One unchanging probe network; sample 32 independent batches with replacement.
    torch.random.default_generator.manual_seed(951)
    net=PairNet(128)
    data=torch.tensor(list((ROOT/'data/book1342.bin').read_bytes()[:200000]))
    gen=torch.Generator().manual_seed(8951)
    scores=[]
    for _ in range(32):
        b=data[torch.randint(len(data)-16,(16,1),generator=gen)+torch.arange(17)]
        net.zero_grad(set_to_none=True)
        F.cross_entropy(net(b[:,:-1]).flatten(0,1),b[:,1:].reshape(-1)).backward()
        scores.append(net.h.weight.grad.clone())
    return net.h.weight.detach(),scores


def run():
    raw=(PATH/'phase_plan.json').read_bytes()
    plan=json.loads(raw)['plan']
    w,scores=gradients()
    def trial(name,schedule):
        p=torch.nn.Parameter(w.clone())
        layer=Layer(p,'Shuffle' if name=='Replay' else name,.003,schedule,
                    width=12 if name=='Long' else 5,threshold=plan['threshold'],limit=plan['limit'])
        wall=[]
        cpu=[]
        peak=0
        for g in scores:
            p.grad=g
            a=perf_counter()
            t=thread_time()
            layer.step(len(wall))
            cpu.append(thread_time()-t)
            wall.append(perf_counter()-a)
            peak=max(peak,nbytes(layer.state))
        return dict(method=name,wall=wall,cpu=cpu,peak=peak,rss=PROC.memory_info().rss,
                    choices=[e['choice'] for e in layer.events],
                    result=hashlib.sha256(p.detach().numpy().tobytes()).hexdigest())
    cold=trial('Gate',None)
    schedule=cold['choices']
    for name in ARMS:
        trial(name,schedule)
    rows=[]
    for rep in range(5):
        order=ARMS.copy()
        random.Random(1000+rep).shuffle(order)
        load=psutil.cpu_percent(.5)
        for name in order:
            r=trial(name,schedule)
            if name in ('Gate','Replay'):
                assert cold['result']==r['result']
            rows.append(dict(rep=rep,load=load,**r))
        print(rep,load,len(rows),flush=True)
    save('scale_probe',dict(cold=cold,records=rows,plan_sha=hashlib.sha256(raw).hexdigest()))


if __name__=='__main__':
    run()
