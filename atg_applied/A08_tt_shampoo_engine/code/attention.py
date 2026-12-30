"""Validate the installed optimizer at actual Transformer decisions, not just terminals."""
from decisions import measure
from study import torch
import bench
from study import ROOT, BOOKS, REFRESH, STEPS, LIMIT, save, F
from tt_shampoo import TTShampoo


def run():
    rows=[]
    for book in BOOKS:
        train=torch.tensor(list((ROOT/f'data/book{book}.bin').read_bytes()[:200000]))
        for seed in (501,502):
            torch.random.default_generator.manual_seed(seed)
            gen=torch.Generator().manual_seed(seed+8000)
            net=bench.Net('attention')
            opt=TTShampoo(net.hidden.parameters(),lr=.01,weight_decay=.01,refresh=REFRESH,
                          fallback='muon',limit=LIMIT)
            aux=torch.optim.AdamW([p for n,p in net.named_parameters()
                                   if not n.startswith('hidden.')],lr=.01,foreach=False)
            for t in range(STEPS):
                b=train[torch.randint(len(train)-16,(16,1),generator=gen)+torch.arange(17)]
                net.zero_grad(set_to_none=True)
                F.cross_entropy(net(b[:,:-1]).flatten(0,1),b[:,1:].reshape(-1)).backward()
                opt.step()
                aux.step()
                if t%REFRESH==0:
                    for name,layer in net.hidden.items():
                        s=opt.state[layer.weight]
                        event=dict(choice=s['choice'],**s['info'])
                        r=measure(s['ring'][:min(8,t+1)].numpy(),event,True)
                        rows.append(dict(book=book,seed=seed,step=t+1,layer=name,
                                         rejects=s['rejects'],**r))
            print(book,seed,len(rows),flush=True)
    save('attention',rows)


if __name__=='__main__':
    run()
