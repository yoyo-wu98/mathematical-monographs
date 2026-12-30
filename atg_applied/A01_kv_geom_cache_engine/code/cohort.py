"""End-to-end batched teacher forcing and free answers, CPU Qwen2 only."""
from study import setup, plans, save, signature, torch, F, sys, clock
from kv_geom_cache.batch import BASIS, Batch
from kv_geom_cache.controls import POLICIES

ALL=list(BASIS)+list(POLICIES)+['Quest']
REDUCED=['FP','K','Scalar','Full','Unit','Off','Mass','Safe','Snap','Stream','Quest']
OFFSETS=[32768+i*2048 for i in range(8)]
SECRETS=[(4096,52000,10,'7062'),(4096,57000,50,'0493'),(4096,62000,80,'3810'),
         (4096,67000,30,'9526'),(8192,72000,20,'5081'),(8192,82000,70,'1654')]


def secret(tok,ids,case):
    n,offset,depth,key=case
    encode=lambda s: tok.encode(s,add_special_tokens=False)
    prompt=ids[0,offset:offset+n].tolist()
    spots=[(32,'Memorize the secret pass key. Ignore all other codes.\n'),
           (n//100*depth,'\nThe secret pass key is '+key+'. Remember this number.\n'),
           (n*4//10,'\nThe locker code is 8932.\n'),(n*9//10,'\nThe room code is 2107.\n')]
    for at,s in spots:
        prompt[at:at+len(encode(s))]=encode(s)
    starts=[i for i in range(n-3) if prompt[i:i+4]==encode(key)]
    assert len(prompt)==n and len(starts)==1
    return (torch.tensor([prompt]),ids[:,offset+n:offset+n+96],
            torch.tensor([encode('\nWhat is the secret pass key? The secret pass key is')]),starts[0])

@torch.inference_mode()
def run(path):
    tok,model,data,meta=setup()
    large=meta['width']!=64
    maps=plans(model,data,meta)
    ids=data['test']
    results=dict(meta=meta,passages=[],secrets=[])
    names=REDUCED if large else ALL
    for off in OFFSETS[:2 if large else 8]:
        t=clock()
        x=ids[:,off:off+769]
        batch=Batch(model,maps,x[:,:512],names)
        # Start/end count dynamic KV cache tensors only. Report the shared
        # external transform bank once, outside the per-request records.
        if off == OFFSETS[0]:
            print('Fixed gauge bytes per layer:', [batch.gauge_bytes(layer=i) for i in range(len(maps))],
                  'distinct total:', batch.gauge_bytes(), flush=True)
        before=batch.sizes()
        states=batch.advance(x[:,512:768])
        rows={}
        for name,u,b,z in zip(names,states,before,batch.sizes()):
            losses=torch.cat([F.cross_entropy(model.lm_head(u[j:j+32]),x[0,513+j:545+j],
                                              reduction='none') for j in range(0,256,32)])
            rows[name]=dict(start=b,end=z,nll=losses.tolist())
        results['passages'].append(dict(offset=off,ids=signature(x),rows=rows))
        print('passage',off,round(clock()-t,2),flush=True)
        save(path,results)
        del batch
    for case in SECRETS[:2 if large else 6]:
        t=clock()
        x,delay,question,pos=secret(tok,ids,case)
        batch=Batch(model,maps,x,names)
        masks=[batch.masks(pos)]
        before=batch.sizes()
        for tail in delay.split(32,1):
            batch.advance(tail)
            masks.append(batch.masks(pos))
        current=question
        tokens=[]
        for _ in range(6):
            current=model.lm_head(batch.advance(current)[:,-1]).argmax(-1,keepdim=True)
            tokens.append(current)
            masks.append(batch.masks(pos))
        rows={}
        for j,(name,y) in enumerate(zip(names,torch.cat(tokens,1))):
            text=tok.decode(y.tolist())
            ans=next((tok.decode(y[:i].tolist()).strip() for i in range(1,7)
                      if len(tok.decode(y[:i].tolist()).lstrip())>=4),text.strip())
            rows[name]=dict(start=before[j],masks=[r[j] for r in masks],tokens=y.tolist(),
                            answer=ans,correct=ans==case[-1])
        results['secrets'].append(dict(case=case,position=pos,ids=signature(x),rows=rows))
        print('secret',case,round(clock()-t,2),flush=True)
        save(path,results)
        del batch

if __name__=='__main__':
    run(sys.argv[1])
