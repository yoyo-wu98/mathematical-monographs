"""Secondary activation-aware comparator and independent checkpoint fold check."""
from .intervene import (safe_open,Layers,inputs,fit,teacher,folded,tq,torch,np,save,
                        project,clock,deepcopy,run,rel,tensor,components)
from .fast import enable


def explicit(l,maps,s):
    # Express every transform on full stored matrices, without head-slice mutation.
    a,(x,z)=maps
    (u,b,t),(w,c,_)=s
    g=torch.block_diag(*[tensor(g) for g,_ in a for _ in range(7)])
    kinv=torch.block_diag(*[tensor(np.linalg.inv(g)) for g,_ in a])
    h=torch.block_diag(*[tensor(h.T) for _,h in a])
    oi=torch.block_diag(*[tensor(np.linalg.inv(h).T) for _,h in a for _ in range(7)])
    out=deepcopy(l)
    src,dst=project(l),project(out)
    for name,m,e in [('q',g,t),('k',kinv,-t),('v',h,b)]:
        p=src[name]
        dst[name].bias.copy_((m@p.bias)*2**e)
        dst[name].weight.copy_(tq.quantize((m@p.weight)*2**(e-u))*2**u)
    dst['o'].weight.copy_(tq.quantize((src['o'].weight@oi)*2**(-b)))
    for name in ['gate','up']:
        v=src[name].weight
        v=(v*z[:,None]) if name=='up' else v
        e=(c if name=='up' else 0)-w
        dst[name].weight.copy_(tq.quantize((v/x)*2**e)*(x*2**w))
    dst['down'].weight.copy_(tq.quantize((src['down'].weight/z)*2**(-c)))
    return out


def channel_search(l,cal,pos):
    # Common scaling of each private input. Reconstruct complete block outputs,
    # including mask, rope, bias, gate and output projections, on training only.
    new=deepcopy(l)
    selections=[]
    for j,((base,_),(dst,n)) in enumerate(zip(components(l),components(new))):
        x=cal[j].unsqueeze(0)
        keys=('q','k','v') if j==0 else ('gate','up')
        def call(block,v):
            if j==1:
                return block(v)
            return block(v,position_embeddings=pos,attention_mask=None)[0]
        truth=call(base,x)
        last=dst.o_proj if j==0 else dst.down_proj
        last.weight.copy_(tq.quantize(last.weight))
        peak=x.abs().mean((0,1)).clamp_min(1e-6)
        scores=[]
        def apply(alpha):
            s=peak.pow(alpha)
            s=s/(s.min()*s.max()).sqrt()
            for k in keys:
                w=getattr(base,k+'_proj').weight
                getattr(dst,k+'_proj').weight.copy_(tq.quantize(w*s))
            return s
        for alpha in range(8):
            scale=apply(alpha/7)
            scores.append(rel(call(dst,x/scale),truth))
        best=int(np.argmin(scores))
        n.weight.div_(apply(best/7))
        selections.append(dict(best=best,relative=scores))
    return new,selections


@torch.inference_mode()
def main():
    enable()
    root,x,_=inputs()
    with safe_open(root/'model.safetensors',framework='pt',device='cpu') as f:
        net=Layers(root,f)
        ids=x['test']
        state=net.embed(ids)
        r=net.rope(state)
        fp=state[:1]
        calstate=net.embed(x['train'][:1,:256])
        pos=net.rope(calstate)
        layers=[]
        for i in range(24):
            l=net.layer(i)
            cal,calstate=teacher(l,calstate,pos)
            t=clock()
            q,scores=channel_search(l,cal,pos)
            elapsed=clock()-t
            state=run(q,state,r)
            del q
            maps,_=fit(l,cal,'joint')
            q,s,_=folded(l,cal,'joint',maps,search=True)
            alt=explicit(l,maps,s)
            dev=rel(run(q,fp,r),run(alt,fp,r))
            fp=run(l,fp,r)
            layers.append(dict(shifts=s,explicit=dev,channel=scores,seconds=elapsed))
            print(i,dev,elapsed,flush=True)
            del q,alt
        save('independent.json',dict(layers=layers,loss=net.finish({'channel':state},ids)))


if __name__=='__main__':
    main()
