"""Offline fixed-prefix comparisons from bundled, non-pickle FP16 Q/K/V."""
from study import (clock,torch,F,att,setup,capture,save,signature,sys,sha,Path,rss)
from kv_geom_cache.controls import Pages,control,cap_for
from kv_geom_cache.eviction import gather_rows
from kv_geom_cache.quant import quantize
import numpy as np

@torch.inference_mode()
def extract(folder):
    tok,model,data,meta=setup()
    ids=data['test'][:,104448:106624]
    q,k,v=capture(model,ids,(11,))[11]
    path=folder/'probe.bin'
    with path.open('wb') as f:
        for x in (q,k,v):
            f.write(x.half().contiguous().numpy().astype('<f2').tobytes())
    save(folder/'probe.json',dict(meta=meta,offset=104448,layer=11,ids=signature(ids),sha=sha(path)))

def raw(folder):
    x=np.fromfile(folder/'probe.bin',dtype='<f2').reshape(1,18,2176,64)
    return torch.from_numpy(x).float().split([14,2,2],1)

def endpoint(k,q):
    # Exact same unrefined affine grid, varying endpoint precision only.
    gain=torch.linspace(.31,2.41,32).repeat(2)
    out={}
    for half in (True,False):
        def decode(x):
            if half:
                return quantize(x,channel=True).decode()
            y=x.unflatten(2,(-1,32))
            a,b=torch.aminmax(y,dim=-2,keepdim=True)
            c=((y-a)*(15/(b-a).clamp_min(1e-20))).round().clamp(0,15)
            return (a+c*((b-a)/15)).flatten(2,3)
        shift=decode(k*gain)/gain-decode(k)
        out['half' if half else 'float']=float((q.reshape(1,2,-1,64)@shift.mT/8).square().mean())
    return out

@torch.inference_mode()
def bench(folder):
    q,k,v=raw(folder)
    results=[]
    sensitivity=[]
    for n in (512,2048):
        a,b,c=q[:,:,:n],k[:,:,:n],v[:,:,:n]
        y=q[:,:,n:n+16]
        ref=att(y,b,c)
        sensitivity.append(endpoint(b,y))
        p=(y.double().reshape(1,2,7,16,64)@b.double().mT.unsqueeze(2)/8).softmax(-1)
        for regime,fraction,bits in [('row',1.,4),('byte',1.,4),('low',.75,4),('low2',.75,2)]:
            budget,read=cap_for(n,64,'Safe',bits,fraction)
            for m in ('Off','Front','Mass','Peak','Guard','Safe','Stream','Snap','Quest'):
                if m=='Safe' and bits==2:
                    continue  # Safe supports uniform INT4 only
                if m=='Quest' and regime=='low':
                    continue  # all INT4 pages cannot fit a 75% resident budget
                t=clock()
                if m=='Quest':
                    store=Pages(b,c,read,bits)
                    costs=store.accounting()
                    live=read
                else:
                    store=control(m,n,rows=regime=='row',fraction=fraction,bits=bits)
                    store.update(b,c,0,query=a)
                    layer=store.layers[0]
                    costs=store.storage()
                    live=layer.live
                build=clock()-t
                assert costs['total']<=budget and (regime!='row' or live==read)
                out=[]
                for j in range(16):
                    z=y[:,:,j:j+1]
                    t=clock()
                    if m=='Quest':
                        kh,vh=store.read(z)
                    else:
                        kh,vh=layer.read()
                    pred=F.scaled_dot_product_attention(z,kh,vh,enable_gqa=True)
                    ms=1000*(clock()-t)
                    if m=='Quest':
                        page=store.choose(z)
                        ids=(page[...,None]*32+torch.arange(32)).flatten(2)
                        ids=torch.cat([ids,torch.arange(n-32,n).expand(1,2,-1)],-1)
                    else:
                        ids=layer.positions.long()
                    target=ref[:,:,j:j+1]
                    exact=att(z,gather_rows(b,ids),gather_rows(c,ids))
                    loss=(1-p[:,:,:,j].gather(-1,ids.unsqueeze(2).expand(1,2,7,-1)).sum(-1)).clamp_min(0)
                    out.append(dict(ms=ms,mse=float((pred-target).square().mean()),
                                    delete=float((exact-target).square().mean()),
                                    distort=float((pred-exact).square().mean()),lost=float(loss.mean())))
                results.append(dict(n=n,mode=m,regime=regime,bits=bits,budget=budget,live=live,
                                    storage=costs,build_ms=build*1000,queries=out))
    return dict(rows=results,endpoint=sensitivity,process_peak=rss())

if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--extract' in sys.argv:
        extract(folder)
    else:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        save(Path(sys.argv[2]),bench(folder))
