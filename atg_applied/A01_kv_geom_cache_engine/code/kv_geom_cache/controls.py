"""CPU comparison controls. Local variants, not upstream implementations."""
import torch
import torch.nn.functional as F
from .hf_cache import KVGeomCache
from .quant import Grid, Block
from .diagnostics import tensor_bytes

POLICIES = dict(Off='geometry', Front='geometry', Mass='h2o', Peak='peak',
                Guard='guard', Safe='safe', Stream='stream', Snap='snap', Pyramid='snap')

def cap_for(n, width=64, mode='Safe', bits=4, fraction=1., envelope=False):
    """Two physical heads. Maximum aligned cap at the stated byte ceiling.

    With batched single overflow the maximum is 31 extra hot rows in place
    of 32 cold ones. Budget the exact worst residue when envelope=True.
    """
    fp=8*width
    cold=width*(bits/2+.5)
    base=int(fraction*((n-32)*width*2.5+32*fp))
    state=20 if mode in ('Safe','Peak','Guard') else 16
    margin=max(0,31*(fp+state)-32*(cold+state)) if envelope else 0
    cap=32+32*int((base-32*(fp+state)-margin)//(32*(cold+state)))
    if cap<128:
        raise ValueError('Insufficient budget')
    return base,min(n,cap)

def control(name,n,d=64,*,bits=4,rows=False,fraction=1.,envelope=False):
    """Identical endpoints and cadence on the packed block path."""
    if name=='FP':
        return KVGeomCache(mode='fp16')
    if name in ('K','Split','Refine','Scalar','Phase','Gain','Full','Unit','Had','Balance',
                'NoSplit','NoRefine','NoPhase','NoValue'):
        sinks=0 if name in ('K','Refine','NoSplit') else 4
        return KVGeomCache(sinks=sinks,residual=32-sinks,refine=name not in ('K','Split','NoRefine'),
                           bits=bits,preallocate=False)
    cap=cap_for(n,d,'Safe' if rows else name,bits,fraction,envelope)[1]
    return KVGeomCache(policy=POLICIES[name],bits=bits,refine=True,sinks=8,residual=24,
                       max_tokens=cap,prune=32,peak_weight=.5,guard=1/16,recent=64,
                       frontier=64 if name=='Front' else 0)

class Pages:
    """One immutable prompt, 32-row pages and a separate FP16 continuation.
    The key grid's extrema double as the index; no FP master or extra index.
    Select using only the first query of a chunk (never consult future queries).
    """
    def __init__(self,k,v,read,bits=4):
        n=k.size(-2)
        if (k.shape!=v.shape or k.shape[:2]!=(1,2) or n%32 or k.size(-1)%32
                or read%32 or not 96<=read<=n):
            raise ValueError('Use aligned two-head CPU pages')
        self.cold=Block.encode(k[...,:-32,:],v[...,:-32,:],bits,32,refine=True)
        self.tail=tuple(t[...,-32:,:].half().contiguous() for t in (k,v))
        self.count=read//32-1
        self.n=n

    def accounting(self):
        grid=self.cold.keys[0]
        index=tensor_bytes(grid.low,grid.high)
        cold=tensor_bytes(self.cold)
        tail=tensor_bytes(self.tail)
        return dict(total=cold+tail,index=index,tail=tail,
                    inspected=index+tail+(cold-index)*self.count//(self.n//32-1))

    def choose(self,q):
        grid=self.cold.keys[0]
        z=q[...,0,:].reshape(1,2,-1,q.size(-1)).unsqueeze(2)
        bound=torch.maximum(z*grid.low.float(),z*grid.high.float()).sum(-1).amax(-1)
        bound[...,0]=torch.inf
        return bound.topk(self.count,sorted=False).indices.sort().values

    def read(self,q):
        ids=self.choose(q)
        heads=torch.arange(2)[None,:,None]
        def take(x):
            # Index a view of compressed storage before unpacking any lanes.
            if x.size(2)==self.n//32-1:
                return x[0,heads,ids]
            return x.unflatten(2,(-1,32))[0,heads,ids].flatten(2,3)
        def decode(g):
            return Grid(*(take(t) for t in (g.payload,g.low,g.high)),g.bits,32,g.channel).decode()
        return tuple(torch.cat((decode(g),x.float()),2)
                     for g,x in zip((self.cold.keys[0],self.cold.values[0]),self.tail))

    def sdpa(self,q,k,v):
        keys,vals=self.read(q)
        m=q.size(-2)
        a,b=(torch.cat(t,2) for t in ((keys,k),(vals,v)))
        mask=torch.arange(a.size(2))[None,:]<=torch.arange(a.size(2)-m,a.size(2))[:,None]
        self.tail=tuple(torch.cat((x,y.half()),2) for x,y in zip(self.tail,(k,v)))
        return F.scaled_dot_product_attention(q,a,b,attn_mask=mask,enable_gqa=True)
