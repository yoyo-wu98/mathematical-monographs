"""CPU Qwen2 teacher forcing. No benchmark drivers or data paths required."""
import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .calibration import capture
from .controls import control, Pages, cap_for
from .diagnostics import tensor_bytes
from .gauge import Gauge

# Keys: 0 identity, 1 gain, 2 phase, 3 both. V: 0 identity, 1 H, 2 balance, 3 selected.
BASIS={'FP':(0,0),'K':(0,0),'Split':(0,0),'Refine':(0,0),'Scalar':(0,0),
       'Phase':(2,0),'Gain':(1,0),'Full':(3,3),'Unit':(2,3),'Had':(3,1),
       'Balance':(3,2),'NoSplit':(3,3),'NoRefine':(3,3),'NoPhase':(1,3),'NoValue':(3,0)}


class Batch:
    """One cache per setting and layer. No mixing of histories across batch items."""
    def __init__(self,model,maps,prompt,names):
        self.model=model
        self.n=prompt.size(1)
        self.names=names
        self.stores=[]
        trace=capture(model,prompt,tuple(range(len(maps))))
        for i,(keys,values,_) in enumerate(maps):
            layer=[]
            x=trace.pop(i)
            for m in names:
                a,b=BASIS.get(m,(2,3))
                g=Gauge(keys[a],values[b])
                q,k,v=g.transform(*x)
                d=k.size(-1)
                if m=='Quest':
                    c=Pages(k,v,cap_for(self.n,d)[1])
                else:
                    c=control(m,self.n,d,rows=True)
                    if m=='Pyramid':
                        # Exchange aligned pages between opposite halves, fixed total.
                        c.config['cap']+=32*(1 if i<len(maps)//2 else -1)
                    c.update(k,v,0,query=q)
                layer.append((g,c))
            self.stores.append(layer)

    def gauge_bytes(self, *, layer=None):
        """Fixed external maps, not request state. Deduplicate views and shared settings."""
        layers = self.stores if layer is None else [self.stores[layer]]
        return tensor_bytes([g for row in layers for g, _ in row])

    def sizes(self):
        """Dynamic KV cache tensors per setting, including policy state, not external gauges."""
        return [sum((c.accounting() if isinstance(c,Pages) else c.storage())['total']
                    for g,c in column) for column in zip(*self.stores)]

    def masks(self,start):
        def one(c):
            if isinstance(c,Pages) or c.layers[0].positions is None:
                return [15,15] # resident, not necessarily read
            ids=c.layers[0].positions[0]
            return (((ids[...,None]==torch.arange(start,start+4)).any(1).int())
                    @ torch.tensor([1,2,4,8],dtype=torch.int32)).tolist()
        return [sum([one(c) for g,c in column],[]) for column in zip(*self.stores)]

    def advance(self,x,chunk=32):
        # Fuse positionwise MLP work across causal chunks. Only attention needs
        # the sequence of updates. Recompute hidden states separately per policy.
        core=self.model.model
        batch,lenx=len(self.names),x.size(1)
        h=core.embed_tokens(x.expand(batch,-1))
        rope=core.rotary_emb(h,torch.arange(self.n,self.n+lenx)[None])
        for block,layer in zip(core.layers,self.stores):
            a=block.self_attn
            u=block.input_layernorm(h)
            q,k,v=[proj(u).view(batch,lenx,-1,a.head_dim).transpose(1,2)
                   for proj in (a.q_proj,a.k_proj,a.v_proj)]
            q,k=apply_rotary_pos_emb(q,k,*rope)
            outs=[]
            for j,(g,c) in enumerate(layer):
                args=g.transform(q[j:j+1],k[j:j+1],v[j:j+1])
                steps=[c.sdpa(*(t[...,s:s+chunk,:] for t in args)) for s in range(0,lenx,chunk)]
                outs.append(g.restore_values(torch.cat(steps,2)))
            y=torch.cat(outs).transpose(1,2).reshape(batch,lenx,-1)
            h=h+a.o_proj(y)
            h=h+block.mlp(block.post_attention_layernorm(h))
        self.n+=lenx
        return core.norm(h)
