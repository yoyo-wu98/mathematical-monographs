"""Layer-streaming CPU checkpoint interventions; run from the distribution root."""
from .corpus import E, inputs, save, clock, json, torch, np, F
from .real import components, apply_rotary_pos_emb
from tri_quant import modules as tq
from tri_quant.gauge_3way import value_basis
from transformers.models.qwen2.modeling_qwen2 import (Qwen2Config,Qwen2DecoderLayer,
                                                        Qwen2RotaryEmbedding,Qwen2RMSNorm)
from safetensors import safe_open
from copy import deepcopy
import sys, math

ATT=('q','k','v','o')
MLP=('gate','up','down')
ALL=ATT+MLP
GROUPS={k:(k,) for k in ALL}
GROUPS.update(qk=ATT[:2],vo=ATT[2:],att=ATT,mlp=MLP,hidden=MLP[1:])
BASE=('rtn','smooth','had','norm','lr','rl','joint','reverse')
EXTRA=(*tq.VALUE,'reconstruct')
ZERO=(0.,0.,0.)


def rel(a,b):
    return float((a-b).norm()/b.norm().clamp_min(1e-25))


def quantiles(x):
    return np.quantile(np.asarray(x),[0,.05,.5,.95,1]).tolist()


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


class Layers:
    def __init__(self,root,f):
        self.f=f
        self.cfg=Qwen2Config.from_pretrained(str(root),local_files_only=True)
        self.cfg._attn_implementation='sdpa'
        self.rot=Qwen2RotaryEmbedding(self.cfg)
        self.norm=Qwen2RMSNorm(896,eps=self.cfg.rms_norm_eps)
        self.norm.weight.copy_(f.get_tensor('model.norm.weight'))
        self.word=f.get_tensor('model.embed_tokens.weight')
        assert self.word.shape==(151936,896) and self.word.device.type=='cpu'
    def embed(self,ids):
        return self.word[ids].float()
    def rope(self,x):
        return self.rot(x,torch.arange(x.shape[1])[None])
    def layer(self,i):
        with torch.device('meta'):
            block=Qwen2DecoderLayer(self.cfg,i)
        block.load_state_dict({k:self.f.get_tensor(f'model.layers.{i}.'+k).float()
                               for k in block.state_dict()},assign=True)
        assert all(p.device.type=='cpu' for p in block.parameters())
        return block.eval()
    def finish(self,states,ids):
        # Chunk vocabulary to bound peak memory. No sampled softmax.
        results={}
        for k,h in states.items():
            y=ids[:len(h),32:].flatten()
            x=self.norm(h[:,31:-1]).flatten(0,1)
            a=torch.full((len(x),),-torch.inf)
            target=torch.zeros_like(a)
            for offset in range(0,len(self.word),16384):
                w=self.word[offset:offset+16384].float()
                logits=F.linear(x,w)
                a=torch.logaddexp(a,logits.logsumexp(1))
                idx=(y>=offset)&(y<offset+len(w))
                target[idx]=logits[idx,y[idx]-offset]
            v=(a-target).view(len(h),96)
            assert torch.isfinite(v).all()
            results[k]=v.tolist()
            print(k,round(math.exp(float(v.mean())),5),flush=True)
        return results


def run(l,x,rope):
    return torch.cat([l(h,position_embeddings=rope,attention_mask=None) for h in x.split(4)])


def project(l):
    return {k:getattr(b,k+'_proj') for b,keys in zip((l.self_attn,l.mlp),(ATT,MLP)) for k in keys}


def teacher(l,x,r):
    a=l.input_layernorm(x)
    mid=x+l.self_attn(a,position_embeddings=r,attention_mask=None)[0]
    b=l.post_attention_layernorm(mid)
    return (a.flatten(0,1),b.flatten(0,1)),mid+l.mlp(b)


def fit(l,cal,name,*,cache=None):
    hlog,mlog=[],{}
    a=tq._attn_maps(l.self_attn,cal[0],64,name,hlog)
    b=tq._mlp_maps(l.mlp,cal[1],name,mlog,cache=cache)
    return (a,b),dict(head=hlog,mlp=mlog)


def vary(maps,name,cache):
    a,b=maps
    if name in ('safe','bounded'):
        b=tq.mlp_gains(cache,name)
    return ([(np.diag(np.clip(np.diag(g)**.25,.5,2)) if name in ('safe','bounded')
              else g,value_basis(h,name)) for g,h in a],b)


def describe(maps):
    a,(x,z)=maps
    heads=[]
    for g,h in a:
        s=np.linalg.svd(h,compute_uv=False)
        heads.append(dict(s=s.tolist(),inverse=1/s[-1],plane=quantiles(np.diag(g))))
    return dict(heads=heads,x=quantiles(x),z=quantiles(z))


def folded(l,cal,name,maps,fmt='mxfp4',fixed=None,search=False,rounded=None):
    q=deepcopy(l)
    shifts,logs=[],[]
    for j,(b,n) in enumerate(components(q)):
        diag={}
        shifts.append(tq.fold_(b,cal[j],norm=n,method=name,maps=maps[j],fmt=fmt,
                    fixed=None if fixed is None else fixed[j],search=search,
                    rounded=rounded,diagnostics=diag))
        logs.append(diag)
    return q,shifts,logs


def pullback(q,maps,shifts,original):
    # Undo each legal change on the decoded matrices, independently of fold_.
    ps=project(q)
    (a,(x,z)),((u,b,t),(w,c,_))=maps,shifts
    for i,(g,h) in enumerate(a):
        for name,count,m in [('q',7,np.linalg.inv(g).T*2**(-t)),
                             ('k',1,g*2**t),('v',1,np.linalg.inv(h).T*2**(-b))]:
            sl=slice(i*count*64,(i+1)*count*64)
            p=ps[name]
            p.weight[sl].copy_((tensor(m)@p.weight[sl].view(count,64,-1)).reshape(-1,896)*2**u)
            p.bias[sl].copy_((p.bias[sl].view(count,64)@tensor(m).T).flatten())
        sl=slice(i*448,(i+1)*448)
        o=ps['o'].weight[:,sl]
        o.copy_((o.reshape(896,7,64)@tensor(h.T)).flatten(1)*2**b)
    ps['gate'].weight.mul_(x*2**w)
    ps['up'].weight.mul_(x*2**w).div_(z[:,None]*2**c)
    ps['down'].weight.mul_(z*2**c)
    for (_,n),(_,src) in zip(components(q),components(original)):
        n.weight.copy_(src.weight)
    return q


def mix(src,alt,keys):
    r=deepcopy(src)
    for k in keys:
        setattr(r.self_attn if k in ATT else r.mlp,k+'_proj',project(alt)[k])
    return r


def weight_log(clean,decoded):
    out={}
    for k,p in project(clean).items():
        x=p.weight.reshape(-1,32)
        y=project(decoded)[k].weight.reshape(-1,32)
        e,step=tq.block_scale(x.abs().amax(1))
        out[k]=dict(exp=quantiles(e),zero=float((y==0).float().mean()),
                    lost=float(((y==0)*x.square()).sum()/x.square().sum()),
                    saturated=float((y.abs()==6*step[:,None]).float().mean()),
                    relative=rel(y,x))
    return out


def local(orig,q,x,r):
    def parts(l):
        a=l.self_attn
        y=l.input_layernorm(x)
        def get(p):
            return p(y).view(1,128,-1,64).transpose(1,2)
        query,key=apply_rotary_pos_emb(get(a.q_proj),get(a.k_proj),*r)
        score=(query@key.repeat_interleave(7,1).transpose(-2,-1))/8
        score.masked_fill_(torch.ones(128,128,dtype=torch.bool).triu(1),-torch.inf)
        top=score[:,:,1:].topk(2).values
        return score.softmax(-1),get(a.v_proj).repeat_interleave(7,1),a.o_proj,top[...,0]-top[...,1]
    p,v,o,margin=parts(orig)
    t,w,j,m=parts(q)
    def out(p,v,o):
        return o((p@v).transpose(1,2).flatten(2))
    y=out(p,v,o)
    ref=orig.post_attention_layernorm(x+y)
    b=orig.mlp
    z=q.mlp
    gate=F.silu(b.gate_proj(ref))
    return dict(kl=float((p*(p.clamp_min(1e-30).log()-t.clamp_min(1e-30).log())).sum(-1).mean()),
        margin=float(margin.mean()),delta_margin=float((m-margin).abs().mean()),
        v=rel(out(p,w,o),y),o=rel(out(p,v,j),y),fixed=rel(out(p,w,j),y),
        released=rel(out(t,w,j),y),gate_fixed=rel(z.down_proj(gate*z.up_proj(ref)),b(ref)),
        gate_released=rel(z(ref),b(ref)))


def discovery(net,data):
    ids=data['oldtest']
    states={'fp':net.embed(ids)}
    rope=net.rope(states['fp'])
    train=net.embed(data['oldtrain'])
    pos=net.rope(train)
    details=[]
    for i in range(24):
        tic=clock()
        l=net.layer(i)
        cal,train=teacher(l,train,pos)
        fp=states['fp']
        jsrc=states.get('joint',fp)
        def step(k,layer,n=8):
            states[k]=run(layer,states.get(k,fp[:n]),rope)
        raw,_s,_=folded(l,cal,'rtn',(None,None))
        step('rtn',raw)
        for method in ('lr','rl','joint'):
            cache=[]
            maps,log=fit(l,cal,method,cache=cache)
            q,_,_=folded(l,cal,method,maps)
            step(method,q)
            if method=='joint':
                clean,_,_=folded(l,cal,method,maps,None)
                step('clean',clean)
                log.update(scales=describe(maps),weights=weight_log(clean,q),
                           drift=rel(states['joint'],run(l,fp,rope)))
                del clean
            pullback(q,maps,[ZERO,ZERO],l)
            for group in ('qk','vo','att','mlp') if method!='joint' else GROUPS:
                step(method+'_'+group,mix(raw,q,GROUPS[group]))
            if method=='joint':
                log.update(local=local(l,q,fp[:1],rope),propagated=local(l,q,jsrc[:1],rope),
                           pullback=rel(run(q,fp[:1],rope),run(folded(l,cal,method,maps)[0],fp[:1],rope)))
                # Round singletons with the paired transform present and FP elsewhere.
                for k in ALL:
                    step('fp_'+k,mix(l,q,[k]))
                for k in ('orient','cap','safe','bounded','identity'):
                    v=vary(maps,k,cache)
                    r=folded(l,cal,k,v)[0]
                    step(k,r)
                    if k in ('cap','orient'):
                        log[k]=local(l,pullback(r,v,[ZERO,ZERO],l),fp[:1],rope)
                    del r
                for tag,v in [('norm_only',(maps[0],(maps[1][0],torch.ones_like(maps[1][1])))),
                              ('hidden_only',(maps[0],(torch.ones_like(maps[1][0]),maps[1][1])))]:
                    r=folded(l,cal,'joint',v)[0]
                    step(tag,mix(raw,pullback(r,v,[ZERO,ZERO],l),MLP))
                del r
                # One 128-token diagnostic window; insert or remove one entire layer.
                dense=folded(l,cal,method,maps)[0]
                for tag,apply,replace,start in [('insert',l,dense,fp[:1]),('restore',dense,l,jsrc[:1])]:
                    if i:
                        states[tag]=run(apply,states[tag],rope)
                    new=run(replace,start,rope)
                    states[tag]=torch.cat([states[tag],new]) if i else new
                del dense
                details.append(log)
            del q
        step('fp',l)
        print('historical layer',i,clock()-tic,flush=True)
    interventions={k:states.pop(k) for k in ('insert','restore')}
    results=net.finish(states,ids)
    single=net.finish(interventions,ids[:1].expand(24,-1))
    save('discovery.json',dict(layers=details,loss=results,one_window=single))


@torch.inference_mode()
def main(job):
    root,x,meta=inputs()
    with safe_open(root/'model.safetensors',framework='pt',device='cpu') as f:
        net=Layers(root,f)
        if job=='discovery':
            discovery(net,x)
        else:
            from .primary import study
            study(net,x,job)


if __name__=='__main__':
    main(sys.argv[1])
