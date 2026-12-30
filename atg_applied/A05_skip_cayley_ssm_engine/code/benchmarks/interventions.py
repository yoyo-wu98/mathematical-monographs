"""Held-out allocation, edit controls, admission forecast, and precision probes."""
from pathlib import Path
import json
import sys
from run_benchmarks import (torch, rng, scan, unit, episodes, SkipRouter, SEEDS, DESIGNS,
                            gates, perm, take, score, sources, digest)
BASE = Path(__file__).resolve().parent
FRESH = range(611,621)
ALLOCATION = {"D40":(40,0),"H4":(28,4),"H8":(16,8),"KV13":(0,13)}


def fit(x,y,hit):
    a,b = x[:32][~hit[:32]].double(), y[:32][~hit[:32]].double()
    return float((a*b).sum()/a.square().sum().clamp_min(1.e-15))


def kv(design,seed,long=False):
    b = 16 if long else 96
    k,v,_,q,y,code,lab = episodes(design,seed+10000 if long else seed,b)
    rows = []
    for m in (8,13):
        s = slice(None) if long else slice(32,None)
        cache = SkipRouter(m,policy="prefix")(k[s],v[s])[0]
        pred,hit = cache.lookup(q[s],torch.zeros_like(y[s]))
        rows.append(dict(design="B" if long else design,seed=seed,m=m,
                         **score(pred,hit,y[s],code[s],lab[s])))
    return rows


def controls(design,seed):
    k,v,u,q,y,_,_ = episodes(design,seed,96)
    cache,mask,*_ = SkipRouter(8)(k,v)
    _,hit = cache.lookup(q,torch.zeros_like(y))
    rows = []
    for kind in ("delta","cayley"):
        a,b,w = gates(k,kind)
        for edit in ("All","Mute","Decay","Freeze","HalfAll","HalfFreeze","Adjacent"):
            if edit=="Adjacent" and kind=="delta":
                continue
            pin = mask[...,None]
            val = v.masked_fill(pin,0.) if edit in ("Mute","Decay") else v
            erase = b*(2/3) if edit.startswith("Half") else b
            rot = w
            if edit=="Decay":
                erase,rot = b.masked_fill(pin,0.),w.masked_fill(pin,0.)
            hold = mask if edit in ("Freeze","HalfFreeze","Adjacent") else None
            aux = torch.cat((k[:,:,:1],k[:,:,:-1]),2) if edit=="Adjacent" else u
            _,s = scan(q=k,k=k,v=val,u=aux,alpha=a,beta=erase,omega=rot,kind=kind,skip=hold)
            x = q @ s.mT
            gain = fit(x,y,hit)
            def errors(g):
                return ((g*x-y).square().sum(-1).masked_fill(hit,0.)[32:]).double().mean(-1)
            rows.append(dict(design=design,seed=seed,kind=kind,edit=edit,hits=int(hit[32:].sum()),
                             gain=gain,raw=float(errors(1.).mean()),mse=float(errors(gain).mean()),
                             episodes=errors(1.).flatten().tolist()))
    return rows


def frontier(seed,n,delay,arrival):
    b = 96
    g = rng(seed+1000*n+100000*delay)
    k = unit(torch.randn(b,n+delay,16,generator=g))
    lab = torch.randint(8,(b,n+delay),generator=g)
    code = unit(torch.eye(8)-1/8).expand(b,-1,-1)
    v = take(code,lab)
    q,y,labels = k[:,:n].clone(),v[:,:n].clone(),lab[:,:n]
    pos = torch.arange(n)+(delay if arrival=="late" else 0)
    if arrival=="late":
        k,v = k.roll(delay,1),v.roll(delay,1)
    proj = torch.randn(16,24,generator=rng(66270))
    # Shared public feature map, no extra data-dependent persistent state.
    def phi(x,d):
        if d==16:
            return x
        z = (x @ proj[:,:d-16]).square()-1
        return unit(torch.cat((4*x,z*.70710678),-1))
    rows = []
    for arm,(d,m) in ALLOCATION.items():
        hit = (pos<m).expand(b,-1)
        if d:
            e = phi(k,d)[:,None,m:]
            a,beta,w = gates(e,"delta")
            _,s = scan(e,e,v[:,None,m:],e,a,beta,w,kind="delta")
            x = phi(q,d)@s[:,0].mT
        else:
            x = torch.zeros_like(y)
        gain = fit(x,y,hit)
        pred = torch.where(hit[...,None],y,gain*x)
        metrics = score(pred[32:],hit[32:],y[32:],code[32:],labels[32:])
        common = pos>=13
        loss = (pred[32:]-y[32:]).square().sum(-1).double()
        correct = (pred[32:]@code[32:].mT).argmax(-1)==labels[32:]
        rows.append(dict(arm=arm,seed=seed,load=n,delay=delay,arrival=arrival,
                         bytes=32*d+97*m,gain=gain,common_n=int(common.sum())*64,
                         common_correct=int(correct[:,common].sum()),
                         common=float(loss[:,common].mean()),**metrics))
    return rows


def moment_score(s,m,h,t):
    """Mean numerator difference: Mute minus Freeze before future writes.

    h=sum kk', t=sum vk' over earlier uncached bindings (with multiplicity).
    Only h,t and the two v-by-d states are needed. No future queries or keys.
    """
    return ((m-s)*((m+s)@h-2*t)).sum((-1,-2))


def forecast(seed,n,slots,regime,policy):
    b = 64
    g = rng(310000+seed+1000*n+10000*slots)
    k = unit(torch.randn(b,n,16,dtype=torch.double,generator=g))
    v = unit(torch.randn(b,n,8,dtype=torch.double,generator=g))
    rank = perm(b,n-1,g)
    first = torch.arange(n-1).expand(b,-1)
    hit = (rank if policy=="random" else first)<slots-1
    if regime=="repeat":
        # Reuse only survivor keys; no ambiguous key in a permanent slot.
        select = (first + n*hit).argsort(1)
        r = select.gather(1,((~hit).long().cumsum(1)-1).clamp_min(0)//3)
        for x in (k,v):
            x[:,:-1] = torch.where(hit[...,None],x[:,:-1],take(x,r))
    keys,vals = k[:,:-1],v[:,:-1]
    def apply(x,y,state=None,hold=None):
        e = x[:,None]
        return scan(e,e,y[:,None],e,*gates(e,"delta"),state=None if state is None else state[:,None],
                    kind="delta",skip=None if hold is None else hold[:,None])[1][:,0]
    s = apply(keys,vals,hold=hit)
    m = apply(k[:,-1:],0*v[:,-1:],s)
    previous = keys.masked_fill(hit[...,None],0.)
    pred = moment_score(s,m,previous.mT @ previous,vals.mT @ previous)/(n-slots)
    # All random variables below are unavailable to the predictor.
    u = unit(torch.randn(b,12,16,dtype=torch.double,generator=g))
    z = unit(torch.randn(b,12,8,dtype=torch.double,generator=g))
    query = keys
    if regime=="drift":
        query = unit(keys+.45*torch.randn(keys.shape,dtype=torch.double,generator=g))
    rows = []
    for delay in (0,12):
        def loss(mat):
            if delay:
                mat = apply(u,z,mat)
            return (query @ mat.mT-vals).square().sum(-1).masked_fill(hit,0.).sum(1)/(n-slots)
        freeze,mute = loss(s),loss(m)
        if not delay and regime!="drift":
            torch.testing.assert_close(pred,mute-freeze,rtol=1e-10,atol=1e-12)
        rows.append(dict(seed=seed,load=n,slots=slots,policy=policy,regime=regime,delay=delay,
                         pred=pred.tolist(),freeze=freeze.tolist(),mute=mute.tolist()))
    return rows


def impulse():
    # Same alternating plane, fixed key read and read co-moving with Q.
    k = torch.tensor([1.,0.],dtype=torch.double).repeat(1,1,32,1)
    one = torch.ones_like(k[...,:1])
    rows = []
    for a in (.9,1.):
        for beta in (0.,.75):
            for w in (0.,.10):
                for age in (1,8,32):
                    x,t = k[:,:,:age],one[:,:,:age]
                    init = k[:,:,:1]
                    _,s = scan(x,x,0*t,x.flip(-1),a*t,beta*t,w*t,init)
                    theta = 2*torch.atan(torch.tensor(w,dtype=k.dtype))*age
                    aligned = torch.stack((theta.cos(),theta.sin()))
                    rows.append(dict(a=a,beta=beta,w=w,age=age,
                                fixed=float(s[...,0].item()),aligned=float((s @ aligned).item())))
    return rows


def precision():
    # Independently scale each dense token product by its spectral norm.
    rows = []
    for kind in ("delta","cayley"):
        a,b,w = .9,.75,.1 if kind=="cayley" else 0.
        c,sn = (1-w*w)/(1+w*w),2*w/(1+w*w)
        p = a*torch.tensor([[(1-b)*c,-(1-b)*sn],[sn,c]],dtype=torch.double)
        mat = torch.eye(2,dtype=torch.double)
        log = 0.
        for i in range(1,2049):
            mat = (p if i%2 else p.flip((0,1)))@mat
            scale = torch.linalg.matrix_norm(mat,ord=2)
            log += float(scale.log10())
            mat = mat/scale
            if i not in (32,64,2048):
                continue
            for dtype in (torch.float32,torch.float64):
                for chunk in ((1,32,64) if i<=64 else (32,)):
                    x = torch.eye(2,dtype=dtype).repeat(chunk//2,1)[None,None]
                    h = torch.eye(2,dtype=dtype)[None,None]
                    approx = 0.
                    for start in range(0,i,chunk):
                        k = x[:,:,:min(chunk,i-start)]
                        if chunk==1:
                            k = torch.eye(2,dtype=dtype)[None,None,start%2:start%2+1]
                        t = torch.ones_like(k[...,:1])
                        _,h = scan(k,k,0*k,k.flip(-1),a*t,b*t,w*t,h,kind=kind,chunk_size=chunk)
                        r = torch.linalg.matrix_norm(h.double(),ord=2).item()
                        if r==0:
                            approx = None
                            break
                        h /= r
                        import math
                        approx += math.log10(r)
                    rows.append(dict(kind=kind,steps=i,chunk=chunk,bits=torch.finfo(dtype).bits,
                                     reference=log,panel=approx))
    return rows


@torch.inference_mode()
def run():
    out = dict(sources={**sources(),"benchmarks/interventions.py":digest(Path(__file__)),
                        "benchmarks/protocol.txt":digest(BASE/"protocol.txt")},
               controls=[],kv=[],frontier=[],forecast=[],precision=precision(),impulse=impulse())
    for s in SEEDS:
        for d in DESIGNS:
            out["controls"].extend(controls(d,s))
            out["kv"].extend(kv(d,s))
        if s in SEEDS[:3]:
            out["kv"].extend(kv("Token",s,True))
    for s in FRESH:
        for n in (16,24,48):
            for delay in (0,64,512):
                for pos in ("early","late"):
                    out["frontier"].extend(frontier(s,n,delay,pos))
        for n in (18,36):
            for slots in (3,9):
                for regime in ("fresh","repeat","drift"):
                    for policy in ("random","prefix"):
                        out["forecast"].extend(forecast(s,n,slots,regime,policy))
        print("frontier and forecast",s,flush=True)
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = run()
    if sys.argv[1:]==["--write"]:
        p = BASE/"interventions.json"
        p.write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
        print(p,p.stat().st_size,digest(p),p.read_text().splitlines()[0])
