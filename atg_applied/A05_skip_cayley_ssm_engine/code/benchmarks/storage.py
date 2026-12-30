"""Terminal supplied-binding controls. No label, target position or query at write time."""
from pathlib import Path
import json
import sys
from run_benchmarks import torch, unit, rng, scan, gates, take, digest, sources
from interventions import fit
BASE = Path(__file__).resolve().parent
SLOT = {"raw":97, "index":66, "q8":73}


def encode(x, codec):
    if codec == "raw":
        return x
    if codec == "index":
        return x.argmax(-1, keepdim=True).to(torch.uint8)
    if codec == "q8":
        return (127*x).round().clamp(-127,127).to(torch.int8)
    raise ValueError(codec)


def decode(x, codec):
    if codec == "raw":
        return x
    if codec == "index":
        return unit(torch.eye(8)-1/8)[x[...,0].long()]
    if codec == "q8":
        return x.float()/127
    raise ValueError(codec)


def bank(k, v, m, codec, policy):
    """Parallel write blocks of at most m. FIFO displaces the oldest rows.

    Return the bounded bank and the ordered stream *sent* to delta. The latter
    is for vectorized prefill, never carried in the state or used at readout.
    """
    if policy not in ("prefix","fifo") or not m:
        raise ValueError((policy,m))
    b,t,_ = k.shape
    kc = k.new_zeros(b,m,16)
    first = encode(v[:,:m],codec)
    vc = first.new_zeros(b,m,first.size(-1))
    valid = torch.zeros(b,m,dtype=torch.bool)
    r = min(t,m)
    kc[:,:r],vc[:,:r],valid[:,:r] = k[:,:r],first,True
    state = (kc,vc,valid)
    if policy=="prefix" or t<=m:
        return state,k[:,m:],v[:,m:]
    ek,ev = [],[]
    for j in range(m,t,m):
        r = min(m,t-j)
        ek.append(kc[:,:r].clone())
        ev.append(vc[:,:r].clone())
        kc[:,:r],vc[:,:r] = k[:,j:j+r],encode(v[:,j:j+r],codec)
    return state,torch.cat(ek,1),decode(torch.cat(ev,1),codec)


def lookup(state,q,codec):
    k,v,valid = state
    eq = (q[:,:,None]==k[:,None]).all(-1) & valid[:,None]
    hit = eq.any(-1)
    values = take(decode(v,codec),eq.long().argmax(-1))
    return hit,values.masked_fill(~hit[...,None],0.)


def cell(seed,n,delay,arrival,family):
    b = 96
    g = rng(seed+1000*n+100000*delay)
    k = unit(torch.randn(b,n+delay,16,generator=g))
    if family=="simplex":
        v = take(unit(torch.eye(8)-1/8).expand(b,-1,-1),
                 torch.randint(8,(b,n+delay),generator=g))
        codecs = ("raw","index")
    else:
        v = unit(torch.randn(b,n+delay,8,generator=g))
        codecs = ("raw","q8")
    q,y = k[:,:n].clone(),v[:,:n].clone()
    if arrival=="late":
        k,v = k.roll(delay,1),v.roll(delay,1)
    proj = torch.randn(16,24,generator=rng(66270))

    def phi(x,d):
        if d==16:
            return x
        z = (x @ proj[:,:d-16]).square()-1
        return unit(torch.cat((4*x,z*.70710678),-1))

    rows = []
    for d in (40,28,16,0):
        for codec in (codecs if d!=40 else ("raw",)):
            m = (1288-32*d)//SLOT[codec]
            for policy in (("prefix","fifo") if m else ("none",)):
                if m:
                    state,u,w = bank(k,v,m,codec,policy)
                    hit,payload = lookup(state,q,codec)
                else:
                    state,u,w = (),k,v
                    hit,payload = torch.zeros(q.shape[:2],dtype=torch.bool),torch.zeros_like(y)
                if d:
                    e = (phi(k,d)[:,m:] if policy!="fifo" else phi(u,d))[:,None]
                    _,s = scan(e,e,w[:,None],e,*gates(e,"delta"),kind="delta")
                    state = (*state,s)
                    x = phi(q,d) @ s[:,0].mT
                else:
                    x = torch.zeros_like(y)
                nb = sum(z.untyped_storage().nbytes() for z in state)//b
                assert nb==32*d+m*SLOT[codec]<=1288
                gain = fit(x,y,hit)
                pred = torch.where(hit[...,None],payload,gain*x)
                loss = (pred[32:]-y[32:]).square().sum(-1).double()
                h = hit[32:]
                if codec!="q8":
                    assert not loss[h].any()
                rows.append(dict(seed=seed,load=n,delay=delay,arrival=arrival,family=family,
                                 width=d,slots=m,codec=codec,policy=policy,bytes=nb,
                                 gain=gain,n=loss.numel(),hits=int(h.sum()),mse=float(loss.mean()),
                                 hit_sse=float(loss[h].sum()),miss_sse=float(loss[~h].sum())))
    return rows


@torch.inference_mode()
def run():
    src = {**sources(),**{"benchmarks/"+p:digest(BASE/p) for p in
                           ("storage.py","interventions.py","protocol.txt")}}
    rows = []
    for seed in range(611,621):
        for n in (16,24,48):
            for delay in (0,64,512):
                for arrival in (("early","late") if delay else ("early",)):
                    for family in ("simplex","sphere"):
                        rows.extend(cell(seed,n,delay,arrival,family))
        print("storage",seed,len(rows),flush=True)
    return dict(sources=src,rows=rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.empty(0).device.type=="cpu"
    data = run()
    if sys.argv[1:]==["--write"]:
        p = Path(__file__).with_suffix(".json")
        p.write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
        print(p,p.stat().st_size,digest(p),p.read_text().splitlines()[0])
