"""Second-stage forecast. Fixed after the myopic trial; no reuse of its test seeds.

Seeds 901..910; 4/12/24 common IID updates, 18/36 writes, 3/9 slots.
Predict historical miss loss on stationary and triplicated keys. Unannounced
query drift is out of model. Primary: MSE difference to always freeze, all
stationary cells. No selection by horizon, occupancy, policy or result.
"""
import json
import sys
from pathlib import Path
from run_benchmarks import torch, rng, unit, perm, take, digest, sources


def predict(s,m,h,t,r,a=.995,beta=.75):
    """Expected total Mute-Freeze for spherical future keys and centered writes."""
    d = h.size(-1)
    c = 1-2*beta/d+2*beta**2/(d*(d+2))
    l = 1-(2*beta-beta**2)/d
    iso = h.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None]*torch.eye(d,dtype=h.dtype)
    second = a**(2*r)*(c**r*(h-iso)+l**r*iso)
    first = (a*(1-beta/d))**r
    return ((m-s)*((m+s)@second-2*first*t)).sum((-1,-2))


def plugin(s,m,h,t,r,a=.995,beta=.75):
    """Use the mean product for both factors: no product covariance."""
    f = (a*(1-beta/h.size(-1)))**r
    return ((m-s)*((m+s)@(f*f*h)-2*f*t)).sum((-1,-2))


def step(s,k,v):
    return .995*(s-.75*(s @ k.unsqueeze(-1))*k[:,None,:])+v.unsqueeze(-1)*k[:,None,:]


def trial(seed,n,slots,regime,policy):
    b = 64
    g = rng(630000+seed+1000*n+10000*slots)
    def draw(t,d):
        return unit(torch.randn(b,t,d,generator=g,dtype=torch.double))
    k,v = draw(n,16),draw(n,8)
    order = perm(b,n-1,g)
    ids = torch.arange(n-1).expand(b,-1)
    mask = (order if policy=="random" else ids)<slots-1
    if regime=="repeat":
        ranks = (ids+n*mask).argsort(1)
        ind = ranks.gather(1,((~mask).long().cumsum(1)-1).clamp_min(0)//3)
        for x in (k,v):
            x[:,:-1] = torch.where(mask[...,None],x[:,:-1],take(x,ind))
    x,y = k[:,:-1],v[:,:-1]
    s = k.new_zeros(b,8,16)
    for i in range(n-1):
        s = torch.where(mask[:,i,None,None],s,step(s,x[:,i],y[:,i]))
    m = step(s,k[:,-1],0*v[:,-1])
    z = x.masked_fill(mask[...,None],0.)
    # Freeze predictions BEFORE sampling the future. No access to drift labels.
    preds = {r:predict(s,m,z.mT @ z,y.mT @ z,r)/(n-slots) for r in (0,4,12,24)}
    approx = {r:plugin(s,m,z.mT @ z,y.mT @ z,r)/(n-slots) for r in preds}
    u,w = draw(24,16),draw(24,8)
    q = x if regime!="drift" else unit(x+.45*torch.randn(x.shape,generator=g,dtype=x.dtype))
    rows = []
    for i in range(24):
        m,s = step(m,u[:,i],w[:,i]),step(s,u[:,i],w[:,i])
        if i+1 not in preds:
            continue
        def loss(state):
            return (q @ state.mT-y).square().sum(-1).masked_fill(mask,0.).sum(1)/(n-slots)
        rows.append(dict(seed=seed,load=n,slots=slots,policy=policy,regime=regime,delay=i+1,
                         plugin=approx[i+1].tolist(),pred=preds[i+1].tolist(),myopic=preds[0].tolist(),
                         freeze=loss(s).tolist(),mute=loss(m).tolist()))
    return rows


@torch.inference_mode()
def run():
    rows = []
    for seed in range(901,911):
        for n in (18,36):
            for slots in (3,9):
                for policy in ("prefix","random"):
                    for regime in ("fresh","repeat","drift"):
                        rows.extend(trial(seed,n,slots,regime,policy))
    return dict(sources={**sources(),"benchmarks/horizon.py":digest(Path(__file__))},forecast=rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = run()
    if sys.argv[1:]==["--write"]:
        p = Path(__file__).with_suffix(".json")
        p.write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
        print(p,p.stat().st_size,digest(p),p.read_text().splitlines()[0])
