"""Write the independent stored-entry numerical envelope, without timing."""
import json
import math
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/"tests")]
from test_precision import CASES, blocks, scalar
from cheby_muon import ChebySoftPolarMuon, chebyshev_mp, noise_estimator, polar_ns


def measure():
    rows=[]
    for family,value in CASES:
        base,scale=blocks(family,value)
        for f in (2.**-10,1.,2.**10):
            x,nu=base*f,scale*f
            e=torch.zeros_like(x)
            e[:,1024:]=nu/32
            k,hit,y,amp=scalar(x,nu,False)
            j,c,s,a=scalar(x,nu,True)
            rms=x.double().norm()/math.sqrt(32)
            rem=x.double()-s
            u=.25*rem/torch.hypot(rem.norm(),rms)+s/torch.hypot(s.norm(),rms)
            for tall in (False,True):
                def view(t):return t.T if tall else t
                def run(t):
                    r=chebyshev_mp(view(t),nu)
                    p=torch.nn.Parameter(torch.zeros_like(view(t)))
                    p.grad=view(t)
                    opt=ChebySoftPolarMuon([p],lr=1.,momentum=0.,weight_decay=0.)
                    opt.step(split_grads=(view(t+e),view(t-e)))
                    return r,opt.diagnostics["0:0"],-p.detach()
                r,d,w=run(x)
                h,q,z=run(x.double())
                assert all(torch.equal(v,b.to(v.dtype)) for v,b in zip(r,h))
                assert torch.equal(w,z.float()) and d==q
                assert (int(r.degree),bool(r.crossed),d.degree,d.crossed)==(k,hit,j,c)
                ulp=int((r.signal.view(torch.int32)-view(y.float()).view(torch.int32)).abs().max())
                ref=view(u)*(8 if tall else 1)
                error=float((w.double()-ref).norm()/ref.norm())
                assert ulp<=1 and error<7e-8 and d.nu==nu
                rows.append(dict(family=family,value=value,factor=f,tall=tall,nu=nu,
                                 hard=[k,hit,float(r.amplitude),amp],soft=[j,c,d.amplitude,a],
                                 hard_ulp=ulp,step_relative_error=error,fp64_cast_exact=True))
    extremes=[]
    for scale in (1e-25,1e-23,1e-12,1.,1e12,1e19,1e20):
        x=scale*torch.eye(8)
        p=torch.nn.Parameter(torch.zeros_like(x))
        p.grad=x
        ChebySoftPolarMuon([p]).step()
        v=noise_estimator(x,(x,-x))
        assert torch.isfinite(p).all() and p.norm()>0 and v==float(x[0,0])**2/8
        extremes.append(dict(scale=scale,stored=float(x[0,0]),variance=v,
                             raw=float(polar_ns(x,0).norm()),soft=float(polar_ns(x).norm()),
                             step=float(p.detach().norm())))
    return dict(blocks=rows,diagonal=extremes)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data=measure()
    p=Path(sys.argv[1])
    p.write_text(json.dumps(data,allow_nan=False,indent=2,sort_keys=True)+"\n")
    assert json.loads(p.read_bytes())==data
    print(p,p.stat().st_size,"FP64-cast exact",len(data["blocks"]),
          "max decimal step error",max(r["step_relative_error"] for r in data["blocks"]))
    for r in data["blocks"]:
        if r["factor"]==1 and not r["tall"]:print(r)
    for r in data["diagonal"]:print(r)
