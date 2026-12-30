"""One-step comparison on matched split draws with component norms."""
import math
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.round2 import save
from cheby_muon import ChebySoftPolarMuon,polar_ns
from cheby_muon.spectral_filter import _mp


def rows():
    for m in (32,64,128):
        n=2*m
        for seed in range(8301,8333):
            gen=torch.Generator().manual_seed(seed)
            noise=torch.randn(2,m,n,generator=gen,dtype=torch.double)*math.sqrt(2/n)
            for strength in (0.,.5**.25,1.6):
                a,b=noise.clone()
                a[0,0]+=strength
                b[0,0]+=strength
                x=(a+b)/2
                p=torch.nn.Parameter(torch.zeros_like(x))
                opt=ChebySoftPolarMuon([p],lr=1.,momentum=0.,weight_decay=0.)
                p.grad=x
                opt.step(split_grads=(a,b))
                s=opt.diagnostics["0:0"]
                nu=x.new_tensor([s.nu])
                f=_mp(x[None]/s.nu,nu,None,smooth=True)
                rms=x.norm()/math.sqrt(m)
                sig=f.signal[0]/torch.hypot(f.signal[0].norm(),rms)
                diff=x-f.signal[0]
                old=.25*diff/rms
                res=.25*diff/torch.hypot(diff.norm(),rms)
                if s.mp_weight==1:
                    torch.testing.assert_close(sig+res,-p.detach(),rtol=1e-10,atol=1e-12)
                r=dict(m=m,x=strength,seed=seed,weight=s.mp_weight,signal=float(sig.norm()),
                       residual=float(res.norm()),legacy=float(old.norm()),degree=s.degree)
                for key,u in dict(Input=x,Soft=polar_ns(x),Raw=polar_ns(x,0),Auto=-p.detach()).items():
                    r[key]=float(u[0,0]/u.norm())
                yield r


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data=list(rows())
    save(Path(sys.argv[1]),data)
    print("matched",len(data))
