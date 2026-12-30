"""Seed-matched gauge and budget controls. No checkpoint."""
from .controlled import chain, Gated, variants, FORMATS, risk, torch, np, balance, Path, json
from tri_quant import canonical_chain
from tri_quant.modules import QuantizedBlock, quantize

BASE=('rtn','smooth','had','norm','lr','rl','joint','reverse')


def mse(factors,ref,fmt):
    a,b,c=[quantize(torch.tensor(t,dtype=torch.float32),fmt).numpy() for t in factors]
    return float(np.mean((a@b@c-ref)**2))


@torch.inference_mode()
def suite():
    rows=[]
    v=(.001,)*3
    for seed in range(4100,4116):
        rng=np.random.default_rng(seed)
        fs=chain(rng)
        block=Gated(rng).eval()
        train,test=[torch.tensor(rng.normal(size=(n,32)),dtype=torch.float32) for n in (128,256)]
        ref=block(test)
        vs=variants(fs,v)
        vs['canonical']=canonical_chain(fs)
        y=vs['canonical'][2]
        u,w=[np.linalg.qr(rng.normal(size=(32,32)))[0] for _ in range(2)]
        vs['random']=u,u.T@w,w.T@y
        row=dict(seed=seed,risk={k:risk(f,v) for k,f in vs.items()})
        for fmt in FORMATS:
            m={}
            for name in BASE:
                for search in (False,True):
                    q=QuantizedBlock(block,train,method=name,fmt=fmt,search=search)
                    m[name+('_grid' if search else '')]=float((q(test)-ref).square().mean())
            c={k:mse(f,y,fmt) for k,f in vs.items()}
            row[fmt]=dict(chain=c,gated=m,
                chain_gap=c['canonical']-min(a for k,a in c.items() if k!='canonical'),
                gated_gap=m['joint_grid']-min(a for k,a in m.items() if k.endswith('_grid') and k!='joint_grid'))
        rows.append(row)
    stress=[]
    for n in (32,64):
        for rank in (n//2,n):
            for spread in (1,8):
                for cond in (2,16):
                    fs=chain(rng,n)
                    a,b,c=fs
                    aa=np.linalg.qr(a)[0]*np.geomspace(1/cond,1,n)
                    yy=np.linalg.qr(b)[0]@np.diag(np.r_[np.geomspace(1,spread,rank),np.zeros(n-rank)])
                    cc=np.linalg.solve(aa@b,yy)
                    triple=aa,b,cc
                    obs=dict(width=n,rank=rank,spread=spread,condition=cond,
                             rtn=mse(triple,yy,'mxfp4'))
                    try:
                        sol=balance(triple,v,sweeps=256)
                    except np.linalg.LinAlgError:
                        assert rank<n
                        obs['status']='rejected'
                    else:
                        assert rank==n
                        obs.update(status='converged' if sol.converged else 'capped',
                                   mx=mse(sol.factors,yy,'mxfp4'),iterations=sol.sweeps)
                    stress.append(obs)
    return dict(rows=rows,stress=stress)


if __name__=='__main__':
    data=suite()
    (Path(__file__).resolve().parents[1]/'evidence/cross.json').write_text(
        json.dumps(data,allow_nan=False,indent=1)+'\n')
    for f in FORMATS:
        for name in ('chain','gated'):
            v=[row[f][name+'_gap'] for row in data['rows']]
            print(f,name,sum(x<0 for x in v),np.mean(v),np.std(v,ddof=1))
