#!/usr/bin/env python3
"""CPU-only randomized checks; no fitted constants or preloaded results."""
import os, sys
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import itertools as it
import json
import math
from pathlib import Path
import hashlib
import numpy as np
import scipy
from scipy.special import digamma, polygamma, ndtr, log_ndtr
from scipy.stats import binom
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [137, 239, 349, 461, 577, 683, 797, 907]
def random(seed, *idx):
    return np.random.default_rng([seed, *idx])

def moment(x):
    x = np.asarray(x)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1)/math.sqrt(len(x))),
                by_seed=x.tolist())

def rates(n, r):
    return digamma((n-np.arange(r))/2)-math.log(n/2)

def diagonal(R):
    return 2*np.log(np.abs(np.diagonal(R,axis1=-2,axis2=-1)))

def slopes():
    """Fresh QR before multiplication; independent terminal path statistics."""
    rows=[]
    M,T=96,48
    for n,r in it.product((20,50,200),(4,8,16)):
        rng=random(708,n,r)
        R=np.broadcast_to(np.eye(r),(M,r,r)).copy()
        for _ in range(T):
            z=rng.normal(size=(M,n,r))/math.sqrt(n)
            R=np.linalg.qr(z,mode="r")@R
        logs=2*np.log(np.linalg.svd(R,compute_uv=False))
        ld=diagonal(R).sum(1)/T
        rows.append(dict(n=n,r=r,theory=float(rates(n,r).sum()),
                         variance=float(polygamma(1,(n-np.arange(r))/2).sum()),
                         mean=float(ld.mean()),se=float(ld.std(ddof=1)/math.sqrt(M)),
                         median_log_condition=float(np.median(logs[:,0]-logs[:,-1])),
                         logdet_rates=ld.tolist()))
    return dict(paths=M,steps=T,rows=rows)

def log_spectrum(R):
    # Cross-check the SVD by ALL elementary symmetric polynomials.
    # e_k(RR') is the sum of squared k-row volumes. Scale rows before QR.
    from scipy.special import logsumexp
    logs=2*np.log(np.linalg.svd(R,compute_uv=False))
    scale=np.linalg.norm(R,axis=-1)
    U=R/scale[:,:,None]
    err=0.
    for k in range(1,R.shape[-1]+1):
        ix=np.array(list(it.combinations(range(R.shape[-1]),k)))
        qr=np.linalg.qr(U[:,ix,:].swapaxes(-1,-2),mode="r")
        lhs=logsumexp((diagonal(qr)+2*np.log(scale[:,ix])).sum(-1),axis=-1)
        rhs=logsumexp(logs[:,ix].sum(-1),axis=-1)
        err=max(err,float(np.max(abs(lhs-rhs))))
    if not np.isfinite(logs).all() or err>1.e-5:
        raise ArithmeticError(("SVD volume check",err))
    return logs,err

def schedules():
    # Benettin QR in the moving frame. By isotropy, each innovation
    # can be sampled in that frame. The cumulative upper triangle is NOT reset.
    M=96
    rows=[]
    for r in (4,8):
        for case,(rule,T) in enumerate([("square",160),("growing",16384),
                                        ("adaptive",384),("pool",1024),
                                        ("log",1024),("log2",1024)]):
            rng=random(943,r,case)
            ref=random(944,r,case)
            R=np.broadcast_to(np.eye(r),(M,r,r)).copy()
            H=np.zeros(M)
            count=np.zeros(M,dtype=int)
            C=np.zeros((M,r))
            i,j=np.triu_indices(r,1)
            obs=[]
            for t in range(1,T+1):
                if rule=="growing":
                    # Exact law of positive-diagonal QR(Z/sqrt(n)).
                    n=256+(t-1)//64
                    U=np.zeros_like(R)
                    U[:,i,j]=rng.normal(size=(M,len(i)))/math.sqrt(n)
                    U[:,np.arange(r),np.arange(r)]=np.sqrt(rng.chisquare(n-np.arange(r),(M,r))/n)
                    R=U@R
                    H+=1/n
                    C+=rates(n,r)
                else:
                    if rule=="adaptive":
                        branch=diagonal(R)[:,0]+H>=0
                        count+=branch
                        choices=[(branch,r,.55),(~branch,r+3,1.)]
                    else:
                        a={"square":1.,"pool":1/(t+1),
                           "log":1/math.sqrt(t*(1+math.log(t))),
                           "log2":1/(math.sqrt(t)*(1+math.log(t)))}[rule]
                        choices=[(slice(None),r,a)]
                    for mask,n,a in choices:
                        size=len(R[mask])
                        if not size: continue
                        def draw(gen):
                            z=gen.normal(size=(size,n,r))
                            base=np.broadcast_to(np.eye(r)*math.sqrt(1-a),(size,r,r))
                            U=np.linalg.qr(np.concatenate([z*math.sqrt(a/n),base],axis=1),mode="r")
                            return U,z
                        U,_=draw(rng)
                        R[mask]=U@R[mask]
                        H[mask]+=a*a/n
                        if a==1:
                            C[mask]+=rates(n,r)
                        else:
                            # Independent conditional drift estimate with a centered control variate.
                            V,z=draw(ref)
                            C[mask]+=diagonal(V)-a*((z*z).sum(1)/n-1)
                if t in (T//4,T):
                    y,err=log_spectrum(R)
                    share=1/np.exp(y-y[:,:1]).sum(1)
                    diag=diagonal(R)
                    obs.append(dict(t=t,H=H.tolist(),branch=count.tolist(),
                                    logs=y.tolist(),qr=diag.tolist(),compensator=C.tolist(),
                                    per_H=(y/H[:,None]).mean(0).tolist(),per_t=(y/t).mean(0).tolist(),
                                    se_H=((y/H[:,None]).std(0,ddof=1)/math.sqrt(M)).tolist(),
                                    min_eigenvalue=float(np.exp(y[:,-1].min())),
                                    median_share=float(np.median(share)),volume_residual=err))
            rows.append(dict(r=r,rule=rule,checkpoints=obs))
    return dict(paths=M,rows=rows)

def selected(x,p,e):
    d=p*x+e*(1-x)
    return np.divide(p*x,d,out=np.array(x,dtype=float),where=d>0)

def wf(N,p,e):
    x=np.arange(N+1)/N
    z=selected(x,p,e)
    W=binom.pmf(np.arange(N+1),N,z[:,None])
    h=np.r_[0,np.linalg.solve(np.eye(N-1)-W[1:N,1:N],W[1:N,-1]),1]
    return W,h

def parity_loop(seed,N,i,p,e,T):
    # Generate actual 64-bit strings: 63 nuisance bits and a parity check bit.
    # Each accepted bit string is classified by the generator's parity statistic.
    rng=random(seed,4,N,i,int(100*p),int(100*e))
    q=i/N
    trace=[i]
    proposals=0
    for _ in range(T):
        if q in (0,1): break
        accepted=[]
        while len(accepted)<N:
            size=4*N
            b=rng.integers(2,size=(size,63),dtype=np.int8)
            last=(b.sum(1)+(rng.random(size)>=q))%2
            valid=((b.sum(1)+last)%2==0)
            ok=rng.random(size)<np.where(valid,p,e)
            proposals+=size
            accepted.extend(valid[ok].tolist())
        trace.append(int(sum(accepted[:N])))
        q=trace[-1]/N
    return dict(trace=trace,proposals_including_unused_tail=proposals)

def phases():
    T=240
    M=5000
    rows=[]
    for N,i,p,e in [(24,6,.8,.2),(24,6,.2,.8),(24,6,.5,.5),
                     (8,1,.6,.4),(24,3,.6,.4),(24,0,1.,0.),(24,1,1.,0.)]:
        W,h=wf(N,p,e)
        prob=np.eye(N+1)[i]@np.linalg.matrix_power(W,T)
        replicate=[]
        demos=[]
        for seed in SEEDS:
            rng=random(seed,5,N,i,int(p*100),int(e*100))
            # Exact class-count lumping of the parity rejection sampler.
            count=np.full(M,i,dtype=int)
            for _ in range(T):
                live=(count>0)&(count<N)
                if not live.any(): break
                count[live]=rng.binomial(N,selected(count[live]/N,p,e))
            replicate.append([(count==N).mean(),(count==0).mean(),((count>0)&(count<N)).mean()])
            demos.append(parity_loop(seed,N,i,p,e,T))
        q=i/N
        traj=[q]
        for _ in range(20):
            q=float(selected(q,p,e))
            traj.append(q)
        row=dict(N=N,i=i,p=p,e=e,population=traj,fixation=float(h[i]),
                 theoretical_T=[float(prob[-1]),float(prob[0]),float(prob[1:-1].sum())],
                 seed_rates=np.array(replicate).tolist(),empirical_T=np.mean(replicate,axis=0).tolist(),
                 raw_parity_examples=demos)
        if i>0:
            row["ratio_for_95pct_fixation"]=brentq(lambda a: wf(N,a/(1+a),1/(1+a))[1][i]-.95,.01,1e4)
        rows.append(row)
    return dict(T=T,runs_per_seed=M,columns=["true","bad_or_zero_support","live"],
                no_acceptance="freeze",rows=rows)

def clean(B,q,p,e,k):
    u,v=q*p**k,(1-q)*e**k
    return math.exp(B*math.log1p(-v))*(-math.expm1(B*math.log1p(-u/(1-v))))

def best(B,q,p,e):
    z,k=-1,0
    while True:
        k+=1
        s=clean(B,q,p,e,k)
        if s>z: z,kstar=s,k
        if B*q*p**(k+1)<=z: return z,kstar



def goodhart():
    rows=[]
    N=12
    for ix,(name,x,w) in enumerate([("escape",[.5,.01,.49],[.95,.8,.1]),
                                    ("hack",[.5,.01,.49],[.75,1.,.1]),
                                    ("blind",[0,.01,.99],[.95,.8,.1])]):
        f=np.array(x)
        trajectory=[f.tolist()]
        for _ in range(40):
            f=f*w
            f/=f.sum()
            trajectory.append(f.tolist())
        gen=random(2026,ix)
        v=np.broadcast_to(x,(40000,3)).copy()
        for t in range(1,1001):
            live=v.max(1)<1
            if not live.any(): break
            probs=v[live]*w
            v[live]=gen.multinomial(N,probs/probs.sum(1)[:,None])/N
        if (v.max(1)<1).any():raise RuntimeError("unresolved")
        rows.append(dict(case=name,initial=x,weights=w,population=trajectory,
                         proxy=(np.array(trajectory)@w).tolist(),fixation_mc=v.mean(0).tolist()))
    return dict(N=N,runs=40000,order=["truth","hack","bad"],rows=rows)

def protocols():
    rows=[]
    M=100000
    for ix,(p,e) in enumerate([(.8,.64),(.8,.4),(.7,.61)]):
        for B,j in it.product((16,256,4096,65536),(1,2,3)):
            q=B**(-j/4)
            rng=random(609,ix,B,j)
            z,k=best(B,q,p,e)
            u,v=q*p**k,(1-q)*e**k
            threshold=730 if ix==0 else math.ceil(500*(p+e))
            u1=q*binom.sf(threshold-1,1000,p)
            v1=(1-q)*binom.sf(threshold-1,1000,e)
            def batch(size,x,y):
                b=rng.binomial(size,y,M)
                a=rng.binomial(size-b,x/(1-y))
                return a,b
            def rate(counts):
                a,b=counts
                return float(((a>0)&(b==0)).mean())
            a,b=batch(B,u,v)
            thin=(a+b>0)&(rng.random(M)<np.divide(a,a+b,out=np.zeros(M),where=a+b>0))
            # Same survivor counts: a clean nonempty batch always wins first-pass.
            if np.any((a>0)&(b==0)&~thin):
                raise ArithmeticError("paired first-pass dominance")
            mix=np.add(batch(B//2,u,v),batch(B//2,u*p,v*e))
            results=[rate((a,b)),rate(batch(B,u1,v1)),rate(mix),rate(batch(B,q*p,(1-q)*e)),float(thin.mean())]
            rows.append(dict(B=B,p=p,e=e,q=q,beta=j/4,rho=math.log(p)/math.log(e),
                             k=k,optimum=z,threshold=threshold,
                             majority=float(math.exp(B*math.log1p(-v1))*(-math.expm1(B*math.log1p(-u1/(1-v1))))),
                             observed=results))
    # Conditional opportunity test, no enormous budgets are materialized.
    gamma=math.log(10)-float(digamma(10))
    cross=[]
    for j in (1,2,3):
        freqs=[]
        for seed in SEEDS:
            v=np.log(random(seed,7).chisquare(20,(1000,512))/20).cumsum(1)
            qlog=log_ndtr(-np.exp(-v/2))
            logB=np.exp(j*gamma*np.arange(1,513)/2)
            Rlog=.5*logB+qlog-.5*np.log1p(-np.exp(qlog))
            freqs.append((Rlog[:,[31,127,511]]>0).mean(0))
        cross.append(dict(b_over_gamma=j/2,fraction_R_above_one_by_seed=np.array(freqs).tolist(),
                          mean=np.mean(freqs,axis=0).tolist()))
    return dict(runs=M,rows=rows,columns=["AND","threshold","half_k_plus_one","shared_AND","first_pass"],
                spectral=dict(n=20,h=1,gamma=gamma,times=[32,128,512],paths_per_seed=1000,
                              diagnostic="continuous log budget only, not observed clean batches",rows=cross))

def sign_model(g,h,L,eta,sigma,a):
    # Uniform signs with exactly h defects relative to a common group sign.
    states=np.array([z for z in it.product((-1,1),repeat=g) if
                     min(z.count(1),z.count(-1))==h])
    y=np.array(list(it.product(range(L+1),repeat=g)))
    b=eta+(1-2*eta)*(ndtr(-a/sigma) if sigma else 0.)
    law=binom.pmf(y[None,:,:],L,np.where(states[:,None,:]>0,1-b,b)).prod(2)
    prior=law.mean(0)
    post=np.divide(law.T@states,law.sum(0)[:,None],out=np.zeros((len(y),g)),where=law.sum(0)[:,None]>0)
    if np.max(abs(law.sum(1)-1))>1e-12: raise ValueError('mass')
    A=float(prior@(post**2).mean(1))
    H=float(prior@abs(post.mean(1)))
    return b,states,post,A,2*H-1,float(prior@(post.mean(1)**2))


def crossover():
    a,sigma,g,G=1.,.55,6,8
    m=G*g
    M=1000
    rows=[]
    grid=np.arange(m)
    u=grid[:,None]-grid
    F=np.maximum(u+1,0)-2*np.maximum(u,0)+np.maximum(u-1,0)
    for L,h,eta in it.product((1,2),range(4),(0.,.1,.25,.4)):
        b,states,post,A,D,C=sign_model(g,h,L,eta,sigma,a)
        samples=[]
        ties=0
        for seed in SEEDS:
            rng=random(seed,8,L,h,round(eta*100))
            z=states[rng.integers(len(states),size=(M,G))]
            y=z[...,None]*a*np.where(rng.random((*z.shape,L))<eta,-1,1)
            y=(y+sigma*rng.normal(size=y.shape)>0).sum(-1)
            idx=y@((L+1)**np.arange(g-1,-1,-1))
            out=post[idx]
            mu=out.mean(-1,keepdims=True)
            tie=abs(mu)<1e-12
            ties+=int(tie.sum())
            hard=np.where(tie,rng.choice([-1,1],size=mu.shape),np.sign(mu))
            pred=(out.reshape(M,m)@F.T).reshape(M,G,g)
            fixed=((hard-z)**2).mean((1,2))
            tied=((mu-z)**2).mean((1,2))
            free=1+np.cumsum(((pred-z)**2).mean(2)-1,axis=1)/G
            samples.append(np.column_stack([fixed,tied,free]))
        target=[1-D,1-C]+[1-A*J/G for J in range(1,G+1)]
        s=np.vstack(samples)
        pairs=s[:,:2,None]-s[:,None,2:]
        rows.append(dict(n=m*L,h=h,eta=eta,bit_error=float(b),A=A,D=D,C=C,
                         break_even_P=m*C/A,forced_root=m*D/A,
                         theory=target,empirical=s.mean(0).tolist(),tie_count=ties,
                         seed_mse=np.mean(samples,axis=1).tolist(),
                         se=(s.std(0,ddof=1)/np.sqrt(len(s))).tolist(),
                         paired_gap=pairs.mean(0).tolist(),
                         paired_se=(pairs.std(0,ddof=1)/np.sqrt(len(s))).tolist()))
    return dict(g=g,G=G,a=a,sigma=sigma,active=G,runs_per_seed=M,
                columns=["forced","tied"]+["P%d"%i for i in range(g,m+1,g)],rows=rows)

def grid_checks():
    # Penalized finite-list LS; actual fixed-feature linear regression.
    rows=[]
    eta=.2
    d=1-2*eta
    sigma=.35
    for m in (4,8,16):
        n=m**3
        rng=random(831,m)
        x=(np.arange(n)+.5)/n
        f=.25+.5*x
        left=np.arange(m)/m
        dist=np.minimum(x[:,None]-left,left+1/m-x[:,None])
        z=2*n*dist
        F=np.maximum(z,0)-np.maximum(z-1,0)
        if not np.array_equal(F.sum(1),np.ones(n)):raise ValueError("gate")
        losses=[]
        for _ in range(16):
            s=rng.choice([-1,1],p=[eta,1-eta],size=(64,n))
            noise=sigma*rng.standard_normal(s.shape)
            Y=(s*f+noise)/d
            fit=(Y@F/F.sum(0))@F.T
            # prefix 0,10,11, with signal of local order 1/sqrt(n)
            a=6/math.sqrt(n)
            book=np.array([0,a,-a])
            yy=((s*a+noise)/d).mean(1)
            pen=8*(1+sigma**2)/d**2*np.log(2)*np.array([1,2,2])/n
            est=book[np.argmin((yy[:,None]-book)**2+pen,axis=1)]
            bump=(-1.)**np.arange(n)/(8*n)
            direct=d*s*bump
            losses.extend(np.column_stack([(est-a)**2,((fit-f)**2).mean(1),((direct-bump)**2).mean(1)]))
        arr=np.array(losses)
        rows.append(dict(m=m,n=n,risk=arr.mean(0).tolist(),se=(arr.std(0,ddof=1)/32).tolist()))
    return dict(runs=1024,eta=eta,sigma=sigma,columns=["list","fixed","bsc"],rows=rows)

def simulate():
    return dict(seeds=SEEDS,numpy=np.__version__,scipy=scipy.__version__,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                slopes=slopes(),retention=schedules(),fixation=phases(),goodhart=goodhart(),
                protocols=protocols(),signs=crossover(),grid=grid_checks())

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-write",action="store_true",help="compare in-memory replay to frozen bytes")
    args=parser.parse_args()
    path=ROOT/"evidence/rsi_sim_results.json"
    buf=(json.dumps(simulate(),indent=2,allow_nan=False)+"\n").encode()
    if not args.no_write: path.write_bytes(buf)
    raw=path.read_bytes()
    if buf!=raw: raise RuntimeError("simulation byte mismatch")
    print(path.relative_to(ROOT),raw.splitlines()[0],len(raw),hashlib.sha256(raw).hexdigest())
    for x in json.loads(raw)["retention"]["rows"]:
        z=x["checkpoints"][-1]
        print(x["r"],x["rule"],np.round(z["per_H"],3),z["median_share"])
