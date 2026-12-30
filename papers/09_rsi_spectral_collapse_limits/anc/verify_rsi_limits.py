#!/usr/bin/env python3
"""Finite checks, independent enumerations, paper table replay and regression controls."""
import os
import sys
sys.dont_write_bytecode=True
os.environ["CUDA_VISIBLE_DEVICES"]=""
for var in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse,hashlib,itertools as it,json,math
from copy import deepcopy
from pathlib import Path
from math import comb,exp,log,sqrt
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.special import log_ndtr
from scipy.stats import norm
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"evidence/rsi_sim_results.json"
TEX=ROOT/"blind/paper.tex"
SIM=ROOT/"code/sim_rsi_phase_transitions.py"
OUT=ROOT/"evidence/rsi_certificate.json"
SEEDS=[137,239,349,461,577,683,797,907]
# Literal integers reproduce the frozen design, including 601 (not 600).
CUTOFF={(.8,.64):730,(.8,.4):601,(.7,.61):655}
mp.mp.dps=60
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok,label):
    if not ok: raise ValueError(label)

def near(a,b,label,tol=1e-10):
    a,b=np.asarray(a),np.asarray(b)
    require(a.shape==b.shape and np.isfinite(a).all() and np.allclose(a,b,atol=tol,rtol=1e-10),label)

def cells(block,keys,expected):
    rows=block["rows"]
    require([tuple(r[k] for k in keys) for r in rows]==list(expected),"cell grid "+str(keys))
    return rows

def array(values,shape,label):
    x=np.asarray(values)
    require(x.shape==shape,label+" shape "+str(shape))
    require(x.dtype.kind in "iuf" and np.isfinite(x).all(),label+" finite numbers")
    return x

def counts(values,shape,n,label,simplex=False):
    x=array(values,shape,label)
    require(all(type(v) in (int,float) for v in np.asarray(values,dtype=object).flat),label+" numeric proportions")
    require(np.all((0<=x)&(x<=1)),label+" range")
    c=np.rint(x*n).astype(np.int64)
    require(np.array_equal(x,c/n),label+" integer counts /"+str(n))
    if simplex:require(np.all(c.sum(axis=-1)==n),label+" simplex")
    return c

def pooled(values,c,n,label):
    # The stored mean is a floating reduction, not necessarily total / (8*n) bit for bit.
    x=array(values,(3,),label)
    require(np.array_equal(x,(c/n).mean(0)) and np.array_equal(np.rint(x*(8*n)),c.sum(0)),label)

def mc(c,p,n):
    p=array(p,c.shape,"MC reference")
    require(np.all((0<=p)&(p<=1)),"MC reference range")
    require(np.all(abs(c-n*p)<=6*np.sqrt(n*p*(1-p))+8),"MC probability")

def probability(value,ref,label,*,horizon=False):
    """Check the small tail in log units; a rounded endpoint is not an absolute tolerance."""
    x=float(array(value,(),label))
    r=float(ref)
    require(0<=x<=1 and math.isfinite(r),label)
    if horizon:
        # Forward iteration can overshoot one by roundoff. Its complement is
        # checked separately in the other two coordinates of the same row.
        require(abs(x-r)<1e-11,label)
    if r==0 or (r==1 and not horizon):
        require(x==r,label)
    elif r<=.5 or horizon:
        require(x>0 and r>0 and abs(log(x)-log(r))<1e-9,label)
    else:
        require(x<1 and r<1 and abs(math.log1p(-x)-math.log1p(-r))<=1e-9+2e-15/(1-r),label)

def population(values,ref,label):
    ref=np.asarray(ref)
    x=array(values,ref.shape,label)
    positive=ref>0
    require(np.all((0<=x)&(x<=1)) and np.array_equal(x>0,positive),label)
    require(np.all(abs(np.log(x[positive])-np.log(ref[positive]))<1e-9),label)

def matrix(d):
    delta=[]
    g=d["slopes"]
    require((g["paths"],g["steps"])==(96,48),"QR grid size")
    for x in cells(g,("n","r"),it.product((20,50,200),(4,8,16))):
        n,r=x["n"],x["r"]
        df=[(n-i)/2 for i in range(r)]
        mu=float(sum(mp.digamma(j)-mp.log(n/2) for j in df))
        var=float(sum(mp.polygamma(1,j) for j in df))
        a=array(x["logdet_rates"],(96,),"QR paths")
        # Descriptive only: no terminal factors in slopes. Markov + union bound:
        # P(any trace > 1e10*r) <= 96e-10; log cond <= r log trace - log det.
        med=float(array(x["median_log_condition"],(),"condition median"))
        require(0<med<=r*log(1e10*r)-48*np.median(a),"condition median sanity")
        near([x[k] for k in ("theory","variance","mean","se")],
             [mu,var,np.mean(a),np.std(a,ddof=1)/sqrt(96)],"log determinant")
        require(abs(x["mean"]-mu)<6*sqrt(var/(96*48)),"volume path average")
    g=d["retention"]
    require(g["paths"]==96,"matrix count")
    cases=dict(square=160,growing=16384,adaptive=384,pool=1024,log=1024,log2=1024)
    for x in cells(g,("r","rule"),it.product((4,8),cases)):
        r,k=x["r"],x["rule"]
        require([z["t"] for z in x["checkpoints"]]==[cases[k]//4,cases[k]],"matrix times")
        for z in x["checkpoints"]:
            t=z["t"]
            i=np.arange(1,t+1)
            L,D,C,H,B=[np.asarray(z[u]) for u in ("logs","qr","compensator","H","branch")]
            require(L.shape==D.shape==C.shape==(96,r) and H.shape==B.shape==(96,),"matrix dimensions")
            require(np.all(B==np.rint(B)) and (k=="adaptive" or not B.any()),"branch counts")
            if k=="adaptive":
                h=B*.55**2/r+(t-B)/(r+3)
                require(0<B.mean()<t and np.all((B>=1)&(B<=t)),"predictable switch")
            elif k in ("square","growing"):
                n=np.full(t,r) if k=="square" else 256+(i-1)//64
                h=sum(1/n)
                target=np.zeros(r)
                for size,freq in zip(*np.unique(n,return_counts=True)):
                    target+=freq*np.array([float(mp.digamma((int(size)-j)/2)-mp.log(int(size)/2)) for j in range(r)])
                near(C,np.tile(target,(96,1)),"exact replacement compensators")
            else:
                a=1/(1+i) if k=="pool" else (i*(1+np.log(i))**(1 if k=="log" else 2))**(-.5)
                h=sum(a*a)/r
            if k not in ("square","growing"):
                # QR pivot <= column norm; log(1+x) <= x before centering.
                require(np.all(C<=0),"mixed compensator sign")
                # Conservative outlier screen, not a distributional guarantee.
                residual=D-C
                dev=abs(residual-np.median(residual,axis=0))
                require(np.all(dev<=32*np.median(dev,axis=0)),"mixed QR path MAD")
            near(H,np.broadcast_to(h,(96,)),"path energies")
            near(L.sum(1),D.sum(1),"volume",1e-7)
            # Frozen residuals are nonzero; the row-volume factors are not stored.
            require(np.all(np.diff(L)<=0) and 0<z["volume_residual"]<1e-6,"ordered SVD")
            per=L/H[:,None]
            near(per.mean(0),z["per_H"],"all ordered slopes")
            near(per.std(0,ddof=1)/sqrt(96),z["se_H"],"all slope SE")
            near((L/t).mean(0),z["per_t"],"time slopes")
            near(np.median(1/np.exp(L-L[:,:1]).sum(1)),z["median_share"],"top share")
            near(log(z["min_eigenvalue"]),L[:,-1].min(),"min SPD")
            zmax=float(np.max(abs((D-C).mean(0))*sqrt(96)/(D-C).std(0,ddof=1)))
            require(zmax<6,"QR compensated paths")
            if t==cases[k] and k in ("square","growing","adaptive"):
                require(z["median_share"]>.99,"shape")
                if k=="growing":require(max(abs(per.mean(0)+np.arange(1,r+1)))<.4,"small steps")
            delta.append(dict(r=r,rule=k,t=t,qr_max_abs_z=zmax,mean_compensator=C.mean(0).tolist(),
                              mean_log_eigenvalues=L.mean(0).tolist(),mean_QR=D.mean(0).tolist(),
                              ordered_minus_drift=(L-C).mean(0).tolist()))
    return delta

@lru_cache(None)
def wf(n,c):
    f=[c*i/(n+(c-1)*i) for i in range(n+1)]
    return np.array([[comb(n,j)*u**j*(1-u)**(n-j) for j in range(n+1)] for u in f])

@lru_cache(None)
def absorb(n,c):
    W=wf(n,c)
    x=np.eye(n+1)[n]
    for _ in range(6000):
        y=W@x
        if max(abs(y-x))<2e-15:return y
        x=y
    raise ArithmeticError("fixation iteration")

@lru_cache(None)
def root(n,i):
    low,high=.01,10.
    for _ in range(45):
        c=(low+high)/2
        if absorb(n,c)[i]>.95:high=c
        else:low=c
    return high

def parity(seed,n,i,p,e):
    rng=np.random.default_rng([seed,4,n,i,int(100*p),int(100*e)])
    trace=[i]
    draws=0
    while 0<i<n and len(trace)<=240:
        accepted=[]
        while len(accepted)<n:
            bits=rng.integers(2,size=(4*n,63),dtype=np.int8)
            odd=rng.random(4*n)>=i/n
            last=np.bitwise_xor.reduce(bits,axis=1)^odd
            strings=np.column_stack([bits,last])
            valid=np.bitwise_xor.reduce(strings,axis=1)==0
            ok=rng.random(4*n)<np.where(valid,p,e)
            accepted.extend(valid[ok])
            draws+=4*n
        i=int(np.count_nonzero(accepted[:n]))
        trace.append(i)
    return dict(trace=trace,proposals_including_unused_tail=draws)

def chains(d):
    g=d["fixation"]
    require((g["runs_per_seed"],g["T"])==(5000,240) and g["columns"]==["true","bad_or_zero_support","live"],"binary counts")
    require(g["no_acceptance"]=="freeze","zero support convention")
    keys=[(24,6,.8,.2),(24,6,.2,.8),(24,6,.5,.5),(8,1,.6,.4),
          (24,3,.6,.4),(24,0,1.,0.),(24,1,1.,0.)]
    for row,(n,i,p,e) in zip(cells(g,("N","i","p","e"),keys),keys):
        W=wf(n,p/e) if e else np.eye(n+1)[[0]+[n]*n]
        y=np.eye(n+1)[i]
        for _ in range(240):y=y@W
        probability(row["fixation"],absorb(n,p/e)[i] if e else float(i>0),"eventual fixation")
        target=np.array([y[-1],y[0],y[1:n].sum()])
        for x,v in zip(array(row["theoretical_T"],(3,),"horizon"),target):
            probability(x,v,"horizon",horizon=True)
        c=counts(row["seed_rates"],(8,3),5000,"binary seeds",simplex=True)
        pooled(row["empirical_T"],c,5000,"binary aggregation /40000")
        require(np.all(c[:,target==0]==0),"unsupported binary outcome")
        mc(c.sum(0),target/target.sum(),40000)
        if i: near(row["ratio_for_95pct_fixation"],root(n,i),"fixation inversion")
        require(row["raw_parity_examples"]==[parity(s,n,i,p,e) for s in SEEDS],"parity replay")
        population(row["population"],[i*p**t/(i*p**t+(n-i)*e**t) if i else 0. for t in range(21)],"population")
    near(absorb(4,2)[1],7661488/9962011,"N4")
    P=sp.Matrix([[comb(4,j)*(2*i)**j*(4-i)**(4-j)/sp.Integer(4+i)**4
                  for j in range(5)] for i in range(5)])
    sol=(sp.eye(3)-P[1:4,1:4]).inv()*P[1:4,4]
    require(sol[0]==sp.Rational(7661488,9962011),"rational fixation")
    g=d["goodhart"]
    require(g["N"]==12 and g["runs"]==40000,"Goodhart sizes")
    require(g["order"]==["truth","hack","bad"],"Goodhart order")
    states=np.array([(i,j,12-i-j) for i in range(13) for j in range(13-i)])
    vertices=[np.where(states[:,i]==12)[0].item() for i in range(3)]
    transient=np.flatnonzero(states.max(1)<12)
    coef=np.array([comb(12,i)*comb(12-i,j) for i,j,k in states])
    result={}
    for row in cells(g,("case",),[("escape",),("hack",),("blind",)]):
        name=row["case"]
        f=np.array([0,.01,.99] if name=="blind" else [.5,.01,.49])
        w=np.array([.75,1,.1] if name=="hack" else [.95,.8,.1])
        near(row["initial"],f,"types")
        near(row["weights"],w,"fitness")
        a=f*w**np.arange(41)[:,None]
        a/=a.sum(1)[:,None]
        population(row["population"],a,"Goodhart formula")
        near(row["proxy"],a@w,"proxy")
        def trans(x):
            v=x*w
            return coef*((v/v.sum())**states).prod(1)
        W=np.array([trans(x) for x in states])
        sol=np.zeros((len(states),3));sol[vertices]=np.eye(3)
        sol[transient]=np.linalg.solve(np.eye(len(transient))-W[np.ix_(transient,transient)],W[np.ix_(transient,vertices)])
        prob=trans(f)@sol
        c=counts(row["fixation_mc"],(3,),40000,"Goodhart fixation",simplex=True)
        require(np.all(c[f==0]==0),"unsupported Goodhart type")
        mc(c,prob,40000)
        result[name]=prob.tolist()
    return result

@lru_cache(None)
def budget(B,j,p0,e0):
    p,e=mp.mpf(str(p0)),mp.mpf(str(e0))
    q=mp.power(B,-j/4)
    def prob(k):
        u,v=q*p**k,(1-q)*e**k
        return (1-v)**B-(1-v-u)**B
    s,k=max((prob(i),i) for i in range(1,151))
    require(B*q*p**151<s,"integer tail")
    u,v=q*p**k,(1-q)*e**k
    t=CUTOFF[p0,e0]
    def tail(x):return mp.betainc(t,1001-t,0,x,regularized=True)
    l,h=q*tail(p),(1-q)*tail(e)
    maj=(1-h)**B-(1-h-l)**B
    het=((1-v)*(1-v*e))**(B//2)-((1-u-v)*(1-u*p-v*e))**(B//2)
    thin=(1-(1-u-v)**B)*u/(u+v)
    exact=[s,maj,het,prob(1),thin]
    require(all(0<x<1 for x in exact),"interior protocol probabilities")
    return k,t,exact

def budgets(d):
    g=d["protocols"]
    require(g["runs"]==100000 and g["columns"]==["AND","threshold","half_k_plus_one","shared_AND","first_pass"],"batch count/columns")
    keys=[(p,e,B,j/4) for p,e in CUTOFF for B in (16,256,4096,65536) for j in range(1,4)]
    out=[]
    for row,(p,e,B,b) in zip(cells(g,("p","e","B","beta"),keys),keys):
        k,t,exact=budget(B,round(4*b),p,e)
        require((row["k"],row["threshold"])==(k,t),"maximizing integer")
        near([row["q"],row["rho"]],[B**-b,log(p)/log(e)],"protocol design")
        for field,x in zip(("optimum","majority"),exact):
            probability(row[field],x,"protocol "+field)
        c=counts(row["observed"],(5,),100000,"batch protocols")
        # Both rules see the same survivor counts in each simulated batch.
        require(c[4] >= c[0], "paired first-pass dominance")
        ref=list(map(float,exact))
        mc(c,ref,100000)
        # Preserve the small tail even where binary64 prints an endpoint.
        sat={name:({"log_p":float(mp.log(x))} if v==0 else {"log_failure":float(mp.log1p(-x))})
             for name,x,v in zip(g["columns"],exact,ref) if v in (0,1)}
        out.append(dict(key=[p,e,B,b],probabilities=ref,saturated_binary64=sat))
    g=g["spectral"]
    gamma=float(mp.log(10)-mp.digamma(10))
    near(g["gamma"],gamma,"direction")
    require((g["n"],g["h"],g["times"],g["paths_per_seed"])==(20,1,[32,128,512],1000),"opportunities design")
    rows=cells(g,("b_over_gamma",),[(.5,),(1.,),(1.5,)])
    require(g["diagnostic"]=="continuous log budget only, not observed clean batches","opportunity diagnostic")
    observed=[counts(r["fraction_R_above_one_by_seed"],(8,3),1000,"opportunity seeds") for r in rows]
    for r,c in zip(rows,observed):
        pooled(r["mean"],c,1000,"opportunity means")
    for i,s in enumerate(SEEDS):
        V=np.log(np.random.default_rng([s,7]).chisquare(20,(1000,512))/20).cumsum(1)[:,[31,127,511]]
        q=log_ndtr(-np.exp(-V/2))
        for j,c in enumerate(observed,1):
            hit=2*q-np.log1p(-np.exp(q)) > -np.exp(np.array(g["times"])*gamma*j/2)
            require(np.array_equal(c[i],hit.sum(0)),"opportunity paths")
    return out

def sign_checks(d):
    g=d["signs"]
    require([g[k] for k in ("a","sigma","active","g","G","runs_per_seed")]==[1,.55,8,6,8,1000],"sign design")
    require(g["columns"]==["forced","tied"]+["P%d"%i for i in range(6,49,6)],"decision set")
    out=[]
    for row in cells(g,("n","h","eta"),it.product((48,96),range(4),(0.,.1,.25,.4))):
        L,h,e=row["n"]//48,row["h"],row["eta"]
        b=e+(1-2*e)*norm.cdf(-1/.55)
        z=np.array([a for a in it.product([-1,1],repeat=6) if abs(sum(a))==6-2*h])
        y=np.array(list(it.product([-1,1],repeat=6*L)))
        distance=(6*L-y @ np.tile(z,(1,L)).T)//2
        W=b**distance*(1-b)**(6*L-distance)
        m=W@z/W.sum(1)[:,None]
        avg=m.mean(1)
        sign=np.where(abs(avg)<1e-12,0,np.sign(avg))
        losses=[2-2*sign[:,None]*z.mean(1),1+avg[:,None]**2-2*avg[:,None]*z.mean(1),
                ((m[:,None,:]-z)**2).mean(2)]
        cond=np.stack([(W*x).sum(0) for x in losses])
        require(np.ptp(cond,axis=1).max()<1e-10,"equalizer per truth")
        D,C,A=1-cond.mean(1)
        theory=np.r_[1-D,1-C,1-A*np.arange(1,9)/8]
        near([row[k] for k in ("bit_error","A","C","D","break_even_P","forced_root")],
             [b,A,C,D,48*C/A,48*D/A],"sign roots",1e-8)
        for field in ("theory","empirical","seed_mse","se","paired_se"):
            v=np.asarray(row[field])
            require(np.isfinite(v).all() and np.all((0<=v)&(v<=4)),"sign loss/SE range")
        near(row["theory"],theory,"raw sign enumeration")
        # Fresh reconstruction of sample losses from raw readings, via bit patterns.
        reps=[]; nt=0
        for seed in SEEDS:
            rng=np.random.default_rng([seed,8,L,h,round(e*100)])
            truth=z[rng.integers(len(z),size=(1000,8))]
            obs=truth[...,None]*np.where(rng.random((*truth.shape,L))<e,-1,1)
            bits=obs+.55*rng.normal(size=obs.shape)>0
            idx=bits.swapaxes(-2,-1).reshape(1000,8,-1)@(2**np.arange(6*L-1,-1,-1))
            ties=sign[idx]==0;nt+=int(ties.sum())
            choice=np.where(ties,rng.choice([-1,1],size=idx.shape),sign[idx])
            free=((truth-m[idx])**2).mean(2)
            reps.append(np.column_stack([((truth-choice[...,None])**2).mean((1,2)),
                        ((truth-avg[idx,None])**2).mean((1,2)),
                        1+(free-1).cumsum(1)/8]))
        s=np.vstack(reps)
        require(row["tie_count"]==nt,"fair tie count")
        near(row["seed_mse"],np.mean(reps,axis=1),"raw fair tie simulation")
        near(row["empirical"],s.mean(0),"sign average")
        near(row["se"],s.std(0,ddof=1)/sqrt(8000),"task SE")
        pair=s[:,:2,None]-s[:,None,2:]
        near(row["paired_gap"],pair.mean(0),"paired gap")
        near(row["paired_se"],pair.std(0,ddof=1)/sqrt(8000),"paired SE")
        require(np.all(abs(s.mean(0)-theory)<6*np.array(row["se"])+8/8000),"sign MC")
        def mark(gain):
            return "zero" if abs(gain)<1e-12 else "negative" if gain<0 else "sub-grid" if gain*8<A else "grid-range"
        out.append(dict(key=[6*L*8,h,e],worst_conditional=cond.max(1).tolist(),
                        equalizer_range=float(np.ptp(cond,axis=1).max()),
                        forced=mark(D),tied=mark(C),
                        forced_wins=[j*6 for j in range(1,9) if 8*D>j*A+1e-11],
                        tied_wins=[j*6 for j in range(1,9) if 8*C>j*A+1e-11]))
    return out

def monotonicity():
    x=sp.Symbol("x")
    Z=[a for a in it.product([-1,1],repeat=6) if abs(sum(a))==4]
    A=C=0
    for i in range(7):
        y=[1]*i+[-1]*(6-i)
        w=[(1+x)**sum(u==v for u,v in zip(a,y)) for a in Z]
        m=[sum(v*t for v,t in zip(vs,w)) for vs in zip(*Z)]
        t=comb(6,i)/sum(w)
        A+=t*sum(v*v for v in m)/6
        C+=t*(sum(m)/6)**2
    p,q=sp.fraction(sp.cancel(C/A))
    coeff=lambda z:list(map(int,reversed(sp.Poly(z,x).all_coeffs())))
    require(coeff(p)==[64,256,544,736,664,400,160,40,4] and coeff(q)==[84,336,724,996,924,580,250,70,9],"h1 polynomial")
    num=coeff(p*q.diff(x)-q*p.diff(x))
    require(min(num)>=0 and max(num)>0,"strict reversed derivative")
    return dict(numerator=coeff(p),denominator=coeff(q),negative_derivative_numerator=num)

def grid_moments(n,m,f,bias,a,cut):
    """Replay only the small grid loss vectors, independently of the ReLU fit."""
    rng=np.random.default_rng([831,m])
    batches=[]
    for _ in range(16):
        flips=rng.random((64,n))<.2
        sign=1.-2*flips
        noise=.35*rng.standard_normal(flips.shape)
        # The penalized three-word decision has boundaries at +/-cut.
        score=(a*sign+noise).mean(1)/.6
        book=a*a*((score<cut)+3*(score < -cut))
        # Pythagoras: projection bias + squared block means of centered errors.
        err=((sign-.6)*f+noise).reshape(64,m,-1).mean(2)/.6
        hist=bias+(err*err).mean(1)
        cube=(.4**2+2.4*flips.mean(1))/(8*n)**2
        batches.append(np.column_stack((book,hist,cube)))
    loss=np.vstack(batches)
    return loss.mean(0),loss.std(0,ddof=1)/32

def grids(d):
    g=d["grid"]
    require((g["runs"],g["eta"],g["sigma"])==(1024,.2,.35),"grid design")
    require(g["columns"]==["list","fixed","bsc"],"grid columns")
    for row in cells(g,("m","n"),[(4,64),(8,512),(16,4096)]):
        n,m=row["n"],row["m"]
        risk,se=[array(row[k],(3,),"grid "+k) for k in ("risk","se")]
        require(np.all(risk>=0) and np.all(se>0),"grid risk/SE range")
        f=.25+.5*(np.arange(n)+.5)/n
        bias=f.reshape(m,-1).var(1).mean()
        var=(.35**2+.64*f**2).mean()/.36
        a=6/sqrt(n)
        cut=(a*a+8*(1+.35**2)*log(2)/(.36*n))/(2*a)
        i=np.arange(n+1)
        from scipy.stats import binom
        w=binom.pmf(i,n,.2)
        mu=a*(1-2*i/n)/.6
        sd=.35/(.6*sqrt(n))
        code=w@(a*a*(norm.cdf((cut-mu)/sd)+3*norm.cdf((-cut-mu)/sd)))
        target=np.array([code,bias+var*m/n,.64/(8*n)**2])
        mean,stderr=grid_moments(n,m,f,bias,a,cut)
        require(np.allclose(se,stderr,atol=0,rtol=1e-11),"grid SE replay")
        require(np.allclose(risk,mean,atol=0,rtol=1e-11),"grid risk replay")
        require(np.all(abs(risk-target)<=6*stderr+np.array([8*a*a/1024,0,0])),"list/histogram/flip risk")
    for d0 in (1,2,3):
        for l in (1,2,4,8):
            walk=[()]
            for axis in range(d0):
                walk=[(i,)+v for i in range(l) for v in (walk if i%2==0 else walk[::-1])]
            m=l**d0
            require(len(set(walk))==m and all(sum(abs(x-y) for x,y in zip(a,b))==1
                    for a,b in zip(walk,walk[1:])),"adjacent traversal")
            levels=np.rint(np.sin(np.array(walk)[:,0]/l)*l).astype(int)
            width=3+int(math.log2(m))
            bits=format(levels[0]+l,"0%db"%width)+"".join(format(j+2,"03b") for j in np.diff(levels))
            decoded=[int(bits[:width],2)-l]
            for i in range(width,len(bits),3):decoded.append(decoded[-1]+int(bits[i:i+3],2)-2)
            require(len(bits)<=4*m and np.array_equal(decoded,levels),"differential round trip")


# Finite challenges. Deliberately separate generators from identities.
from scipy.special import digamma, gammaln, polygamma, logsumexp
from scipy.integrate import quad

GRID=.25*2.**(-np.arange(13))
PENALTY=np.log(6*(np.arange(13)+1)*(np.arange(13)+2)/.05)

def bands2(center,cost):
    """Log-minor centers (...,3) in order 11,22,det; cost (...,3,13)."""
    radius=np.min((PENALTY+cost)/GRID,axis=-1)
    lo,hi=center-radius,center+radius
    tl=np.logaddexp(lo[...,0],lo[...,1])
    th=np.logaddexp(hi[...,0],hi[...,1])
    lower=np.stack((tl-log(2),lo[...,2]-th),axis=-1)
    upper=np.stack((th,hi[...,2]-tl+log(2)),axis=-1)
    # For two axes logit(P) equals the log-eigenvalue gap. Never round via a logistic.
    return lower,upper,lower[...,0]-upper[...,1],upper[...,0]-lower[...,1]

def share_exit(gap,low,high):
    return (gap<low)|(gap>high)

def gaussian_cgf(n):
    a=np.array([n,n-1])[:,None]/2
    mean=digamma(a[:,0])-log(n/2)
    def signed(z):
        return np.cumsum(gammaln(a+z)-gammaln(a)-z*digamma(a),axis=0)
    cost=np.maximum(signed(GRID),signed(-GRID))
    require(np.all(cost>=0) and np.all(cost<=GRID**2/2*np.cumsum(polygamma(1,a-GRID),axis=0)+1e-13),
            "gamma cgf curvature")
    return np.cumsum(mean)[[0,0,1]],cost[[0,0,1]]

def check_gaussian():
    # Direct quadrature versus partial-gain mgf bound (k=1), including n=2.
    def trial(n,a,z):
        shape=n/2
        def density(y):
            return exp(shape*log(shape)+(shape-1)*log(y)-shape*y-math.lgamma(shape))
        def integ(f):
            return quad(lambda y:f(math.log1p(a*(y-1)))*density(y),0,np.inf,epsabs=2e-11)[0]
        mu=integ(lambda x:x)
        def second(s):
            fx=exp(math.lgamma(shape+s)-math.lgamma(shape)-s*log(shape))
            fy=exp(-s-shape*math.log1p(-s/shape))
            return (fx*((digamma(shape+s)-log(shape))**2+polygamma(1,shape+s))+
                    fy*((s/(shape-s))**2+shape/(shape-s)**2))
        bound=.5*(a*z)**2*(second(a*z)+second(-a*z))
        for sign in [-1,1]:
            actual=log(integ(lambda x:exp(sign*z*(x-mu))))
            require(-1e-11<actual<=bound+1e-10,"partial-gain mgf")
    for n,a in it.product([2,6],[.05,.55,.975]):trial(n,a,.25)
    rng=np.random.default_rng(4101)
    R=np.tile(np.diag([2.,.5]),(192,1,1))
    center=np.tile(np.log([4.,.25,1.]),(192,1))
    cost=np.zeros((192,3,len(GRID)))
    # Log odds 79, 80 and 81 all map to one at binary64 precision.
    require(share_exit(80.,78.,79.) and share_exit(79.,80.,81.) and
            not share_exit(80.,80.,80.),"share log-odds endpoints")
    ordered=np.zeros(192,dtype=bool)
    shares=np.zeros_like(ordered)
    choices=np.zeros(192,dtype=int)
    nontrivial=0
    span=0.
    cgf={n:gaussian_cgf(n) for n in (2,6)}
    for t in range(1,513):
        small=abs(R[:,0,0])<1
        choices+=small
        for n,mask in [(2,small),(6,~small)]:
            if not mask.any():continue
            G=rng.normal(size=(int(mask.sum()),n,2))/sqrt(n)
            R[mask]=np.linalg.qr(G,mode='r')@R[mask]
            drift,psi=cgf[n]
            center[mask]+=drift
            cost[mask]+=psi
        L,U,low,high=bands2(center,cost)
        eig=2*np.log(np.linalg.svd(R,compute_uv=False))
        gap=eig[:,0]-eig[:,1]
        near(eig.sum(1),2*np.log(np.abs(R.diagonal(axis1=1,axis2=2))).sum(1),"triangular determinant")
        require(np.all(U>L) and np.all(high>=low),"ordered band orientation")
        outside=((eig<L)|(eig>U)).any(1)
        missed=share_exit(gap,low,high)
        require(not np.any(missed & ~outside),"ordered bands imply share coverage")
        ordered|=outside
        shares|=missed
        nontrivial+=int((low>0).sum())
        span=max(span,float(gap.max()))
    crossed=ordered|shares
    require(crossed.sum()<24,"band coverage stress")
    require(choices.min()<choices.max() and nontrivial>0,"adaptive bands nonvacuous")
    return dict(paths=len(R),horizon=t,exits=int(crossed.sum()),
                ordered_exits=int(ordered.sum()),share_exits=int(shares.sum()),
                informative_share_steps=nontrivial,
                small_steps=[int(choices.min()),int(choices.max())],max_log_span=span,quadratures=12)

def angular_ratio(z,theta):
    return sqrt(1-z*z)/(1+z*np.cos(theta))

def plane_and_rank():
    # Two orthogonal integrations: conditional area ratio, then normalized traceless moment.
    for z in [0,.1,.5,.9,.999]:
        mean=quad(lambda a:angular_ratio(z,a),0,np.pi,epsabs=1e-12)[0]/np.pi
        defect=1-quad(lambda a:sqrt(angular_ratio(z,a)),0,np.pi)[0]/np.pi
        near(mean,1.,"planar martingale")
        require(defect>=z*z/384-1e-12,"angular defect")
        angles=2*np.pi*np.arange(96)/96
        off=z*np.sin(angles)
        near(np.mean(off**2),2*z**2/4,"traceless identity")
    # Exact expectations for every principal minor in three bounded kernels.
    y=sp.symbols("y",positive=True)
    outcomes=[sp.Rational(1,2),sp.Rational(3,2)]
    ranks=[]
    for diag in [(y,y,y),(y,1,1),(1,1,1)]:
        surviving=[]
        for k in [1,2,3]:
            for subset in it.combinations(diag,k):
                det=sp.prod(map(sp.sympify,subset))
                mean=sum(det.subs(y,w)**sp.Rational(1,2*k) for w in outcomes)/2
                require((mean==1)==(y not in subset),"rank fractional moment")
                if mean==1:surviving.append(k)
        ranks.append(max(surviving,default=0))
    require(ranks==[0,2,3],"rank clock")
    return dict(ranks=ranks,planar_gaps=5)

def correlated_matrix():
    C=np.eye(3)/6+np.ones((3,3))/18
    return C/C.trace()

def correlated():
    C=correlated_matrix()
    Z=np.array(list(it.product([-1.,1.],repeat=6))).reshape(-1,3,2)
    W=Z.transpose(0,2,1)@C@Z
    near(W.mean(0),np.eye(2),"correlated isotropy")
    d=float((C@C).trace())
    near(d,3/8,"effective energy")
    # Off-diagonal sample mixing makes the variance floor strictly positive.
    floor=2*(d-np.sum(C.diagonal()**2))
    require(floor>0,"correlated variance floor")
    for theta in np.arange(17)*np.pi/17:
        v=np.array([np.cos(theta),np.sin(theta)])
        y=v@W@v
        near(y.var(),2*d-2*(v**4).sum()*np.sum(C.diagonal()**2),"fourth moment identity")
    rng=np.random.default_rng(4102)
    S=np.array([[3.,.4],[.4,.7]])
    center=np.log([S[0,0],S[1,1],np.linalg.det(S)])
    cost=np.zeros((3,len(GRID)))
    spread=[]
    for step in range(48):
        a=.45 if S[0,0]>1 else .15
        R=np.linalg.cholesky(S).T
        A=(1-a)*np.eye(2)+a*W
        batch=R.T@A@R
        L=np.log(np.column_stack((batch[:,0,0]/S[0,0],batch[:,1,1]/S[1,1],
                                  np.linalg.det(batch)/np.linalg.det(S))))
        F=R/np.linalg.norm(R,axis=0)
        near(L[:,:2],np.log((F.T@A@F).diagonal(axis1=1,axis2=2)),"moving compression")
        near(L[:,2],np.linalg.slogdet(A)[1],"compressed determinant")
        center+=L.mean(0)
        spread.append(abs(L.mean(0)[0]-L.mean(0)[1]))
        xi=(L-L.mean(0))[:,:,None]*GRID
        cost+=np.maximum(logsumexp(xi,axis=0),logsumexp(-xi,axis=0))-log(64)
        lower,upper,lo,hi=bands2(center,cost)
        S=batch[rng.integers(64)]
        logs=np.log(np.linalg.eigvalsh(S)[::-1])
        require(np.all((lower<=logs)&(logs<=upper)) and not share_exit(logs[0]-logs[1],lo,hi),
                "noninvariant spectrum")
    require(max(spread)>1e-5,"directional center separation")
    # Spherical non-Gaussian Z=s*g, s^2=1/2,3/2. Wick moments of g.
    fourth=(.5**2+1.5**2)/2
    nu,tau=(3*fourth-1)/2,fourth
    for k in range(1,6):
        # E||zz'-I||_F^2 = E||z||^4 - k.
        near(k*(k+2)*fourth-k,k*(2*nu+(k-1)*tau),"radial drift")
    for n in [2,7,63]:
        C=.8*np.eye(n)/n+.2*np.ones((n,n))/n
        near(np.trace(C@C),.04+.96/n,"correlation floor")
    return dict(arrays=len(W),d=d,variance_floor=float(floor),center_gap=float(max(spread)),
                radial_slope=[-nu,-nu-tau],steps=step+1)

X0=np.array([.5,.01,.25,.24])
W4=np.array([.75,1.,.10,.85])
RHO=np.array([.25,.5,.5,.75])

def mix_step(x,w,a):
    return x*(1-a+a*w/(x@w))

def critical(c,rho):
    return 2*(c[0]-rho*c)/(1-rho)

def log_frontier(logB,logq,logf,rho):
    return logB+logq[...,None]-rho*(logB+logf)

def selection():
    from fractions import Fraction as Q
    rises=[]
    for schedule in ["half","adaptive","freeze"]:
        x=X0.copy()
        w=list(map(lambda v:Q(str(v)),W4))
        ref=list(map(lambda v:Q(str(v)),X0))
        signs=[]
        for t in range(11):
            a=Q(1,2) if schedule=="half" else (Q(t<2,4) if schedule=="freeze"
                    else (Q(1,3) if x[0]>.55 else Q(3,4)))
            z=sum(i*j for i,j in zip(w,ref))
            turn=sum(ref[j]*(w[j]-w[0]) for j in range(1,4))
            ref=[v+a*(v*u/z-v) for v,u in zip(ref,w)]
            new=mix_step(x,W4,float(a))
            near(new,list(map(float,ref)),"partial refit")
            near((new-x)@W4,float(a)*np.sum(x*(W4-x@W4)**2)/(x@W4),"proxy variance")
            if a:
                signs.append(int(np.sign(new[0]-x[0])))
                require(signs[-1]==int(turn<0)-int(turn>0),"false mean turn")
            if schedule=="half" and t==2:near([new[0],new@W4],[.587830,.758595],"partial peak",5.1e-7)
            x=new
        require(signs==sorted(signs,reverse=True),"one turn")
        rises.append(signs.count(1))
    require(rises[0]==3 and rises[-1]==2,"turn schedule")
    bc=critical(1-W4,RHO)
    near(bc,[.5,1.,-.8,1.1],"critical constants")
    return dict(rises=rises,critical=bc.tolist(),perfect=.5)

def audit_design(u,v):
    return np.prod(1-v)-np.prod(1-u-v)

def persistent():
    B,q,p=6,.2,.5
    f=np.array([.1,.3,.4])
    rates=np.array([.25,.125,.0625])
    rho=log(p)/np.log(rates)
    R=B*q/(B*f)**rho
    best=0.
    # Outcomes: discarded, surviving true, surviving false. Only rows with max=1 contribute.
    outcomes=np.array(list(it.product(range(3),repeat=B)))
    good=outcomes[(outcomes.max(1)==1)]
    for j,counts_ in enumerate(it.combinations_with_replacement(range(1,5),B),1):
        k=np.array(counts_)
        u=q*p**k
        false=f*rates**k[:,None]
        v=false.sum(1)
        mass=np.column_stack((1-u-v,u,v))
        brute=mass[np.arange(B),good].prod(1).sum()
        success=audit_design(u,v)
        near(success,brute,"persistent product")
        F=false.sum(0)
        require(np.all(u.sum()<=R*F**rho+1e-14),"classwise Jensen")
        if k[0]==k[-1]:near(np.repeat(u.sum(),3),R*F**rho,"common equality")
        require(success<=math.e*u.sum()*exp(-F.sum()) and 1-success>=max(1-exp(-F.sum()),exp(-2*u.sum())),
                "purity converse")
        best=max(best,success)
    for power in [12,24,48,96]:
        B=2**power
        q=B**(-.25)
        f=np.array([B**(-.75),1-q-B**(-.75)])
        rho=np.array([.5,.25])
        R=B*q/(B*f)**rho
        D=(np.log(2+R)/R)**(1/rho)
        require(R.argmin()==1 and D.argmax()==0,"separate bottlenecks")
        # First common crossing, both the success and large-R failure designs.
        for cap in [1.,D.max()]:
            rates=p**(1/rho)
            k=max(1,int(np.ceil(np.max(np.log(cap/(B*f))/np.log(rates)))))
            F=B*f*rates**k
            require(np.all(F<=cap*(1+1e-12)) and np.any(F>=rates*cap*(1-1e-12)),"crossing")
            near(R*F**rho,np.repeat(B*q*p**k,2),"common crossing")
    require(j==84,"heterogeneous assignments")
    return dict(designs=j,outcomes=len(outcomes),best=float(best),crossings=8)

def coupled():
    from decimal import Decimal,localcontext,ROUND_CEILING
    c=1-W4
    loss=np.zeros(4)
    last=np.log(X0)
    steps=np.arange(1,4097)
    gains=1/np.sqrt(steps)
    times=[64,1024,4096]
    policies={}
    for t,a in enumerate(gains,1):
        # Positive masses are tracked in log units past binary64 underflow.
        logx=last+np.log1p(a*(W4/np.exp(logsumexp(last+np.log(W4)))-1))
        previous=last+loss
        loss-=np.log1p(-a*c)
        require(np.all(logx+loss>=previous-1e-11) and abs(logsumexp(logx))<1e-10,"population correction")
        if t in times:
            with localcontext() as ctx:
                ctx.prec=70
                B=int((Decimal("1.3")*Decimal(t).sqrt()).exp().to_integral_value(rounding=ROUND_CEILING))
            policies[t]=(B,logx.copy(),loss.copy())
        last=logx
    result=[]
    for n in [2,3,6]:
        rng=np.random.default_rng([4103,n])
        Y=rng.chisquare(n,(512,4096))/n
        ratios=np.log1p(gains*(Y-1))
        V=ratios.cumsum(1)[:,np.array(times)-1]
        require(abs(V[:,-1].mean()+log(4096)/n)<2.5 and .3<V[:,-1].var()/(2*log(4096)/n)<3.,
                "critical directional scale")
        row=[]
        for t,v in zip(times,V.T):
            B,logx,loss=policies[t]
            G=log_ndtr(-np.exp(-v/2))
            logf=np.tile(logx,(len(G),1))
            logf[:,0]+=np.log1p(-np.exp(G))
            value=log_frontier(log(B),logx[0]+G,logf,RHO)
            direct=(1-RHO)*log(B)+logx[0]+G[:,None]-RHO*logf
            near(value,direct,"joint margin sign")
            approx=(1-RHO)*log(B)-loss[0]+RHO*loss+G[:,None]
            require(np.max(abs(value-approx))<20,"bounded correction")
            row.append(int((value.min(1)>0).sum()))
        result.append([n]+row)
    require(all(0<=k<=512 for row in result for k in row[1:]),"margin denominators")
    # Gaussian tails cannot be inferred from a sub-Gaussian upper bound.
    require(norm.sf(2)>0 and 2>sqrt(3),"bounded tail obstruction")
    return result


def clock_checks():
    """Deterministic tests of the estimates used to cross limiting regimes."""
    # Partial Gaussian drift and variance, computed by integration, not simulated paths.
    ratios=[]
    for n in (2,3,6):
        k=n/2
        def density(y):
            return exp(k*log(k)+(k-1)*log(y)-k*y-math.lgamma(k))
        a=.005
        def moment(j):
            return quad(lambda y:math.log1p(a*(y-1))**j*density(y),0,np.inf,epsabs=1e-14)[0]
        mean=moment(1)
        var=moment(2)-mean*mean
        require(abs(n*mean/a**2+1)<.02 and abs(n*var/a**2-2)<.04,"directional leading coefficients")
        ratios.append([n,mean/a**2,var/a**2])
    # A deterministic stream: false classes retain their identities. Compare the
    # exact log probabilities to their bounded-error versions and finite brackets.
    rho=RHO
    c=1-W4
    prev=np.log(X0)
    loss=np.zeros(4)
    bound=-log(X0[1])*W4.max()/W4.min()**2
    active=set()
    trials=0
    for t in range(1,513):
        a=1/sqrt(t)
        before=prev+loss
        prev=prev+np.log1p(a*(W4/exp(logsumexp(prev+np.log(W4)))-1))
        loss-=np.log1p(-a*c)
        require(np.all(prev+loss>=before-1e-12) and np.max(prev+loss-np.log(X0))<=bound,"type cost correction")
        if t not in (1,4,32,128,512):continue
        for logV in (-5.,-1.,3.):
            g=log_ndtr(-np.exp(-.5*(logV+np.array([-.5,0,.5]))))
            f=np.tile(prev,(3,1))
            f[:,0]+=np.log1p(-np.exp(g))
            exact=(loss[0]-rho*loss-g[1])/(1-rho)
            active.add(int(exact.argmax()))
            for offset in (-2,0,2):
                lb=exact.max()+offset
                M=(1-rho)*lb-loss[0]+rho*loss+g[1]
                r=log_frontier(lb,prev[0]+g,f,rho)
                require(np.all(np.diff(r,axis=0)>=-1e-12),"directional budget bracket")
                near(M,(1-rho)*(lb-exact),"schedule displacement")
                require(abs(M.min())<=abs(offset)+1e-10 and abs(M.min())>=(1-rho.max())*abs(offset)-1e-10,
                        "critical displacement scale")
                require(np.all(abs(M-r[1])<=bound*2+10),"exact margin correction")
                trials+=1
    # Harmonic loss with bounded remainder; n=2 is the unique balance in r>=2.
    require(np.max(abs(loss-2*c*sqrt(t)-.5*c*c*log(t)))<4,"second selection order")
    require([sp.sign(sp.Rational(1,n)-sp.Rational(1,2)) for n in (2,3,6)]==[0,-1,-1],
            "intermittency balance")
    # Direct no-hit and stream products at finite horizons.
    for j in (1,2):
        x=np.arange(2,1002,dtype=float)**(-j)
        no_more=np.cumprod(1-x)
        expected=1/np.arange(2,1002) if j==1 else np.arange(3,1003)/(2*np.arange(2,1002))
        near(no_more,expected,"conditional failure iteration")
    # A single calibrated cutoff protects every persistent false type.
    p=.5
    e=p**(1/rho)
    tau=(p+max(e))/2
    def KL(v):return tau*log(tau/v)+(1-tau)*math.log((1-tau)/(1-v))
    for n in (17,64,200):
        cut=math.ceil(tau*n)
        for v in [p,*e]:
            err=sum(comb(n,j)*v**j*(1-v)**(n-j) for j in range(n+1) if (j<cut)==(v==p))
            require(0<err<=exp(-n*KL(v)),"persistent threshold tail")
    return dict(directional_coefficients=ratios,brackets=trials,active=sorted(active),stream_products=2,
                threshold_tails=15)


def challenge():
    return dict(rank_shape=plane_and_rank(),gaussian=check_gaussian(),correlated=correlated(),
                turning=selection(),purity=persistent(),margin_counts=coupled(),clocks=clock_checks())

def replay_simulator():
    import subprocess
    subprocess.run([sys.executable,"-B",str(SIM),"--no-write"],check=True)


def production_mutations():
    """Invoke the real no-write entry point, one corrupt input or production formula per run."""
    from unittest.mock import patch
    import contextlib,io
    base=json.loads(DATA.read_bytes())
    raw=DATA.read_bytes()
    load=json.loads
    cases=[
        ("sign root",("signs","rows",0,"break_even_P"),999,"sign roots"),
        ("protocols k",("protocols","rows",0,"k"),999,"maximizing integer"),
        ("fixation",("fixation","rows",0,"fixation"),.5,"eventual fixation"),
        ("opportunity",("protocols","spectral","rows",0,"mean"),[1]*3,"opportunity means"),
        ("sign grid",("signs","rows"),base["signs"]["rows"][:-1],"cell grid ('n', 'h', 'eta')"),
        ("risk",("signs","rows",0,"theory",0),.5,"raw sign enumeration"),
        ("parity",("fixation","rows",0,"raw_parity_examples"),[],"parity replay"),
        ("paired uncertainty",("signs","rows",0,"paired_se"),[],"paired SE"),
        ("pooled",("fixation","rows",2,"seed_rates"),[base["fixation"]["rows"][2]["empirical_T"]]*8,
         "binary seeds integer counts /5000"),
        ("ninth",("protocols","spectral","rows",0,"fraction_R_above_one_by_seed"),
         base["protocols"]["spectral"]["rows"][0]["fraction_R_above_one_by_seed"]+
         [base["protocols"]["spectral"]["rows"][0]["mean"]],"opportunity seeds shape (8, 3)"),
        ("broadcast",("protocols","rows",0,"observed"),[base["protocols"]["rows"][0]["observed"]]*2,
         "batch protocols shape (5,)"),
        ("paired first-pass",("protocols","rows",21,"observed",4),.99999,"paired first-pass dominance"),
        ("Goodhart count",("goodhart","rows",1,"fixation_mc",0),.873401,"Goodhart fixation integer counts /40000"),
        ("Goodhart order",("goodhart","order"),["hack","truth","bad"],"Goodhart order"),
        ("freeze",("fixation","no_acceptance"),"retry","zero support convention"),
        ("saturated positive",("fixation","rows",1,"fixation"),0.,"eventual fixation")]
    def inject(path,value):
        def parse(buf,*args,**kwargs):
            parsed=load(buf,*args,**kwargs)
            if buf==raw:
                x=parsed
                for part in path[:-1]:x=x[part]
                x[path[-1]]=value
            return parsed
        return patch.object(json,"loads",parse)
    def wrong_bands(c,psi):
        low,high,l,h=good_bands(c,psi)
        return high,low,l,h
    good_bands=bands2
    def wrong_psi(n):
        mean,cost=good_psi(n)
        return -mean,cost
    good_psi=gaussian_cgf
    def alter(name,fn):return patch.dict(globals(),{name:fn})
    probes=[(name,inject(path,val),target) for name,path,val,target in cases]
    probes.extend([
        ("area denominator",alter("angular_ratio",lambda z,a:sqrt(1-z*z)),"planar martingale"),
        ("band direction",alter("bands2",wrong_bands),"ordered band orientation"),
        ("miss upper share",alter("share_exit",lambda gap,lo,hi:gap<lo),"share log-odds endpoints"),
        ("drift sign",alter("gaussian_cgf",wrong_psi),"band coverage stress"),
        ("ignore correlation",alter("correlated_matrix",lambda:np.eye(3)/3),"effective energy"),
        ("replace mixture",alter("mix_step",lambda x,w,a:x*w/(x@w)),"partial refit"),
        ("critical sign",alter("critical",lambda c,r:2*(c[0]+r*c)/(1-r)),"critical constants"),
        ("discard no-hit",alter("audit_design",lambda u,v:np.prod(1-v)),"persistent product"),
        ("mass sign",alter("log_frontier",lambda b,q,f,r:b+q[:,None]-r*(b-f)),"joint margin sign")])
    for name,ctx,expected in probes:
        with patch.object(sys,"argv",[__file__,"--check"]),ctx,contextlib.redirect_stdout(io.StringIO()):
            try:main()
            except ValueError as exc:
                require(str(exc)==expected,"wrong production rejection "+name+": "+str(exc))
            else:raise RuntimeError("survived: "+name)
        print("REJECT",name,"=>",expected,flush=True)
    print("Full entry-point mutations rejected:",len(probes))


def controls(d):
    # Fail individually, without a blanket digest check concealing which fields matter.
    neutral=d["fixation"]["rows"][2]
    spectral=d["protocols"]["spectral"]["rows"][0]
    obs=d["protocols"]["rows"][0]["observed"]
    mutations=[
        # name, block, validator, row, field, substitution, required rejection
        ("root","signs",sign_checks,0,"break_even_P",999,"sign roots"),
        ("paired first-pass","protocols",budgets,21,"observed",
         d["protocols"]["rows"][21]["observed"][:4]+[.99999],"paired first-pass dominance"),
        ("best k","protocols",budgets,0,"k",999,"maximizing integer"),
        ("fixation","fixation",chains,0,"fixation",.5,"eventual fixation"),
        ("opportunity","spectral",budgets,0,"mean",[1,1,1],"opportunity means"),
        ("omitted sign","signs",sign_checks,-1,None,None,"cell grid ('n', 'h', 'eta')"),
        ("risk","signs",sign_checks,0,"theory",[.5]+d["signs"]["rows"][0]["theory"][1:],"raw sign enumeration"),
        ("parity","fixation",chains,0,"raw_parity_examples",[],"parity replay"),
        ("paired uncertainty","signs",sign_checks,0,"paired_se",[],"paired SE"),
        ("pooled neutral seeds","fixation",chains,2,"seed_rates",[neutral["empirical_T"]]*8,
         "binary seeds integer counts /5000"),
        ("ninth opportunity seed","spectral",budgets,0,"fraction_R_above_one_by_seed",
         spectral["fraction_R_above_one_by_seed"]+[spectral["mean"]],"opportunity seeds shape (8, 3)"),
        ("duplicated protocols row","protocols",budgets,0,"observed",[obs,obs],"batch protocols shape (5,)")]
    rejected={}
    for name,block,test,index,col,val,expected in mutations:
        key="protocols" if block=="spectral" else block
        c={key:deepcopy(d[key])}
        rows=(c[key]["spectral"] if block=="spectral" else c[key])["rows"]
        if col is None:rows.pop(index)
        else:rows[index][col]=val
        try:test(c)
        except ValueError as exc:
            require(str(exc)==expected,"wrong rejection for "+name+": "+str(exc))
            rejected[name]=str(exc)
        else:raise RuntimeError("accepted mutation: "+name)
    require(len(rejected)==12,"control count")
    return rejected

def table(header,rows):
    out=[r"\begin{center}\small\begin{tabular}{"+("r"*(1+header.count("&")))+"}",
         r"\toprule "+header+r"\\ \midrule"]
    out.extend(" & ".join(map(str,row))+r"\\" for row in rows)
    return "\n".join(out+[r"\bottomrule\end{tabular}\end{center}"])

def tables(d,extra):
    yield "coupled",table(r"$n$&$t=64$&$t=1024$&$t=4096$",extra["margin_counts"])
    s=[]
    for r in d["retention"]["rows"]:
        z=r["checkpoints"][-1]
        s.append([r["r"],r["rule"],z["t"],"%.3f"%np.mean(z["H"]),"%.5f"%z["median_share"],
                  "%.3f"%z["per_H"][0],"%.3f"%z["per_H"][-1]])
    yield "matrix",table(r"$r$&rule&$T$&mean $H_T$&median share&first&last",s)
    s=[]
    for r in d["retention"]["rows"]:
        if r["rule"]=="growing":
            z=r["checkpoints"][-1]
            s.append([r["r"],"rate"]+["%.3f"%v for v in z["per_H"]]+[""]*(8-r["r"]))
            s.append([r["r"],"SE"]+["%.3f"%v for v in z["se_H"]]+[""]*(8-r["r"]))
    yield "ordered",table("$r$&stat&1&2&3&4&5&6&7&8",s)
    s=[]
    for r in d["protocols"]["rows"]:
        if r["B"]==65536 and r["e"]==.64:
            s.append([r["beta"],r["k"],"%.5f"%r["optimum"],"%.5f"%r["observed"][0],
                      "%.6f"%r["majority"],"%.5f"%r["observed"][1],"%.5f"%r["observed"][4]])
    yield "budget",table(r"$\beta$&$k$&AND&MC&threshold&MC&first MC",s)
    s=[]
    for r in d["goodhart"]["rows"]:
        s.append([r["case"]]+["%.5f"%r["population"][t][0] for t in [1,3,40]]+
                  ["%.5f"%r["proxy"][-1]]+["%.5f"%v for v in r["fixation_mc"][:2]])
    yield "feedback",table(r"case&$x_{T,1}$&$x_{T,3}$&$x_{T,40}$&$Z_{40}$&true fix.&hack fix.",s)


def check_paper(d,extra):
    src=TEX.read_bytes().decode("ascii")
    require(src.startswith("\\ifx\\XeTeXversion\\undefined\\pdfoutput=1\\fi\n"),"portable source")
    keys=[]
    for key,value in tables(d,extra):
        a,b="% BEGIN "+key+"\n","% END "+key
        require(src.count(a)==src.count(b)==1 and a+value+"\n"+b in src,"paper table "+key)
        keys.append(key)
    require(sorted(keys)==["budget","coupled","feedback","matrix","ordered"],"five distinct tables")
    g=extra["gaussian"]
    require(r"band is \textbf{%d} of 192"%g["exits"] in src,"coverage transcription")
    require(f'{g["informative_share_steps"]:,} of 98,304' in src,"informative share steps")
    require(f'{g["ordered_exits"]} ordered exits and {g["share_exits"]} share exits' in src,
            "separate exit counts")
    print("Table blocks:",", ".join(keys))


def main():
    if not __debug__:raise SystemExit("optimized Python disabled: use a normal interpreter")
    ap=argparse.ArgumentParser(description="Replay finite checks and compare the frozen certificate.")
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--check","--no-write",action="store_true",help="read-only byte comparison (default)")
    mode.add_argument("--write",action="store_true",help="explicitly regenerate the certificate")
    mode.add_argument("--mutations",action="store_true",help="production injections, no disk writes")
    mode.add_argument("--sim-replay",action="store_true",help="one-thread simulator byte replay")
    args=ap.parse_args()
    if args.mutations:return production_mutations()
    if args.sim_replay:return replay_simulator()
    inputs=[TEX,Path(__file__).resolve(),SIM,DATA]
    for p in inputs+([] if args.write else [OUT]):
        require(p.is_file() and p.resolve()==p,"expected regular input: "+str(p.relative_to(ROOT)))
    d=json.loads(DATA.read_bytes())
    require(d["seeds"]==SEEDS,"frozen seeds")
    diagnostics=matrix(d)
    extra=challenge()
    print("challenges",extra,flush=True)
    fix=chains(d)
    ref=budgets(d)
    risks=sign_checks(d)
    require([sum(r["forced"]==s for r in risks) for s in ["negative","sub-grid","grid-range"]]==[21,1,10],"forced root counts")
    require(30 not in risks[5]["tied_wins"] and 30 in risks[7]["tied_wins"],"reversed tied switch")
    require(36 in risks[2]["forced_wins"] and d["signs"]["rows"][2]["paired_gap"][0][5]>0,"near tie reversal")
    grids(d)
    derivative=monotonicity()
    bad=controls(d)
    print("negative controls rejected: %d/12"%len(bad),bad)
    require(d["source_sha256"]==sha(SIM),"simulator source")
    print("three-type fixation",fix)
    print("max equalizer spread",max(r["equalizer_range"] for r in risks))
    print("maximum compensated QR z",max(r["qr_max_abs_z"] for r in diagnostics))
    check_paper(d,extra)
    report=dict(scope="finite challenges and simulation summaries, not proof certification",
                challenges=extra,
                descriptive_only={"slopes.median_log_condition":"sanity bound only; terminal factors absent",
                                  "retention.volume_residual":"range check only; row volumes absent"},
                protocol_columns=d["protocols"]["columns"],
                sources={str(p.relative_to(ROOT)):sha(p) for p in inputs},
                matrix=diagnostics,three_type_absorption=fix,protocol_reference=ref,signs=risks,
                exact_monotonicity=derivative,rejected=bad,passed=True)
    buf=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    if args.write:
        require(not OUT.is_symlink() and OUT.parent.resolve()==OUT.parent,"output location")
        OUT.write_bytes(buf)
    raw=OUT.read_bytes()
    require(raw==buf,"certificate byte comparison")
    print(OUT.relative_to(ROOT),raw.splitlines()[0],len(raw),sha(OUT))

if __name__=="__main__": main()
