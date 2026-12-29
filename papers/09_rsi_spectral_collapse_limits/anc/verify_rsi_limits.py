#!/usr/bin/env python3
"""Finite checks, independent enumerations, paper table builder and regression controls."""
import os
import sys
sys.dont_write_bytecode=True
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
def lookup(public, original):
    path = ROOT / public
    return path if path.is_file() else ROOT / original

TEX = lookup("rsi_spectral_collapse_theory.tex", "theory/rsi_spectral_collapse_theory.tex")
DATA = lookup("anc/rsi_sim_results.json", "evidence/rsi_sim_results.json")
SIM = lookup("anc/sim_rsi_phase_transitions.py", "code/sim_rsi_phase_transitions.py")
OUT = ROOT / ("anc/rsi_certificate.json" if (ROOT / "anc").is_dir() else "evidence/rsi_certificate.json")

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
    g=d["R1"]
    require((g["paths"],g["steps"])==(96,48),"QR grid size")
    for x in cells(g,("n","r"),it.product((20,50,200),(4,8,16))):
        n,r=x["n"],x["r"]
        df=[(n-i)/2 for i in range(r)]
        mu=float(sum(mp.digamma(j)-mp.log(n/2) for j in df))
        var=float(sum(mp.polygamma(1,j) for j in df))
        a=array(x["logdet_rates"],(96,),"QR paths")
        # Descriptive only: no terminal factors in R1. Markov + union bound:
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
    g=d["R2"]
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
    g=d["archive"]
    require(g["runs"]==100000 and g["columns"]==["AND","threshold","half_k_plus_one","shared_AND","first_pass"],"batch count/columns")
    keys=[(p,e,B,j/4) for p,e in CUTOFF for B in (16,256,4096,65536) for j in range(1,4)]
    out=[]
    for row,(p,e,B,b) in zip(cells(g,("p","e","B","beta"),keys),keys):
        k,t,exact=budget(B,round(4*b),p,e)
        require((row["k"],row["threshold"])==(k,t),"maximizing integer")
        near([row["q"],row["rho"]],[B**-b,log(p)/log(e)],"protocol design")
        for field,x in zip(("optimum","majority"),exact):
            probability(row[field],x,"protocol "+field)
        c=counts(row["observed"],(5,),100000,"archive protocols")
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

def shells(d):
    g=d["R3"]
    require([g[k] for k in ("a","sigma","active","g","G","runs_per_seed")]==[1,.55,8,6,8,1000],"shell design")
    require(g["columns"]==["forced","tied"]+["P%d"%i for i in range(6,49,6)],"decision set")
    out=[]
    for row in cells(g,("n","h","eta"),it.product((48,96),range(4),(0.,.1,.25,.4))):
        L,h,e=row["n"]//48,row["h"],row["eta"]
        b=e+(1-2*e)*norm.cdf(-1/.55)
        z=np.array([a for a in it.product([-1,1],repeat=6) if abs(sum(a))==6-2*h])
        y=np.array(list(it.product([-1,1],repeat=6*L)))
        distance=(6*L-y@np.tile(z,(1,L)).T)//2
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
             [b,A,C,D,48*C/A,48*D/A],"shell roots",1e-8)
        for field in ("theory","empirical","seed_mse","se","paired_se"):
            v=np.asarray(row[field])
            require(np.isfinite(v).all() and np.all((0<=v)&(v<=4)),"shell loss/SE range")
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
        near(row["empirical"],s.mean(0),"shell average")
        near(row["se"],s.std(0,ddof=1)/sqrt(8000),"task SE")
        pair=s[:,:2,None]-s[:,None,2:]
        near(row["paired_gap"],pair.mean(0),"paired gap")
        near(row["paired_se"],pair.std(0,ddof=1)/sqrt(8000),"paired SE")
        require(np.all(abs(s.mean(0)-theory)<6*np.array(row["se"])+8/8000),"shell MC")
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

def controls(d):
    # Fail individually, without a blanket digest check concealing which fields matter.
    neutral=d["R2"]["rows"][2]
    spectral=d["archive"]["spectral"]["rows"][0]
    obs=d["archive"]["rows"][0]["observed"]
    mutations=[
        # name, block, validator, row, field, substitution, required rejection
        ("root","R3",shells,0,"break_even_P",999,"shell roots"),
        ("best k","archive",budgets,0,"k",999,"maximizing integer"),
        ("fixation","R2",chains,0,"fixation",.5,"eventual fixation"),
        ("opportunity","spectral",budgets,0,"mean",[1,1,1],"opportunity means"),
        ("omitted shell","R3",shells,-1,None,None,"cell grid ('n', 'h', 'eta')"),
        ("risk","R3",shells,0,"theory",[.5]+d["R3"]["rows"][0]["theory"][1:],"raw sign enumeration"),
        ("parity","R2",chains,0,"raw_parity_examples",[],"parity replay"),
        ("paired uncertainty","R3",shells,0,"paired_se",[],"paired SE"),
        ("pooled neutral seeds","R2",chains,2,"seed_rates",[neutral["empirical_T"]]*8,
         "binary seeds integer counts /5000"),
        ("ninth opportunity seed","spectral",budgets,0,"fraction_R_above_one_by_seed",
         spectral["fraction_R_above_one_by_seed"]+[spectral["mean"]],"opportunity seeds shape (8, 3)"),
        ("duplicated archive row","archive",budgets,0,"observed",[obs,obs],"archive protocols shape (5,)")]
    rejected={}
    for name,block,test,index,col,val,expected in mutations:
        key="archive" if block=="spectral" else block
        c={key:deepcopy(d[key])}
        rows=(c[key]["spectral"] if block=="spectral" else c[key])["rows"]
        if col is None:rows.pop(index)
        else:rows[index][col]=val
        try:test(c)
        except ValueError as exc:
            require(str(exc)==expected,"wrong rejection for "+name+": "+str(exc))
            rejected[name]=str(exc)
        else:raise RuntimeError("accepted mutation: "+name)
    require(len(rejected)==11,"control count")
    return rejected

def tables(d):
    def table(header,rows):
        out=[r"\begin{center}\small\begin{tabular}{"+("r"*(1+header.count("&")))+"}",
             r"\toprule "+header+r"\\ \midrule"]
        out.extend(" & ".join(map(str,row))+r"\\" for row in rows)
        return "\n".join(out+[r"\bottomrule\end{tabular}\end{center}"])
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
    for r in d["archive"]["rows"]:
        if r["B"]==65536 and r["e"]==.64:
            s.append([r["beta"],r["k"],"%.5f"%r["optimum"],"%.5f"%r["observed"][0],
                      "%.6f"%r["majority"],"%.5f"%r["observed"][1],"%.5f"%r["observed"][4]])
    yield "budget",table(r"$\beta$&$k$&AND&MC&threshold&MC&first MC",s)
    s=[]
    for r in d["goodhart"]["rows"]:
        s.append([r["case"]]+["%.5f"%r["population"][t][0] for t in [1,3,40]]+
                  ["%.5f"%r["proxy"][-1]]+["%.5f"%v for v in r["fixation_mc"][:2]])
    yield "feedback",table(r"case&$q_1$&$q_3$&$q_{40}$&$Z_{40}$&true fix.&hack fix.",s)
    s=[]
    for r in d["R3"]["rows"]:
        if r["n"]==48 and (r["h"],r["eta"]) in [(0,.1),(0,.25),(0,.4),(1,.1),(1,.4),(2,.1)]:
            s.append([r["h"],r["eta"]]+["%.4f/%.4f"%(r["theory"][i],r["empirical"][i])
                    for i in [0,1,5,9]]+["%.2f"%r["break_even_P"]])
    yield "shell",table(r"$h$&$\eta$&forced&tied&$P=24$&$P=48$&$P^*$",s)
    yield "grid",table(r"$n$&$m$&list&histogram&noiseless flips",
                       [[r["n"],r["m"]]+["%.4g"%x for x in r["risk"]] for r in d["grid"]["rows"]])

def main():
    if not __debug__:raise SystemExit("optimized Python disabled: use a normal interpreter")
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--tables",action="store_true",help="regenerate TeX blocks before compiling")
    mode.add_argument("--no-write",action="store_true",help="check frozen files without writing")
    args=ap.parse_args()
    d=json.loads(DATA.read_bytes())
    require(d["seeds"]==SEEDS and d["revision"]=="R2","frozen R2 design")
    diagnostics=matrix(d)
    fix=chains(d)
    ref=budgets(d)
    risks=shells(d)
    require([sum(r["forced"]==s for r in risks) for s in ["negative","sub-grid","grid-range"]]==[21,1,10],"forced root counts")
    require(30 not in risks[5]["tied_wins"] and 30 in risks[7]["tied_wins"],"reversed tied switch")
    require(36 in risks[2]["forced_wins"] and d["R3"]["rows"][2]["paired_gap"][0][5]>0,"near tie reversal")
    grids(d)
    derivative=monotonicity()
    bad=controls(d)
    print("negative controls rejected: %d/11"%len(bad),bad)
    require(d["source_sha256"]==sha(SIM),"simulator source")
    print("three-type fixation",fix)
    print("max equalizer spread",max(r["equalizer_range"] for r in risks))
    print("maximum compensated QR z",max(r["qr_max_abs_z"] for r in diagnostics))
    src=TEX.read_text()
    blind=ROOT/"blind/paper.tex"
    public = TEX.parent == ROOT and Path(__file__).resolve().parent == ROOT / "anc"
    omit_blind = public and not blind.exists()
    blind_src = None if args.tables or omit_blind else blind.read_text()
    blind_files = [] if omit_blind else [blind, blind.with_suffix(".pdf")]
    for key,value in tables(d):
        a,b="% BEGIN "+key+"\n","% END "+key
        require(src.count(a)==src.count(b)==1,key+" delimiters")
        if blind_src is not None:
            require(blind_src.count(a)==blind_src.count(b)==1 and a+value+"\n"+b in blind_src,"blind table "+key)
        src=src.split(a)[0]+a+value+"\n"+b+src.split(b)[1]
    if args.tables:
        TEX.write_text(src)
        require(TEX.read_text()==src,"TeX readback")
        print(TEX,TEX.read_bytes().splitlines()[0],TEX.stat().st_size,sha(TEX))
        return
    require(TEX.read_text()==src,"stale tables")
    report=dict(revision="R3",scope="finite checks on frozen R2 data, not proof certification",
                descriptive_only={"R1.median_log_condition":"sanity bound only; terminal factors absent",
                                  "retention.volume_residual":"nonzero range check only; row volumes absent"},
                protocol_columns=d["archive"]["columns"],
                sources={str(p.relative_to(ROOT)):sha(p) for p in
                         [SIM,Path(__file__).resolve(),DATA,TEX,TEX.with_suffix(".pdf")] + blind_files},
                matrix=diagnostics,three_type_absorption=fix,protocol_reference=ref,shell=risks,
                exact_monotonicity=derivative,rejected=bad,passed=True)
    buf=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    if not args.no_write:OUT.write_bytes(buf)
    require(OUT.read_bytes()==buf,"certificate byte comparison")
    print(OUT,OUT.read_bytes().splitlines()[0],len(buf),sha(OUT))

if __name__=="__main__": main()
