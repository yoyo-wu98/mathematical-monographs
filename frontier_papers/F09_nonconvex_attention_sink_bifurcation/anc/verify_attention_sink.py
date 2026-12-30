#!/usr/bin/env python3
"""Single-threaded, deterministic tests. No GPU/MPS framework is imported."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = ""
import argparse
import ast
import inspect
import hashlib
import json
import math as m
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
# Resolve the submission as a unit, never search the working directory.
FLAT = (HERE / "paper.tex").is_file()
TEX = HERE / "paper.tex" if FLAT else HERE.parent / "blind" / "paper.tex"
OUT = (HERE if FLAT else HERE.parent / "evidence") / "attention_sink_certificate.json"
SEED = 931249
NS = (128, 2048, 32768)
EPS = 1e-8

def require(ok, label):
    if not ok:
        raise AssertionError(label)

def close(x, y, tol, label):
    require(abs(x-y) <= tol, label)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def bisect(f, lo, hi):
    require(f(lo)*f(hi) <= 0, "root not bracketed")
    left = f(lo) < 0
    for _ in range(75):
        mid = (lo+hi)/2
        if (f(mid) < 0) == left:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2

def edge(a, c):
    return a / m.cosh(2.0*a/c)**2

def raw(x, a, c):
    return 2*a*x if c is None else c*m.tanh(2*a*x/c)

def phase(a, c):
    b = a if c is None else edge(a,c)
    x = min(1., a) if c is None else (
        1. if b >= 1 else bisect(lambda v: edge(a,c/v) - v if v else a,0.,1.))
    F = 1-x*x+raw(x,a,c)
    return dict(b=b, x=x, F=F, H=1-x*x, max_exponent=F-raw(1,a,c),
                ipr=max(0,1-1/b) if b else 0.)

def fold():
    y = bisect(lambda x: 2*x*m.tanh(x)-1,0,2)
    c = 2*m.cosh(y)**2/y
    a = c*y/2
    am = bisect(lambda v:edge(v,6)-1,0,3*y)
    ap = bisect(lambda v:edge(v,6)-1,3*y,20)
    close(edge(a,c),1,1e-13,"edge tangency")
    close(edge(am,6),1,1e-13,"first crossing")
    close(edge(ap,6),1,1e-13,"second crossing")
    require(edge(2.,6)>1>edge(5.,6),"re-entry")
    return dict(y=y,c=c,a=a,roots_c6=[am,ap])

def cap_mass(n,C):
    return 1/(1+n*m.exp(-2.0*C))

def cap_test():
    for n in NS:
        C = m.log(n)/2
        close(cap_mass(n,C),.5,1e-14,"cap threshold")
        for v in (.2,2,60):
            w=1/(1+n*m.exp(-2*C*m.tanh(v)))
            require(w <= cap_mass(n,C)+1e-15,"cap inequality")
    return {str(n):[cap_mass(n,f*m.log(n)) for f in (.4,.5,.6)] for n in NS}

def pd_moment(b,r):
    return m.gamma(r-1/b)/(m.gamma(r)*m.gamma(1-1/b))

def sticks(gen):
    # GEM(1/2,0) independent size-biased factors; charge all residual to one atom
    # for the upper moment bound. Sampling does not use the REM implementation.
    k=24000
    rem=np.ones(k)
    peak=np.zeros(k)
    sums={r:np.zeros(k) for r in (2,3,4)}
    for j in range(1,257):
        v=gen.beta(.5,j*.5,size=k)
        p=v*rem
        peak=np.maximum(peak,p)
        for r in sums:
            sums[r] += p**r
        rem *= 1-v
    out={"draws":k,"breaks":256}
    for r in sums:
        lo=sums[r].mean()
        hi=lo+(rem**r).mean()
        target=pd_moment(2,r)
        require(lo-.018<target<hi+.018,"GEM moment")
        out["P"+str(r)]=[lo,hi,target]
    p=(peak>.5).mean()
    close(p,2/m.pi,.018,"GEM peak")
    out["top_gt_half"]=[p,(np.maximum(peak,rem)>.5).mean(),2/m.pi]
    return out

def rounded_integral(n,a,h=1/512,c=None):
    # Nearest bins in *transformed* logits. Invert each half-bin edge;
    # outside the open tanh range the extended inverse is infinite.
    L=m.log(n)
    R=a*m.sqrt(2*L)
    C=None if c is None else c*L
    J=m.ceil((9*R if C is None else C*m.tanh(9*R/C))/h)
    j=np.arange(-J,J+1)
    def cdf(t):
        if C is None:
            return ndtr(t/R)
        inv=np.copysign(np.inf,t)
        valid=abs(t)<C
        inv[valid]=C*np.arctanh(t[valid]/C)
        return ndtr(inv/R)
    # Reflect the right half to avoid subtracting CDFs close to one.
    pmf=cdf((.5-abs(j))*h)-cdf((-.5-abs(j))*h)
    require(np.isfinite(pmf).all() and pmf.min()>=-1e-15,"bin probabilities")
    np.maximum(pmf,0,out=pmf)
    residual=1-pmf.sum()  # includes floating summation error
    require(abs(residual)<1e-12 and j[J]==0,"bin residual")
    pmf[J] += residual
    require(pmf.min()>=0 and abs(pmf.sum()-1)<1e-14,"normalized bins")
    start=-J-m.ceil((m.log(n)+22)/h)
    stop=J+m.ceil(5/h)
    z=np.exp(np.arange(start-J,stop+J+1)*h)
    D=1<<(len(z)+len(pmf)-2).bit_length()
    kern=np.fft.rfft(pmf[::-1],D)
    def conv(x):
        return np.fft.irfft(np.fft.rfft(x,D)*kern,D)[2*J:2*J+stop-start+1]
    lap=np.maximum(0,1-conv(-np.expm1(-z)))**(n-1)
    return [n*h*np.dot(lap,conv(z**r*np.exp(-z)))/m.gamma(r) for r in (2,3)]

def rem(gen,fold_data):
    rows=[]
    specs=[(.6,None),(1.,None),(2.,None),(2.,6.),(5.,6.),
           (fold_data["a"],fold_data["c"])]
    for n in NS:
        L=m.log(n)
        count=1024
        acc=[[] for _ in specs]
        for _ in range(count//32):
            X=gen.standard_normal((32,n))
            for i,(a,c) in enumerate(specs):
                s=a*m.sqrt(2*L)*X
                if c is not None:
                    s=c*L*np.tanh(s/(c*L))
                mx=s.max(axis=1)
                u=np.exp(s-mx[:,None])
                S=u.sum(axis=1)
                w=u/S[:,None]
                H=np.log(S)+mx-(s*w).sum(axis=1)
                z0=mx+np.log(S)-L*raw(1,a,c)
                # A deterministic probe with feature rho*sqrt(2 log n).
                gap=mx+np.log(S)-L*raw(1.25,a,c)
                acc[i].append(np.stack([H/L,1/S,(w*w).sum(axis=1),
                    (w*w*w).sum(axis=1),1/(1+np.exp(gap)),H/m.sqrt(L),
                    np.exp(z0),m.sqrt(4*m.pi*L)/S],axis=1))
        for (a,c),batches in zip(specs,acc):
            y=np.concatenate(batches)
            mu=y.mean(axis=0)
            se=y.std(axis=0,ddof=1)/m.sqrt(count)
            require(np.all(y[:,2]<=y[:,1]+1e-14) and np.all(y[:,2]+1e-14>=y[:,1]**2),
                    "participation inequalities")
            info=dict(n=n,a=a,c=c,rows=count,limits=phase(a,c),mean=mu,
                      se=se,median=np.median(y,axis=0))
            quad=rounded_integral(n,a,c=c)
            coarse=rounded_integral(n,a,1/256,c)
            for r in (2,3):
                close(quad[r-2],coarse[r-2],.003,"mesh refinement")
                close(mu[r],quad[r-2],.003+5*se[r],"finite row moments")
            info.update(finite_P23=quad,coarse_P23=coarse)
            rows.append(info)
    return dict(columns="H/L,max,P2,P3,probe1.25,H/sqrtL,Z/exp(L*f1),sqrt4piL*max",
                data=rows)

def check_table(doc):
    # Format from the serialized values, not a previously rounded display.
    rows=[r for r in doc["REM"]["data"] if r["n"]==32768]
    fold=doc["fold"]
    specs=[(.6,None),(1,None),(2,None),(2,6),(5,6),(fold["a"],fold["c"])]
    require([(r["a"],r["c"]) for r in rows]==specs,"table profiles")
    labels=[r"0.6,\infty",r"1,\infty",r"2,\infty","2,6","5,6","a_0,c_0"]
    expected=[]
    for label,row in zip(labels,rows):
        vals=(row["mean"][0],row["mean"][2],row["se"][2],
              row["finite_P23"][0],row["limits"]["ipr"])
        h,p,se,finite,limit=(format(x,".4f").removeprefix("0") for x in vals)
        expected.append(f"$({label})$ & {h} & {p} ({se}) & {finite} & {limit}"+r"\\")
    source=TEX.read_text(encoding="ascii")
    block=source.split(r"\label{tab:rows}",1)[1].split(r"\bottomrule",1)[0]
    actual=block.split(r"\midrule",1)[1].strip().splitlines()
    require(actual==expected,"Table 1 differs from JSON; expected:\n"+"\n".join(expected))

def gd_step(x,g,lr):
    return x+lr*g

def signed_step(x,lr,decay):
    return (1.0-lr*decay)*x+lr

def partial_polar(G):
    u,s,v=np.linalg.svd(G,full_matrices=False)
    return (u*(s>1e-12*s[0]))@v

def dlog(g):
    # log(1+exp(g)), with no under/overflow in the leading term
    return max(0.,g)+m.log1p(m.exp(-abs(g)))

def ladd(x,y):
    return max(x,y)+m.log1p(m.exp(-abs(x-y)))

def adam_rate(beta2,p):
    return -m.log(beta2)/(2.0*p)

def trained(opt,lr,T,C=None,n=7,decay=0.,p=1,b2=.98):
    # q=k=x in the contrast coordinate; raw margin z=x^2.
    # p=1: CE; p=2: half squared off-mass. Store moments in log units.
    x=.25
    l1=l2=-m.inf
    b1=.9
    eps=EPS if opt=="AdamE" else 0.
    for t in range(1,T+1):
        z=x*x
        s=z if C is None else 2*C*m.tanh(z/(2*C))
        u=s-m.log(n)
        logh=-dlog(u) if p==1 else -2*dlog(u)-dlog(-u)
        if C is not None:
            logh+=m.log(4)-z/C-2*m.log1p(m.exp(-z/C))
        lg=m.log(x)+logh
        if opt=="GD":
            x=gd_step(x,m.exp(lg),lr)
        elif opt=="Sign":
            x=signed_step(x,lr,decay)
        elif opt=="Polar":
            # polar([[-g]])=-1 for finite positive g, even below float range
            x=(1-lr*decay)*x+lr
        elif opt in ("Adam0","AdamE"):
            l1=ladd(l1+m.log(b1),lg+m.log1p(-b1))
            l2=ladd(l2+m.log(b2),2*lg+m.log1p(-b2))
            lm=l1-m.log1p(-b1**t)
            lv=(l2-m.log1p(-b2**t))/2
            x=(1-lr*decay)*x+lr*m.exp(lm-(ladd(lv,m.log(eps)) if eps else lv))
        else:
            raise ValueError(opt)
    z=x*x
    eff=z if C is None else 2*C*m.tanh(z/(2*C))
    return [z,eff,-dlog(eff-m.log(n))]

def kinetics():
    opts=("GD","Sign","Polar","Adam0","AdamE")
    grid=[2.**i for i in range(-17,3)]
    scans={}
    traj={}
    hits=0
    for opt in opts:
        vals=[trained(opt,lr,128) for lr in grid]
        err=[(1-m.exp(v[2])-.9)**2 for v in vals]
        best=min(range(len(grid)),key=err.__getitem__)
        hits+=int(best==0 or best==len(grid)-1)
        scans[opt]=dict(all_z_eff_logoff=vals,squared_errors=err,best_lr=grid[best])
        traj[opt]={}
        for C in (None,2.):
            times=[8,64,512,4096,32768]
            data=[trained(opt,.025,t,C=C) for t in times]
            traj[opt][str(C)]=data
            if opt in ("Sign","Polar"):
                close(data[-1][0],(.25+.025*times[-1])**2,.001,"normalized quadratic")
            if C:
                require(data[-1][1]<=2*C,"plateau ceiling")
    require(hits==0,"validation boundary")
    close(trained("Sign",.03,2048,decay=.7)[0],1/.7**2,1e-10,"decay fixed point")
    close(trained("GD",.1,1)[0],(.25+.025*7/(7+m.exp(.0625)))**2,1e-14,"GD step")
    rates=[]
    for b in (.95,.98,.999):
        for p,C in ((1,None),(2,None),(1,2.)):
            T=131072
            z=trained("Adam0",.025,T,C=C,p=p,b2=b)[0]
            rate=adam_rate(b,1/C if C else p)
            close(z/T,rate,25/T,"Adam0 terminal margin")
            rates.append([b,p,C,z/T,rate])
    return dict(lr=grid,grid=scans,boundary_hits=hits,paths=traj,
                times=times,lr_path=.025,adam0_T=T,adam0_rates=rates)

def matrix_loss(P,C=None,n=7):
    # heads by (one query, two key rows) by d; n identical ordinary tokens.
    q=P[:,0,:]
    K=P[:,1:,:]
    root=m.sqrt(q.shape[1])
    S=(q[:,None,:]@K.transpose(0,2,1))[:,0,:]/root
    if C:
        T=C*np.tanh(S/C)
        D=1/np.cosh(S/C)**2
    else:
        T=S
        D=np.ones_like(S)
    off=1/(1+np.exp(T[:,0]-T[:,1])/n)
    avg=off.mean()
    g=avg*off*(1-off)/len(P)
    dS=D*g[:,None]*np.array([-1.,1.])
    dQ=(dS[:,None,:]@K)/root
    dK=dS[:,:,None]*q[:,None,:]/root
    return avg**2/2,np.concatenate([dQ,dK],axis=1),off

def multi():
    P0=np.array([[[.4,.2],[.25,0],[0,-.25]],
                 [[.3,.4],[.2,.05],[-.15,-.1]]])
    trials=[]
    for cap in (None,1.):
        _,G,_=matrix_loss(P0,cap)
        approx=np.zeros_like(G)
        for idx in np.ndindex(P0.shape):
            step=np.zeros_like(G)
            step[idx]=1e-5
            approx[idx]=(matrix_loss(P0+step,cap)[0]-matrix_loss(P0-step,cap)[0])/2e-5
        err=abs(approx-G).max()
        require(err<2e-10,"coupled finite differences")
        for mode in ("Polar","Sign","GD"):
            P=P0.copy()
            lr=.06 if mode!="GD" else 1.
            wd=.5 if mode!="GD" else 0.
            for _ in range(640):
                _,G,_=matrix_loss(P,cap)
                if mode=="Polar":
                    for h in range(len(P)):
                        G[h,:1]=partial_polar(G[h,:1])
                        G[h,1:]=partial_polar(G[h,1:])
                elif mode=="Sign":
                    G=np.sign(G)
                P=(1-lr*wd)*P-lr*G
            loss,_,off=matrix_loss(P,cap)
            R=(P[:,0]*(P[:,1]-P[:,2])).sum(axis=1)/(2*m.sqrt(2))
            B=(P[:,0]*(P[:,1]+P[:,2])).sum(axis=1)/(2*m.sqrt(2))
            if mode=="Sign" or (mode=="Polar" and not cap):
                target=(m.sqrt(2) if mode=="Sign" else .5)/wd**2
                require(abs(R-target).max()<2e-6 and abs(B).max()<1e-6,"matrix gain")
            require((off<matrix_loss(P0,cap)[2]).all(),"increasing sink mass")
            trials.append(dict(mode=mode,C=cap,fd_max=err,lr=lr,decay=wd,
                               w0=1-off,R=R,B=B,loss=loss))
    Z=np.zeros_like(P0)
    require(not matrix_loss(Z)[1].any(),"saddle")
    return trials

def l2():
    # One free factor: CE gap z, one rival.
    lam=.1
    fixed=bisect(lambda x:lam*x-1/(1+m.exp(x)),0,10)
    x=.1
    for _ in range(100):
        x-=.1*np.sign(lam*x-1/(1+m.exp(x)))
    y=x-.1*np.sign(lam*x-1/(1+m.exp(x)))
    require(min(x,y)<fixed<max(x,y) and max(x,y)<1/lam,"L2 bracket")
    return dict(root=fixed,cycle=[x,y],decoupled=1/lam)


def polar_crossing():
    # Acute but not collinear. Use both SVD blocks on the capped invariant plane.
    P0=np.array([[[1.,.2],[.2,1.],[-.2,-1.]]])
    def angle(P):
        q,l,r=P[0]
        k=(l-r)/m.sqrt(2)
        return m.atan2(q[0]*k[1]-q[1]*k[0],q@k)
    out=[]
    for delta in (0.,.05):
        lam=.5
        lr=(1-delta)/lam
        P=P0.copy()
        initial=prev=angle(P)
        max_drift=0.
        for t in range(256):
            _,G,_=matrix_loss(P,1.)
            G[0,:1]=partial_polar(G[0,:1])
            G[0,1:]=partial_polar(G[0,1:])
            P=delta*P-lr*G
            # Roundoff transverse to the invariant plane can be amplified
            # by the cap. Store the antisymmetric contrast explicitly.
            max_drift=max(max_drift,float(abs(P[0,1]+P[0,2]).max()))
            require(max_drift<1e-12,"polar plane before projection")
            l=(P[0,1]-P[0,2])/2
            P[0,1],P[0,2]=l,-l
            cur=angle(P)
            if t==0:
                first=cur
                require(first*initial<0,"polar rays cross")
            if delta==0:
                close(cur,(-1)**(t+1)*initial,1e-12,"excluded two-cycle")
            else:
                require(abs(cur)<abs(prev) or abs(cur)<1e-12,"polar contraction")
            prev=cur
        q,l,r=P[0]
        gain=q@(l-r)/(2*m.sqrt(2))
        close(gain,2. if delta else 10/13,1e-10,"capped polar gain")
        require(np.max(abs(l+r))<1e-12,"symmetric keys")
        out.append(dict(delta=delta,lr=lr,decay=lam,R=gain,
                        max_plane_drift=max_drift,signed_angles=[initial,first,cur]))
    return out

def transfer(gen):
    # One-rival training via the actual loss; independent fresh rows, paired
    # across gains and caps. Project the two-row keys before the query.
    records=[]
    draws=8
    rho=1.25
    for n in NS:
        u=m.sqrt(2*m.log(n))
        x=np.column_stack((gen.standard_normal((draws,n)),np.full(draws,rho*u)))
        tokens=np.stack(((1+x)/2,(1-x)/2),axis=-1)
        for a in (.6,1.,2.,5.):
            lam=m.sqrt(m.sqrt(2)/(a*u))
            lr=.06
            require(0<lr*lam<1,"transfer step")
            for c in (None,6.):
                C=None if c is None else c*m.log(n)
                P=np.array([[[.4,.2],[.25,0.],[0.,-.25]]])
                for _ in range(2048):
                    _,G,_=matrix_loss(P,C,n=1)
                    require(np.all(np.isfinite(G) & (G!=0)),"transfer gradient")
                    P=(1-lr*lam)*P-lr*np.sign(G)
                logits=tokens@P[0,1:,:]@P[0,0]/m.sqrt(2)
                err=abs(logits-a*u*x).max()
                require(err<1e-6,"train-test calibration")
                s=logits if C is None else C*np.tanh(logits/C)
                z=np.logaddexp.reduce(s[:,:-1],axis=1)
                target=1/(1+np.exp(z-s[:,-1]))
                records.append(dict(n=n,a=a,c=c,decay=lam,max_error=err,draws=draws,
                                    top=np.exp(s[:,:-1].max(axis=1)-z),probe=target,
                                    asymptotic_gap=raw(rho,a,c)-phase(a,c)['F']))
    return records

def window(f):
    # Analytic fold expansion; check both branches and the log-quarter scale.
    y,c,a=f["y"],f["c"],f["a"]
    D=(2*m.tanh(y)+2*y/m.cosh(y)**2)/(a*c)
    out=[]
    for s in (-1,0,1):
        for t in (-1,0,1):
            L=1.e12
            lhs=m.sqrt(L)*(edge(a+s/L**.25,c+t/L**.5)-1)
            pred=t/c-D*s*s
            close(lhs,pred,.001,"fold window")
            out.append([s,t,lhs,pred])
    return dict(D=D,values=out)

def rare_layer(f,D):
    # Deterministic large-L diagnostic, not an exact finite-N oracle.
    # Poissonize the other tokens in the shifted Mellin integral; integrate
    # on short panels, using the linear Laplace complement in the far bulk.
    def panels(lo,hi,count,order):
        t,w=np.polynomial.legendre.leggauss(order)
        step=(hi-lo)/count
        grid=lo+step*(np.arange(count)[:,None]+(1+t)/2)
        return grid.ravel(),np.tile(w*step/2,count)
    def scaled(L,a,c,order):
        u=m.sqrt(L)
        DL=m.sqrt(4*m.pi*L)
        def score(s):
            # L [f(1+s/(2L))-f(1)], avoiding cancellation.
            if c is None:
                return a*s
            y=2*a/c
            t=np.tanh(a*s/(L*c))
            return L*c*t/(m.cosh(y)**2*(1+m.tanh(y)*t))
        v,w=panels(-28,8,36,order)
        z,dz=panels(-20,-100/u,40,order)
        left=u*np.dot(dz,np.exp(score(u*z)-u*z-z*z/4))
        s,ds=panels(-100,64,164,order)
        mass=ds*np.exp(-s-s*s/(4*L))
        x=np.exp(v[:,None]+score(s))
        m0=((-np.expm1(-x))@mass+np.exp(v)*left)/DL
        return [np.dot(w*np.exp(-m0),(x**r*np.exp(-x))@mass)/m.gamma(r)
                for r in (2,3)]
    records=[]
    for name,s,t in (("linear",0,0),("fold",0,0),("detuned",1,1)):
        k=1 if name=="linear" else 2
        h=t/f["c"]-D*s*s
        A=m.exp(h*h/k)*m.erfc(h/m.sqrt(k))/(2*m.sqrt(k))
        for L in (400,10000,1000000):
            a,c=(1.,None) if k==1 else (f["a"]+s/L**.25,f["c"]+t/L**.5)
            fine=scaled(L,a,c,10)
            coarse=scaled(L,a,c,6)
            for j,val in enumerate(fine):
                close(val,coarse[j],1e-6,"critical quadrature refinement")
                if L==1000000:
                    close(val,1/((j+1)*A),.06,"critical participation constant")
            records.append(dict(profile=name,L=L,scaled_P23=fine,coarse=coarse,
                                limits=[1/A,.5/A]))
    return records

def coupled_clock():
    # Same two heads and GD as the matrix finite-difference test.
    q=np.array([[.4,.2],[.3,.4]])
    k=np.array([[.25,.25],[.35,.15]])/m.sqrt(2)
    vals=[]
    for t in range(1,32769):
        z=np.sum(q*k,axis=1)
        off=7/(np.exp(z)+7)
        xi=(off.mean()*off*(1-off)/2)[:,None]
        q,k=q+xi*k,k+xi*q
        if t in (640,2048,8192,32768):
            z=np.sum(q*k,axis=1)
            vals.append(dict(t=t,gap=z,ratio=np.exp(2*z)/(98*t*z)))
    ref=next(r["R"] for r in multi() if r["mode"]=="GD" and r["C"] is None)
    require(abs(vals[0]["gap"]-2*ref).max()<1e-10,"contrast vs matrix")
    require(abs(z[0]-z[1])<.1 and min(z)>7,"coupled growth")
    return vals

def cosine(gen):
    # Draw an exact spherical coordinate via independent Gaussian and chi-square.
    out=[]
    for n in NS:
        L=m.log(n)
        d=m.ceil(L**5)
        x=gen.standard_normal(n)
        scale=np.sqrt((x*x+gen.chisquare(d-1,size=n))/d)
        u=m.sqrt(2*L)
        maxerr=max(abs(scale-1))
        for a in (.6,1.,2.):
            s=a*u*x
            y=s/scale
            err=max(abs(s-y))
            require(err<=max(abs(s))*maxerr/(1-maxerr)+1e-12,"sphere coupling")
            logZ=np.logaddexp.reduce(y)
            out.append(dict(n=n,a=a,d=d,err=err,top=m.exp(max(y)-logZ),
                            signal=1/(1+m.exp(logZ-1.25*a*u*u))))
    return out

def mutations():
    # Change one source expression, parse and compile a replacement, then
    # exercise the real caller through its live global binding. Only the
    # designated invariant counts; syntax/runtime errors cannot score a kill.
    out=[]
    for fn,old,new,test,label in [
            (edge,"2.0*a","1.0*a",fold,"edge tangency"),
            (cap_mass,"-2.0*C","-1.0*C",cap_test,"cap threshold"),
            (signed_step,"1.0-lr",".99-lr",kinetics,"normalized quadratic"),
            (adam_rate,"2.0*p","1.0*p",kinetics,"Adam0 terminal margin"),
            (pd_moment,"gamma(1-1/b)","gamma(2-1/b)",
             lambda:sticks(np.random.default_rng(SEED)),"GEM moment"),
            (partial_polar,"1e-12*s","2.0*s",multi,"matrix gain")]:
        name=fn.__name__
        src=inspect.getsource(fn)
        require(src.count(old)==1 and old!=new,"unique mutation site")
        changed=src.replace(old,new)
        scope={}
        exec(compile(ast.parse(changed),"<mutant>","exec"),globals(),scope)
        require(scope[name] is not fn and globals()[name] is fn,"mutation binding")
        try:
            globals()[name]=scope[name]
            test()
        except AssertionError as e:
            if str(e)!=label:
                raise
            out.append(dict(kernel=name,old=old,new=new,killed_by=label,
                            old_source=sha(src.encode()),new_source=sha(changed.encode())))
        else:
            raise RuntimeError("surviving mutant "+name)
        finally:
            globals()[name]=fn
        require(globals()[name] is fn,"mutation restoration")
    require(len(out)==6,"mutation coverage")
    return out

def tidy(v):
    if isinstance(v,dict):
        return {k:tidy(x) for k,x in v.items()}
    if isinstance(v,(np.ndarray,tuple,list)):
        return [tidy(x) for x in v]
    if isinstance(v,(float,np.floating)):
        return float(format(v,".11g"))
    if isinstance(v,np.integer):
        return int(v)
    return v

def generate():
    f=fold()
    gen=np.random.default_rng(SEED)
    result=dict(source_sha256=sha(Path(__file__).read_bytes()),seed=SEED,
                fold=f,cap=cap_test(),PD=sticks(gen),REM=rem(gen,f),
                training=kinetics(),matrix=multi(),regularizer=l2(),
                window=window(f),transfer=transfer(gen),coupled=coupled_clock(),
                cosine=cosine(gen),mutations=mutations())
    result["polar_crossing"]=polar_crossing()
    result["critical_mean"]=rare_layer(f,result["window"]["D"])
    b=(json.dumps(tidy(result),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    check_table(json.loads(b))
    print("independent_rows",len(NS)*1024,"map_evaluations",len(result["REM"]["data"])*1024,"boundary_hits",
          result["training"]["boundary_hits"],"kills",len(result["mutations"]))
    return b

def numeric(actual,expected,path="$"):
    # Exact structure, integral parameters, text (including source hashes)
    # and table; permit small floating drift in the numerical diagnostics.
    require(type(actual) is type(expected),"type mismatch "+path)
    if isinstance(actual,dict):
        require(actual.keys()==expected.keys(),"keys "+path)
        for key in actual:
            numeric(actual[key],expected[key],path+"."+key)
    elif isinstance(actual,list):
        require(len(actual)==len(expected),"length "+path)
        for i,(a,b) in enumerate(zip(actual,expected)):
            numeric(a,b,f"{path}[{i}]")
    elif isinstance(actual,float):
        require(m.isfinite(expected) and m.isclose(actual,expected,rel_tol=1e-7,abs_tol=1e-8),
                "numeric drift "+path)
    else:
        require(actual==expected,"mismatch "+path)

def main():
    if not __debug__:
        sys.exit("run without -O")
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    group.add_argument("--check-numeric",action="store_true")
    args=parser.parse_args()
    if not TEX.is_file() or (not args.write and not OUT.is_file()):
        sys.exit("need paper.tex, verifier and certificate in a flat or structured layout")
    data=generate()
    if args.write:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_bytes(data)
    oracle=OUT.read_bytes()
    if args.check_numeric:
        check_table(json.loads(oracle))
        numeric(json.loads(data),json.loads(oracle))
        print("NUMERIC invariants and table OK; no byte claim")
        return
    if oracle!=data:
        sys.exit("byte mismatch")
    print("WRITE" if args.write else "CHECK",OUT.name,len(data),sha(data))

if __name__=="__main__":
    main()
