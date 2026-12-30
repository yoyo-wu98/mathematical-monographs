#!/usr/bin/env python3
"""CPU-only deterministic falsification tests. Use --write, --check (local bytes), or --validate (numerical)."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "COPYFILE_DISABLE", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import inspect
import warnings
from copy import deepcopy
from scipy.integrate import quad, IntegrationWarning
from scipy.optimize import minimize_scalar
from scipy.special import eval_chebyu
from scipy.special import hyp2f1, ndtr, roots_legendre
import scipy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "evidence/tikhonov_polar_certificate.json"
COMPAT = ROOT / "evidence/bures_muon_certificate.json"
SEED = 5122905
rng = np.random.default_rng
svd = np.linalg.svd
norm = np.linalg.norm


def require(ok, name):
    if not ok:
        raise AssertionError(name)


def op(x):
    return float(norm(x, 2))


def polar(x, tau):
    u, s, v = svd(x, full_matrices=False)
    return (u * (s / np.hypot(s, tau) if tau else (s > 0))) @ v


def stats(values):
    a = np.asarray(values)
    return dict(mean=a.mean(0).tolist(), se=(a.std(0, ddof=1)/math.sqrt(len(a))).tolist())


def close(a, b, msg, tol=2e-11):
    require(np.allclose(a, b, atol=tol, rtol=tol), msg)


RAYS = ("Muon", "Tikhonov", "SGD")


def predict(x, g):
    # Integrate the full cross transform on the negative axis; no edge layer.
    b = 1 + math.sqrt(g)
    t2 = x*x
    active = x > g**.25
    cl = max(0., (1-g/t2**2)/(1+g/t2)) if active else 0.
    cr = max(0., (1-g/t2**2)/(1+1/t2)) if active else 0.
    y = math.sqrt((1+t2)*(g+t2)/t2) if active else b
    atom = x * math.sqrt(cl*cr)
    out = dict(edge=b, bbp=g**.25, top=y, left2=cl, right2=cr, atom=atom)

    def d(u):
        return 2/(1+g+u*u+math.hypot(u,b)*math.hypot(u,2-b))

    # Bulk kernel is invariant under X -> g/X. Never subtract the outlier.
    small = g/t2 if active else t2
    for k,h in zip(RAYS, [0., b, None]):
        if h is None:
            bulk, e, top = small, 1., y
        else:
            def integrand(w):
                val = d(math.hypot(h,w))
                return val/(1+small*val)
            with warnings.catch_warnings():
                warnings.simplefilter("error",IntegrationWarning)
                integ = quad(integrand,0,np.inf,epsabs=2e-13,epsrel=2e-13)[0]
            bulk = small*(2/math.pi)*integ
            e, top = d(h), y/math.hypot(y,h)
        pair = bulk + atom*top
        require(math.isfinite(pair) and 0 <= bulk <= pair,"nonnegative pairing")
        out[k] = dict(pair=pair, bulk=bulk, energy_per_row=e,
                      sqrt_m_cos=pair/(x*math.sqrt(e)), m_F=pair**2/e, Op=(pair/top)**2)
    for k in ("GD_F","Leeb"):
        out[k] = dict(cos=atom/x, F=atom**2, Op=atom**2)
    return out


def check_prediction(x,g,t):
    # Independent cut + atom. Geometric panels resolve either near-critical end.
    r = math.sqrt(g)
    b = 1+r
    z = x*x
    y = math.sqrt(z+1+g+g/z) if x>math.sqrt(r) else b
    mass = max(0., z-g/z)
    cl,cr = mass/(z+g),mass/(z+1)
    atom = mass/y
    close([t[k] for k in ("left2","right2","top","atom","edge","bbp")],
          [cl,cr,y,atom,b,math.sqrt(r)],"rectangular overlaps")
    panels = {0.,math.pi/2,math.pi}
    for step,upper in [(1-r,False),(abs(1-z/r),True)]:
        while 1e-14 < step < 1:
            panels.add(math.pi-step if upper else step)
            step *= 4
    nodes, w = roots_legendre(48)
    p = sorted(panels)
    mid = np.array([(l+h)/2 for l,h in zip(p,p[1:])])
    half = np.diff(p)/2
    angle = (mid[:,None]+half[:,None]*nodes).ravel()
    s = np.sqrt((1-r)**2+4*r*np.sin(angle/2)**2)
    mp = (half[:,None]*w).ravel()*2/np.pi*(np.sin(angle)/s)**2
    ker = z*s/((1-z/r)**2+4*z/r*np.cos(angle/2)**2)
    close(mp.sum(),1.,"MP cut")
    for k,h in zip(RAYS,[0.,b,None]):
        f = lambda a: a if h is None else a/np.hypot(a,h)
        bulk, e = (mp*ker)@f(s),mp@(f(s)**2)
        a = bulk+atom*f(y)
        require(t[k]["pair"]>=0 and t[k]["bulk"]>=0,"negative pairing")
        if x>=1.e4:
            require(math.isclose(t[k]["bulk"],bulk,rel_tol=1e-11),"tiny bulk")
            if h is None:
                require(t[k]["bulk"]==g/z,"linear duality")
        close([t[k][j] for j in ("bulk","pair","energy_per_row","m_F","Op","sqrt_m_cos")],
              [bulk,a,e,a*a/e,(a/f(y))**2,a/x/math.sqrt(e)],"cut vs axis",2e-10)
    for k in ("GD_F","Leeb"):
        close([t[k][j] for j in ("cos","F","Op")],[atom/x,atom**2,atom**2],"atom scores")


def weights(s, g, cutoff=0.):
    b = 1+math.sqrt(g)
    d = s*s-1-g
    disc = np.sqrt(np.maximum(d*d-4*g,0.))
    x2 = np.maximum((d+disc)*.5,0.)
    keep = s > b+cutoff
    return dict(GD_F=np.where(keep,disc/np.maximum(s,1e-100),0.),
                Leeb=np.where(keep,np.sqrt(x2*(x2+g)/(x2+1)),0.))


def rank_draws(m,n,x,reps,rand,guard):
    b = 1+math.sqrt(m/n)
    samples = {}
    def add(key,val):
        samples.setdefault(key,[]).append(val)
    for _ in range(reps):
        Y = rand.standard_normal((m,n))/math.sqrt(n)
        Y[0,0] += x
        u,s,v = svd(Y,full_matrices=False)
        coef = x*u[0]*v[:,0]
        add("top",s[0])
        add("left2",u[0,0]**2)
        add("right2",v[0,0]**2)
        # Reconstruct the right projection independently of the stored SVD row.
        add("left_minus_right",u[0,0]**2-(Y[:,0]@u[:,0]/s[0])**2)
        add("atom",coef[0])
        add("retained",float(s[0]>b+guard))
        add("retained_10",float(s[0]>b+.10))
        for key,w in dict(Muon=np.ones(m),Tikhonov=s/np.hypot(s,b),SGD=s,
                          **weights(s,m/n,guard),GD_10=weights(s,m/n,.10)["GD_F"]).items():
            a, q = float(coef@w), float(w@w)
            f = max(a,0.)**2/q if q else 0.
            o = (max(a,0.)/max(w))**2 if q else 0.
            c = a/(x*math.sqrt(q)) if q else 0.
            if key not in RAYS:
                add(key+".F", f)
                add(key+".Op", o)
                add(key+".cos", c)
                add(key+".loss", x*x+q-2*a)
            else:
                add(key+".pair", a)
                add(key+".energy_per_row", q/m)
                add(key+".sqrt_m_cos", math.sqrt(m)*c)
                add(key+".m_F", m*f)
                add(key+".Op", o)
        for score in ("m_F","Op"):
            for i,j in zip(RAYS,RAYS[1:]):
                add(i+"-"+j+"."+score,samples[i+"."+score][-1]-samples[j+"."+score][-1])
    return {k:stats(v) for k,v in samples.items()}


def mc():
    rows = []
    train,control = rng(SEED),rng(SEED+10)
    for m,n in [(64,128),(80,80)]:
        for x in [.45,(m/n)**.25,1.45,3.]:
            rows.append(dict(m=m,n=n,x=x,limit=predict(x,m/n),
                             observed=rank_draws(m,n,x,36,train,.02),
                             replicate=rank_draws(m,n,x,96,control,.02)))
    return dict(repetitions=36,control_repetitions=96,rows=rows,gd_absolute_guard=.02,
                note="Finite-size reference on independent draws. GD_10: old .10 guard.")


def scores(S,D):
    a = max(float(np.vdot(S,D)),0.)
    return [a*a/(norm(S)*norm(D))**2 if norm(D) else 0.,
            (a/(np.linalg.svd(S,compute_uv=False).sum()*op(D)))**2 if norm(D) else 0.,
            (norm(S-D)/norm(S))**2]


def bench():
    rand = rng(SEED+1)
    m,n,reps = 24,48,48
    b = 1+math.sqrt(m/n)
    cases = {}
    for case,B in [("flat_high",4096),("rank2_small",1),("power_1.2",4),
                   ("t3_noise",2),("sparse_rows",2),("dense_gauss_prior",1),
                   ("row_mixture_prior",1),("anisotropic_noise",2)]:
        data,control = {},{}
        zeros = []
        for _ in range(reps):
            def frame(d):
                q,r=np.linalg.qr(rand.normal(size=(d,m)),mode="reduced")
                return q*np.sign(np.diag(r))
            scale=1/math.sqrt(B)
            s0=scale/math.sqrt(n)
            Z=s0*rand.normal(size=(m,n))
            bayes=None
            if case=="flat_high":
                S=frame(n).T
            elif case=="rank2_small":
                S=(frame(m)[:,:2]*[1.7,1.15])@frame(n)[:,:2].T
            elif case=="power_1.2":
                S=(frame(m)*(2.5/np.arange(1,m+1)**1.2))@frame(n).T
            elif case=="t3_noise":
                Z=rand.standard_t(3,size=(m,n))*s0/math.sqrt(3)
                S=(frame(m)*(1.8/np.arange(1,m+1)**.7))@frame(n).T
            elif case=="sparse_rows":
                S=np.zeros((m,n))
                S[:3]=rand.choice([-1.,1.],(3,n))*.24
                Z[3:]=0  # only touched rows receive gradients
            elif case=="anisotropic_noise":
                S=rand.choice([-1.,1.],(m,n))*.13
                Z[0]*=45
            else:
                sd=s0*(1.6 if case=="row_mixture_prior" else .6)
                active=rand.random((m,1))<.2 if case=="row_mixture_prior" else np.ones((m,1))
                S=rand.normal(size=(m,n))*sd*active
                # A draw with no active row has zero oracle denominator. Score zero.
                p=sd**2/(sd**2+s0**2)
                post=1.
                if case=="row_mixture_prior":
                    odds=math.log(.25)+.5*n*math.log(1-p)+.5*p*np.sum((S+Z)**2,axis=1,keepdims=True)/s0**2
                    post=np.exp(-np.logaddexp(0.,-odds))
                bayes=(S+Z)*(p*post)
            if not norm(S):
                zeros.append(_)
            Y=S+Z
            u,s,v=svd(Y,full_matrices=False)
            s[s < s[0]*1e-13]=0
            D={"SGD":Y,"AdamW":Y/(abs(Y)+1e-8),"Muon":(u*(s>0))@v}
            for k,factor in [("half",.5),("Tikhonov",1.),("twice",2.),("eight",8.)]:
                D[k]=(u*(s/np.hypot(s,b*factor*scale)))@v
            for k,w in weights(s/scale,m/n).items():
                D[k]=(u*(w*scale))@v
            if bayes is not None:
                D["exact_posterior"]=bayes
            for k,d in D.items():
                data.setdefault(k,[]).append(scores(S,d) if norm(S) else [0.,0.,0.])
                # Independent evaluation via Gram eigenvalues and trace products.
                a0,b0=S@S.T,d@d.T
                tr=np.trace(a0)
                dot=max(0.,np.trace(S@d.T))
                nuc=svd(S,compute_uv=False).sum()
                den=nuc**2*np.linalg.eigvalsh(b0)[-1]
                other=[dot**2/(tr*np.trace(b0)) if den else 0.,dot**2/den if den else 0.,
                       np.trace((S-d)@(S-d).T)/tr if tr else 0.]
                control.setdefault(k,[]).append(other)
        # No tuning on evaluation draws: rank discrete dampings using first 16 only.
        train=16
        grid=["half","Tikhonov","twice","eight"]
        chosen=max(grid,key=lambda k:np.mean(np.array(data[k])[:train,0]))
        data["Tikhonov_grid"]=data[chosen]
        control["Tikhonov_grid"]=control[chosen]
        mu={}
        for k,a in data.items():
            arr=np.asarray(a)[train:]
            diff=arr-np.asarray(data["Tikhonov"])[train:]
            mu[k]=dict(mean=arr.mean(0).tolist(),se=(arr.std(0,ddof=1)/math.sqrt(len(arr))).tolist(),
                       paired_se_vs_edge=(diff.std(0,ddof=1)/math.sqrt(len(arr))).tolist(),
                       F_wins_vs_edge=int(sum(diff[:,0]>1e-12)))
        cases[case]=dict(batch=B,control={k:stats(a[train:]) for k,a in control.items()},
                         train_F={k:np.mean(np.array(data[k])[:train,0]) for k in grid},zero_draw_indices=zeros,selected=chosen,methods=mu)
    return dict(cases=cases,m=m,n=n,train=train,test=reps-train,sigma=1/math.sqrt(n),
                metrics=["F_oracle_fraction","op_oracle_fraction","relative_squared_F_error_no_step"],
                note="AdamW first bias-corrected step at W=0. MP nominal on misspecified rows/t3. Grid by mean F on train; MSE meaningful only for estimators in signal units.")


class IterationLimit(ArithmeticError):
    pass


def normalize(G,tau):
    # Common power of two, so ordinary shifted-Gram trials retain their rounding.
    scale=math.ldexp(1.,math.frexp(max(float(np.max(abs(G))),tau))[1]-1)
    return G/scale,tau/scale


def _iterate(G,tau,eps,method):
    # Unchecked binary64 experiment, not a certified error bound.
    G,tau=normalize(G,tau)
    if tau<1.e-50:
        raise FloatingPointError("extreme relative shift")
    I=np.eye(len(G))
    GG=G@G.T
    d=math.sqrt(norm(GG,np.inf)+tau*tau)
    A=(GG+tau*tau*I)/(d*d)
    X=I.copy()
    lo=tau/d
    if method=="NS":
        R=A
        r=lo**2
        k=0
        while 1-r>eps:
            C=1.5*I-.5*R
            X=C@X
            R=(C@R)@C
            r=r*(3-r)**2/4
            k+=1
            if k>=100:
                raise IterationLimit("NS")
        bound=max(0.,1-r)
    else:
        # Scaled Newton warm-up then ordinary Halley, with linear solves.
        R=A
        hi=1.
        k=0
        while hi/lo>2:
            mu=1/math.sqrt(lo*hi)
            X=.5*(mu*X+np.linalg.solve(R,X)/mu)
            hi=.5*(math.sqrt(hi/lo)+math.sqrt(lo/hi))
            lo=1.
            R=(X@A)@X
            k+=1
            if k>=40:
                raise IterationLimit("scaling")
        X=X/hi
        q=(hi-lo)/(hi+lo)
        while 2*q/(1+q)>eps:
            R=(X@A)@X
            X=np.linalg.solve(I+3*R,(3*I+R)@X)
            q=q**3
            k+=1
            if k>=80:
                raise IterationLimit("Halley")
        bound=2*q/(1+q)
    return X@(G/d),k,bound,1/((tau/d)**2)


def ceilings(c,eps):
    return dict(NS=math.ceil(math.log(max(1.,c/2),25/16))+math.ceil(math.log2(math.log2(1/eps))),
                scaled_Halley=math.ceil(math.log2(max(1.,math.log2(math.sqrt(c)))))+
                              math.ceil(math.log(math.log(2/eps,3),3)))


def gram(G,tau,eps,method,detail=False):
    """Checked demonstration: SVD reference always charged, even on success.

    The four-tuple reports output, attempted count, scalar estimate, scale bound.
    A failed solve has no completed count/estimate. Only detail=True reports
    measured error and fallback; neither estimate is a roundoff guarantee.
    """
    require(tau>0 and 0<eps<.5 and method in ("NS","scaled_Halley"),"parameters")
    H,t=normalize(G,tau)
    # A finite zero from s/hypot(s,tau) with an overflowed denominator
    # is not a reference. Normalize before BOTH the SVD and the iteration.
    ref=polar(H,t)
    require(np.isfinite(ref).all(),"nonfinite SVD")
    c=1+norm(H@H.T,np.inf)/t**2 if t>=1.e-50 else None
    k=bound=err=None
    reason=""
    try:
        with np.errstate(all="raise",under="ignore"):
            D,k,bound,_=_iterate(G,tau,eps,method)
            err=op(D-ref)
            if not math.isfinite(err) or err>eps:
                reason="SVD discrepancy"
    except (np.linalg.LinAlgError,FloatingPointError,IterationLimit) as exc:
        k=bound=err=None
        reason=type(exc).__name__
    if reason:
        D=ref
    if detail:
        return D,dict(k=k,bound=bound,kappa_upper=c,method=method,tau=tau,
                      ceiling=ceilings(c,eps)[method] if c is not None else None,raw_error=err,fallback=reason,error=op(D-ref))
    return D,k,bound,c


def iterations():
    rand=rng(SEED+2)
    results=[]
    eps=1e-7
    O=np.array([[.6,-.8],[.8,.6]])
    def run(G,tau,kind,s=None):
        for method in ("NS","scaled_Halley"):
            D,meta=gram(G,tau,eps,method,True)
            if s is not None:
                B=O if kind=="rotated" else np.eye(2)
                exact=(B*[s/math.hypot(s,1),1/math.sqrt(2)])@B.T
                meta.update(s=s,analytic_error=op(D-exact))
            results.append(dict(kind=kind,**meta))
    for kind in ("dense","deficient","zero"):
        G=rand.normal(size=(10,17))/4
        if kind=="deficient":
            G[5:]=G[:5]
        if kind=="zero":
            G[:]=0
        for tau in [2.,.3,.015]:
            run(G,tau,kind)
    for s in (1e3,1e4,1e5,1e6):
        run((O*[s,1.])@O.T,1.,"rotated",s)
        run(np.diag([s,1.]),1.,"diagonal",s)
    extremes=[]
    for scale in (1e-200,1e200):
        for method in ("NS","scaled_Halley"):
            D,z=gram(scale*np.diag([3.,1.]),scale,eps,method,True)
            target=np.diag([3/math.sqrt(10),1/math.sqrt(2)])
            extremes.append(dict(scale=scale,analytic_error=op(D-target),**z))
    for s in (1e18,1e200,1e-200):
        D,z=gram(np.diag([s,1.]),1.,eps,"NS",True)
        target=np.diag([s/math.hypot(s,1),1/math.sqrt(2)])
        extremes.append(dict(scale=s,analytic_error=op(D-target),**z))
    scalars=[]
    for scale in (1e-300,1.,1e300,1.3e308):
        for method in ("NS","scaled_Halley"):
            D,z=gram(np.array([[scale]]),scale,eps,method,True)
            scalars.append(dict(weight=float(D[0,0]),**z))
    return dict(rows=results,extremes=extremes,scalars=scalars,eps=eps,note="bound: ideal recurrence in float, error: checked vs SVD after fallback")


def scalar_stop(c,eps,method):
    # Independent of X, R and the Cayley variable: track the least multiplier.
    s=1/math.sqrt(c)
    k=0
    if method=="NS":
        while (1-s)*(1+s)>eps:
            s=s*(3-s*s)/2
            k+=1
    else:
        while s<.5:
            s=2*math.sqrt(s)/(1+s)
            k+=1
        while 1-s>eps:
            s=s*(3+s*s)/(1+3*s*s)
            k+=1
    return k


def check_iterations(it):
    require(it["eps"]==1e-7 and len(it["rows"])==34,"Gram design")
    require([(r["tau"],r["method"]) for r in it["scalars"]]==
            [(s,k) for s in (1e-300,1.,1e300,1.3e308) for k in ("NS","scaled_Halley")],"scalar design")
    for t in it["scalars"]:
        e=abs(t["weight"]-math.sqrt(.5))
        require(not t["fallback"] and e<=it["eps"] and t["error"]==t["raw_error"] and
                abs(t["error"]-e)<1e-14 and t["k"]==scalar_stop(t["kappa_upper"],it["eps"],t["method"]),
                "normalized scalar target")
    extra=it["extremes"]
    require([r["scale"] for r in extra]==[1e-200]*2+[1e200]*2+[1e18,1e200,1e-200],"scale tests")
    require(extra[4]["fallback"]=="IterationLimit" and extra[5]["fallback"]=="FloatingPointError","exhaustion fallback")
    for r in extra:
        require(0<=r["analytic_error"]<=it["eps"] and 0<=r["error"]<=it["eps"],"scale accuracy")
        if r["fallback"]:
            require(r["error"]==0 and all(r[k] is None for k in ("k","bound","raw_error")),"scale abort")
        else:
            require(r["k"]==scalar_stop(r["kappa_upper"],it["eps"],r["method"]) and
                    0<=r["bound"]<=it["eps"] and r["error"]==r["raw_error"],"scale finish")
    for r in it["rows"]:
        eps,c,k=it["eps"],r["kappa_upper"],r["k"]
        cap=ceilings(c,eps)[r["method"]]
        require(r["ceiling"]==cap and 0<=r["error"]<=eps,"Gram accuracy")
        if "s" in r:
            require(r["analytic_error"]<=1.01*eps,"rotated accuracy")
        if k is None:
            require(r["fallback"] in ("LinAlgError","FloatingPointError") and
                    r["error"]==0 and r["kind"]=="rotated" and r["bound"] is None and r["raw_error"] is None,"solve failure")
            continue
        require(type(k) is int and 0<=k<=cap,"iteration count")
        require(k==scalar_stop(c,eps,r["method"]),"scalar stopping time")
        require(0<=r["bound"]<=eps and r["raw_error"]>=0,"scalar residual")
        require(bool(r["fallback"])==(r["raw_error"]>eps) and
                r["error"]==(0 if r["fallback"] else r["raw_error"]),"fallback")
        if r["kind"] in ("dense","deficient","zero"):
            require(not r["fallback"] and r["raw_error"]<=r["bound"]+2e-11,"well scaled")
        if r["kind"]=="diagonal" and r["method"]=="NS":
            require(k>math.log(c/8,9/4) and not r["fallback"],"startup lower bound")
            w=math.sqrt(2/c)
            for _ in range(k):
                w=w*(3-w*w)/2
            require((1-w)/math.sqrt(2)<eps,"second mode")


def paths():
    # Equal noise streams and validation budgets per method. Targets nonzero, H acts on rows.
    rand=rng(SEED+3)
    m,n,T=8,16,64
    lam=np.arange(1,m+1)[:,None]**(-.8)
    steps=[.003,.01,.03,.1,.3,1.]
    report={}
    for case,scale in [("high",.03),("small",1.),("t3",.5),("sparse",.6)]:
        losses={k:[] for k in ["Muon","Tikhonov","SGD","AdamW","GD_F"]}
        for rep in range(10):
            target=rand.standard_normal((m,n))*.3
            noise=rand.standard_normal((T,m,n))*scale/math.sqrt(n)
            if case=="t3":
                noise=rand.standard_t(3,size=noise.shape)*scale/math.sqrt(3*n)
            if case=="sparse":
                target[2:]=0
                noise[:,2:]=0
            for method in losses:
                W=np.zeros((len(steps),m,n))
                lr=np.asarray(steps)[:,None,None]
                a=v=0.
                for t,Z in enumerate(noise,1):
                    G=lam*(W-target)+Z
                    if method=="AdamW":
                        a=.9*a+.1*G
                        v=.999*v+.001*G*G
                        D=(a/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)+.01*W
                    elif method=="SGD":
                        D=G
                    else:
                        U,s,V=svd(G,full_matrices=False)
                        if method=="Muon":
                            w=s>1.e-13*s[:,:1]
                        elif method=="Tikhonov":
                            w=s/np.hypot(s,scale*(1+math.sqrt(m/n)))
                        else:
                            w=scale*weights(s/scale,m/n)["GD_F"]
                        D=(U*w[:,None,:])@V
                    W-=lr*D
                losses[method].append(np.sum(lam*(W-target)**2,axis=(1,2))/np.sum(lam*target**2))
        report[case]={}
        for method,raw in losses.items():
            raw=np.array(raw)
            idx=int(np.argmin(raw[:4].mean(0)))
            report[case][method]=dict(lr=steps[idx],mean=raw[4:,idx].mean(),
                                      se=raw[4:,idx].std(ddof=1)/math.sqrt(6),
                                      losses=raw.tolist(),test=raw[4:,idx].tolist(),train=raw[:4].mean(0).tolist())
    return dict(ratios=report,steps=steps,train=4,test=6,T=T,n=n,m=m,alpha=.8)


def renewal(bins,step=.12):
    # Scalar, unit variance and shift. Discretize the transition CDF, clamp tails.
    x=np.arange(-20*bins,20*bins+1)*step/bins
    z=np.clip(((x[1:]+x[:-1])/2-x[:,None])/step,-1.,1.)
    cdf=ndtr(x[:,None]+z/np.sqrt(np.maximum(1-z*z,1e-24)))
    P=np.diff(cdf,axis=1,prepend=0.,append=1.)
    C=abs(x)<=step/4
    rho=C/C.sum()
    epsilon=.8*P[np.ix_(C,C)].min()*C.sum()
    require(epsilon>0 and P.min()>=0,"minorization")
    U=P-epsilon*C[:,None]*rho
    require(U.min()>=-1e-14,"substochastic")
    pi=np.linalg.solve(np.eye(len(x))-P.T+1.,np.ones(len(x)))
    # Literal series (15); independent normalized invariant solve above.
    mass=rho.copy()
    acc=np.zeros_like(x)
    for j in range(10000):
        acc+=mass
        mass=mass@U
        if mass.sum()<1e-14:
            break
    return dict(bins=bins,epsilon=epsilon,terms=j+1,tail=mass.sum(),
                series=acc@(x*x/2)/acc.sum(),stationary=pi@(x*x/2),
                cycle=acc.sum(),reciprocal=1/(epsilon*pi[C].sum()))


def response23(Y,tau):
    # Closed 2-by-2 inverse square root, checked separately against batched SVD.
    R=Y@Y.transpose(0,2,1)
    a,b,c=R[:,0,0]+tau*tau,R[:,0,1],R[:,1,1]+tau*tau
    q=np.sqrt(a*c-b*b)
    den=q*np.sqrt(a+c+2*q)
    R[:,0,0]=(c+q)/den
    R[:,1,1]=(a+q)/den
    R[:,1,0]=R[:,0,1]=-b/den
    return R@Y


def chain(M,tau,rand):
    sig=svd(rand.normal(size=(65536,2,3)),compute_uv=False)
    w=sig/np.hypot(sig,tau)
    aa=(sig*w).sum(1)/6
    bb=(w*w).sum(1)/6
    a,b=aa.mean(),bb.mean()
    probe=rand.normal(size=(50,2,3))
    ref=np.stack([polar(x,tau) for x in probe])
    rows=[]
    for step in (.04,.02):
        X=np.zeros((3072,6))
        T=round(22/step)
        for _ in range(T):
            Y=(X@M+rand.standard_normal(X.shape)).reshape(-1,2,3)
            D=response23(Y,tau).reshape(-1,6)@M.T
            X-=step*D
        risk=(X*X).sum(1)/2
        coeff_se=stats(1.5*(bb-b*aa/a)/a)["se"]
        rows.append(dict(eta=step,steps=T,leading=1.5*step*b/a,
                         leading_se=step*coeff_se,**stats(risk)))
    return dict(tau=tau,a=a,b=b,paths=len(X),probe_error=np.max(abs(response23(probe,tau)-ref)),rows=rows)


def dynamics():
    rand=rng(SEED+4)
    # Scalar finite-eta sign chain stationary law on offset lattice.
    eta=.22
    from math import erfc, sqrt
    j=np.arange(-22,23)
    x=(j+.21)*eta
    up=np.array([.5*erfc(t/sqrt(2)) for t in x])
    down=np.array([.5*erfc(-t/sqrt(2)) for t in x])
    pi=np.r_[0.,np.cumsum(np.log(up[:-1])-np.log(down[1:]))]
    pi=np.exp(pi-max(pi))
    pi/=sum(pi)
    flow=max(abs(pi[:-1]*up[:-1]-pi[1:]*down[1:]))
    # Numerically integrate one-dimensional coefficients for the small-step expansion.
    z=np.linspace(-9,9,40001)
    rho=np.exp(-z*z/2)*(z[1]-z[0])/math.sqrt(2*math.pi)
    h=z/np.hypot(z,1.)
    a,b=float(rho@(z*h)),float(rho@(h*h))
    samples=[]
    for step in [.12,.06,.03]:
        w=np.zeros(4096)
        for _ in range(600):
            y=w+rand.standard_normal(w.shape)
            w-=step*y/np.hypot(y,1.)
        samples.append(dict(eta=step,observed=np.mean(w*w)/2,se=stats(w*w/2)["se"],leading=step*b/(4*a)))
    # Noncommuting SPD factors: nonlinear paths plus a linear Lyapunov control.
    H=np.diag([.8,1.45])
    P=np.array([[1.,.21],[.21,1.]])
    Q=np.array([[1.,-.1,0.],[-.1,.95,0.],[0.,0.,1.1]])
    M=np.kron(np.sqrt(H)@P,Q)
    p,z=rand.normal(size=(2,6))
    d=polar((M.T@p+z).reshape(2,3),.4).ravel()
    y=p-eta*M@d
    identity=abs((y@y-p@p)+2*eta*p@(M@d)-eta**2*norm(M@d)**2)
    A=M@M.T
    ev,U=np.linalg.eigh(A)
    nonlinear=[chain(M,t,rand) for t in (.4,0.)]
    am,bm=nonlinear[0]["a"],nonlinear[0]["b"]
    F=np.eye(6)-eta*am*A
    C=(U*(eta*bm/(am*(2-eta*am*ev))))@U.T
    residual=norm(C-F@C@F.T-eta**2*bm*A)
    amp=math.sqrt((3/2)**2-1)
    return dict(balance=flow,omitted_boundary_flux=pi[0]*down[0]+pi[-1]*up[-1],
                raw_lattice_risk=pi@(x*x)/2,small_eta=samples,a=a,b=b,
                energy_identity=identity,commutator=norm(H@P-P@H),lyapunov=residual,
                nonlinear=nonlinear,renewal=[renewal(i) for i in (8,16,32)],
                two_cycle_error=abs(2*amp-3*amp/math.hypot(amp,1.)))


def check_dynamics(d):
    require(max(abs(d[k]) for k in ("energy_identity","two_cycle_error","lyapunov","balance"))<1e-11,"dynamics")
    require(d["commutator"]>.1 and d["b"]>d["a"]**2,"anisotropy")
    close([d["a"],d["b"]],[.564890847246,.344320457581],"Gaussian coefficients")
    close(d["raw_lattice_risk"],.073782169019382,"lattice")
    require(0<=d["omitted_boundary_flux"]<1e-40,"boundary flux")
    require(len(d["renewal"])==3 and len(d["small_eta"])==3,"scalar design")
    for r in d["renewal"]:
        close(r["series"],r["stationary"],"renewal risk")
        close(r["cycle"],r["reciprocal"],"renewal time")
        require(r["tail"]<1e-13,"series tail")
    fine=d["renewal"][-1]["series"]
    require(abs(fine-d["renewal"][-2]["series"])<2e-5,"renewal refinement")
    for r in d["small_eta"]:
        t=r["eta"]
        close(r["leading"],t*d["b"]/(4*d["a"]),"leading risk")
        require(0<r["se"]<.03*r["leading"] and
                abs(r["observed"]-r["leading"])<3*r["se"]+.05*t*t,"small step")
    require(abs(d["small_eta"][0]["observed"]-fine)<3*d["small_eta"][0]["se"],"grid vs MC")
    require([n["tau"] for n in d["nonlinear"]]==[.4,0.],"nonlinear design")
    for n in d["nonlinear"]:
        require(n["probe_error"]<1e-11 and len(n["rows"])==2,"nonlinear kernel")
        for r in n["rows"]:
            close(r["leading"],1.5*r["eta"]*n["b"]/n["a"],"matrix leading")
            require(0<r["se"]<.02*r["leading"] and
                    abs(r["mean"]-r["leading"])<4*math.hypot(r["se"],r["leading_se"])+.5*r["eta"]**2,
                    "nonlinear risk")


def equivalent(alpha,c,h,m=None,order=128):
    # gamma=1/2. J = integral_0^1 1/(1+ab*t^(2 alpha)/c^2) dt.
    g=.5
    p=1/(2*alpha)
    if m is not None:
        x2=c*c*(np.arange(1,m+1)/m)**(-2*alpha)

    def fixed(u):
        def J(ab):
            if m is not None:
                return (x2/(x2+ab[...,None])).mean(-1)
            return hyp2f1(1.,p,1+p,-ab/(c*c))
        lo,hi=0.,math.sqrt(g)
        for _ in range(51):
            r=(lo+hi)*.5
            a=u+r+(1-g)/u
            j=J(a*(u+r))
            mask=r*a>g*(1-j)
            lo,hi=np.where(mask,lo,r),np.where(mask,r,hi)
        return r/g,j

    # Fourth-power map resolves both ends without truncating the w integral.
    nodes,weights=roots_legendre(order)
    t=(nodes+1)*.5
    w=(t/(1-t))**4
    jac=4*w/(t*(1-t))
    pair=(weights*jac)@fixed(np.hypot(h,w))[1]/np.pi
    energy=1-h*fixed(np.asarray([float(h)]))[0][0] if h else 1.
    return pair,energy


def dense_case(alpha,c,m,reps,rand,h):
    strength=c*(np.arange(1,m+1)/m)**(-alpha)
    estimates=[]
    for _ in range(reps):
        Y=rand.normal(size=(m,2*m))/math.sqrt(2*m)
        Y[np.diag_indices(m)]+=strength
        u,s,v=svd(Y,full_matrices=False)
        pair=((u.T*strength)*v[:,:m]).sum(1)
        estimates.append([pair.sum()/m,pair@(s/np.hypot(s,h))/m,np.mean(s*s/(s*s+h*h))])

    def triple(size,order):
        return [equivalent(alpha,c,0.,size,order)[0],*equivalent(alpha,c,h,size,order)]
    z=stats(estimates)
    return dict(m=m,n=2*m,c=c,h=h,alpha=alpha,reps=reps,limit=triple(None,256),
                coarse=triple(None,128),profile=triple(m,128),profile_coarse=triple(m,64),
                observed=z["mean"],se=z["se"])


def dense():
    h=1+math.sqrt(.5)
    rand=rng(SEED+5)
    d=dense_case(.3,.7,80,32,rand,h)
    d["fields"]=["raw_pair_per_row","Tikhonov_pair_per_row","Tikhonov_energy_per_row"]
    d["additional"]=[dense_case(.3,.7,320,12,rand,h),dense_case(.65,.7,160,24,rand,h),
                     dense_case(.1,1.,160,24,rand,1.)]
    d["resolution"]="Gauss-Legendre 128/256 (continuum), 64/128 (empirical profile)"
    return d


from functools import lru_cache
from scipy.optimize import brentq
from scipy.special import expit


@lru_cache(None)
def tail_reference():
    # t=exp(-u), w=exp(v). J(ab)=E[logistic(1.3u-log(ab/.49))].
    u,w=roots_legendre(144)
    u=(u+1)*40
    w=w*40*np.exp(-u)
    def at(y):
        def J(r):
            return w@expit(1.3*u-math.log((y+r+.5/y)*(y+r)/.49))
        r=brentq(lambda z:z*(y+z+.5/y)-.5*(1-J(z)),0.,1.,xtol=1e-30)
        return J(r),2*r
    h=1+math.sqrt(.5)
    def integral(s):
        return 2/math.pi*quad(lambda t:math.exp(t)*at(math.hypot(s,math.exp(t)))[0],
                              -32,52,epsabs=1e-10,epsrel=1e-10)[0]
    return [integral(0.),integral(h),1-h*at(h)[1]]


def check_dense(d):
    require([v["m"] for v in d["additional"]]==[320,160,160],"dense sizes")
    for case in [d]+d["additional"]:
        close(case["limit"],case["coarse"],"continuum refinement",2e-8)
        close(case["profile"],case["profile_coarse"],"discrete refinement",2e-8)
        err=abs(np.subtract(case["observed"],case["profile"]))
        se=np.asarray(case["se"])
        require(np.all((se>0)&(se<.003)) and np.all(err<4*se),"finite profile")
    close(d["limit"],[.721918,.465724,.368474],"continuum",6e-7)
    require(np.all(abs(np.subtract(d["additional"][0]["profile"],d["limit"])) <
                   abs(np.subtract(d["profile"],d["limit"]))),"width refinement")
    # Independent integration in log profile coordinates, using a scalar root.
    c65=d["additional"][1]
    require((c65["alpha"],c65["c"],c65["h"])==(.65,.7,1+math.sqrt(.5)),"tail design")
    close(c65["limit"],tail_reference(),"tail continuum",2e-8)
    A=d["additional"][-1]
    e=A["c"]**2/(1-2*A["alpha"])
    for row in ("limit","profile","observed"):
        p0,p1,q=A[row]
        require(p1**2/q>max(p0**2,e*e/(1+e))+.003,"interior witness")


def power():
    rand=rng(SEED+6)
    rows=[]
    shifts=np.r_[0.,np.geomspace(.001,1e4,61)]
    for m in (48,192):
        n=2*m
        for alpha in (.3,.5,1.,1.4):
            v=np.arange(1,m+1)**(-alpha)
            weak,strong=(.2*m**alpha,10*m**alpha) if alpha<1 else (
                (.2*m**.4,m/math.log(m)) if alpha==1 else (.7,m**.9))
            cases={"weak":weak,"strong":strong}
            if alpha>=.5:
                cases.update({str(e):math.sqrt(m*e)/norm(v) for e in (.05,1.,20.)})
            for label,A in cases.items():
                x=A*v
                obs=[]
                picks=[]
                for _ in range(12):
                    N=rand.normal(size=(m,n))/math.sqrt(n)
                    Y=N.copy()
                    Y[np.diag_indices(m)]+=x
                    u,s,V=svd(Y,full_matrices=False)
                    coef=((u.T*x)*V[:,:m]).sum(1)
                    f=s/np.hypot(s,shifts[:,None])
                    f=np.vstack((f,s))
                    rf=np.maximum(f@coef,0)**2/((f*f).sum(1)*(x@x))
                    Q=u@V
                    rop=max(0.,x@np.diag(Q)/x.sum())**2/op(Q)**2
                    gap=abs(rf[0]-rop*v.sum()**2/(m*(v@v)))
                    require(gap<1e-12,"effective rank")
                    k=int(np.argmax(rf))
                    # Independent left-Gram eigenproblem; never use U,V,s or coef.
                    vals,L=np.linalg.eigh(Y@Y.T)
                    diagonal=np.sum(L*(x[:,None]*(Y[:,:m].T@L)),axis=0)
                    q=1/np.sqrt(vals+shifts[:,None]**2)
                    q=np.vstack([q,np.ones(m)])
                    alt=np.maximum(q@diagonal,0)**2/((q*q)@vals*(x@x))
                    close(rf,alt,"independent grid",1e-10)
                    require(alt.max()-alt[k]<1e-11,"grid index")
                    picks.append(dict(k=k,independent_k=int(np.argmax(alt)),
                                      value=float(alt[k]),best=float(alt.max()),grid=alt.tolist(),
                                      raw=float(alt[0]),linear=float(alt[-1])))
                    obs.append([rop,rf[0],rf[-1],max(rf),gap])
                rows.append(dict(alpha=alpha,m=m,n=n,A=A,case=label,e=x@x/m,picks=picks,**stats(obs)))
    return dict(reps=12,fields=["raw_Op","raw_F","SGD_F","grid_max_F","identity_abs"],
                grid="zero, 61 geometric .001 to 1e4, infinity",rows=rows)


def check_power(p):
    require(len(p["rows"])==34,"power design")
    interior=0
    require(p["reps"]==12 and len({(r["alpha"],r["m"],r["case"]) for r in p["rows"]})==34,"power cases")
    for r in p["rows"]:
        a,m,e=r["alpha"],r["m"],r["e"]
        v=np.arange(1,m+1)**(-a)
        opq,fq,sg,best,gap=r["mean"]
        require(all(0<=q<=1 for q in (opq,fq,sg,best)) and 0<=gap<1.e-12 and
                max(fq,sg)<=best+1e-13,"power scores")
        require(len(r["picks"])==12,"grid draws")
        for t in r["picks"]:
            require(all(type(t[j]) is int and 0<=t[j]<=62 for j in ("k","independent_k"))
                    and 0<=max(t["raw"],t["linear"])<=t["best"]+1e-12<=1+1e-12
                    and min(t["raw"],t["linear"],t["value"])>=0 and abs(t["value"]-t["best"])<=1e-11,
                    "independent maximum")
            grid=t["grid"]
            require(len(grid)==63 and min(grid)>=0 and max(grid)<=1+1e-12 and
                    t["independent_k"]==int(np.argmax(grid)),"independent argmax")
            close([t["raw"],t["linear"],t["best"],t["value"]],
                  [grid[0],grid[-1],max(grid),grid[t["k"]]],"grid endpoint/index",1e-12)
            require(max(grid)-grid[t["k"]]<=1e-11,"grid tie")
            if t["best"]>max(t["linear"],t["raw"])+1e-9:
                require(0<t["k"]==t["independent_k"]<62,"interior index")
                interior+=1
        z=stats([[t["raw"],t["linear"],t["best"]] for t in r["picks"]])
        for name in ("mean","se"):
            close(r[name][1:4],z[name],"grid statistics",1e-10)
        close(fq,opq*v.sum()**2/m/(v@v),"effective rank")
        close(e,r["A"]**2*(v@v)/m,"power energy")
        if a>=.5:
            require(abs(sg-e/(1+e))<4*r["se"][2]+.002,"linear crossover")
            require(sg<=best+1e-13 and best-sg<.002,"grid crossover")
        if r["case"]=="strong":
            weak=next(i for i in p["rows"] if i["m"]==m and i["alpha"]==a and i["case"]=="weak")
            require(opq-weak["mean"][0]>.32 and
                    opq-weak["mean"][0]>5*math.hypot(weak["se"][0],r["se"][0]),"nuclear regimes")


    require(interior>0,"strict interior win")


def multi():
    rand=rng(SEED+7)
    m,n=160,320
    spike=np.array([3.,1.8,.6])
    samples=[]
    for _ in range(48):
        Y=rand.normal(size=(m,n))/math.sqrt(n)
        Y[np.arange(3),np.arange(3)]+=spike
        u,s,v=svd(Y,full_matrices=False)
        h=1+math.sqrt(m/n)
        coef=(u[:3]*spike[:,None])*v[:,:3].T
        w=weights(s[:2],m/n)
        samples.append([coef.sum(),coef.sum(0)@(s/np.hypot(s,h)),
                        u[0,1]**2+u[1,0]**2+v[0,1]**2+v[1,0]**2,
                        *np.diag(coef[:2,:2]),*(z[0]/z[1] for z in w.values())])
    ts=[predict(x,m/n) for x in spike]
    weights2=weights(np.array([r["top"] for r in ts[:2]]),m/n)
    targets=[sum(r[key]["pair"] for r in ts) for key in RAYS[:2]]+[0.,ts[0]["atom"],ts[1]["atom"]]
    targets.extend(z[0]/z[1] for z in weights2.values())
    return dict(m=m,n=n,reps=len(samples),spikes=spike.tolist(),targets=targets,
                fields=["raw","edge","cross_leakage","atom1","atom2","GD_ratio","Leeb_ratio"],**stats(samples))


def blocks(weight_fn):
    g=.5
    y=[]
    for x in [3.,1.8,1.25]:
        cl=math.sqrt((x*x-g/x**2)/(x*x+g))
        cr=math.sqrt((x*x-g/x**2)/(x*x+1))
        outer=np.outer([cl,math.sqrt(1-cl*cl)],[cr,math.sqrt(1-cr*cr)])
        loc=math.sqrt(x*x+1+g+g/x**2)
        y.append(loc)
        w=weight_fn(np.array([loc]),g)
        F,L=(w[k][0] for k in ("GD_F","Leeb"))
        target=np.diag([x,0.])
        close(norm(target-F*outer)**2,x*x-(x*cl*cr)**2,"F block")
        close(op(target-L*outer),x*math.sqrt(1-cr*cr),"operator block")
    w=weight_fn(np.array(y[:2]),g)
    require(abs(w["GD_F"][0]/w["GD_F"][1]-w["Leeb"][0]/w["Leeb"][1])>.1,"two-spike weights")


def ordered(t):
    for metric,sign in (("m_F",1),("Op",-1)):
        a,b,c=[sign*t[k][metric] for k in RAYS]
        require(a<b<c,"ray ordering")


def check_rank(mp):
    require(mp["repetitions"]==36 and mp["control_repetitions"]==96 and len(mp["rows"])==8 and mp["gd_absolute_guard"]==.02,"rank design")
    for row in mp["rows"]:
        x,g=row["x"],row["m"]/row["n"]
        o,t,ref=row["observed"],row["limit"],row["replicate"]
        check_prediction(x,g,t)
        ordered(t)
        ordered({k:{a:o[k+"."+a]["mean"] for a in ("m_F","Op")} for k in RAYS})
        require(set(o)==set(ref) and len(o)>30,"rank metrics")
        for stream in (o,ref):
            z=stream["left_minus_right"]
            close(z["mean"],stream["left2"]["mean"]-stream["right2"]["mean"],"paired overlaps")
            if g==.5 and x==3.:
                require(z["mean"]>5*z["se"],"signed rectangular contrast")
            for key in ("left2","right2","retained","retained_10"):
                require(0<=stream[key]["mean"]<=1,"projection fraction")
        for k,z in o.items():
            b=ref[k]
            require(min(z["se"],b["se"])>=0 and
                    abs(z["mean"]-b["mean"])<=4*math.hypot(z["se"],b["se"])+1e-12,
                    "replicate "+k)
        for i,j in zip(RAYS,RAYS[1:]):
            for a in ("m_F","Op"):
                contrast=o[i+"-"+j+"."+a]
                close(contrast["mean"],o[i+"."+a]["mean"]-o[j+"."+a]["mean"],"paired rank")
                require(abs(contrast["mean"])>2*contrast["se"],"paired direction")
        for k in RAYS:
            z=o[k+".pair"]
            require(abs(z["mean"]-t[k]["pair"])<4*z["se"]+.01*t[k]["pair"],"pair "+k)
        z=o["SGD.energy_per_row"]
        require(abs(z["mean"]-1-x*x/row["m"])<4*z["se"],"linear energy")
        if x>1.4:
            for k in ("GD_F","Leeb"):
                z=o[k+".F"]
                require(abs(z["mean"]-t[k]["F"])<4*z["se"]+.025*t[k]["F"],"retained ray")
            require(abs(o["GD_F.loss"]["mean"]-o["Leeb.loss"]["mean"])>1e-6,"distinct losses")


def check_bench(bench):
    require((bench["train"],bench["test"])==(16,32) and len(bench["cases"])==8,"bench split")
    for case,row in bench["cases"].items():
        methods=row["methods"]
        require(row["selected"]==max(row["train_F"],key=row["train_F"].get),"training grid")
        require(methods[row["selected"]]==methods["Tikhonov_grid"],"grid selection")
        for k,method in methods.items():
            require(all(0<=v<=1+1e-12 for v in method["mean"][:2]) and
                    all(v>=0 for v in method["se"]),"duality")
            close(method["mean"],row["control"][k]["mean"],"independent score")
            close(method["se"],row["control"][k]["se"],"independent SE")
        if case=="rank2_small":
            require(methods["GD_F"]["mean"]!=methods["Leeb"]["mean"],"distinct methods")
            gap=np.subtract(methods["Muon"]["mean"],methods["Tikhonov"]["mean"])
            require(np.all(gap[:2]*[-1,1]>4*np.array(methods["Muon"]["paired_se_vs_edge"][:2])),
                    "paired reversal")
        if case=="flat_high":
            require(methods["SGD"]["mean"][0]<methods["Muon"]["mean"][0],"flat ranking")
        if case=="dense_gauss_prior":
            close(methods["SGD"]["mean"][:2],methods["exact_posterior"]["mean"][:2],"posterior")


def check_paths(paths):
    require((paths["train"],paths["test"])==(4,6) and len(paths["ratios"])==4,"path split")
    for row in paths["ratios"].values():
        require(len(row)==5,"methods")
        for p in row.values():
            mat=np.array(p["losses"])
            require(mat.shape==(10,6) and np.all(mat>=0),"loss grid")
            train=mat[:4].mean(0)
            close(p["train"],train,"training paths")
            idx=int(np.argmin(train))
            require(p["lr"]==paths["steps"][idx],"training argmin")
            z=stats(mat[4:,idx])
            close(p["test"],mat[4:,idx],"held-out column")
            close([p["mean"],p["se"]],[z["mean"],z["se"]],"held-out SE")


def cheb_path(Y,limit,nu=1.):
    """Stream Phi_k, k=0,...,limit, on the SMALL side. No spectrum or spike."""
    m,n=Y.shape
    g=m/n
    Z=Y if nu==1. else Y/nu
    A=(Z@Z.T-(1+g)*np.eye(m))/(2*math.sqrt(g))
    prev=np.zeros_like(Y)
    cur=Y
    for k in range(limit+1):
        yield cur
        if k<limit:
            prev,cur=cur,2*(A@cur)-prev


def blind_filter(G,nu=1.):
    """Return (first degree or None, estimate in G units). No SVD."""
    require(math.isfinite(nu) and nu>0 and 1<len(G)<=G.shape[1],"noise units and shape")
    m,n=G.shape
    g=m/n
    for k,F in enumerate(cheb_path(G,math.ceil(math.log(m)**2),nu)):
        size=norm(F)
        if size**2>=nu**2*m*math.log(m)**2:
            D=F/size
            yhat=norm(G@D.T)/nu  # shared singular vectors, m by m
            amp=math.sqrt(max(0.,(yhat**2-1-g)**2-4*g))/yhat if yhat>1+math.sqrt(g) else 0.
            return k,nu*amp*D
    return None,np.zeros_like(G)


def centered_column(path):
    """Fixed Gram budget, unknown strength. Use only products of iterates."""
    last=path[-1]
    h=np.array([np.vdot(D,last)/len(last) for D in path])
    h[-1]-=1.
    return sum(a*D for a,D in zip(h,path))


def calibration(y,g):
    # Factored discriminant in (7), separate from the implementation.
    hi,lo=1+math.sqrt(g),1-math.sqrt(g)
    return math.sqrt((y-hi)*(y+hi)*(y-lo)*(y+lo))/y if y>hi else 0.


def stop_reference(Y,x,decomp,result):
    """Off path: use signed spectral weights, never the streamed iterates."""
    m,n=Y.shape
    g=m/n
    U,s,V=decomp
    j,F=result
    a=(s*s-1-g)/(2*math.sqrt(g))
    trace=[]
    ref=np.zeros_like(Y)
    y=amp=0.
    first=None
    for k in range(math.ceil(math.log(m)**2)+1):
        w=s*eval_chebyu(k,a)
        e=float(w@w)
        trace.append(e)
        if e>=m*math.log(m)**2:
            first=k
            y=math.sqrt(((s*w)@(s*w))/e)
            amp=calibration(y,g)
            ref=(U*(w*(amp/math.sqrt(e))))@V
            break
    require(j==first,"first spectral crossing")
    returned=float(norm(F))
    close(returned,amp,"calibrated amplitude",2e-10)
    require(norm(ref-F)<=2e-9*max(1.,amp),"calibrated matrix")
    target=np.zeros_like(F)
    target[0,0]=x
    loss=norm(target-F)**2
    close(loss,norm(target-ref)**2,"calibrated loss",2e-9)
    score=max(0.,F[0,0]/returned)**2 if returned else 0.
    draw=dict(degree=j,crossed=j is not None,miss=j is None,energy=trace,
              y_hat=y if j is not None else None,amplitude=returned,pairing=float(F[0,0]))
    return draw,[j if j is not None else 0,score,loss,float(returned==0.)]


def scale_controls(fn):
    Y=rng(SEED+12).standard_normal((128,256))/16
    Y[0,0]+=1.5
    j,F=fn(Y)
    require(j is not None and j>0 and norm(F)>0,"scale witness")
    stop_reference(Y,1.5,svd(Y,full_matrices=False),(j,F))
    for nu in (128.,1e-3):
        k,G=fn(Y*nu,nu)
        require(k==j,"original-unit crossing")
        require(norm(G/nu-F)<2e-10,"original-unit calibration")
    return j


def stop_controls():
    degree=scale_controls(blind_filter)
    # degree zero, crossing at the inclusive cap, miss, hit below calibration edge
    for Y,j,zero in [(3*np.eye(8),0,False),(.5*np.eye(2),1,True),
                     (np.zeros((8,16)),None,True),(2*np.eye(8),1,True)]:
        result=blind_filter(Y)
        stop_reference(Y,1.,svd(Y,full_matrices=False),result)
        require(result[0]==j and (norm(result[1])==0)==zero,"stop boundary")
    return dict(scales=[1.,128.,1e-3],degree=degree)


def scalar_oracle(s,c):
    # R_F on unit directions. Log-shift grid plus refinement; explicit mesh error.
    left,right=math.log(min(s))-math.log(1e4),math.log(max(s))+math.log(1e4)
    grid=np.linspace(left,right,math.ceil((right-left)/.003)+1)
    def objective(t):
        w=s/np.sqrt(s*s+np.exp(2*np.asarray(t)[...,None]))
        return np.maximum(w@c,0)**2/np.sum(w*w,axis=-1)
    values=objective(grid)
    j=int(np.argmax(values))
    opt=minimize_scalar(lambda t:-objective(t),method="bounded",
                        bounds=(grid[max(0,j-1)],grid[min(j+1,len(grid)-1)]))
    return float(max(values[j],-opt.fun,max(0.,c.sum())**2/len(s),max(0.,s@c)**2/(s@s)))


def identities():
    rows=[]
    for g in (.04,.25,.5,.99,1.):
        r=math.sqrt(g)
        a,b=(1-r)**2,(1+r)**2
        t,w=roots_legendre(96)
        angle=(t+1)*math.pi/2
        z=a+4*r*np.sin(angle/2)**2
        xi=(z-1-g)/(2*r)
        jac=math.pi*r*np.sin(angle)
        weight=jac*np.sqrt((b-z)*(z-a))/(2*math.pi*g)
        U=eval_chebyu(np.arange(17)[:,None],xi)
        gram=(U*(w*weight))@U.T
        for rho in (1.001,1.4,2.5):
            x=rho*g**.25
            y2=(1+x*x)*(1+g/x**2)
            p=(y2-1-g)/(2*r)
            v=eval_chebyu(np.arange(17),p)
            # Christoffel maximizer on the independent angular MP grid.
            u=v/norm(v)
            response=(u@v)**2/((w*weight)@((u@U)**2))
            rows.append(dict(g=g,rho=rho,weight_error=max(abs(weight-np.sin(angle)**2)),
                             gram_error=op(gram-np.eye(17)),bbp_error=abs(p-math.cosh(2*math.log(rho))),
                             kernel_error=abs(response/(v@v)-1)))
    return rows


def ideal(m,g,x,k):
    a=2*math.log(x/g**.25)
    y2=(1+x*x)*(1+g/x**2)
    u=np.sinh(a*np.arange(1,k+2))/math.sinh(a)
    t=y2*np.array([u[-1]**2,u@u])/m
    return (t/(1+t)).tolist()


def check_shares(t,m,g,x,k):
    # Independent geometric representation; no absolute error floor.
    lam=x*x/math.sqrt(g)
    r=lam**-2
    v=[lam**j*(1-r**(j+1))/(1-r) for j in range(k+1)]
    z=x*x+1+g+g/(x*x)
    target=[1/(1+(m/z)/h) for h in (v[-1]**2,math.fsum(u*u for u in v))]
    require(len(t)==2 and 0<t[0]<=t[1]<=1 and all(
        math.isclose(a,b,rel_tol=2e-12,abs_tol=0.) for a,b in zip(t,target)),"relative MP shares")


PHASE_FIELDS=["cheb","power","envelope","bulk_per_row","gram_error","outlier_share"]
SIZES=(64,192,384)
ASPECTS=(.5,1.)
REPS=12


def phase_case(m,g,rand):
    n=round(m/g)
    x=1.4*g**.25
    star=math.log(m)/(4*math.log(x/g**.25))
    cap=math.ceil(2.5*star)
    k=np.arange(cap+1)
    samples=[]
    baselines=[]
    discrepancies=[]
    stops=[]
    stop_draws=[]
    center=round(star)
    adaptive=[]
    for rep in range(REPS):
        Y=rand.normal(size=(m,n))/math.sqrt(n)
        Y[0,0]+=x
        # SVD for reference scores only. c gives pairing with the UNIT signal.
        U,s,V=svd(Y,full_matrices=False)
        c=U[0]*V[:,0]
        def rf(w):
            return float(max(0.,w@c)**2/(w@w)) if np.any(w) else 0.
        gd=weights(s,g)["GD_F"]
        baselines.append([rf(np.ones(m)),scalar_oracle(s,c),rf(gd),rf(s),max(0.,c[0])**2])
        W=s[:,None]*eval_chebyu(k,(s[:,None]**2-1-g)/(2*math.sqrt(g)))
        Q=np.linalg.qr(W,mode="reduced")[0]
        envelope=np.cumsum((Q.T@c)**2)
        gram=W[1:].T@W[1:]/m
        trial=[]
        path=[]
        for i,D in enumerate(cheb_path(Y,cap)):
            if i<=center:
                path.append(D)
            if i==center:
                F=centered_column(path)
                # Independent spectral synthesis, including the sign of the column.
                M=W[:,:i+1]
                h=M.T@W[:,i]/m
                h[-1]-=1.
                w=M@h
                require(norm(F-(U*w)@V)<1e-9*max(1.,norm(w)),"centered column")
                adaptive.append(max(0.,F[0,0])**2/norm(F)**2 if norm(F) else 0.)
                close(adaptive[-1],rf(w),"centered score",1e-9)
                path.clear()
            e=norm(D)**2
            score=max(0.,D[0,0])**2/e
            close(score,rf(W[:,i]),"recurrence score",2e-10)
            close(e/(W[:,i]@W[:,i]),1.,"recurrence norm",2e-10)
            if rep==0:
                discrepancies.append(norm(D-(U*W[:,i])@V)/math.sqrt(e))
            trial.append([score,rf(s*(s/s[0])**(2*i)),envelope[i],gram[i,i],
                          op(gram[:i+1,:i+1]-np.eye(i+1)),W[0,i]**2/e])
        samples.append(trial)
        draw,metrics=stop_reference(Y,x,(U,s,V),blind_filter(Y))
        stop_draws.append(draw)
        stops.append(metrics)
    data=np.array(samples)
    base=np.array(baselines)
    require(np.all(data[:,:,:2]<=data[:,:,2:3]+1e-10),"sample envelope")
    require(np.all(base[:,1]+1e-12>=base[:,[0,3]].max(1)),"scalar endpoints")
    return dict(m=m,n=n,g=g,x=x,critical=star,recurrence_error=max(discrepancies),
                gd_limit=((1-g/x**4)**2/((1+g/x**2)*(1+1/x**2))),
                adaptive_kernel=dict(k=center,draws=adaptive,**stats(adaptive)),
                baselines=dict(draws=base.tolist(),**stats(base)),
                stop=dict(draws=stop_draws,zero_count=int(sum(t[3] for t in stops)),**stats(stops)),
                curve=[dict(k=int(i),ratio=i/star,ideal=ideal(m,g,x,i),draws=data[:,i].tolist(),**stats(data[:,i]))
                       for i in k])


def refinements():
    angles=[]
    for g in (.25,.5,1.):
        for eps in (.1,.01,.001,.0001):
            x=g**.25*(1+eps)
            b=(1+math.sqrt(g))**2
            y2=(1+x*x)*(1+g/x**2)
            ratio=2*math.log1p(eps)/math.log(y2/b)
            angles.append([g,eps,ratio,eps*ratio,b/(2*math.sqrt(g))])
    rand=rng(SEED+9)
    trials=[]
    for _ in range(16):
        Y=rand.normal(size=(128,256))/16
        Y[0,0]+=3.
        Y[1,1]+=1.8
        U,s,V=svd(Y,full_matrices=False)
        c=(3*U[0]*V[:,0]+1.8*U[1]*V[:,1])/math.hypot(3,1.8)
        gd=weights(s,.5)["GD_F"]
        D=list(cheb_path(Y,9))[-1]
        D/=norm(D)
        trials.append([max(0.,3*D[0,0]+1.8*D[1,1])**2/(9+1.8**2),max(0.,c[0])**2,
                       max(0.,gd@c)**2/(gd@gd),norm(D-np.outer(U[:,0],V[0]))])
    return dict(near=angles,multi=stats(trials))


def verify_refinements(p):
    require([(a,b) for a,b,*_ in p["near"]]==[(a,b) for a in (.25,.5,1.)
            for b in (.1,.01,.001,.0001)],"near grid")
    for g,eps,ratio,val,limit in p["near"]:
        theta=2*math.log1p(eps)
        h=4*math.sqrt(g)*math.sinh(theta/2)**2/(1+math.sqrt(g))**2
        require(math.isclose(ratio,theta/math.log1p(h),rel_tol=2e-8),"near ratio")
        close([ratio*eps,limit],[val,(1+math.sqrt(g))**2/(2*math.sqrt(g))],"speedup")
        require(abs(val-limit)<3*eps,"near asymptote")
    top,single,all_gd,error=p["multi"]["mean"]
    require(0<=error<.005 and abs(top-single)<.005 and 0<=top<all_gd<=1,"dominant spike")


def wide_trial(m,g,rand,cap):
    # Gaussian row-first bidiagonal reduction, retaining the true right vector.
    n=round(m/g)
    x=1.4*g**.25
    first=x+rand.normal()/math.sqrt(n)
    tail=math.sqrt(rand.chisquare(n-1)/n)
    d=np.r_[math.hypot(first,tail),np.sqrt(rand.chisquare(np.arange(n-1,n-m,-1))/n)]
    l=np.r_[0.,np.sqrt(rand.chisquare(np.arange(m-1,0,-1))/n)]
    right=rand.normal(size=n-1)
    v=np.r_[first/d[0],right*(tail/d[0]/norm(right))]
    center=cap+1
    # row offset j, column i represents D[i,i+j-center].
    cur=np.zeros((2*cap+3,m))
    cur[center]=d
    cur[center-1]=l
    prev=np.zeros_like(cur)
    a=(d*d+l*l-1-g)/math.sqrt(g)
    b=l[1:]*d[:-1]/math.sqrt(g)
    sample=[]
    if m<=32:
        Y=np.zeros((m,n))
        Y[:,:m]=np.diag(d)+np.diag(l[1:],-1)
        direct=cheb_path(Y,cap)
    for k in range(cap+1):
        block=cur[center: center+cap+1,0]
        pairing=block@v[:cap+1]
        energy=np.vdot(cur,cur)
        if m<=32:
            D=next(direct)
            close([pairing,energy],[D[0]@v,norm(D)**2],"banded control",1e-10)
        sample.append(max(0.,pairing)**2/energy)
        if k<cap:
            out=a*cur-prev
            out[:-1,1:]+=b*cur[1:,:-1]
            out[1:,:-1]+=b*cur[:-1,1:]
            prev,cur=cur,out
    return sample


def wide():
    rand=rng(SEED+11)
    rows=[]
    for g in ASPECTS:
        wide_trial(24,g,rand,8)
        for m in (4096,65536):
            star=math.log(m)/(4*math.log(1.4))
            cap=math.ceil(1.55*star)
            x=1.4*g**.25
            draws=[wide_trial(m,g,rand,cap) for _ in range(8)]
            rows.append(dict(m=m,g=g,x=x,reps=8,draws=draws,gd_limit=predict(x,g)["atom"]**2/x**2,
                             ratios=(np.arange(cap+1)/star).tolist(),
                             **stats(draws)))
    return rows


def check_summary(row,samples,n,width,bounded,label):
    a=np.asarray(samples)
    require(a.shape==(n,width) and len(row["mean"])==len(row["se"])==width,label+" shape")
    for i in bounded:
        mu,se=row["mean"][i],row["se"][i]
        require(np.all((a[:,i]>=0)&(a[:,i]<=1+1e-12)) and 0<=mu<=1+1e-12 and
                0<=se and se**2<=mu*(1-mu)/(n-1)+1e-13,label+" score/SE")
    z=stats(a)
    for key in ("mean","se"):
        close(row[key],z[key],label+" "+key,2e-12)


def check_stop(row):
    m,g,x=row["m"],row["g"],row["x"]
    stop=row["stop"]
    cap=math.ceil(math.log(m)**2)
    threshold=m*math.log(m)**2
    obs=[]
    require(len(stop["draws"])==REPS,"stop draws")
    for i,t in enumerate(stop["draws"]):
        j=t["degree"]
        hit=j is not None
        require(t["crossed"] is hit and t["miss"] is (not hit) and
                (not hit or (type(j) is int and 0<=j<=cap)),"stop flags")
        e=t["energy"]
        require(len(e)==1+(j if hit else cap) and min(e)>0 and
                next((k for k,z in enumerate(e) if z>=threshold),None)==j,"first crossing")
        for z,r in zip(e,row["curve"]):
            bulk,_,share=r["draws"][i][3:]
            close(bulk,z*(1-share)/m,"stop energy decomposition",2e-9)
        y,a,p=t["y_hat"],t["amplitude"],t["pairing"]
        require((hit and y is not None and y>=0) or (not hit and y is None),"stop estimate")
        ref=calibration(y,g) if hit else 0.
        require(a>=0 and abs(p)<=a+1e-12 and (a>0)==(ref>0) and
                (a>0 or p==0),"stop zero and sign")
        close(a,ref,"stop amplitude",2e-10)
        score=max(0.,p/a)**2 if a else 0.
        if a and j<len(row["curve"]):
            close(score,row["curve"][j]["draws"][i][0],"stop pairing",2e-10)
        obs.append([j if hit else 0,score,x*x+a*a-2*x*p,float(a==0)])
    zeros=sum(v[3] for v in obs)
    require(type(stop["zero_count"]) is int and stop["zero_count"]==zeros,"stop count")
    require(len(stop["mean"])==4,"stop columns")
    _,sc,loss,rate=stop["mean"]
    require(rate==zeros/REPS and sc<=1-rate+1e-12 and loss>=0,"zero lattice")
    check_summary(stop,obs,REPS,4,(1,3),"stop")


def check_wide(rows):
    require([(r["g"],r["m"]) for r in rows]==[(g,m) for g in ASPECTS for m in (4096,65536)],"wide sizes")
    for r in rows:
        g,m,x=r["g"],r["m"],r["x"]
        star=math.log(m)/(4*math.log(1.4))
        mu=r["mean"]
        close([x,r["gd_limit"]],[1.4*g**.25,(1-g/x**4)**2/((1+g/x**2)*(1+1/x**2))],"wide limit")
        close(r["ratios"],np.arange(math.ceil(1.55*star)+1)/star,"wide degree")
        require(r["reps"]==8 and len(mu)==len(r["se"])==len(r["ratios"]) and
                all(0<=v<=1 for v in mu),"wide scores")
        check_summary(r,r["draws"],8,len(mu),range(len(mu)),"wide")
        require(mu[round(.5*star)]<.25*r["gd_limit"] and abs(mu[-1]-r["gd_limit"])<.035,"wide transition")


def phase():
    rand=rng(SEED+8)
    rows=[phase_case(m,g,rand) for g in ASPECTS for m in SIZES]
    profiles=[]
    # Deterministic MP/outlier proxy only; these dimensions are not simulated.
    for m in (10**6,10**24,10**96):
        g=.5
        x=1.4*g**.25
        star=math.log(m)/(4*math.log(1.4))
        for ratio in (.5,.8,1.,1.2,1.5):
            k=round(star*ratio)
            profiles.append(dict(m=m,k=k,ratio=k/star,share=ideal(m,g,x,k)))
    return dict(reps=REPS,units=stop_controls(),fields=PHASE_FIELDS,reference=["Muon","Tikhonov_sup","GD_SVD","linear","top"],
                share_order=["single_energy","kernel_energy"],pairing="returned matrix vs unit signal",
                adaptive=["k_or_zero","score","squared_loss","zero_return"],identity=identities(),
                proxy=profiles,rows=rows,refinements=refinements(),wide=wide())


def check_phase(p):
    verify_refinements(p["refinements"])
    check_wide(p["wide"])
    require(p["reps"]==REPS and p["fields"]==PHASE_FIELDS and
            p["reference"]==["Muon","Tikhonov_sup","GD_SVD","linear","top"] and
            p["adaptive"]==["k_or_zero","score","squared_loss","zero_return"] and
            p["share_order"]==["single_energy","kernel_energy"] and
            p["pairing"]=="returned matrix vs unit signal","phase fields")
    require(p["units"]==dict(scales=[1.,128.,1e-3],degree=3),"unit control")
    require([(r["g"],r["m"]) for r in p["rows"]]==[(g,m) for g in ASPECTS for m in SIZES],"phase design")
    require(len(p["identity"])==15 and len(p["proxy"])==15,"identity design")
    for t in p["identity"]:
        require(max(t[j] for j in t if j.endswith("_error"))<2e-11,"MP identity")
    design=[(m,f) for m in (10**6,10**24,10**96) for f in (.5,.8,1.,1.2,1.5)]
    for t,(m,f) in zip(p["proxy"],design,strict=True):
        star=math.log(m)/(2*math.log(1.4**2))
        k=round(f*star)
        require(t["m"]==m and type(t["k"]) is int and t["k"]==k,"proxy design")
        close(t["ratio"],k/star,"proxy ratio")
        check_shares(t["share"],m,.5,1.4*.5**.25,k)
    require(p["proxy"][-4]["share"][1]<1e-12 and p["proxy"][-2]["share"][0]>.999999,"proxy transition")
    for r in p["rows"]:
        g,m,x=r["g"],r["m"],r["x"]
        star=math.log(m)/(4*math.log(1.4))
        close([r["critical"],x,r["n"],r["gd_limit"]],
              [star,1.4*g**.25,m/g,predict(x,g)["atom"]**2/x**2],"threshold")
        require(r["recurrence_error"]<1e-9,"matrix recurrence")
        base=r["baselines"]
        check_summary(base,base["draws"],REPS,5,range(5),"baseline")
        raw,tik,gd,sg,top=base["mean"]
        require(all(0<=q<=1 for q in (raw,tik,gd,sg,top)) and tik>=max(raw,sg)-1e-12,"phase baselines")
        curve=r["curve"]
        require(len(curve)==1+math.ceil(2.5*star),"degree grid")
        last=0.
        for k,t in enumerate(curve):
            require(t["k"]==k,"degree")
            close(t["ratio"],k/star,"degree ratio")
            check_shares(t["ideal"],m,g,x,k)
            check_summary(t,t["draws"],REPS,6,(0,1,2,5),"degree")
            for i,(a,b,c,d,e,f) in enumerate(t["draws"]):
                before=curve[k-1]["draws"][i] if k else [0.]*6
                require(max(before[2],a,b)<=c+1e-10 and d>=0 and
                        max(before[4],abs(d-1))<=e+1e-10,"Gram and oracle bounds")
                if not k:
                    close([a,b,c],[base["draws"][i][3]]*3,"linear draw")
            u,powq,opt,bulk,err,share=t["mean"]
            require(all(0<=v<=1+1e-12 for v in (u,powq,opt,share)) and
                    0<=bulk and 0<=err and max(last,u,powq)<=opt+1e-10,"polynomial envelope")
            last=opt
        close(curve[0]["mean"][:2],[sg,sg],"degree zero")
        adapt=r["adaptive_kernel"]
        require(adapt["k"]==round(star) and len(adapt["draws"])==REPS,"centered design")
        for val,trial in zip(adapt["draws"],curve[adapt["k"]]["draws"]):
            require(0<=val<=trial[2]+1e-10,"centered oracle")
        z=stats(adapt["draws"])
        close([adapt["mean"],adapt["se"]],[z["mean"],z["se"]],"centered statistics")
        check_stop(r)
        sc=r["stop"]["mean"][1]
        if m==max(SIZES):
            u,q=curve[-1]["mean"][:2]
            require(u>max(q,tik) and abs(u-gd)<.08 and sc>tik,"finite transition")


BOUNDARY=tuple((x,g) for g in (.5,.9999,1.) for x in (g**.25-1e-5,g**.25,g**.25+1e-5))
LARGE=((1e4,.5),(1e6,.5))


def numeric_guard(item,field=""):
    if isinstance(item,dict):
        for key,value in item.items():
            numeric_guard(value,key)
    elif isinstance(item,list):
        for v in item:
            numeric_guard(v,field)
    elif isinstance(item,(int,float,np.number)):
        require(math.isfinite(item),"finite "+field)
        if field.endswith(("_se","_error")) or field in ("error","se","paired_se_vs_edge","balance","energy_identity","lyapunov"):
            require(item>=0,"negative "+field)


def validate(obj,check_digest=True):
    require(obj["schema"]==4 and obj["seed"]==SEED and all(isinstance(obj[f],str) and obj[f]
            for f in ("python","numpy","scipy")),"provenance")
    require(obj["source_sha256"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"source")
    require(obj.get("rejected")==planned(),"mutation ledger")
    numeric_guard(obj)
    check_phase(obj["phase"])
    check_rank(obj["mp"])
    check_dense(obj["dense"])
    check_iterations(obj["gram"])
    check_dynamics(obj["dynamics"])
    check_bench(obj["one_step"])
    check_paths(obj["paths"])
    check_power(obj["power"])
    blocks(weights)
    r=obj["multi"]
    require(len(r["mean"])==len(r["targets"])==len(r["se"])==7,"multi design")
    def anchor(x):
        cl=math.sqrt((1-.5/x**4)/(1+.5/x**2))
        cr=math.sqrt((1-.5/x**4)/(1+1/x**2))
        return np.array([x*cl*cr,x*cr/cl])
    close(r["targets"][5:],anchor(3.)/anchor(1.8),"independent ratio anchors")
    for i,(a,b,s) in enumerate(zip(r["mean"],r["targets"],r["se"])):
        require((0<=a<.012 if i==2 else abs(a-b)<4*s),"multi-spike")
    require(r["mean"][5]-r["mean"][6]>.15,"ratio separation")
    for key,points in (("boundary",BOUNDARY),("large",LARGE)):
        require(len(obj[key])==len(points) and {(z["x"],z["g"]) for z in obj[key]}==set(points),"probe tuples")
        for z in obj[key]:
            check_prediction(z["x"],z["g"],z["result"])
    require(obj.get("corruptions")==list(attacks(deepcopy(obj))),"corruption ledger")
    if check_digest:
        require(obj.get("payload_sha256")==seal(obj),"payload integrity")


def mutate(plan=False):
    # Compile a one-expression substitution in a private namespace. Run the
    # original and mutant on identical inputs; only the named failure counts.
    caught=[]
    def trial(fn,before,after,probe,reason):
        source=inspect.getsource(fn)
        require(source.count(before)==1,"mutation site "+before)
        if plan:
            caught.append(dict(kernel=fn.__name__,original=before,mutated=after,test=reason))
            return
        probe(fn)
        env=globals().copy()
        exec(compile(source.replace(before,after),"<kernel mutation>","exec"),env)
        try:
            probe(env[fn.__name__])
        except AssertionError as e:
            require(str(e)==reason,"unexpected rejection "+str(e))
            caught.append(dict(kernel=fn.__name__,original=before,mutated=after,test=reason))
        else:
            raise AssertionError("surviving mutant: "+after)

    def rank(x):
        return lambda fn:check_prediction(x,.5,fn(x,.5))
    trial(predict,"bulk = small*(2/math.pi)*integ","bulk = 0.",rank(.45),"cut vs axis")
    trial(predict,"bulk, e, top = small","bulk, e, top = t2-atom*y",rank(1e4),"tiny bulk")
    trial(predict,"x > g**.25","x > math.sqrt(g)",rank(.78),"rectangular overlaps")
    trial(predict,"left2=cl, right2=cr","left2=cr, right2=cl",rank(1.45),"rectangular overlaps")
    trial(weights,"np.sqrt(x2*(x2+g)/(x2+1))","disc/s",blocks,"operator block")
    trial(weights,"disc/np.maximum(s,1e-100)","np.sqrt(x2)",blocks,"F block")

    def small_gram(fn):
        G=np.diag([10.,1.])
        D=fn(G,1.,1e-7,"NS")[0]
        require(op(D-polar(G,1.))<1e-7,"shifted target")
    trial(_iterate,"GG+tau*tau*I","GG",small_gram,"shifted target")
    def rotation(fn):
        O=np.array([[.6,-.8],[.8,.6]])
        G=(O*[1e4,1.])@O.T
        D=fn(G,1.,1e-7,"scaled_Halley")[0]
        require(op(D-polar(G,1.))<1e-7,"rotation guard")
    trial(gram,"if reason:","if False:",rotation,"rotation guard")
    def dense_probe(fn):
        close(fn(.3,.7,1+math.sqrt(.5)),[.465724,.368474],"rectangular trace",6e-7)
    trial(equivalent,"a=u+r+(1-g)/u","a=u+r",dense_probe,"rectangular trace")
    def block_probe(fn):
        Y=rng(22).normal(size=(4,2,3))
        close(fn(Y,.4),[polar(y,.4) for y in Y],"matrix damping")
    trial(response23,"R[:,0,0]+tau*tau","R[:,0,0]",block_probe,"matrix damping")
    trial(dynamics,"leading=step*b/(4*a)","leading=step*a/(4*b)",lambda fn:check_dynamics(fn()),"leading risk")
    trial(paths,"np.argmin(raw[:4].mean(0))","np.argmin(raw[4:].mean(0))",lambda fn:check_paths(fn()),"training argmin")
    def score_probe(fn):
        close(fn(np.diag([4.,1.]),np.eye(2))[:2],[25/34,1.],"dual geometry")
    trial(scores,"np.linalg.svd(S,compute_uv=False).sum()","norm(S)",score_probe,"dual geometry")
    def recurrence(fn):
        Y=rng(99).normal(size=(6,12))/math.sqrt(12)
        U,s,V=svd(Y,full_matrices=False)
        for k,D in enumerate(fn(Y,5)):
            close(D,(U*(s*eval_chebyu(k,(s*s-1.5)/math.sqrt(2))))@V,"Chebyshev recurrence")
    trial(cheb_path,"2*(A@cur)-prev","2*(A@cur)+prev",recurrence,"Chebyshev recurrence")
    trial(cheb_path,"(1+g)*np.eye(m)","np.eye(m)",recurrence,"Chebyshev recurrence")
    def observed(fn):
        z=fn(64,128,3.,36,rng(72),.02)
        close(z["left2"]["mean"]-z["right2"]["mean"],z["left_minus_right"]["mean"],"paired overlaps")
    trial(rank_draws,'add("left2",u[0,0]**2)\n        add("right2",v[0,0]**2)',
          'add("left2",v[0,0]**2)\n        add("right2",u[0,0]**2)',observed,"paired overlaps")
    trial(power,"max(rf),gap","rf[-1],gap",lambda fn:check_power(fn()),"grid statistics")
    def ratio(fn):
        r=fn()
        close(r["targets"][5:],[1.97382343,1.72964780],"ratio anchor",1e-8)
    trial(multi,"targets.extend(z[0]/z[1]","targets.extend(.5+z[0]/z[1]",ratio,"ratio anchor")
    def calibration_probe(fn):
        Y=3*np.eye(8)
        stop_reference(Y,1.,svd(Y,full_matrices=False),fn(Y))
    trial(blind_filter,"nu*amp*D","10*nu*amp*D",calibration_probe,"calibrated amplitude")
    trial(blind_filter,"nu**2*m","m",scale_controls,"original-unit crossing")
    trial(blind_filter,"nu*amp*D","amp*D",scale_controls,"original-unit calibration")

    def centered_probe(fn):
        Y=rng(551).normal(size=(32,64))/8
        Y[0,0]+=1.4
        U,s,V=svd(Y,full_matrices=False)
        w=s[:,None]*eval_chebyu(np.arange(4),(s[:,None]**2-1.5)/math.sqrt(2))
        ref=w@(w.T@w[:,-1]/len(Y))-w[:,-1]
        close(fn(list(cheb_path(Y,3))),(U*ref)@V,"central degree synthesis",2e-10)
    trial(centered_column,"h[-1]-=1.","h[-1]-=0.",centered_probe,"central degree synthesis")
    def small_share(fn):
        x=1.4*.5**.25
        check_shares(fn(10**96,.5,x,82),10**96,.5,x,82)
    trial(ideal,"t/(1+t)","1-1/(1+t)",small_share,"relative MP shares")
    def huge_probe(fn):
        with np.errstate(over="ignore"):
            d=fn(np.array([[1.3e308]]),1.3e308,1e-7,"NS")[0]
        close(d[0,0],math.sqrt(.5),"analytic scalar",1e-8)
    trial(gram,"ref=polar(H,t)","ref=polar(G,tau)",huge_probe,"analytic scalar")
    return caught


def probes(j):
    rows=j["mp"]["rows"]
    low=[r["observed"] for r in rows if r["x"]==.45]
    for o in low:
        for k in ("Muon","Tikhonov","SGD"):
            o[k+".m_F"]["mean"]=0.
    yield "A1 erase subcritical scores"
    for o in low:
        for m in ("m_F","Op"):
            a,b=o["Muon."+m],o["SGD."+m]
            a["mean"],b["mean"]=b["mean"],a["mean"]
    yield "A2 reverse observed order"
    for k in ("GD_F","Leeb"):
        rows[6]["observed"][k+".F"]["mean"]=0.
    yield "A3 zero strong estimators"
    j["dense"]["observed"][0]-=.119
    yield "A4 dense bias"
    for r in j["gram"]["rows"][:2]:
        r["k"]=999999
        yield "A5 count "+r["method"]
    for r in j["dynamics"]["small_eta"]:
        r["observed"]*=1.179
    yield "A6 stationary bias"
    j["dynamics"]["raw_lattice_risk"]=-999.
    yield "A7 negative lattice risk"
    j["dynamics"]["omitted_boundary_flux"]=1.
    yield "A7 boundary leak"
    j["one_step"]["cases"]["rank2_small"]["methods"]["Muon"]["mean"][0]=.99
    yield "A7 invented rank two"
    for r in rows:
        t=r["limit"]
        t["left2"],t["right2"]=t["right2"],t["left2"]
    yield "C swap left/right"
    for r in rows:
        for k in ("F","Op","cos","loss"):
            r["observed"]["Leeb."+k]=deepcopy(r["observed"]["GD_F."+k])
    yield "C clone shrinker MC"
    for r in j["one_step"]["cases"].values():
        r["methods"]["Leeb"]=deepcopy(r["methods"]["GD_F"])
    yield "C clone shrinker bench"
    j["gram"]["rows"][0]["k"]=100000
    yield "C count"
    j["paths"]["ratios"]["high"]["SGD"]["lr"]=999
    yield "C learning rate"
    j["mp"]["rows"][0]["limit"]["bbp"]=1.7
    yield "legacy BBP"
    j["mp"]["rows"][0]["limit"]["Muon"]["bulk"]=0.
    yield "legacy bulk"
    j["dense"]["limit"][0]=-4.
    yield "legacy limit"
    j["gram"]["rows"][0]["error"]=.1
    yield "legacy accuracy"
    j["dynamics"]["lyapunov"]=.1
    yield "legacy Lyapunov"
    j["one_step"]["cases"]["flat_high"]["methods"]["SGD"]["mean"][0]=2.
    yield "legacy duality"
    j["paths"]["ratios"]["small"]["Tikhonov"]["mean"]=-1.
    yield "legacy holdout"


def r2_attacks(j):
    j["mp"]["rows"][3]["observed"]["left2"]["mean"]-=.02
    yield "paired projection"
    j["power"]["rows"][0]["picks"][0]["k"]=999
    yield "invalid grid index"
    for key in ("mean","targets"):
        j["multi"][key][5]+=.5
    yield "joint ratio drift"
    j["gram"]["extremes"][4]["bound"]=1
    yield "bound after abort"
    j["gram"]["rows"][18]["analytic_error"]=-1
    yield "negative analytic error"
    j["dynamics"]["nonlinear"][0]["rows"][0]["leading_se"]=-999
    yield "negative leading SE"
    j["one_step"]["cases"]["flat_high"]["methods"]["Muon"]["paired_se_vs_edge"][0]=-1
    yield "negative paired SE"
    j["power"]["rows"][0]["mean"][3]=2
    yield "power outside unit interval"
    for a in ("limit","coarse"):
        j["dense"]["additional"][1][a][0]+=.1
    yield "joint tail drift"
    j["boundary"]=[deepcopy(j["boundary"][0]) for _ in range(9)]
    yield "duplicate boundaries"
    j["source_sha256"]="0"*64
    yield "foreign source"
    j["rejected"]=j["rejected"][:1]
    yield "incomplete mutation ledger"
    j["corruptions"]=[]
    yield "missing corruption ledger"
    j["large"][0]["result"]["SGD"]["bulk"]=0.
    yield "lost tiny bulk"
    j["phase"]["rows"][0]["curve"][0]["ratio"]=1.
    yield "wrong scaling"
    j["phase"]["rows"][0]["curve"][1]["mean"][2]=0.
    yield "false polynomial optimum"
    j["phase"]["identity"][0]["gram_error"]=.2
    yield "false MP Gram"
    j["phase"]["rows"][0]["stop"]["se"][0]=float("inf")
    yield "nonfinite SE"


def r3_attacks(j):
    p=j["phase"]
    r=p["rows"][0]
    wide=p["wide"][0]
    central=round(1/wide["ratios"][1])
    wide["mean"][central]=0.
    yield "wide central degree"
    wide["mean"][0]=.25
    yield "wide degree zero"
    wide["se"][central]*=2
    yield "wide center SE"
    stop=r["stop"]
    stop["mean"][2]=1e6
    yield "stop loss"
    stop["mean"][1]=.99
    yield "stop score"
    stop["mean"][3]=1.
    yield "false zero rate"
    stop["se"][2]*=2
    yield "stop loss SE"
    stop["draws"][0]["amplitude"]*=10
    yield "stop calibration"
    stop["draws"][0]["pairing"]*=-1
    yield "stop sign"
    stop["draws"][0]["degree"]=0
    yield "stop degree"
    stop["draws"][0]["miss"]=True
    yield "stop miss"
    stop["zero_count"]+=1
    yield "zero lattice"
    for i,name in enumerate(PHASE_FIELDS):
        r["curve"][-1]["mean"][i]=1. if i==2 else 0.
        yield "last degree "+name
    r["curve"][round(r["critical"])]["mean"][0]=0.
    yield "dense central degree"
    r["adaptive_kernel"]["mean"]=0.
    yield "centered column score"
    r["curve"][-1]["se"][2]=.5
    yield "impossible score SE"
    p["proxy"][-5]["share"][0]=0.
    yield "erased tiny share"
    p["proxy"][0]["ratio"]=5.
    yield "proxy ratio"
    p["proxy"][1]["m"]=10**5
    yield "foreign proxy design"
    p["refinements"]["near"][1]=deepcopy(p["refinements"]["near"][0])
    yield "duplicate near grid"
    p["refinements"]["near"][0][2]*=1.0001
    yield "near ratio"
    j["power"]["rows"][0]["picks"][0]["k"]=0
    yield "raw index with linear value"
    j["gram"]["scalars"][-1]["weight"]=0.
    yield "overflowed SVD"


def attacks(j):
    yield from probes(j)
    yield from r2_attacks(j)
    yield from r3_attacks(j)


@lru_cache(None)
def planned():
    return mutate(plan=True)


def seal(j):
    values={k:v for k,v in j.items() if k!="payload_sha256"}
    return hashlib.sha256(json.dumps(values,sort_keys=True,allow_nan=False).encode()).hexdigest()


def verify_record(j):
    # Attack the semantic layer, not just the byte checksum. Restore containers
    # in place between yields so references inside probes remain live.
    def reset(dst,src):
        items=src.items() if isinstance(src,dict) else enumerate(src)
        for k,v in items:
            if isinstance(v,(dict,list)) and len(dst[k])==len(v):
                reset(dst[k],v)
            else:
                dst[k]=deepcopy(v)
    copy=deepcopy(j)
    killed=[]
    for name in attacks(copy):
        require(copy!=j,"ineffective attack "+name)
        try:
            validate(copy,check_digest=False)
        except AssertionError:
            killed.append(name)
        else:
            raise AssertionError("accepted "+name)
        reset(copy,j)
        require(copy==j,"probe reset")
    require(killed==j["corruptions"],"corruption coverage")
    return len(killed)


def build():
    def cases(points):
        return [dict(x=x,g=g,result=predict(x,g)) for x,g in points]
    obj=dict(schema=4,seed=SEED,numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0],
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             mp=mc(),dense=dense(),gram=iterations(),dynamics=dynamics(),one_step=bench(),paths=paths(),
             multi=multi(),power=power(),boundary=cases(BOUNDARY),large=cases(LARGE),phase=phase())
    obj["rejected"]=mutate()
    obj["corruptions"]=list(attacks(deepcopy(obj)))
    obj["payload_sha256"]=seal(obj)
    validate(obj)
    verify_record(obj)
    validate(obj)
    return obj


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true",help="regenerate (also the default)")
    mode.add_argument("--check",action="store_true",help="recompute, require identical local bytes")
    mode.add_argument("--validate",action="store_true",help="numerical checks on stored data, not byte replay")
    args=parser.parse_args()
    start=time.perf_counter()
    if args.validate:
        obj=json.loads(CERT.read_bytes())
        validate(obj)
        print("stored numerical invariants; no local regeneration;",verify_record(obj),"corruptions")
        return
    obj=build()
    data=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("ascii")
    validate(json.loads(data))
    for dest in (CERT,COMPAT):
        if dest==COMPAT and not dest.exists():
            print("optional compatibility copy absent")
            continue
        if not args.check:
            dest.write_bytes(data)
        got=dest.read_bytes()
        require(got==data,"replay mismatch "+str(dest))
        validate(json.loads(got))
        print("byte-identical" if args.check else "generated",dest.relative_to(ROOT),got.splitlines()[0],
              len(got),hashlib.sha256(got).hexdigest(),"kernel mutants",len(obj["rejected"]),
              "corruptions",len(obj["corruptions"]))
    print("elapsed %.3fs"%(time.perf_counter()-start))


if __name__=="__main__":
    main()
