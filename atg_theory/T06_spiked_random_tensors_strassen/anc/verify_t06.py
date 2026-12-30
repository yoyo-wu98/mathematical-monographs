#!/usr/bin/env python3
"""CPU checks for rectangular filtering. Keep the release PDF beside paper.tex."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import sympy as sy
import mpmath as mp

def require(ok, why):
    if not ok:
        raise ValueError(why)

def unit(x):
    return x / np.linalg.norm(x)

def frac(x):
    return mp.nstr(x, 51)

def cuts(dims):
    N = math.prod(dims)
    # Only subsets containing axis zero, then turn short side to the left.
    for mask in range(1,2**len(dims)-1,2):
        a = math.prod(d for j,d in enumerate(dims) if mask >> j & 1)
        yield min(a,N//a),max(a,N//a)

def pval(x,k,s=0):
    a,b = 0,1
    for _ in range(k):
        a,b = b,x*b-a
    return b+s*a

def address(xs,weights,copies,split):
    i,j,k = split
    return min(copies*weights[other]*abs(xs[other]-xs[h])
               +min(weights[i],weights[j]+weights[k])*abs(xs[i]-xs[h])
               for h,other in [(j,k),(k,j)])

def identities():
    mp.mp.dps = 65
    s,r,x,t = sy.symbols("s r x t", positive=True)
    gamma = s**2
    theta = r*sy.sqrt(s)
    rho2 = (theta**2+1)*(theta**2+gamma)/theta**2
    require(sy.simplify((rho2-1-gamma)/s-r**2-r**-2)==0,"BBP transform")
    L = (1-gamma/theta**4)/(1+gamma/theta**2)
    R = (1-gamma/theta**4)/(1+1/theta**2)
    require(sy.simplify(L-(1-r**-4)/(1+s/r**2))==0,"left overlap")
    require(sy.simplify(rho2*R/(r**2*s)-(1-r**-4)*(1+s/r**2))==0,
            "contracted overlap")
    require(sy.simplify((x+1/x+sy.sqrt((x+1/x)**2-4)).subs(x,4)-8)==0,
            "inverse map")
    # First column of the Jacobi recurrence, and deformed spectral Gram.
    K=7
    J=sy.zeros(K+2)
    for j in range(K+1):
        J[j,j+1]=J[j+1,j]=1
    e=sy.eye(K+2)[:,0]
    def basis(B,c):
        f,g=0*e,e
        cols=[]
        for j in range(K+1):
            cols.append(g+c*f)
            f,g=g,(B*g-f).expand()
        return sy.Matrix.hstack(*cols)
    F=basis(J-s*e*e.T,s)
    require(F.T*F==sy.eye(K+1),"MP orthogonality")
    D=basis(J+t*e*e.T,0)
    require(all(D[i,j]==(t**(j-i) if i<=j else 0)
                for i in range(K+2) for j in range(K+1)),"deformation")
    require(sy.expand((D.T*D)[K,K]-sum(t**(2*i) for i in range(K+1)))==0,
            "restart variance")
    for k in range(1,9):
        require(sy.cancel(pval(t+1/t,k)-(t**(k+1)-t**(-k-1))/(t-1/t))==0,
                "Chebyshev value")
    # Scalar resolvent underlying the polar integral (square aspect, r=1).
    m = lambda z: 2/(z*z+mp.sqrt(z**4+4*z*z))
    I = 2/mp.pi*mp.quad(lambda z: m(z)/(1+2*m(z)),[0,1,mp.inf])
    require(abs(I-2/mp.pi)<mp.mpf("1e-54"),"polar integral")
    # Uniform signal argument: a balanced cut, and two unbalanced cuts.
    rows=[]
    for a,b in sorted(cuts([16,16,256])):
        beta=32
        require(sy.simplify(beta/sy.sqrt(b)/(sy.Rational(a,b)**sy.Rational(1,4)))==2,
                "common SNR")
        degree=mp.log(a)/(4*mp.log(2))
        require(abs(degree-round(float(degree)))<mp.mpf("1e-54"),"degree")
        rows.append([a,b,16,int(mp.nint(degree))])
    require(rows==[[16,4096,16,1]]*2+[[256,256,16,2]],"balancing")
    costs=[address([0,1,8],[1,1,2],6,q) for q in [(0,1,2),(1,0,2),(2,0,1)]]
    require(costs==[50,55,20],"wire cost")
    # A cut count over unit intervals independently prices the three optima.
    for C,pairs in zip(costs,[[(1,8,6),(0,8,1)],[(0,8,6),(1,8,1)],
                              [(0,1,6),(1,8,2)]]):
        require(C==sum(w for l,h,w in pairs for j in range(8) if l<=j<h),
                "integrated flattening ranks")
    # Exact best gain at first degree one, r=1/2.
    G=(D.T*D)[:2,:2].subs(t,sy.Rational(1,4))
    top=max(G.eigenvals(),key=float)
    require(sy.simplify(top-(33+sy.sqrt(65))/32)==0,"bank eigenvalue")
    u=mp.mpf(1)/2
    sig=(33+mp.sqrt(65))/32
    rate=1/(2*u*u*sig)
    require(rate<mp.mpf("1.7")<1/(2*u*u*(1+u**4)),"bank separation")
    xi=mp.mpf("1.4")
    critical=mp.log(4096)/(4*mp.log(xi))
    require(abs(xi**(4*critical)/4096-1)<mp.mpf("1e-56"),"window identity")
    for b in range(1,10):
        costs_b=[address([0,1,8],[1,1,2],b,q) for q in [(0,1,2),(1,0,2),(2,0,1)]]
        require(costs_b==[7*b+8,8*b+7,b+14],"copy crossover")
    one=[address([0,1,8],[1,1,2],1,q) for q in [(0,1,2),(1,0,2),(2,0,1)]]
    require(one==[15]*3,"single-copy flip")
    return dict(cuts=rows,wire=costs,one_copy=one,log_budget=[50,55,40],
                polar_square=frac(I),K4096=frac(critical),bank_rate=frac(rate),
                bank_gain=str(top),mp_dps=mp.mp.dps)

def gram_op(X):
    m,M=X.shape
    return lambda v:(X@(X.T@v)-(M+m)*v)/math.sqrt(m*M)

def chain(op,g,s,k):
    prev=np.zeros_like(g)
    f=g
    for j in range(k+1):
        yield f+s*prev
        if j<k:
            prev,f=f,op(f)-prev

def filtered(X,g,k):
    for v in chain(gram_op(X),g,math.sqrt(X.shape[0]/X.shape[1]),k):
        pass
    return unit(v)

def limits(m,M,t):
    return 2+2*(1+math.sqrt(m/M))*(t+1)/math.sqrt(m)+(t+1)**2/math.sqrt(m*M)

def invert(h):
    h=max(2.,h)
    return math.sqrt((h+math.sqrt(h*h-4))/2)

def stop(X,g,t,cap):
    m,M=X.shape
    s=math.sqrt(m/M)
    B=limits(m,M,t)
    A=2*m**0.125
    op=gram_op(X)
    for j,v in enumerate(chain(op,unit(g),s,cap)):
        if np.linalg.norm(v)>A*pval(B,j,s):
            q=unit(v)
            h=float(q@op(q))
            return j,q,invert(h),h
    return None

def simulate_big():
    # Largest short side = 4096. One observation; no dense Gram is formed.
    rng=np.random.default_rng(60219)
    dims=(4096,64,64)
    Z=rng.standard_normal(dims)
    u,v,w=[unit(rng.standard_normal(d)) for d in dims]
    G=[rng.standard_normal(d) for d in dims]
    truth=(u,v,w)
    row=np.outer(v,w).reshape(-1)
    tpl=u[:,None]*row
    records=[]
    short_edges=[]
    last=0.
    for r in (0.,0.85,1.5,2.,4.,8.):
        Z.reshape(4096,-1)[:]+=(r-last)*64*tpl
        last=r
        measures=[]
        for i in range(3):
            X=np.moveaxis(Z,i,0).reshape(dims[i],-1)
            m,M=X.shape
            t=math.sqrt(2*math.log(m))
            out=stop(X,G[i],t,24)
            if r==1.5 and m==64:
                # Small, separate diagnostic. The filter remains matrix-free.
                eig=np.linalg.eigvalsh((X@X.T-(m+M)*np.eye(m))/math.sqrt(m*M))
                B=limits(m,M,t)
                require(np.max(abs(eig))<B and out is None,"short-cut abstention")
                short_edges.append([i,round(B,5),round(float(eig[0]),5),
                                    round(float(eig[-1]),5)])
            if out is None:
                measures.append(None)
            else:
                j,q,estimate,h=out
                obs=float(q@truth[i])**2
                s=math.sqrt(m/M)
                theory=(1-r**-4)/(1+s/r**2) if r>1 else 0.
                B=limits(m,M,t)
                A=2*m**0.125
                E=B+2*r*math.sqrt(s)*(1+t/math.sqrt(m))
                require(abs(estimate**2-r*r)<=E+(r*r+2*E)/A**2+1,
                        "finite amplitude bound on this draw")
                if r*r>2*E:
                    require(math.sqrt(max(0,1-obs))<=E/(r*r-E)+1/A,"finite angle")
                measures.append([j,round(estimate,5),round(obs,5),round(theory,5)])
            del X
        records.append([r,measures])
    return records,short_edges

def tensor_trials():
    rng=np.random.default_rng(116)
    # Shared cube. True directions are coordinate vectors by invariance.
    n=64
    rows=[]
    for r,K in [(0.7,2),(1.8,0),(1.8,1),(1.8,3)]:
        values=[]
        for _ in range(24):
            X=rng.standard_normal((n,n*n))
            X[0,0]+=r*n**.75
            q=filtered(X,rng.standard_normal(n),K)
            T=(q@X).reshape(n,n)
            a=filtered(T,rng.standard_normal(n),5)
            b=unit(T.T@a)
            z=unit(X@np.outer(a,b).reshape(-1))
            values.append([q[0]**2,abs(T[0,0])/math.sqrt(n),a[0]**2,z[0]**2])
        rows.append([r,K,np.mean(values,axis=0).round(5).tolist()])
    return rows

def score_winner(scores):
    """First maximum. No access to the spike or candidate labels."""
    scores=np.asarray(scores)
    require(scores.ndim==1 and np.all(np.isfinite(scores)), "invalid scores")
    return int(np.argmax(scores))

def choose(X,As,Bs):
    # Rows are candidates, in (first start, probe) order.
    Y=(As[:,:,None]*Bs[:,None,:]).reshape(len(As),-1)@X.T
    i=score_winner(np.linalg.norm(Y,axis=1))
    return As[i],Bs[i],unit(Y[i])

def mixture(r):
    t=r*r
    D=np.array([[1.,t],[0.,1.]])
    c=np.linalg.eigh(D.T@D)[1][:,-1]
    return c*np.sign(c[1])

def joint_bank():
    """Pair starts across filters and nest L=1 in L=8 on the same tensor."""
    rng=np.random.default_rng(27511)
    n,J,L,ell,reps=36,128,8,3,24
    rows=[]
    for r in (.5,.8):
        vals=np.empty((reps,2,2,4))
        for rep in range(reps):
            X=rng.standard_normal((n,n*n))
            X[0,0]+=r*n**.75
            G=rng.standard_normal((n,J))
            probes=rng.standard_normal((J,n,L))
            P1=gram_op(X)(G)+G/math.sqrt(n)
            for k,c in enumerate(([0.,1.],mixture(r))):
                Q=(c[0]*G+c[1]*P1).T
                Q/=np.linalg.norm(Q,axis=1,keepdims=True)
                raw=(Q@X).reshape(J,n,n)
                TT=raw.transpose(0,2,1)
                H=raw@TT/n-2*np.eye(n)
                prev,y=np.zeros_like(probes),probes
                for _ in range(ell):
                    prev,y=y,H@y-prev
                A=y+prev
                A/=np.linalg.norm(A,axis=1,keepdims=True)
                B=TT@A
                B/=np.linalg.norm(B,axis=1,keepdims=True)
                require(np.allclose(A[0,:,0],filtered(raw[0],probes[0,:,0],ell),
                                    atol=1e-10,rtol=0),"batched filter")
                for j,l in enumerate((1,L)):
                    def pool(Y):
                        return Y[:,:,:l].transpose(0,2,1).reshape(-1,n)
                    a,b,u=choose(X,pool(A),pool(B))
                    M=(u@X).reshape(n,n)
                    anew=unit(M@b)
                    bnew=unit(M.T@anew)
                    # Evaluate hidden coordinates only after observable selection.
                    pre=(a[0]*b[0])**2
                    post=min(u[0]**2,anew[0]**2,bnew[0]**2)
                    vals[rep,k,j]=[pre,post,pre<.25,post<.25]
        for k,name in enumerate(("pure","mix")):
            for j,l in enumerate((1,L)):
                v=vals[:,k,j]
                rows.append([r,name,l,*v[:,:2].mean(0).round(5).tolist(),
                             *v[:,2:].sum(0).astype(int).tolist()])
    return dict(n=n,J=J,ell=ell,reps=reps,rows=rows)

def window_trials():
    """Exact tridiagonal Gaussian sampling, short Ritz calculation only for Z."""
    rng=np.random.default_rng(71002)
    r=math.sqrt(2.)
    rows=[]
    reps=32
    for m,k in ((1024,5),(16384,7)):
        for M in (4*m,64*m):
            s=math.sqrt(m/M)
            scale=math.sqrt(m*M)
            vals=[]
            for rep in range(reps):
                parallel=r*math.sqrt(scale)+rng.normal()
                z2=parallel**2+rng.chisquare(m-1)
                # In the z-basis, the residual of u is Haar independently
                # of the bidiagonal lengths. The independent start stays iid.
                u=np.empty(m)
                u[0]=parallel/math.sqrt(z2)
                u[1:]=unit(rng.normal(size=m-1))*math.sqrt(1-u[0]**2)
                a2=rng.chisquare(M-np.arange(1,m+1))
                b2=rng.chisquare(m-np.arange(1,m))
                diag=(a2+np.r_[z2,b2]-(m+M))/scale
                off=np.sqrt(a2[:-1]*b2)/scale
                def op(x):
                    y=diag*x
                    y[1:]+=off*x[:-1]
                    y[:-1]+=off*x[1:]
                    return y
                g=rng.normal(size=m)
                Y=np.column_stack(list(chain(op,g,s,k)))
                single=float(unit(Y[:,-1])@u)**2
                proj=np.linalg.qr(Y,mode="reduced")[0].T@u
                oracle=float(proj@proj)
                require(single<=oracle+1e-10 and oracle<=1+1e-10,"Krylov inclusion")
                h=96
                B=np.diag(off[:h-1],1)
                d,U=np.linalg.eigh(B+B.T+np.diag(diag[:h]))
                residual=abs(off[h-1]*U[-1,-1])
                # Interlacing and a row-sum bound for the trailing minor
                # certify the Ritz root is isolated from the second eigenvalue.
                upper=np.max(diag[1:]+np.r_[0.,off[1:]]+np.r_[off[1:],0.])
                require(residual<1e-9 and d[-1]>upper+.01,"Ritz separation")
                Z=U[:,-1]@g[:h]
                A=(1+s/r**2)/(1-r**-4)
                odds=Z**2*A**2*r**(4*k)/m
                pred=np.array([odds,odds/(1-r**-4)])
                pred=pred/(1+pred)/A
                vals.append([single,oracle,*pred,*abs([single,oracle]-pred)])
            rows.append([m,M,k,*np.mean(vals,axis=0).round(5).tolist()])
    return dict(reps=reps,rows=rows)

def gains():
    # Sample exactly the first column needed for degree one, in the z-basis.
    rng=np.random.default_rng(71003)
    reps=4096
    rows=[]
    for r in (.85,.5):
        t=r*r
        for n in (36,256,4096,65536):
            M=n*n
            scale=n**1.5
            z2=(r*n**.75+rng.normal(size=reps))**2+rng.chisquare(n-1,reps)
            a2=rng.chisquare(M-1,reps)
            b2=rng.chisquare(n-1,reps)
            diag=(a2+z2-M)/scale
            off2=a2*b2/scale**2
            for name,(a,b) in (("pure",[0.,1.]),("mix",mixture(r))):
                gain=(a+b*diag)**2+b*b*off2
                lemma=gain*z2/(t*scale)
                V=(a+t*b)**2+b*b
                mu=t+(n-1)/scale
                var=(2*(M-1+n)+4*t*scale)/scale**2
                exact=(a+b*mu)**2+b*b*(var+(M-1)*(n-1)/scale**2)
                require(abs(gain.mean()-exact)<7*gain.std()/math.sqrt(reps),
                        "first-column mean")
                rows.append([r,n,name,*np.round([gain.mean(),exact,lemma.mean(),V,
                            1/(2*t*lemma.mean()),1/(2*t*V)],5).tolist()])
    return dict(reps=reps,rows=rows)

def checked_block(raw,g,k):
    """Filter in raw units; independently evaluate U_(2k)(d/2) by binomial sum."""
    b=len(g)
    T=raw/math.sqrt(b)
    A=filtered(raw,g,k)
    U,d,_=np.linalg.svd(T,full_matrices=False)
    eig=d**2-2
    gram=gram_op(raw)(np.eye(b))
    require(np.allclose(gram,T@T.T-2*np.eye(b),atol=1e-11,rtol=0)
            and np.allclose(np.linalg.eigvalsh(gram),eig[::-1],atol=1e-10,rtol=0),
            "block Gram spectrum")
    w=sum((-1)**i*math.comb(2*k-i,i)*d**(2*k-2*i) for i in range(k+1))
    ref=unit(U@(w*(U.T@g)))
    require(min(np.linalg.norm(A-ref),np.linalg.norm(A+ref))<1e-9,
            "block direction / double normalization")
    return A,eig

def scale_control():
    raw=math.sqrt(2)*np.diag([math.sqrt(3),1.])
    A,_=checked_block(raw,np.ones(2),1)
    require(np.allclose(A,[1.,0.],atol=1e-12),"two-entry scale discriminator")

    # Known full band including both endpoints, plus a separated outlier.
    grid=np.r_[np.linspace(-2.,2.,17),4.]
    raw=math.sqrt(len(grid))*np.diag(np.sqrt(grid+2))
    _,eig=checked_block(raw,np.ones(len(grid)),4)
    require(np.allclose(eig,grid[::-1],rtol=0,atol=1e-11),"Gram band and outlier")

def tie_control():
    # The same two observable scores, with different hidden labels.
    X=np.array([[1.,0.,0.,1.]])
    v=np.eye(2)
    for truth in v:
        a,b,_=choose(X,v,v)
        require(np.array_equal(a,v[0]) and np.array_equal(b,v[0])
                and (a@truth)*(b@truth)==truth[0],"tied observable candidates")
    for labels in ((.1,.9),(.9,.1)):
        i=score_winner([1.,1.])
        require(i==0 and labels[i]==labels[0],"first tie")
    require(score_winner([1.,2.])==1,"strict score")


def search_bank():
    rng=np.random.default_rng(317)
    n=36
    r=.85
    reps=[]
    for _ in range(12):
        X=rng.standard_normal((n,n*n))
        X[0,0]+=r*n**.75
        H=(X@X.T-(n*n+n)*np.eye(n))/n**1.5
        g=rng.standard_normal((n,512))
        for k in range(2):
            Q=g if k==0 else H@g+g/math.sqrt(n)
            Q=Q/np.linalg.norm(Q,axis=0)
            pairs=[]
            for q in Q.T:
                T=(q@X).reshape(n,n)
                a=filtered(T,rng.standard_normal(n),5)
                b=unit(T.T@a)
                pairs.append((a,b))
            a,b,_=choose(X,*map(np.array,zip(*pairs)))
            product=float((a[0]*b[0])**2)
            z=X[:,0]
            var=float(np.linalg.norm(z if k==0 else H@z+z/math.sqrt(n))**2
                      /np.linalg.norm(z)**2)
            reps.append([max(abs(z@Q))/math.sqrt(n),product,var])
    return np.mean(np.array(reps).reshape(-1,2,3),axis=0).round(5).tolist()

def polar_trial():
    # Separate diagnostic: exact polar by small symmetric eigensolve only.
    rng=np.random.default_rng(911)
    vals=[]
    for m,M in [(128,128),(32,512)]:
        v=[]
        for _ in range(16):
            X=rng.standard_normal((m,M))
            X[0,0]+=(m*M)**.25
            d,U=np.linalg.eigh(X@X.T)
            Q=(U/np.sqrt(d))@(U.T@X)
            require(np.linalg.norm(Q@Q.T-np.eye(m))<1e-5,"polar rows")
            v.append(Q[0,0])
        vals.append(round(float(np.mean(v)),5))
    return vals

def blocked_checks():
    mp.mp.dps=65
    gamma,C=sy.symbols("gamma C",positive=True)
    require(sy.simplify(2*C*(2-gamma)/(8*C)+gamma/4-sy.Rational(1,2))==0,
            "rectangular extreme exponent")
    m,n=sy.symbols("m n",positive=True)
    require(sy.simplify((m*n*n)**sy.Rational(1,4)/(sy.sqrt(m)*sy.sqrt(n))-
                        m**(-sy.Rational(1,4)))==0,"rectangular half law")
    scale_control()
    rows=[]
    for r,a,b in [(.8,32,64),(.8,64,32),(1.8,32,64),(1.8,64,32)]:
        if a==32:
            rng=np.random.default_rng(616)  # paired across strengths
        gma=mp.log(a)/mp.log(b)
        h=mp.exp((2-gma)/8)
        require(abs(h**(2*mp.log(b))*mp.mpf(a)**mp.mpf(".25")/mp.sqrt(b)-1)
                <mp.mpf("1e-55"),"block threshold")
        stats=[]
        for _ in range(12):
            X=rng.standard_normal((a,b*b))
            X[0,0]+=r*(a*b*b)**.25
            z=X[:,0]
            H=(X@X.T-(b*b+a)*np.eye(a))/(b*math.sqrt(a))
            P=H+np.eye(a)*math.sqrt(a)/b
            probe=rng.standard_normal(a)
            q=unit(P@probe)
            raw=(q@X).reshape(b,b)
            hidden=(z@P@probe)/(math.sqrt(b)*np.linalg.norm(P@probe))
            require(abs(raw[0,0]/math.sqrt(b)-hidden)<1e-10,"block hidden projection")
            A,eig=checked_block(raw,rng.standard_normal(b),4)
            require(-2.00001<=eig[-1]<-1.85 and eig[0]>.20,"collapsed block spectrum")
            stats.append([np.linalg.norm(P@z)**2/(z@z),float(A[0]**2),
                          eig[-1],eig[1],eig[0],abs(hidden)])
        rows.append([a,b,np.mean(stats,axis=0).round(5).tolist(),r,
                     sum(int(v[4]>2 and v[5]>1) for v in stats)])
    return rows


def negative_controls():
    """Inject actual operator defects, with independent reference outputs."""
    from unittest.mock import patch
    import sys
    this=sys.modules[__name__]
    X=np.zeros((4,16))
    X[:,:4]=np.diag([10.,4.,4.,4.])
    g=np.array([1.,1.,0.,0.])
    def test_op():
        # H = diag(10,-1/2,-1/2,-1/2); P1 = H + I/2.
        require(np.allclose(filtered(X,g,1),[1,0,0,0]),"operator control")
    def test_stop():
        # A=2*4^(1/8); for t=0, B=3.625. First weight 10.5/sqrt(2)
        # is below A*(B+.5), but the second exceeds the threshold.
        out=stop(X,g,0.,4)
        require(out is not None and out[0]==2,"stopping control")
        y=np.array([104.,-1.,0.,0.])
        h=(10*104**2-.5)/(104**2+1)
        require(np.allclose(out[1],unit(y)) and abs(out[3]-h)<1e-10,
                "Rayleigh control")
        require(abs(out[2]**2+1/out[2]**2-h)<1e-10 and out[2]>1,"root control")
    def test_cost():
        require(address([0,1,8],[1,1,2],6,(2,0,1))==20,"wire control")
    oldchain=chain
    oldval=pval
    oldfilter=filtered
    cases=[
        ("filtered",lambda raw,g,k:oldfilter(raw/math.sqrt(len(g)),g,k),scale_control),
        ("score_winner",lambda scores:len(scores)-1,tie_control),
        ("gram_op",lambda X:lambda g:(X@(X.T@g)-16*g)/8,test_op),
        ("chain",lambda op,g,s,k:oldchain(op,g,0,k),test_op),
        ("invert",lambda h:math.sqrt(h),test_stop),
        ("pval",lambda x,j,s:oldval(x,j,s)/2,test_stop),
        ("address",lambda xs,weights,b,cut:6,test_cost)]
    for symbol,mutant,test in cases:
        original=getattr(this,symbol)
        test()
        with patch.object(this,symbol,mutant):
            try:
                test()
            except ValueError as exc:
                if symbol=="filtered":
                    require("double normalization" in str(exc),"wrong scale rejection")
            else:
                raise ValueError("undetected operator defect: "+symbol)
        require(getattr(this,symbol) is original,"failed restoration: "+symbol)
        test()  # Rerun the unpatched baseline after each expected rejection.
    return len(cases)

def crosschecks():
    rng=np.random.default_rng(257)
    vals=[]
    for m,M in [(64,256),(256,256),(128,2048)]:
        X=rng.standard_normal((m,M))
        X[0,0]+=1.6*(m*M)**.25
        H=(X@X.T-(M+m)*np.eye(m))/math.sqrt(m*M)
        d,V=np.linalg.eigh(H)
        g=rng.standard_normal(m)
        s=math.sqrt(m/M)
        F=np.array([np.broadcast_to(pval(d,j,s), d.shape) for j in range(5)])
        P=np.array(list(chain(gram_op(X),g,s,4)))
        require(np.allclose(P.T,V@(F*(V.T@g)).T,atol=1e-8),"recurrence")
        f=F[:,-1]
        w=V.T@g
        C=(F[:,:-1]*w[:-1])@(F[:,:-1]*w[:-1]).T
        odds=w[-1]**2*(f@np.linalg.solve(C,f))
        proj=np.linalg.qr(P.T)[0].T@V[:,-1]
        require(abs(odds/(1+odds)-proj@proj)<1e-9,"empirical kernel")
        vals.append([m,M,round(float(proj@proj),6)])
    # Jacobi deformation / half-degree prediction on independent Gaussian cubes.
    indicators=[]
    for _ in range(16):
        n=80
        r=1.55
        X=rng.standard_normal((n,n*n))
        X[0,0]+=r*n**.75
        g=rng.standard_normal(n)
        q=filtered(X,g,1)
        z=X[:,0]
        H=(X@X.T-(n*n+n)*np.eye(n))/n**1.5
        a=H@z+z/math.sqrt(n)
        require(abs(abs(z@q)-abs(a@g)/np.linalg.norm(H@g+g/math.sqrt(n)))<1e-10,
                "same data contraction")
        indicators.append((float((a@a)/(z@z)),float(abs(z@q)/math.sqrt(n))))
    return dict(kernel=vals,contraction=np.mean(indicators,axis=0).round(5).tolist())

def analytic_checks():
    mp.mp.dps=65
    r=mp.mpf("1.8")
    s=mp.mpf("0.125")
    x=r*r+r**-2
    # Independent quadrature in the semicircle coordinate.
    for a,b in [(0,1),(1,3),(4,4)]:
        value=mp.quad(lambda z: 2/mp.pi*mp.sin(z)**2*
                       pval(2*mp.cos(z),a,s)*pval(2*mp.cos(z),b,s)/
                       (1+s*s+2*s*mp.cos(z)),[0,mp.pi])
        require(abs(value-int(a==b))<mp.mpf("1e-52"),"MP quadrature")
    p=mp.mpf("0.72")
    gain=mp.quad(lambda z: 2/mp.pi*mp.sin(z)**2*pval(2*mp.cos(z),5)**2/
                 (1+p*p-2*p*mp.cos(z)),[0,mp.pi])
    require(abs(gain-sum(p**(2*i) for i in range(6)))<mp.mpf("1e-53"),
            "deformation integral")
    for j in range(10):
        a=mp.mpf("2.7")
        require(abs(pval(-a,j,s))<=pval(a,j,s),"trigger bound")
    C=(1+s/r**2)/(1-r**-4)
    require(abs(pval(x,90,s)/r**180-C)<mp.mpf("1e-50"),"window constant")
    require(abs(sum(pval(x,j,s)**2 for j in range(91))/r**360
                -C*C/(1-r**-4))<mp.mpf("1e-50"),"kernel window")
    # Algebra of powers at K=(1/2+delta) Kcrit, second degree l.
    delta=sy.Rational(1,4)
    require((sy.Rational(1,2)+delta)/2-sy.Rational(1,4)==delta/2
            and 3*delta>sy.Rational(1,2),"half degree")
    # Joint second-depth / restart threshold: max Gaussian load n^(1/4).
    C2=1/(8*mp.log(2))
    require(abs(mp.exp(1/(8*C2))-2)<mp.mpf("1e-58"),"second bank")
    require(abs(2*C2*mp.log(2)+mp.mpf(".25")-mp.mpf(".5"))<mp.mpf("1e-58"),
            "extreme exponent")
    require(2*C2*mp.log(mp.mpf("1.9"))<mp.mpf(".25")<2*C2*mp.log(mp.mpf("2.1")),
            "second transition")
    y=sy.symbols("y",positive=True)
    require(sy.cancel((y+1/y)**2-4-(y-1/y)**2)==0,"inverse discriminant")
    H=mp.sqrt(mp.mpf("1.2"))
    a=mp.mpf(".22")+2*mp.log(H)
    require(mp.mpf(".375")<a<mp.mpf(".5") and
            2*mp.exp(mp.mpf(".125"))<mp.mpf("2.4")<mp.mpf("2.45")<
            2*mp.exp(mp.mpf(".25")),"refresh separation")
    return dict(window_constant=frac(C),V5=frac(gain),refresh_power=frac(1-2*a))

def numeric():
    blocks=blocked_checks()
    stops,short_edges=simulate_big()
    return dict(blocks=blocks,windows=window_trials(),gains=gains(),
                joint=joint_bank(),kernel=crosschecks(),polar=polar_trial(),cube=tensor_trials(),
                search=search_bank(),stops=stops,short_edges=short_edges)

def sanity(data):
    """Regressions on the recomputed reference RNG/BLAS trajectory.

    Even with --check-numeric, all 18 stopping steps/abstentions are exact
    and the seed-616 overlap checks below retain their strict 2e-5 bounds.
    Only compare() tolerates trial-float drift (<2.1e-5) in the saved JSON;
    symbolic, quadrature and operator checks do not use this allowance.
    """
    b=data["blocks"]
    require(len(b)==4 and [row[3] for row in b]==[.8,.8,1.8,1.8],"block regimes")
    for a,n,(gain,cos,low,second,high,h),r,hits in b:
        require(-2.001<low<-1.92 and .6<second<2.5 and high>1,"block edges")
        if r>1:
            require(high>2 and hits>=2 and cos>.1,"block outlier")
        else:
            require(1.35<high<2.35 and 0<cos<.1,"block bulk")
    require(abs(b[0][2][1]-.00481936)<.00002 and abs(b[1][2][1]-.04325338)<.00002,
            "seed 616 independent overlap regression")
    w=data["windows"]["rows"]
    require(len(w)==4 and max(max(v[-2:]) for v in w)<.2,"window errors")
    g=data["gains"]["rows"]
    require(len(g)==16 and all(abs(v[5]-v[6])<.04 for v in g if v[1]==65536)
            and g[-1][-2]<1.7<g[-2][-2],"mixture plug-in separation")
    j=data["joint"]
    require(len(j["rows"])==8 and [v[2] for v in j["rows"]]==[1,8]*4 and
            all(0<=x<=1 for v in j["rows"] for x in v[3:5]) and
            all(0<=x<=j["reps"] for v in j["rows"] for x in v[5:]),"paired bank")
    require([[v[0] if v else None for v in row] for r,row in data["stops"]]
            ==[[None]*3]*3+[[9,11,11],[4,3,3],[3,2,2]],"18 stopping records")
    q=data["cube"]
    require(q[0][2][2]<.10 and q[2][2][2]>.12 and q[3][2][-1]>.80,
            "alternating diagnostic")
    require(abs(data["polar"][0]-2/math.pi)<.08,"polar diagnostic")
    require(data["search"][1][0]>data["search"][0][0],"bank diagnostic")
    require(len(data["short_edges"])==2 and
            [r for r,_ in data["stops"]]==[0.,.85,1.5,2.,4.,8.],"stopping design")
    for r,results in data["stops"]:
        if r<=.85:
            require(not any(results),"false alarm")
        if r>=2:
            for row in results:
                require(row and abs(row[1]-r)<.1 and abs(row[2]-row[3])<.05,
                        "calibration diagnostic")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# Release manifest: the supplied PDF, not the output of a local TeX build.
# Kept outside the numerical certificate so --write cannot rebind the PDF.
RELEASE_PDF = (205478, "3ee50e54e6a69edb964b2d00d14648e836ef90821198326bd447477a162e5006")

def check_release_pdf(path):
    require(path.is_file(),"missing release PDF: "+path.name)
    data=path.read_bytes()
    require((len(data),hashlib.sha256(data).hexdigest())==RELEASE_PDF,
            "release PDF mismatch: "+path.name)

def paths():
    here=Path(__file__).resolve()
    if (here.parent/"paper.tex").is_file():
        base=here.parent
        return here,base/"paper.tex",base/"t06_certificate.json"
    base=here.parent.parent
    tex=base/"blind"/"paper.tex"
    if not tex.is_file():
        tex=base/"paper"/"paper.tex"
    return here,tex,base/"evidence"/"t06_certificate.json"

def encode(a):
    return json.dumps(a,sort_keys=True,indent=2,allow_nan=False)+"\n"

def close(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(close(i,j) for i,j in zip(a,b))
    if type(a) is float:
        return type(b) is float and abs(a-b)<2.1e-5
    return type(a) is type(b) and a==b

def compare(fresh,saved,tolerant):
    require(isinstance(saved,dict) and set(saved)==set(fresh),"certificate schema")
    for key in fresh:
        if key=="trials" and tolerant:
            require(close(fresh[key],saved[key]),"trial mismatch")
        else:
            require(encode(fresh[key])==encode(saved[key]),"mismatch: "+key)

def mutations(fresh):
    edits=[("source",),("article",),("exact","cuts",0,2),("exact","cuts",2,3),
           ("exact","wire",2),("exact","bank_rate"),("analytic","window_constant"),
           ("trials","stops",3,1,0,1),("trials","cube",2,2,2),
           ("trials","search",0,0),("trials","kernel","kernel",0,2),
           ("trials","blocks",0,2,1),("trials","blocks",2,2,4),
           ("trials","windows","rows",0,4),("trials","gains","rows",1,5),
           ("trials","joint","rows",1,4),("trials","joint","rows",2,5)]
    for keys in edits:
        bad=copy.deepcopy(fresh)
        node=bad
        for k in keys[:-1]:
            node=node[k]
        old=node[keys[-1]]
        if isinstance(old,str):
            node[keys[-1]]=("1" if old[0]=="0" else "0")+old[1:]
        else:
            node[keys[-1]]=old+(.001 if type(old) is float else 1)
        try:
            compare(fresh,bad,True)
        except ValueError:
            continue
        raise ValueError("survived mutation "+str(keys))
    return len(edits)

def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    for flag in ("write","check","check-numeric"):
        group.add_argument("--"+flag,action="store_true")
    args=ap.parse_args()
    src,tex,target=paths()
    article=tex.read_bytes().decode("ascii")
    require(article.startswith(r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"+"\n"),
            "first line")
    require(r"\author{Anonymous}" in article,"anonymous TeX required")
    check_release_pdf(tex.with_suffix(".pdf"))
    fresh=dict(schema=2,article=digest(tex),source=digest(src),
               exact=identities(),analytic=analytic_checks(),trials=numeric())
    sanity(fresh["trials"])
    killed=mutations(fresh)
    defects=negative_controls()
    if args.write:
        import tempfile
        target.parent.mkdir(exist_ok=True)
        payload=encode(fresh).encode("ascii")
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
            tmp=Path(f.name)
            f.write(payload)
        try:
            require(tmp.read_bytes()==payload,"incomplete write")
            tmp.chmod(0o644)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    raw=target.read_bytes().decode("ascii")
    saved=json.loads(raw)
    require(encode(saved)==raw,"noncanonical certificate")
    compare(fresh,saved,args.check_numeric)
    print("PASS: T1--T4 diagnostics; release PDF verified; internal mutations rejected:",killed,
          "operator defects rejected:",defects,"certificate:",digest(target))

if __name__=="__main__":
    main()
