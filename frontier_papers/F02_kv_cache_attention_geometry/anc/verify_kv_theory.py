#!/usr/bin/env python3
"""CPU-only finite checks, not a formal proof. Run with the designated Python."""
import os
for name in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS',
             'MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
from fractions import Fraction as F
from itertools import product, combinations
import sys, json, hashlib, math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def require(cond, message):
    if not cond:
        raise AssertionError(message)
def emit(name,obj):
    path=ROOT/'evidence'/name
    data=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    path.write_bytes(data)
    got=path.read_bytes()
    require(got==data and json.loads(got)['status']=='PASS','write-back')
    print(path, len(got),sha(path),repr(got.splitlines()[0]))
def soft(z):
    u=np.exp(z-np.max(z,axis=-1,keepdims=True))
    return u/u.sum(axis=-1,keepdims=True)
def adj(X):
    return X.conj().T
def sym(X):
    return (X+adj(X))/2
def power(A,t):
    d,U=np.linalg.eigh(sym(A))
    require(d.min()>0,'not positive definite')
    return sym((U*d**t)@adj(U))
def bw(A,B):
    # Right polar factor computation: positive solution M A M = B.
    S=power(A,.5)
    I=power(A,-.5)
    return sym(I@power(S@B@S,.5)@I)
def fidelity(A,B):
    return float(np.linalg.svd(power(A,.5)@power(B,.5),compute_uv=False).sum())
def amp(A,B,M):
    return float((np.trace(A@M)*np.trace(np.linalg.solve(M,B))).real)
def pair_metric(A,B):
    a=A.diagonal().real.reshape(2,-1).sum(0)
    b=B.diagonal().real.reshape(2,-1).sum(0)
    return np.diag(np.tile(np.sqrt(b/a),2)),float(np.sqrt(a*b).sum()**2)
def realify(C):
    return np.block([[C.real,-C.imag],[C.imag,C.real]])
def project(H):
    r=len(H)//2
    return (H[:r,:r]+H[r:,r:]+1j*(H[r:,:r]-H[:r,r:]))/2
def rotate(X,angles):
    a,b=np.split(X,2,axis=-1)
    c,s=np.cos(angles),np.sin(angles)
    return np.concatenate([a*c-b*s,b*c+a*s],axis=-1)
def factors(G,C,r):
    # G = X^T L X.  Row-vector encoder, decoder, discarded eigenvalue sum.
    S=power(C,.5)
    e,U=np.linalg.eigh(sym(S@G@S))
    U=U[:,::-1][:,:r]
    return S@U,adj(U)@power(C,-.5),float(e[:len(e)-r].sum())
def error(x):
    return float(np.max(np.abs(x)))
def diam(x):
    return float(np.linalg.norm(x[:,None,:]-x[None,:,:],axis=-1).max())
def rank_exact(X):
    rows=[[F(int(v)) for v in row] for row in X]
    i=0
    for j in range(X.shape[1]):
        k=next((k for k in range(i,len(rows)) if rows[k][j]),None)
        if k is None: continue
        rows[i],rows[k]=rows[k],rows[i]
        for k in range(i+1,len(rows)):
            if rows[k][j]:
                t=rows[k][j]/rows[i][j]
                rows[k]=[a-t*b for a,b in zip(rows[k],rows[i])]
        i+=1
    return i

def test1(rng):
    # Independent rational Taylor division: V(s)^T p(s) = N(s)/D(s).
    p=[F(1,6),F(1,3),F(1,2)]
    a=[-2,1,3]; v=[1,-3,7]; w=[4,0,-1]
    E=lambda x: sum(pi*xi for pi,xi in zip(p,x))
    D=[E([F(x**j,math.factorial(j)) for x in a]) for j in range(3)]
    N=[E([F(x**j*y,math.factorial(j))+(F(x**(j-1)*z,math.factorial(j-1)) if j else 0)
          for x,y,z in zip(a,v,w)]) for j in range(3)]
    O=[]
    for j in range(3): O.append(N[j]-sum(D[k]*O[j-k] for k in range(1,j+1)))
    c=[x-E(a) for x in a]
    require(O==[E(v),E([x*y+z for x,y,z in zip(c,v,w)]),
               E([x*x*(y-E(v))/2+x*z for x,y,z in zip(c,v,w)])],'exact jets')
    ev=0.; tests=0; ratios=np.zeros(3); jac=0.
    for i in range(96):
        n=7
        z=rng.normal(size=n); p=soft(z); V=rng.normal(size=(n,4))
        W=rng.normal(size=V.shape)*.2; a=rng.normal(size=n)*10**rng.uniform(-2,1)
        o=p@V; C=V-o; c=a-p@a; h=np.ptp(a); A=diam(V); B=diam(W)
        P=np.diag(p)-np.outer(p,p)
        jac=max(jac,error(V.T@P-C.T*p),error(C.T@P-C.T*p))
        u=(p*c)@C+p@W; t=(p*c*c)@C/2+(p*c)@W
        y=soft(z+a)@(V+W)-o
        ratios=np.maximum(ratios,[np.linalg.norm(y-u)/(A*h*h/(12*np.sqrt(3))+B*np.tanh(h/4)),
                    np.linalg.norm(y-u-t)/(A*h**3/48+B*h*h/(12*np.sqrt(3))),
                    np.linalg.norm((soft(z+a)-p)@V)/(A*np.tanh(h/4))])
        for size in (1,2,3):
            for S in combinations(range(n),size):
                m=np.zeros(n,dtype=bool); m[list(S)]=True
                lhs=o-soft(z[~m])@V[~m]
                rhs=(p[m]@C[m])/(1-p[m].sum())
                ev=max(ev,error(lhs-rhs),abs(float(np.linalg.norm(lhs)-np.linalg.norm(rhs))))
                tests+=1
    require(ev<1e-13 and jac<1e-13 and max(ratios)<=1+1e-12,'K1 finite checks')
    # Enumerate independent signs with scalar V and nonuniform key variances.
    p=np.array([.6,.3,.1]); V=np.array([[0.],[1.],[-3.]])
    lev=(p*(V[:,0]-p@V[:,0]))**2
    dk=np.array([.1,.2,.3]); dv=dk[::-1]
    vals=[]
    for signs in product((-1,1),repeat=6):
        y=(p*(V[:,0]-p@V[:,0]))@(dk*signs[:3])+p@(dv*signs[3:])
        vals.append(y*y)
    noise=abs(float(np.mean(vals)-lev@(dk*dk)-(p*p)@(dv*dv)))
    loss=p*np.abs(V[:,0]-p@V[:,0])/(1-p)
    require(noise<1e-14 and loss[2]>.33 and loss[0]<1e-15,'sink')
    v=np.array([1,2,-4,4,-3])
    require(v.sum()==0 and v[2]+v[3]==0 and v[0]+v[1]==3,'set cancellation')
    z=np.array([10.,-10.]); p=soft(z); a=-2*z
    true=float(soft(z+a)[1]-p[1]); lin=float(40*p.prod())
    require(true>.99999 and lin<1e-7 and soft(z+a).argmax()!=p.argmax(),'flip')
    h=2.4
    sharp=abs(float(soft(np.array([0.,h/2]))[1]-soft(np.array([0.,-h/2]))[1]-np.tanh(h/4)))
    require(sharp<1e-15,'sharp TV')
    small=soft(np.array([-.01,0,.01]))@np.array([1.,-2,1])
    require(small>0,'zero first variation')
    return dict(exact_rational_coefficients=list(map(str,O)),eviction_checks=tests,
                eviction_max_abs=ev,jacobian_max_abs=jac,noise_64_signs_abs=noise,
                sink_single_errors=loss.tolist(),key_weights=lev.tolist(),
                value_weights=(np.array([.6,.3,.1])**2).tolist(),batch_errors=[1,0],
                flip_true=true,flip_linear=lin,sharp_tv_abs=sharp,
                zero_linear_true=float(small),max_ratios_R1_R2_TV=ratios.tolist())

def test2(rng):
    dims={}
    for m,expect in [([3,2,1],6),([2,2,1],10),([1,-1],8),([0,0,1],18)]:
        n=len(m)*2; J=realify(1j*np.diag(m)).astype(int)
        N=np.kron(np.eye(n,dtype=int),J)-np.kron(J.T,np.eye(n,dtype=int))
        dims[str(m)]=n*n-rank_exact(N)
        require(dims[str(m)]==expect,'rational centralizer dimension')
    signs=np.diag([1,-1]); J=realify(1j*np.diag([1,-1]))
    T=np.kron(signs,np.array([[0,1],[1,0]]))
    require(error(T@J-J@T)==0,'opposite frequencies')
    mx=0.; prices=[]
    for _ in range(24):
        D=rng.normal(size=(6,6)); E=rng.normal(size=(6,6))
        A=np.eye(6)+D@D.T/6; B=np.eye(6)+E@E.T/6
        C=project(A); H=project(B); U=bw(C,H); M=bw(A,B)
        S,fp=pair_metric(A,B); f=fidelity(A,B); g=2*fidelity(C,H)
        R=realify(np.diag(np.exp(1j*np.array([.13,.27,.55]))))
        Rg=realify(np.eye(3)*np.exp(.71j))
        T=power(S,.5)@R; W=realify(U)
        mx=max(mx,error(U@C@U-H),error(M@A@M-B),error(T@R-R@T),
               error(W@Rg-Rg@W),error(np.linalg.solve(T,R@T)-R),
               abs(amp(A,B,M)-f*f),abs(amp(A,B,S)-fp),abs(amp(A,B,W)-g*g),
               error(W@realify(C)@W-realify(H)))
        require(fp+1e-12>=g*g and g>=f-1e-12,'nested metric classes')
        prices.append(fp/(f*f))
    require(mx<1e-12,'K2 accuracy')
    H=realify(np.array([[2.,1.],[1.,2.]])); H[0,0]+=1
    B=H@H; A=np.eye(4)
    chain=[fidelity(A,B)**2,(2*fidelity(project(A),project(B)))**2,pair_metric(A,B)[1]]
    require(chain[0]<chain[1]<chain[2] and pair_metric(A,A)[1]==16,'strictness')
    require(amp(A,B,H*3)>0 and abs(amp(A,B,H*3)-chain[0])<1e-12,'scale ray')
    return dict(exact_rational_nullities=dims,opposite_frequency_mix=True,
                trials=24,max_abs_residual=mx,price_range=[min(prices),max(prices)],
                full_complex_pair_squared=chain,identity_price=1)

def test3(rng):
    X=rng.normal(size=(9,5)); A=rng.normal(size=(6,9))
    D=rng.normal(size=(5,5)); C=np.eye(5)+D.T@D/5
    G=(A@X).T@(A@X); residual=0.
    s=np.linalg.svd(A@X@power(C,.5),compute_uv=False)
    for r in range(6):
        enc,dec,t=factors(G,C,r)
        Y=X@enc@dec
        actual=np.linalg.norm(A@(X-Y)@power(C,.5))**2
        residual=max(residual,abs(float(t-actual)),abs(float(t-s[r:]@s[r:])))
    require(residual<1e-10,'weighted low rank')
    # Nonseparable loss sees only the two diagonal entries; can fit both by rank 1.
    X=np.diag([2.,1.]); Y=np.array([[2.,1.],[2.,1.]])
    require(np.linalg.matrix_rank(Y)==1 and error(np.diag(X-Y))==0,'nonseparable')
    # Distinct winners, even fixing p, all key and query data, and value spectrum.
    cases=[[F(i,8) for i in a] for a in [[0,1,1,1,2,2,3,6],[1,1,1,1,1,1,5,5]]]
    rows=[]
    for case in cases:
        mean=sum(case)/8
        err=[min((v-mean)**2 for v in case), (F(sum(map(round,case)),8)-mean)**2,mean**2]
        require(mean==F(1,4) and sum(v*v for v in case)==F(7,8) and
                sum((v-mean)**2 for v in case)/64==F(3,512),'35-bit summary')
        rows.append(list(map(str,err)))
    require(rows==[['0','1/64','1/16'],['1/64','0','1/16']],'reversal')
    # Additive isotropic model: enumerate all 2^(2x2) transformed noise matrices.
    K=np.array([[1.,2.],[2.,-1.]]); M=np.array([[1.7,.4],[.4,1.1]])
    Q=np.array([[1.,.5],[-.2,1.]])
    V=np.array([[1.,-.2],[-.4,1.]])
    R=power(M,.5); A=K.T@K/2; B=np.zeros((2,2)); actual=0.
    for q in Q:
        p=soft(K@q/np.sqrt(2))
        L=(V-p@V).T*p
        B+=np.linalg.norm(L)**2*np.outer(q,q)/4
        for sign in product((-1.,1.),repeat=4):
            N=np.array(sign).reshape(2,2)*np.sqrt(np.trace(A@M)/2)/4
            actual+=np.linalg.norm(L@N@np.linalg.solve(R,q)/np.sqrt(2))**2/32
    delta=abs(float(actual-amp(A,B,M)/32))
    require(delta<1e-13,'quantization model')
    def qmin(x):
        m=x.min(0); s=np.ptp(x,axis=0)
        return m+np.rint((x-m)*3/s)*s/3
    K=rng.normal(size=(32,6)); d=np.exp(rng.normal(size=6))
    inv=error(qmin(K*d)/d-qmin(K))
    require(inv<1e-13,'per-channel equivariance')
    def grid(x): return np.mean(np.rint(np.array(x)*3)/3-np.array(x))
    require(grid([0,1])==0 and abs(grid([0,.1,1]))>.03,'grid counterexample')
    # Exact decoder identity, and additive / bit allocation example.
    p=soft(rng.normal(size=7)); v=rng.normal(size=(7,3)); keep=[0,2,5]
    w=rng.normal(size=(3,3)); a=rng.normal(size=3)
    u=p[keep]/p[keep].sum(); t=soft(np.log(u)+a)
    mix=error((t@(v[keep]+w)-p@v)-((u@v[keep]-p@v)+(t-u)@v[keep]+t@w))
    require(mix<1e-13,'mixed decoder')
    # An exact finite-budget enumeration vs a Lagrange water level at an integer point.
    opts=[(16*4.**(-i)+4.**(-j),i,j) for i in range(7) for j in range(7-i)]
    require(min(opts)[1:]==(4,2),'bit allocation')
    return dict(weighted_tail_max_abs=residual,nonseparable_rank1_loss=0,
                equal_spectrum_eviction_quant_zero_squared=rows,noise_model_abs=delta,
                channel_homogeneity_abs=inv,joint_decomposition_abs=mix,bit_pair=[4,2])
def sharp_tests(rng):
    # Operator TV over events rather than one random value array.
    maxima=np.zeros(6)
    for n in [2,3,5,16,64]:
        for _ in range(8):
            p=soft(rng.normal(size=(500,n))*3)
            a=rng.random(p.shape);a=(a-a.min(1,keepdims=True))/np.ptp(a,axis=1,keepdims=True)
            h=10**rng.uniform(-1.5,1.3,size=(len(a),1))
            E=lambda x:(p*x).sum(1,keepdims=True)
            tv=lambda x:np.sum(abs(x),axis=1,keepdims=True)/2
            c=a-E(a);v=E(c*c)
            e=p*(c*c-v);f=p*(c**3-3*v*c-E(c**3))
            y=soft(np.log(p)+h*a)-p
            resid=tv(y-p*c*h);quad=tv(y-p*c*h-e*h*h/2)
            vc=0.;wc=0.
            for i in range(1,65):
                z=np.minimum(.25,v*np.exp(h*i/64))
                vc+=z*(1-(i-.5)/64)/64
                wc+=np.sqrt(z)/128
            assert np.all(resid<=h**2*vc+2e-14) and np.all(tv(y)<=h*wc+2e-14)
            ratios=np.hstack([tv(e)*6*np.sqrt(3),tv(f)*8,resid*12*np.sqrt(3)/h**2,
                               quad*48/h**3,tv(y)/np.tanh(h/4),v*4])
            maxima=np.maximum(maxima,ratios.max(0))
    require(max(maxima)<=1+2e-9,'sharp operators')
    p=(3-np.sqrt(3))/6
    assert abs(p*(1-p)*(1-2*p)/2-1/(12*np.sqrt(3)))<1e-15
    assert abs(.25*(1-6*.25)/6)==1/48
    from decimal import Decimal as D,localcontext
    with localcontext() as ctx:
        ctx.prec=60
        h=D('1e-9');u=(3-D(3).sqrt())/6
        tilt=lambda p:p*h.exp()/(1+p*(h.exp()-1))-p-h*p*(1-p)
        sharp=[float(tilt(u)/h**2),float(-tilt(D('.5'))/h**3)]
        assert np.allclose(sharp,[1/(12*np.sqrt(3)),1/48],rtol=1e-9,atol=0)
    rel=[]
    for s in (.1,.01,.001):
        v=np.array([1,-2,1+s*s])
        u=s**3/3
        rel.append(abs((soft(np.array([-s,0,s]))@v-v.mean())/u-1))
    assert rel[-1]>900
    return dict(trials=20000,TV_ratios_p2_p3_R1_R2_tanh_variance=maxima.tolist(),
                limiting_constants=sharp,clipped_variance_checks=40000,nonzero_u_relative=rel)
def geometry_tests(rng):
    pi=np.pi
    dims={}
    for m,dim in [([0,pi],8),([1,1+2*pi],8),([1,2*pi-1],8),([pi,-pi],16),
                  ([0,2*pi,1],18),([1,.5,.25],6)]:
        R=realify(np.diag(np.exp(1j*np.array(m))));I=np.eye(len(R))
        dims[str(m)]=int(R.size-np.linalg.matrix_rank(np.kron(I,R)-np.kron(R.T,I),tol=1e-10))
        assert dims[str(m)]==dim
    # Odd fixed block plus a Nyquist plane, no averaging of real blocks.
    R=np.diag([1.,-1.,-1.]);A=np.diag([2.,1.,4.]);B=np.diag([4.,9.,1.])
    M=bw(A,B)
    assert error(M@R-R@M)<1e-12 and abs(amp(A,B,M)-(np.sqrt(8)+5)**2)<1e-10
    vals=np.zeros(7)
    for _ in range(32):
        X,Y=rng.normal(size=(2,6,6));U=sym(X);V=sym(Y)
        der=lambda x,y,z:(y@x@z+z@x@y)/2+(x@(y@z+z@y)+(y@z+z@y)@x)/4
        cur=np.trace((der(U,V,V)-der(V,U,V))@U)
        D,P=np.linalg.eigh(U);g=lambda t,D=D,P=P:(P*np.exp(t*D))@P.T
        a=g(.25);b=g(.75)
        geo=power(a,.5)@power(power(a,-.5)@b@power(a,-.5),.5)@power(a,.5)
        H=X.T@X+np.eye(6);L=Y.T@Y+np.eye(6);R=realify(np.diag(np.exp(1j*rng.uniform(0,.05,3))))
        Z=X[:,:3];A=Z@Z.T;B=H@A@H
        Q=np.linalg.svd(A).U;F=Q.T@A@Q;G=Q.T@B@Q
        S=bw(F[:3,:3],G[:3,:3]);N=np.linalg.solve(S@F[:3,:3],G[:3,3:])
        W=Q@np.block([[S,N],[N.T,N.T@np.linalg.solve(S,N)+np.eye(3)]])@Q.T
        assert np.linalg.eigvalsh(W).min()>0
        L0=np.linalg.cholesky(L);e,J=np.linalg.eigh(L0.T@H@L0)
        T=(J.T*1.)@L0.T/e[:,None]**.25
        phi=realify(np.diag(np.exp(1j*rng.normal(size=3))))
        D=phi@power(pair_metric(H,L)[0],.5)
        assert np.linalg.norm(np.linalg.solve(H,R@H)-R,2)<=(np.linalg.cond(H)+1)*2*np.sin(.025)
        E=rng.normal(size=(6,6))*.02
        r=np.linalg.norm(E);eta=r/np.sqrt(np.trace(H)/6)
        y=power(H,.5)+E
        assert np.linalg.eigvalsh((1+eta)*(H+np.eye(6)*r*r/eta)-y@y.T).min()>-1e-10
        vals=np.maximum(vals,[abs(cur+np.linalg.norm(U@V-V@U)**2/4),error(geo-g(.5)),
                          error(W@A@W-B)/error(B),error(T.T@T-bw(H,L)),error(R@D-D@R),
                          abs(amp(H,L,T.T@T*7)/fidelity(H,L)**2-1),error(g(.5)@U@U-g(.5)@U@np.linalg.solve(g(.5),g(.5)@U))])
    assert max(vals)<1e-8,vals
    A=np.diag([1.,0.]);B=np.eye(2)-A
    assert error(A@B)==0 and pair_metric(A,B)[1]==1
    return dict(integer_nullity=dims,trials=32,curvature_geodesic_PSD_WUSH_phase_ray_ODE=vals.tolist(),
                singular_projected_product=pair_metric(A,B)[1])
def extra(rng):
    from eval_real_qwen_heads import (fit_decoder,grid,qk,count,singleton,full_cost,backward,worst)
    # Exercise the compiled code even on a clean checkout. No fallback surrogate.
    from masks import library
    from tempfile import TemporaryDirectory
    import subprocess
    scratch=TemporaryDirectory(dir=ROOT)
    lib=Path(scratch.name)/'path.so'
    subprocess.run(['clang','-Wall','-Wextra','-O3','-ffp-contract=off','-shared',
                    str(ROOT/'code/path.c'),'-o',str(lib)],check=True)
    import masks
    old=masks.OUT
    masks.OUT=lib.parent
    library.cache_clear()
    try:library()
    finally:
        masks.OUT=old
        scratch.cleanup()
    tiny=soft(np.array([[0.,-400,-400],[np.log(2.),0,0]]))
    values=np.array([0.,1.,-1.])[:,None]
    for local in [True,False]:
        od,loss=backward(tiny,values,tiny@values,2,local)
        assert od.tolist()==[0] and loss[0]==0
    for bad in (np.array([[1.,0.,0.]]),np.array([[.5,np.nan,.5]]),np.array([[.5,-.1,.6]])):
        try:backward(bad,values,np.zeros((1,1)),2)
        except AssertionError as exc:assert 'path failure' in str(exc)
        else:raise AssertionError('invalid probabilities accepted')
    try:backward(tiny,values,np.full((2,1),1e300),2)
    except AssertionError as exc:assert 'path failure 3' in str(exc)
    else:raise AssertionError('nonfinite score accepted')
    assert amp(np.eye(2),np.diag([1.,4.]),np.diag([1.,2.]))==9
    assert pair_metric(np.eye(2),np.diag([1.,4.]))[1]==10 or np.isclose(pair_metric(np.eye(2),np.diag([1.,4.]))[1],10)
    K=np.tile([[0.,0.],[0,1],[1,0],[1,1]],(8,1));Q=np.eye(2)
    p=soft(Q@K.T/np.sqrt(2));o=p@K;A=K.T@K/32
    B=np.diag(np.sum((p[:,:,None]*(K-o[:,None]))**2,(1,2))/4)
    M=bw(A,B);ratio=amp(A,B,M)/amp(A,B,Q)
    def loss(T,b):
        y=soft(Q@np.linalg.inv(T)@qk(K@T.T,b,False).T/np.sqrt(2))@K
        return float(np.mean((o-y)**2))
    gridloss=[[loss(T,b) for b in (2,3,4)] for T in (Q,power(M,.5),np.array([[.8,-.6],[.6,.8]]))]
    assert abs(ratio-(2+np.sqrt(3))/4)<1e-12 and gridloss[0]==[0]*3 and min(gridloss[1])>0
    T=power(M,.5)
    exact=[]
    for b in range(1,13):
        Khat=qk(K@T.T,b,False)@np.linalg.inv(T).T
        a=-Khat[0,0];u=1/np.sqrt(2)
        assert np.allclose(Khat[:4],[[-a,-a],[0,1],[1,0],[1+a,1+a]],atol=1e-12)
        weights=np.exp(u*np.array([-a,0,1,1+a]))
        predicted=(weights[1]+weights[3])/weights.sum()-.5
        got=(soft(Q@Khat.T*u)@K)[0,1]-.5
        assert abs(got-predicted)<1e-13 and abs(got)>1e-10
        exact.append(float(got))
    # Collapsed class: every query returns the unweighted centroid.
    assert np.allclose(soft(Q@np.zeros_like(K.T))@K,np.array([.5,.5]))
    adaptive=[]
    for v in ([0,0,0,1,3,6,7,7],[0,0,0,2,2,6,6,8]):
        assert sum(v)==24 and sum(a*a for a in v)==144
        s=F(max(v),3);mean=sum(round(a/s)*s for a in v)/8
        adaptive.append([str(min((x-3)**2 for x in v)),str((mean-3)**2)])
    assert adaptive==[['0','1/144'],['1','0']]
    z=np.array([[50.,0.]])
    p=soft(z);V=np.array([[0.],[1.]])
    assert abs(singleton(z,p,V,p@V)[0,0]-1)<1e-14
    k=rng.normal(size=(96,64));h=k.copy();h[65:]+=100
    assert error(qk(k[:65],2)-qk(h[:65],2))==0 and error(qk(k,2)[:65]-qk(h,2)[:65])>0
    try:count(1,256)
    except ValueError:pass
    else:raise AssertionError('zero keep')
    assert [full_cost(b) for b in (2,3,4)]==[384,512,640]
    v=np.array([1.,2,-4,4,-3])[:,None];p=np.ones((1,5))/5
    paths=[]
    for local in (True,False):
        od,L=backward(p,v,p@v,3,local)
        paths.append(v[od,0].tolist())
    assert paths==[[1.,2.],[1.,-3.]]
    v=np.array([0.,1.,-3.])[:,None];p=np.tile([.6,.3,.1],(7,1))
    assert backward(p,v,p@v,1)[0][0]==0
    mats=[]
    for q in np.eye(2):
        p=soft(np.r_[q,0]/np.sqrt(2))
        mats.append(np.outer((np.diag(p)-np.outer(p,p)).ravel(),np.outer(q,q).ravel()))
    assert np.linalg.matrix_rank(sum(mats))==2
    assert abs(worst(np.eye(2),np.eye(2),.2)-(np.sqrt(2)+.2)**2)<1e-11
    mx=0.;mxw=0.
    for _ in range(24):
        X=rng.normal(size=(13,4))@rng.normal(size=(4,7));Y=rng.normal(size=(13,6))
        for r in range(5):
            a,b,tail=fit_decoder(X,Y,r)
            mx=max(mx,abs(np.mean((X@a@b-Y)**2)-tail))
        L=rng.normal(size=(6,13));D=rng.normal(size=(7,3))
        u,s,_=np.linalg.svd(D,full_matrices=False);H=(u*s)@u.T
        _,s,V=np.linalg.svd(L@X@H,full_matrices=False)
        for r in range(4):
            R=X@H@V[:r].T@V[:r]@np.linalg.pinv(H)
            mxw=max(mxw,abs(np.linalg.norm(L@(X-R)@D)**2-s[r:]@s[r:]))
    assert mxw<1e-8
    for _ in range(50):
        cost=rng.integers(24,size=16);losses=rng.integers(7,size=16)
        for b in range(30):
            valid=cost<=b
            assert set(np.where(valid&(losses==min(losses[valid],default=-1)))[0])=={
                i for i in range(16) if cost[i]<=b<min(cost[losses<losses[i]],default=100)}
    return dict(C_source=sha(ROOT/'code/path.c'),C_saturation_gap400=[0,0.0],C_guards=4,nyquist_products=[9,10],square_coordinate_shifts=exact,square_trace_ratio=ratio,square_MSE=gridloss,adaptive=adaptive,paths=paths,
                rearrangement_rank=2,RRR_120_max=float(mx),singular_weights_96_max=float(mxw),
                budget_tests=1500,saturation_partial_zero_keep=True)
def certificate():
    rng=np.random.default_rng(62029)
    return dict(status='PASS',seed=62029,source_sha256=sha(__file__),numpy=np.__version__,
                python=sys.version.split()[0],scope='Finite CPU checks only; see paper for proofs.',
                K1=test1(rng),K2=test2(rng),K3=test3(rng),sharp=sharp_tests(rng),
                geometry=geometry_tests(rng),controls=extra(rng))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--out',default='evidence/kv_theory_certificate.json')
    args=parser.parse_args()
    path=(ROOT/args.out).resolve()
    require(path.is_relative_to(ROOT),'output scope')
    out=certificate()
    raw=(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if args.check:require(path.read_bytes()==raw,'certificate bytes changed')
    else:path.write_bytes(raw)
    assert json.loads(path.read_bytes())==out
    print(path,path.stat().st_size,sha(path),path.read_text().splitlines()[0])
    print(json.dumps(out))
