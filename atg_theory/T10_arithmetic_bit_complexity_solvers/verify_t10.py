#!/usr/bin/env python3
"""Deterministic T10 certificates. Python >=3.10, sympy and mpmath."""
import os
os.environ.update(OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  VECLIB_MAXIMUM_THREADS="1")
import argparse
import hashlib
import itertools as it
import json
import math
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import mpmath as mp
import sympy as sp

mp.mp.dps = 100
def require(x, msg="invariant failed"):
    if not x:
        raise ValueError(msg)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()

def two(k):
    return F(2)**k

def flg(x):
    h = x.numerator.bit_length()-x.denominator.bit_length()
    return h-int(x < two(h))

def v2(x):
    def v(k):
        return (k & -k).bit_length()-1
    require(x != 0)
    return v(abs(x.numerator))-v(x.denominator)

def real(x):
    return mp.mpf(x.numerator)/x.denominator

def digits(x):
    return mp.nstr(x, 28)

class FP:
    """Round exact reals (rationals or their square roots) to a finite lattice.
    Domain exceptions trap. Signed zeros identified. No FMA or saturation."""
    def __init__(self, p, lo=-126, hi=127, fn=False):
        require(isinstance(p,int) and p>=1, "positive fraction width")
        self.p,self.lo,self.hi,self.fn = p,lo,hi,fn
        self.max = (2**(p+1)-1-int(fn))*two(hi-p)
        self.tiny = two(lo-p)
        self.ebits = (hi-lo+1).bit_length()

    def rnd(self, x, root=False, free=False):
        x = F(x)
        if not x:
            return F(0)
        if x < 0:
            require(not root)
            return -self.rnd(-x, free=free)
        h = flg(x)//(2 if root else 1)
        d = two((h if free else max(h,self.lo))-self.p)
        z = x/(d*d if root else d)
        n = math.isqrt(int(z)) if root else int(z)
        bound = F(2*n+1,2)**(2 if root else 1)
        y = (n+int(z > bound or (z == bound and n%2)))*d
        if not free and y > self.max:
            raise OverflowError("range")
        return y

    def bits(self,x):
        require(x == self.rnd(x))
        h = max(self.lo,flg(abs(x))) if x else self.lo
        raw = ((h-self.lo)<<self.p)+int(abs(x)/two(h-self.p))
        raw |= int(x<0) << (self.p+self.ebits)
        return format(raw, "0%dx"%((1+self.p+self.ebits+3)//4))

    def decode(self, raw):
        a = int(raw,16)
        sign = a >> (self.ebits+self.p)
        e = (a>>self.p) & ((1<<self.ebits)-1)
        f = a & ((1<<self.p)-1)
        y = ((1<<self.p)*int(e>0)+f)*two(self.lo+max(0,e-1)-self.p)
        require(sign in (0,1) and y<=self.max)
        return -y if sign else y

formats = {"FP64":FP(52,-1022,1023),"FP32":FP(23),"TF32":FP(10),
           "FP16":FP(10,-14,15),"BF16":FP(7),
           "E4M3FN":FP(3,-6,8,True),"E5M2":FP(2,-14,15)}

def trapped(fn):
    try:
        fn()
    except OverflowError:
        return True
    return False

def lattice(f):
    u = two(-f.p-1)
    R = f.rnd
    require(R(1+u)==1 and R(1+3*u)==1+4*u)
    require(R(f.tiny/2)==0 and R(3*f.tiny/2)==2*f.tiny)
    require(R(f.max)==f.max and trapped(lambda:R(2*f.max)))
    mid=(1+u)**2
    require(R(mid,True)==1 and R(mid+u*u,True)==1+2*u)
    seq = [F(0), f.tiny, two(f.lo), F(1), 1+2*u, f.max]
    if f.p<=3:
        seq=[f.decode(hex(i)) for i in range(int(f.bits(f.max),16)+1)]
        for i,(a,b) in enumerate(zip(seq,seq[1:])):
            require(a<b and R((a+b)/2)==(b if i%2 else a))
    for x in seq:
        for y in (x,-x):
            require(f.decode(f.bits(y))==y)
    return dict(p=f.p,emin=f.lo,emax=f.hi,maximum=str(f.max),
                checked_nonnegative=len(seq),one=f.bits(F(1)),last=f.bits(f.max))

def bucket_test(f):
    # A 5x5 family: only the off-diagonal 2x2 rectangles depend on y.
    r=max(1,f.p-1)
    b=f.p+3
    t,unit=two(-r),two(-b)
    L=int(t/unit)
    results=[]
    for q in range(0,6):
        cells={}
        for j in range(-L,L+1):
            y=j*unit
            key=(f.rnd((1+y)/2),f.rnd((1-y)/2),j%(1<<q))
            cells.setdefault(key,[]).append(y)
        d=min(t,two(-f.p-2))
        if f.p>=b-1 or f.p+q>=b or q>b-r+1:
            d=F(0)
        span=max(max(c)-min(c) for c in cells.values())
        require(span==2*d and any(-d in c and d in c for c in cells.values()))
        angles=[mp.atan(real(max(c)/t))-mp.atan(real(min(c)/t)) for c in cells.values()]
        radius=mp.sin(max(angles)/2)
        require(abs(radius-real(d)/mp.sqrt(real(t*t+d*d)))<mp.mpf('1e-94'))
        results.append([q,len(cells),str(span),digits(radius)])
    return dict(r=r,b=b,q_cells_diameter_radius=results)

def grid_sweep():
    count=0
    for p,r,b in it.product(range(1,7), range(1,6),range(1,9)):
        if r>b:
            continue
        f=FP(p)
        t=two(-r)
        vals=[(j*two(-b),j) for j in range(-2**(b-r),2**(b-r)+1)]
        pairs=[(y,j,f.rnd((1+y)/2),f.rnd((1-y)/2)) for y,j in vals]
        for q in range(b+2):
            bins={}
            for y,j,a,c in pairs:
                bins.setdefault((a,c,j%(1<<q)),[]).append(y)
            d=0 if (p>=b-1 or p+q>=b or q>b-r+1) else min(t,two(-p-2))
            require(max(max(z)-min(z) for z in bins.values())==2*d)
            require(any(d in z and -d in z for z in bins.values()))
            count+=1
    return count

coef=tuple(map(F,("3.4445","-4.7750","2.0315")))
@lru_cache(None)
def coeff(f):
    return tuple(map(f.rnd,coef))

def step(f,x,op):
    R=f.rnd
    x=R(x)
    if op=="S":
        return R(R(x+R(1/x))/2)
    z=R(x*x)
    if op=="N":
        return R(x*R(F(3,2)-R(z/2)))
    if op=="H":
        return R(R(x*R(3+z))/R(1+R(3*z)))
    a,b,c=coeff(f)
    if op=="Q":
        B=R(R(b*z)+R(c*R(z*z)))
        return R(R(a*x)+R(B*x))
    if op=="V":
        return R(x*R(a+R(z*R(b+R(c*z)))))
    raise ValueError(op)

def orbit(f,x,op="Q"):
    seen={}
    hist=[]
    while x not in seen:
        require(len(hist)<20000,"orbit cap")
        seen[x]=len(hist)
        hist.append(x)
        x=step(f,x,op)
    i=seen[x]
    cycle=hist[i:]
    err=[abs(x-1) for x in cycle]
    return dict(head=i,period=len(cycle),cycle=[str(y) for y in cycle],
                bits=[f.bits(y) for y in cycle],liminf=str(min(err)),
                limsup=str(max(err)),best_ever=str(min(abs(y-1) for y in hist)))

def all_basins(f):
    # Every positive lattice point <=1. Reuse tails; count distinct cycles.
    owner={}
    counts={}
    for i in range(1,int(f.bits(F(1)),16)+1):
        x=f.decode(hex(i))
        seen={}
        while x not in owner and x not in seen:
            seen[x]=len(seen)
            x=step(f,x,"Q")
        if x in owner:
            label=owner[x]
        else:
            c=list(seen)[seen[x]:]
            label=(str(min(c)),len(c),str(min(abs(z-1) for z in c)),
                   str(max(abs(z-1) for z in c)))
        for y in seen:
            owner[y]=label
        counts[label]=counts.get(label,0)+1
    require(sum(counts.values())==int(f.bits(F(1)),16))
    return [list(k)+[v] for k,v in sorted(counts.items())]

def polar(f):
    a,b,c=coef
    x=mp.mpf('0.5')
    for _ in range(6):
        x=x*(real(a)+x*x*(real(b)+real(c)*x*x))
    v=F(1,2)
    for _ in range(6):
        v=v*(a+v*v*(b+c*v*v))
    require(abs(x-real(v))<mp.mpf('1e-93'))
    require(step(f,1,"N")==step(f,1,"H")==step(f,1,"S")==1)
    return dict(coefficients=list(map(str,coeff(f))),true_six=digits(x),
                **{k:orbit(f,F(1,2),k) for k in ("Q","V","N","H","S")})

def tube():
    a,b,c=coef
    def val(x):
        return x*(a+b*x*x+c*x**4)
    def deriv(x):
        return a+3*b*x*x+5*c*x**4
    # f' quadratic in x^2: evaluate its vertex if contained
    pad=two(-16)
    def image(iv):
        l,h=iv
        require(F(1,2)<=l<=h<=F(6,5))
        ds=[deriv(l),deriv(h)]
        v=-3*b/(10*c)
        if l*l<=v<=h*h:
            ds.append(a+3*b*v+5*c*v*v)
        if min(ds)*max(ds)>0:
            L,H=sorted((val(l),val(h)))
        else:
            # Lipschitz enclosure using 16 equal cells
            mid=[val(l+(h-l)*F(2*i+1,32)) for i in range(16)]
            rad=max(map(abs,ds))*(h-l)/32
            L,H=min(mid)-rad,max(mid)+rad
        return (F(math.floor((L-pad)*10**9),10**9),
                F(math.ceil((H+pad)*10**9),10**9)),max(map(abs,ds))
    bands=[(F(x,10000),F(y,10000)) for x,y in
           [(6810,6830),(11330,11355),(7500,7560),(10420,10520)]]
    def inside(sm,big):
        require(big[0]<sm[0]<=sm[1]<big[1])
    cone=[]
    for iv,nxt,B in zip(bands,bands[1:]+bands[:1],(103,187,143,14)):
        im,D=image(iv)
        inside(im,nxt)
        require(D<F(B,100))
        cone.append(list(map(str,im)))
    entry=[]
    iv=(F(1,2),)*2
    for _ in range(11):
        iv,_=image(iv)
        entry.append([int(x*10**9) for x in iv])
    inside(iv,bands[0])
    require((1+two(-24))**8-1 < 9*two(-24))
    require(9*sum(abs(w)*F(6,5)**i for i,w in zip((1,3,5),coef))<200)
    return dict(transient_nanounits=entry,padded_images=cone)

def U(x,k):
    a,b=0,1
    for _ in range(k):
        a,b=b,2*x*b-a
    return b

def cheb(f):
    # Literal straight-line evaluation, exact residual replay.
    def execute(x,K,power):
        R=f.rnd
        y=R(x)
        prev,v=F(0),F(1)
        local,cast=[],[]
        for _ in range(K):
            try:
                w=R(y*v) if power else R(R(2*y*v)-prev)
            except OverflowError:
                return "range"
            local.append(w-(y*v if power else 2*y*v-prev))
            cast.append((y-x)*v*(1 if power else 2))
            prev,v=v,w
        def kernel(t,i):
            return t**i if power else U(t,i)
        require(v-kernel(y,K)==sum(e*kernel(y,K-j-1) for j,e in enumerate(local)))
        err=v-kernel(x,K)
        require(err==sum((e+c)*kernel(x,K-j-1) for j,(e,c) in enumerate(zip(local,cast))))
        if f is formats["E5M2"] and power and x==F(9,2) and K==4:
            # Operand 5 is a separate probe, not the fifth power update.
            require(y==4 and R(y*5)==20 and R(x*5)==24)
            require(v==256 and R(y*v)==R(x*v)==1024)
            require(local==[0]*4 and cast==[F(-1,2),-2,-8,-32])
        return dict(value=str(v),error=str(err),stored=str(y),
                    max_local=str(max(map(abs,local))),max_cast=str(max(map(abs,cast))))
    # gamma=1: lambda=2+2*x; spike x=5/4, lambda=9/2
    data={}
    for K in (4,8,16,32):
        data[K]=[execute(x,K,power) for x,power in
                 [(F(3,4),False),(F(1),False),(F(5,4),False),
                  (F(9,2),True),(F(5,4),True)]]
    # Input collapse at the edge: z=1+2^-p-1 rounds to 1.
    z=1+two(-f.p-1)
    require(f.rnd(z)==1 and U(z,6)>7)
    # Signed scalar envelope attained, but not forced by round-to-nearest.
    for x in (F(-1),F(3,4),F(5,4)):
        k=6
        weights=[U(x,j) for j in range(k)]
        require(max(sum(s*y for s,y in zip(sig,weights))
                    for sig in it.product([-1,1],repeat=k))==sum(map(abs,weights)))
    return {str(k):v for k,v in data.items()}

def filter_certificate():
    N,K=31,12
    # Discrete MP energy check using sine quadrature.
    phi=[j*mp.pi/(N+1) for j in range(1,N+1)]
    w=[2*mp.sin(a)**2/(N+1) for a in phi]
    row=[[U(mp.cos(a),k) for a in phi] for k in range(K+1)]
    for i,j in it.product(range(K+1),repeat=2):
        v=mp.fsum(h*x*y for h,x,y in zip(w,row[i],row[j]))
        require(abs(v-int(i==j))<mp.mpf('1e-93'))
    # Exact rational enclosure of sqrt with two-sided bounds.
    def bounds(x):
        s=10**55
        k=math.isqrt(int(s*s*x))
        return F(k,s),F(k+1,s)
    z=F(5,4)
    # One bulk mode x=1, one spike, a=1, radii sqrt(m)*2^-p.
    # r_j applies to b_j, j=0,...,K-1 (b_K exact).
    m=1024
    root=32
    margin=U(z,K)-root*(K+1)
    B=[bounds((j+1)**2+U(z,j)**2) for j in range(K)]
    lo,hi=[root*sum(u) for u in zip(*B)]
    p=next(p for p in range(1,100) if hi*two(-p)<margin)
    require(lo*two(1-p)>=margin and p>1)
    # Construct the norm-ball extremizer in 100-digit arithmetic.
    amp=[]
    for j in range(K):
        b,s=j+1,real(U(z,j))
        d=mp.sqrt(b*b+s*s)
        e=(b/d,-s/d)
        require(abs(sum(x*x for x in e)-1)<mp.mpf('1e-95'))
        amp.append(root*(b*e[0]-s*e[1]))
    require(real(lo)<=sum(amp)<=real(hi))
    rates=[]
    for k,th in [(16,'0.05'),(64,'0.1'),(128,'0.2'),(1024,'0.02')]:
        t=mp.mpf(th)
        seq=[mp.sinh((j+1)*t)/mp.sinh(t) for j in range(k+1)]
        ratio=sum(seq[:-1])/seq[-1]
        require(abs(ratio-mp.sinh(k*t/2)/(2*mp.sinh(t/2)*mp.cosh((k+1)*t/2)))<mp.mpf('1e-91'))
        rates.append([k,th,digits(ratio)])
    return dict(nodes=N,K=K,m=m,margin=str(margin),p=p,
                amplification=digits(sum(amp)),relative_sums=rates)

def feasible(f,trace):
    """(4) for y on the unlimited p-grid, powers d*s, d nonnegative.
    None denotes an infinite endpoint. lo>hi means infeasible."""
    lo=hi=None
    for y,d in trace:
        require(isinstance(d,int) and d>=0,"need a nonnegative integral slope")
        if not y:
            continue
        # ceil(log2(abs(y)/Fmax)) = -floor(log2(Fmax/abs(y))).
        L=-flg(f.max/abs(y))
        H=v2(y)-f.lo+f.p
        if not d:
            if not L<=0<=H:
                return 1,0
            continue
        l,h=-((-L)//d),H//d
        lo=l if lo is None else max(lo,l)
        hi=h if hi is None else min(hi,h)
    return lo,hi

def partial_top(f):
    R=f.rnd
    results={}
    for sign in [-1,1]:
        for x,y in [(431,416),(432,448),(433,448),(448,448),
                    (463,448),(464,448),(465,480),(480,480)]:
            raw=sign*x
            ref=R(raw,free=True)
            require(ref==sign*y and trapped(lambda:R(raw))==(y>448))
            if y<=448:
                require(R(raw)==ref)
            require(feasible(f,[(ref,1)])[0]==int(y>448))
        for loads in [(480,),(30,16),(15,32)]:
            a=[F(sign*loads[0]),*map(F,loads[1:])]
            trace=[(x,1) for x in a]
            if len(a)==2:
                trace.append((math.prod(a),2))
            require(all(R(x,free=True)==x for x,_ in trace))
            L,H=feasible(f,trace)
            old=max(-((f.hi-flg(abs(y)))//d) for y,d in trace)
            def replay(s):
                v=[R(x*two(-s)) for x in a]
                if len(v)==2:
                    v.append(R(math.prod(v)))
                return v==[y*two(-d*s) for y,d in trace]
            require(old==0 and trapped(lambda:replay(old)) and L==1)
            require(H==(14 if len(a)==1 else 7))
            for s in range(-2,H+3):
                try:
                    ok=replay(s)
                except OverflowError:
                    ok=False
                require(ok==(L<=s<=H))
            results["*".join(map(str,a))]=dict(interval=[L,H],false_positive=old)
    require(trapped(lambda:R(32**2)) and step(f,32,"S")==16)
    return results

def scaling(f):
    R=f.rnd
    require(feasible(f,[(0,1),(1,0)])==(None,None))
    require(feasible(f,[(0,1)])==feasible(f,[])==(None,None))
    require(feasible(f,[(2*f.max,0)])==(1,0))
    top=partial_top(f) if f is formats["E4M3FN"] else None
    a=F(5,4)
    h=f.hi//2+1
    require(trapped(lambda:R(R(a*two(h))**2)))
    trace=[(a*two(h),1),(R(a*a,free=True)*two(2*h),2)]
    L,H=feasible(f,trace)
    for s in range(L-2,H+3):
        try:
            x=R(a*two(h-s))
            ok=(x==a*two(h-s) and R(x*x)==trace[1][0]*two(-2*s))
        except OverflowError:
            ok=False
        require(ok==(L<=s<=H))
    require(R(f.tiny**2)==0 and R(F(1,4))==F(1,4))
    # Scalar and diagonal SPD root/transport checks; actual rounded operations.
    def db(y,z):
        return R(R(y+R(1/z))/2),R(R(z+R(1/y))/2)
    def coupled(y,z,halley):
        v=R(y*z)
        c=(R(R(3+v)/R(1+R(3*v))) if halley else R(R(3-v)/2))
        return R(y*c),R(z*c)
    roots=[]
    for fn in (db,lambda y,z:coupled(y,z,False),lambda y,z:coupled(y,z,True)):
        y,z=F(1,4),F(1)
        for _ in range(7):
            y,z=fn(y,z)
        roots.append([str(y),str(z),str(y*y-F(1,4))])
        require(abs(y-F(1,2))<=two(-f.p))
    A,B=F(1,4),F(1)
    root=R(A,True)
    T=R(R(R(R(root*B)*root),True)/R(root*root))
    require(T==2 and R(R(T*A)*T)==B)
    # All these operations have a mixed-scale example with safe normalized nodes.
    # Sequentially lose two small positive squares.
    k=(f.p+2)//2
    lost=R(R(1+two(-2*k))+two(-2*k))
    require(lost==1)
    # Order matters: computed off-diagonal product 0 instead of eta.
    eta=two(-f.p-1)
    unit=two(-2*f.p-1)
    require(R(R(1+eta)-1)==0 and R(unit)==unit and eta/unit==2**f.p)
    require(R(eta+unit)==eta+unit and int(f.bits(eta+unit),16)==int(f.bits(eta),16)+1)
    return dict(safe=[L,H],roots=roots,cancelled_offdiag=str(eta),
                spacing=str(unit),partial_top=top)

def extreme():
    f=formats['FP64']
    R=f.rnd
    results={}
    for e in (-520,520):
        x=two(e)
        require(R(x)==x)
        raw="range" if trapped(lambda:R(x*x)) else str(f.bits(R(x*x)))
        w=R(x*two(-e-1))
        out=R(w*w)*two(2*(e+1))
        require(out==x*x)
        # W^T diag(f) W, f=1/x, and T(A,A) with A=x.
        require(R(out*two(-e))==x)
        ref=real(x)
        require(abs(mp.sqrt(mp.sqrt(ref)*ref*mp.sqrt(ref))/ref-1)<mp.mpf('1e-95'))
        results[str(e)]=dict(raw_square=raw,external=2*(e+1),mantissa=str(R(w*w)))
    require(R(two(-1040))!=0 and R(two(-1080))==0)
    for delta in [520,540]:
        trace=[(two(d*e),d) for e in (-delta,520) for d in (1,2)]
        lo,hi=feasible(f,trace)
        require((lo,hi)==(9,537-delta))
        for s in (8,9,17,18,521):
            try:
                valid=all(R(R(two(e-s))**2)==two(2*(e-s)) for e in (-delta,520))
            except OverflowError:
                valid=False
            require(valid==(lo<=s<=hi))
        results["pair_"+str(delta)]=[lo,hi]
    return results

def symbols():
    x,t,y,a,b,c=sp.symbols('x t y a b c',positive=True)
    rot=sp.Matrix([[t,-y],[y,t]])
    B=sp.Matrix([[1,0,1,0],[1,0,-1,0],[0,1,0,1],[0,1,0,-1]])/sp.sqrt(2)
    P=sp.Matrix([[0,1],[1,0]])
    A=B*sp.diag(P,rot)*B.T
    require(B.T*B==sp.eye(4) and rot.T*rot==(t*t+y*y)*sp.eye(2))
    require(A[0,2]==(1-y)/2 and A[0,3]==(1+y)/2)
    require(sp.simplify((rot/sp.sqrt(t*t+y*y)).det())==1)
    q=x*(a+b*x*x+c*x**4)
    require(sp.expand(q-(a*x+(b*x**2+c*x**4)*x))==0)
    H=x*(3+x*x)/(1+3*x*x)
    require(sp.cancel((1-H)/(1+H)-((1-x)/(1+x))**3)==0)
    require(sp.expand(1-x*(3-x*x)/2-(1-x)**2*(2+x)/2)==0)
    for k in range(10):
        require(sp.expand(U(x,k)-sp.chebyshevu(k,x))==0)
    e=sp.symbols('e:6')
    w,v=0,1
    for d in reversed(e):
        w,v=v,2*x*v-w+d
    require(sp.expand(v-U(x,6)-sum(d*U(x,i) for i,d in enumerate(e)))==0)
    T=sp.sqrt(a*b)/a
    require(sp.simplify(T*a*T-b)==0)
    require(sp.simplify(sp.sqrt(a*x**2*b*y**2)/(a*x**2)-y*T/x)==0)
    require(sp.simplify((x*a+1/(b/x))/2-x*(a+1/b)/2)==0)
    for fac in ((3-a*b)/2,(3+a*b)/(1+3*a*b)):
        require(sp.cancel(fac.subs({a:x*a,b:b/x},simultaneous=True)-fac)==0)
    # Price break-even for a given pair of schedules.
    n,h,w=sp.symbols("n h w",positive=True)
    require(sp.cancel((n*w-h*w*x).subs(x,n/h))==0)
    return "polar, residual transport, Clenshaw, root scaling, price identities"

def first(f,r,k):
    x=two(-r)
    seen=set()
    while x not in seen:
        seen.add(x)
        try:
            x=step(f,x,k)
        except OverflowError:
            return None
        if abs(x-1)<=F(1,128):
            return len(seen)
    return None

def curve(f):
    out=[]
    for r in range(1,17):
        n,h=[first(f,r,k) for k in "NH"]
        out.append([r,n,h,str(F(n,h)) if n and h else None])
        a=real(two(-r))
        for j in range(1,5):
            a=a*(3+a*a)/(1+3*a*a)
            require(abs((1-a)/(1+a)-((1-real(two(-r)))/(1+real(two(-r))))**(3**j))<mp.mpf('1e-93'))
    return out

def frontier(r,cap,brute=False):
    # Label = (polynomial cost, rational base cost); weight=(p+1)^2
    menu=[(k+tag,formats[name]) for k in 'NH'
          for tag,name in [('4','E4M3FN'),('B','BF16')]]
    def trim(D):
        best=math.inf
        ans={}
        for key in sorted(D):
            if key[1]<best:
                ans[key]=D[key]
                best=key[1]
        return ans
    @lru_cache(None)
    def advance(x,i):
        return step(menu[i][1],x,menu[i][0][0])
    states={two(-r):{(0,0):''}}
    exits={}
    for j in range(cap):
        nxt={}
        for x,labels in states.items():
            for i,(name,f) in enumerate(menu):
                y=advance(x,i)
                if y==0:
                    continue
                D=exits if abs(y-1)<=F(1,128) else nxt.setdefault(y,{})
                w=(1+f.p)**2
                for (n,h),seq in labels.items():
                    key=(n+w,h) if name[0]=='N' else (n,h+w)
                    word=seq+name
                    D[key]=min(word,D.get(key,word))
        states=nxt if brute else {x:trim(d) for x,d in nxt.items()}
    result=trim(exits)
    if brute:
        # Independent full word enumeration, including all proper prefixes.
        alt={}
        for ids in it.product(range(4),repeat=cap):
            x=two(-r)
            costs=[0,0]
            word=''
            for i in ids:
                x=advance(x,i)
                name,f=menu[i]
                costs[int(name[0]=='H')]+=(1+f.p)**2
                word+=name
                if abs(x-1)<=F(1,128):
                    k=tuple(costs)
                    alt[k]=min(word,alt.get(k,word))
                    break
        require(result==trim(alt))
    return [[n,h,s] for (n,h),s in result.items()]

def precision_menu():
    hits=[]
    for p in range(1,25):
        f=FP(p)
        hits.append([p,first(f,3,"N"),first(f,3,"H")])
    return hits

def real_control():
    # Outward-rounded rational enclosures of the UNROUNDED maps.
    scale=2**160
    def hit(r,op):
        lo=hi=two(-r)
        def f(x):
            return x*(3-x*x)/2 if op=="N" else x*(3+x*x)/(1+3*x*x)
        for i in range(1,20):
            require(0<=lo<=hi<=1)
            lo,hi=F(math.floor(f(lo)*scale),scale),F(math.ceil(f(hi)*scale),scale)
            if lo>=F(127,128):
                return i
            require(hi<F(127,128))
        raise ValueError("no certified hit")
    out=[[hit(r,k) for k in "NH"] for r in range(1,7)]
    require([4*n-9*h for n,h in out]==[-2,-3,5,0,-1,7])
    return out

def bridge():
    """T1 central pair -> dense Hadamard block -> T3 Gram replay -> T4 exits."""
    f=formats["BF16"]
    t,d=two(-6),two(-9)
    def fiber(q):
        return [j for j in range(-16,17) if j%(1<<q)==2%(1<<q) and
                all(f.rnd((1+s*j*two(-10))/2)==F(1,2) for s in (1,-1))]
    require(fiber(2)==[-2,2] and fiber(3)==[2])
    def matrix(state):
        a,u,v=state
        return tuple(tuple(x/2 for x in row) for row in
                     [(a,a,v,u),(a,a,-v,-u),(a,-a,u,-v),(a,-a,-u,v)])
    def success(state,eps):
        a,u,v=state
        x,y=(u+v)/2,(v-u)/2
        l=1+x*x+y*y-eps*eps
        require(0<=eps<1 and l>0)
        m=2*(8*x+y)
        return abs(a-1)<=eps and m>=0 and 65*l*l<=m*m

    def engine(grid):
        R=lru_cache(None)(grid.rnd)
        b0,b1,b2=coeff(grid)
        def gram(state,shift):
            # Actual 16 four-term dots. Track even cancelled products.
            tr=[]
            def save(x,k):
                y=R(x)
                tr.append((y,k))
                return y
            cols=list(zip(*matrix(state)))
            X=[[save(x*two(-shift),1) for x in col] for col in cols]
            def dot(a,b):
                w=[save(x*y,2) for x,y in zip(a,b)]
                return save(save(w[0]+w[1],2)+save(w[2]+w[3],2),2)
            return [[dot(a,b) for b in X] for a in X],tr
        @lru_cache(None)
        def graph(state):
            G,tr=gram(state,0)
            require(all(not y or two(grid.lo)<=abs(y)<=grid.max for y,k in tr))
            require(all(G[i][j]==0 for i in range(4) for j in range(4) if i!=j))
            require(G[0][0]==G[1][1] and G[2][2]==G[3][3])
            l,h=feasible(grid,set(tr))
            require(l<=0<=h)
            return tuple(G[i][i] for i in range(4)),h
        def same(state,shift):
            _,tr=gram(state,0)
            _,actual=gram(state,shift)
            return [(x*two(-k*shift),k) for x,k in tr]==actual
        @lru_cache(None)
        def advance(state,op):
            z,h=graph(state)
            def entry(x,g):
                if op=="N":
                    return R(x*R(F(3,2)-R(g/2)))
                if op=="H":
                    return R(R(x*R(3+g))/R(1+R(3*g)))
                require(op=="Q")
                B=R(R(b1*g)+R(b2*R(g*g)))
                return R(R(b0*x)+R(x*B))
            Y=tuple(tuple(entry(x,g) for x,g in zip(row,z)) for row in matrix(state))
            ans=tuple(2*Y[0][i] for i in (0,3,2))
            require(Y==matrix(ans))
            return ans,h
        return graph,same,advance
    graph,same,advance=engine(f)
    def solve(q,eps):
        y=0 if q==2 else d
        start=(F(1),t-y,t+y)
        require(graph(start)[1]==(59 if q==2 else 56))
        # Exhaust all prefix words, retaining every success at its first hit.
        exits={}
        def visit(state,word,n,h,S):
            if success(state,eps):
                exits.setdefault((n,h,S),(word,state))
                return
            if len(word)==6:
                return
            for op in "NHQ":
                nxt,top=advance(state,op)
                visit(nxt,word+op,n+dict(N=4,H=0,Q=8)[op],h+4*(op=="H"),min(S,top))
        visit(start,"",0,0,63)
        frontier=[]
        for key,(word,state) in sorted(exits.items()):
            n,h,S=key
            if any(k!=key and k[0]<=n and k[1]<=h and k[2]>=S for k in exits):
                continue
            cur=start
            fails=False
            for op in word:
                require(same(cur,S))
                fails |= not same(cur,S+1)
                cur=advance(cur,op)[0]
            require(fails and cur==state)
            # Negative observation: same word, opposite low-block angle.
            def mirror(z):
                return z[0],z[2],z[1]
            other=mirror(start)
            for op in word:
                require(same(other,S))
                other=advance(other,op)[0]
            require(other==mirror(state) and success(mirror(other),eps))
            frontier.append([n,h,S,word,list(map(str,state))])
        return frontier
    out={}
    for q in (2,3):
        for den in (8,64):
            rows=solve(q,F(1,den))
            require(bool(rows)==(q==3 or den==8))
            out["q%d_eps1_%d"%(q,den)]=rows
    def cheapest(rows,shift):
        return min((n+F(9,4)*h for n,h,S,_,_ in rows if S>=shift),default=math.inf)
    require(cheapest(out["q2_eps1_64"],0)==math.inf)
    require(cheapest(out["q2_eps1_8"],60)==cheapest(out["q3_eps1_8"],57)==math.inf)
    require([cheapest(out["q2_eps1_8"],k) for k in (58,59)]==[36,37])
    require(cheapest(out["q3_eps1_8"],56)==32 and cheapest(out["q3_eps1_64"],56)==36)
    require(max(row[2] for row in out["q2_eps1_8"])==59)
    require(max(row[2] for row in out["q3_eps1_8"])==56)
    # Full dense Q orbits, compared with scalar graphs only after evaluation.
    for name in ("BF16","FP16"):
        grid=formats[name]
        _,_,step4=engine(grid)
        state=(F(1),t,t)
        states=[]
        while state not in states:
            states.append(state)
            new=step4(state,"Q")[0]
            require(new==tuple(step(grid,x,"Q") for x in state))
            state=new
        i=states.index(state)
        require((i,len(states)-i)==((11,2) if name=="BF16" else (10,4)))
        if name=="BF16":
            require(states[i:]==[(F(11,16),)*3,(F(71,64),)*3])
            require(all(not success(z,F(1,8)) for z in states[i:]))
            require(success(states[5],F(5,16)) and 1-states[5][0]==F(5,16))
        out[name]=dict(fifth=list(map(str,states[5])),entry=i,
                       cycle=[list(map(str,z)) for z in states[i:]])
    return out

def compute():
    # Independent grammar checks use no external manuscript or binding.
    header=b"\\ifx\\XeTeXversion\\undefined\\pdfoutput=1\\fi\n\\author{"
    stub=header+b"}\n"
    example=header+br"An {example} \} % ignored }"+b"\nname}\n"
    require(body(example)==digest(stub))
    require(body(stub[:-1]+br"\def\X{Y}"+b"\n")!=body(stub))
    evidence=dict(edge_identities=edge_symbols(),symbolic=symbols(),cells=grid_sweep(),tube=tube(),
                  joint=joint(),cone=filter_certificate(),extreme=extreme(),formats={},
                  precision=precision_menu(),real_times=real_control(),bridge=bridge())
    for name,f in formats.items():
        e=dict(edge=edge_check(f),minimax=minimax(f),transport=transport(f),lattice=lattice(f),collision=bucket_test(f),polar=polar(f),
               filter=cheb(f),scale=scaling(f),cost=curve(f))
        if name in ("E4M3FN","E5M2","BF16","FP16"):
            e["basins"]=all_basins(f)
        evidence["formats"][name]=e
    require(evidence['formats']['BF16']['basins']==[['11/16',2,'7/64','5/16',16256]])
    require(evidence["formats"]["E5M2"]["polar"]["Q"]["cycle"]==
            ["1/2","5/4","-1","-1/2","-5/4","1"])
    # Repetition certifies failure of this policy, not of its action menu.
    f=formats["E4M3FN"]
    x=F(1,8)
    for _ in range(6):
        x=step(f,x,"N")
        require(abs(1-x)>F(1,128))
    require(x==step(f,x,"N")==F(15,16) and first(f,3,"N") is None)
    require(step(formats["BF16"],x,"N")==F(255,256))
    for r in (1,3,5):
        require(frontier(r,5,True)==frontier(r,5))
    evidence["pareto"]={str(r):frontier(r,10) for r in (1,3,5,7,9)}
    return evidence

def minimax(f):
    ell,r=F(2,11),F(7,11)
    g=lambda x:x*(1+ell+ell*ell-x*x)
    scale=2/(g(r)+g(ell))
    require(g(1)==g(ell) and 3*r*r==1+ell+ell*ell)
    E=1-g(ell)*scale
    require(scale*g(r)==1+E)
    R=f.rnd
    a,b=R(scale*(1+ell+ell*ell)),R(-scale)
    return dict(exact=str(E),rounded=[str(R(x*R(a+R(b*R(x*x))))) for x in map(R,[ell,r,1])])

def transport(f):
    # Noncommuting SPD data. Verify a candidate square root and transport.
    R=f.rnd
    def prod(A,B):
        return [[R(sum(R(x*y) for x,y in zip(a,b))) for b in zip(*B)] for a in A]
    q=F(1,4)
    h=F(1,2)
    A=[[1,0],[0,q]]
    S=[[1,0],[0,h]]
    inv=[[1,0],[0,2]]
    C=[[1,q],[q,q]]
    T=prod(prod(inv,C),inv)
    B=prod(prod(T,A),T)
    require(T==[[1,h],[h,1]] and prod(A,B)!=prod(B,A))
    require(prod(prod(S,B),S)==prod(C,C))
    # Positive lower Cholesky reconstruction (A) and diagonal Lyapunov solve.
    require(prod(S,S)==A and R(A[1][1],True)==h)
    X=[[R(B[i][j]/R(A[i][i]+A[j][j])) for j in range(2)] for i in range(2)]
    require(X[0][1]==h and X[1][1]==1)
    return [[str(x) for x in row] for row in B]

def joint():
    """Abstract diagonal data, a=d_j=1. No supplied output coordinates."""
    X=(F(0),F(1),F(5,4))
    g=(F(1),)*3
    def case(K):
        base=[weight*U(x,K) for x,weight in zip(X,g)]
        b,c,target=abs(base[0]),abs(base[1]),base[2]
        kernels=[tuple(U(x,j) for x in X) for j in range(K)]
        # D(v) = sum sqrt(A+Bv); a positive numerator on the whole simplex.
        terms=[(z*z+y*y,x*x-y*y) for x,y,z in kernels]
        require(target>0 and target**2>b*b+c*c and c>0)
        def loss(t):
            numer=real(target)-real(b)*mp.sqrt(t)-real(c)*mp.sqrt(1-t)
            return numer/mp.fsum(mp.sqrt(real(A)+real(B)*t) for A,B in terms)
        endpoints=[mp.mpf(0),mp.mpf(1)]
        candidates=endpoints[:]
        if b:
            # The derivative of N/D has sign N'D-ND', strictly increasing
            # in sign test value since N''D-ND''>0. Both endpoint slopes diverge.
            left,right=endpoints
            for _ in range(324):
                t=(left+right)/2
                if mp.diff(loss,t)<0:
                    left=t
                else:
                    right=t
            candidates.append((left+right)/2)
        else:
            require(all(B<=0 for A,B in terms))  # N strictly increasing, D nonincreasing
        v=min(candidates,key=loss)
        h=loss(v)
        if K==5:
            require(base[0]==0 and v==0 and h>mp.mpf(".834"))
        else:
            require(0<v<1 and h<min(map(loss,endpoints)))
            require(abs(mp.diff(loss,v))<mp.mpf("1e-90"))

        # Outward rational bounds independent of bisection accuracy. For r>0
        # sqrt(x) <= (x+r^2)/(2r). Test the affine majorant at BOTH vertices.
        unit=10**24
        l=F(int(v*unit),unit)
        u=l+F(1,unit) if b else l
        L=F(int(h*unit),unit)
        H=L+F(1,unit)
        def rad(x):
            scale=10**64
            return F(math.isqrt(int(x*scale**2)),scale)
        pieces=[(c,F(1),F(-1))]+([(b,F(0),F(1))] if b else [])
        pivot=F(int(v*10**55),10**55)
        rows=[(w,A,B,rad(A+B*pivot)) for w,A,B in pieces+[(L,A,B) for A,B in terms]]
        for end in (0,1):
            require(sum(w*(A+B*end+r*r)/(2*r) for w,A,B,r in rows)<target)
        require(sum(w*rad(A+B*l) for w,A,B in pieces+[(H,A,B) for A,B in terms])>target)
        if b:
            # Twice the derivative of the true contact violation at bracket ends.
            for t,sign in [(l,1),(u,-1)]:
                d=F(0)
                for w,A,B in pieces+[(L,A,B) for A,B in terms]:
                    r=rad(A+B*t)
                    m=sign*B
                    # Test the worst radius too (constant weights for baseline).
                    d+=m*w/(r+F(1,10**64) if m>=0 else r)
                # Radius uncertainty pertains only to terms in D.
                d-=sum(abs(B)*(H-L)/rad(A+B*t) for A,B in terms)
                require(d>0)
        require(L>F(1,2) and H<1)  # p_* = 1
        # Separate min N and max D. Bound both radicals and the ratio
        # outwards, using exactly the same stage budgets as for L,H.
        require(all(B<=0 for A,B in terms) and any(B<0 for A,B in terms))
        gap=F(1,10**64)
        den=sum(rad(A) for A,B in terms)
        margin=target-rad(b*b+c*c)
        sep_lo=(margin-gap)/(den+K*gap)
        sep_hi=margin/den
        if K==4:
            require(b*b/(b*b+c*c)==F(1,26))
            scale=F(339,500)
            require(F(1,4)<scale*sep_lo<=scale*sep_hi<F(1,2)<scale*L<scale*H<1)
            for lo,hi,printed in [(sep_lo,sep_hi,736459),
                                  (scale*sep_lo,scale*sep_hi,499319),
                                  (scale*L,scale*H,500434)]:
                require(printed-F(1,2)<10**6*lo<=10**6*hi<printed+F(1,2))
        else:
            require(b==0 and L<=sep_lo<=sep_hi<=H)
        # Drive the original reverse recurrence from g, not the support sum.
        w=[(-1 if y<0 else 1)*mp.sqrt(t) for y,t in zip(base,(v,1-v))]+[-1]
        errors=[]
        for row in kernels:
            direction=[real(x)*y for x,y in zip(row,w)]
            e=[h*x/mp.norm(direction) for x in direction]
            require(abs(mp.norm(e)-h)<mp.mpf("1e-92"))
            errors.append(e)
        def replay(es):
            prev,cur=[0]*3,list(map(real,g))
            for e in reversed(es):
                prev,cur=cur,[2*real(x)*a-bb+ee for x,a,bb,ee in zip(X,cur,prev,e)]
            return cur
        require(replay([[0]*3]*K)==list(map(real,base)))
        vec=replay(errors)
        require(vec[2]>0 and abs(mp.norm(vec[:2])-vec[2])<mp.mpf("1e-90"))
        require(max(abs(vec[i]-w[i]*vec[2]) for i in (0,1))<mp.mpf("1e-90"))
        return dict(K=K,base=list(map(str,base)),square_weight=digits(v),
                    critical_radius=digits(h),endpoints=list(map(digits,map(loss,endpoints))),
                    v_bounds=list(map(str,(l,u))),eta_bounds=list(map(str,(L,H))),
                    p=1,stage_vectors=[list(map(digits,e)) for e in errors],
                    replay=list(map(digits,vec)))
    # Shrinking bulk energy: one mode at 1, a=g_*=1, d=2^-K.
    for k in (4,8,16,32,64):
        d=two(-k)
        z=F(5,4)
        bulk=U(F(1),k)*d/(k+1)
        margin=U(z,k)-bulk
        total=sum(U(z,j) for j in range(k))
        # Equation (3) places eta_* above 1/2, hence p_*=1.
        require(bulk*bulk==two(-2*k) and margin>0 and
                2*margin**2>(d*total)**2)
    return dict(interior=case(4),boundary=case(5))

def edge_check(f):
    mu=two(-f.p-1)
    out=[]
    for k in (2,4,6,8):
        # U_k(1) exactly reproducible up to k+1<=2^(p+1)
        if k+1<=2**(f.p+1):
            x=1-mu/2
            require(f.rnd(x)==1)
            v,b=F(1),F(0)
            for j in range(k):
                v,b=f.rnd(f.rnd(2*v)-b),v
            require(v==k+1)
            if mu*k*k<=1:
                require(1-U(x,k)/(k+1)>=mu*k*(k+2)/12)
            y=F(5,4)
            require(f.rnd(y+mu/2)==y)
            D=F(sum(2*U(y,i)*U(y,k-i-1) for i in range(k)),U(y,k))
            require(U(y+mu/2,k)>=U(y,k)*(1+mu*D/2))
            z=1+mu
            require(f.rnd(z)==1)
            rel=U(z,k)/(k+1)-1
            require(rel>=mu*k*(k+2)/3)
            require(abs(real(rel)+1-mp.sinh((k+1)*mp.acosh(real(z)))/
                        ((k+1)*mp.sqrt(real(z*z-1))))<mp.mpf("1e-75"))
            out.append([k,str(rel)])
        for x in [F(i,16) for i in range(-16,21)]+[1+mu,1-mu/2]:
            v,b=F(1),F(0)
            y=f.rnd(x)
            w=max(F(1),abs(x))
            h=w+abs(x-y)+mu*((4+2*mu)*abs(y)+1)/2
            try:
                for j in range(1,k+1):
                    a=2*y*v
                    c=f.rnd(a)
                    d=f.rnd(c-b)
                    if any(0<abs(t)<two(f.lo) for t in (a,c-b)):
                        break
                    b,v=v,d
                    require(abs(v-U(x,j))<=U(h,j)-U(w,j))
            except OverflowError:
                continue
    return out

def edge_symbols():
    x,y=sp.symbols('x y')
    for k in range(1,10):
        d=sp.diff(U(x,k),x).subs(x,1)
        require(d==k*(k+1)*(k+2)//3)
        require(sp.expand(U(y,k)-U(x,k)-2*(y-x)*sum(
            U(x,k-i)*U(y,i-1) for i in range(1,k+1)))==0)
    z=mp.mpf('1.25')
    th=mp.acosh(z)
    for k in (5,16,32):
        D=((k+1)*mp.coth((k+1)*th)-mp.coth(th))/mp.sinh(th)
        require(abs(mp.diff(lambda x:mp.log(U(x,k)),z)-D)<mp.mpf("1e-90"))
    return "positive majorant convolution and edge derivative"

here=Path(__file__).resolve()
base=here.parent
# A flat extraction may itself be named code; never infer layout by basename.
flat=any((base/name).is_file() for name in ("paper.tex","t10_certificate.json"))
target=base/"t10_certificate.json" if flat else base.parent/"evidence"/"t10_certificate.json"
sources=[base/"paper.tex"] if flat else [base.parent/d/"paper.tex" for d in ("blind","paper")]

def body(raw):
    # One literal author field at the start of a line. Preserve every byte
    # outside the group, including line endings and same-line suffixes.
    import re
    raw.decode("ascii")
    matches=list(re.finditer(br"(?m)^[ \t]*\\author[ \t]*\{",raw))
    require(len(matches)==1 and raw.splitlines()[0]==
            br"\ifx\XeTeXversion\undefined\pdfoutput=1\fi","source layout")
    start=i=matches[0].end()
    depth=1
    while i<len(raw):
        c=raw[i:i+1]
        if c==b"\\":
            i+=2   # escaped brace, percent or backslash
            continue
        if c==b"%":
            end=raw.find(b"\n",i)
            require(end>=0,"unterminated author comment")
            i=end
        depth+=(c==b"{")-(c==b"}")
        if not depth:
            return digest(raw[:start]+raw[i:])
        i+=1
    raise ValueError("unterminated author group")

def binding():
    ids=[body(p.read_bytes()) for p in sources if p.is_file()]
    require(ids and len(set(ids))==1,"missing or inconsistent text")
    return dict(program=digest(here.read_bytes()),body=ids[0])

def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group(required=True)
    for name in ("write","check","check-numeric"):
        modes.add_argument("--"+name,action="store_true")
    args=parser.parse_args()
    data={"schema":"T10-2","numeric":compute()}
    if not args.check_numeric:
        data["binding"]=binding()
    if args.write:
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(encode(data))
    raw=target.read_bytes()
    if args.check_numeric:
        ref=json.loads(raw)
        require(encode(data["numeric"])==encode(ref["numeric"]),"numeric mismatch")
    else:
        require(encode(data)==raw,"certificate or binding mismatch")
    print("PASS", "numeric" if args.check_numeric else "full", len(raw),digest(raw))
if __name__=="__main__":
    main()
