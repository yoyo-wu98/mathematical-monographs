#!/usr/bin/env python3
"""Recompute certificates with exact finite rounding; no network, model or GPU libraries."""
import os
os.environ.update(OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import argparse
import hashlib
import itertools as it
import json
import math
import struct
from fractions import Fraction as F
from pathlib import Path
import mpmath as mp
import sympy as sp

def need(test, label):
    if not test:
        raise ValueError(label)

def pow2(e):
    return F(2)**e

def val(x):
    if not x:
        return math.inf
    def tz(n):
        return (n & -n).bit_length()-1
    return tz(abs(x.numerator))-tz(x.denominator)

def lg(x):
    e = x.numerator.bit_length()-x.denominator.bit_length()
    return e-int(x < pow2(e))

def rn(x, h=F(1)):
    return h*round(F(x)/h)

class Format:
    # magnitude bits, trailing bits, bias, largest finite magnitude code
    def __init__(self, bits, p, bias, last):
        self.sign, self.p, self.bias, self.last = 1 << (bits-1), p, bias, last
        self.lo, self.top = pow2(1-bias-p), self.decode(last)

    def decode(self, code):
        need(0 <= code < 2*self.sign, "width")
        m = code % self.sign
        need(m <= self.last, "exceptional input")
        e,u = divmod(m,1 << self.p)
        z = ((1 << self.p) + u if e else u)*pow2(max(1,e)-self.bias-self.p)
        return -z if code >= self.sign else z

    def neighbors(self, x):
        """(lower code, upper code, probability of upper), on finite hull."""
        y = abs(F(x))
        need(y <= self.top, "out of finite hull")
        if not y:
            return 0,0,F(0)
        e = max(1-self.bias, lg(y))
        t = y/pow2(e-self.p)
        k = int(t)
        c = ((self.bias+e-1) << self.p)+k
        d = c+int(t != k)
        if x < 0:
            return self.sign+d, self.sign+c, F(k+int(t != k))-t
        return c,d,t-k

    def code(self, x, uniform=None):
        a,b,r = self.neighbors(x)
        if uniform is not None:
            need(0 <= uniform < 1, "uniform")
            return b if uniform < r else a
        return b if r > F(1,2) or (r == F(1,2) and a % 2) else a

    def op(self, kind, x, y, z=0, uniform=None):
        a,b,c = map(self.decode,(x,y,z))
        if kind == "add": v = a+b
        elif kind == "mul": v = a*b
        elif kind == "div": v = a/b
        elif kind == "fma": v = a*b+c
        else: raise ValueError(kind)
        return self.code(v, uniform)

formats = {"binary16":Format(16,10,15,0x7bff), "bf16":Format(16,7,127,0x7f7f),
           "e4m3fn":Format(8,3,7,126), "e2m1":Format(4,1,1,7)}

def codecs():
    ans = {}
    for name,f in formats.items():
        # Exhaust every nonnegative finite code; test all small-format cells,
        # and both sides of each exponent change plus strided large cells.
        checks = 0
        for k in range(f.last+1):
            x = f.decode(k)
            need(f.code(x)==k and f.decode(k+f.sign)==-x, "finite encoding")
            if name=="binary16":
                need(struct.pack(">e",float(x))==k.to_bytes(2,"big"), "binary16")
            if name=="bf16":
                need(struct.pack(">f",float(x))==(k << 16).to_bytes(4,"big"), "bf16")
            if k == f.last or (f.p>3 and k%127 and (k+1)%(1 << f.p) not in (0,1)):
                continue
            y = f.decode(k+1)
            for s in [1,-1]:
                for i in [1,2,3]:
                    t = s*(x+(y-x)*F(i,4))
                    a,b,r = f.neighbors(t)
                    A,B = f.decode(a),f.decode(b)
                    need(A*(1-r)+B*r==t and A<B, "SR mean")
                    need(f.code(t,0)==b and f.code(t,r)==a,"SR draws")
                    need(f.code(t)==(f.sign if s<0 else 0)+k+int(i==3 or i==2 and k%2),
                         "RN parity")
                    checks += 1
            if x and y <= f.top:
                one = f.code(1)
                need(f.op("mul",one,k)==f.op("div",k,one)==f.op("add",0,k)
                     ==f.op("fma",one,k,0)==k,"arithmetic")
        ans[name]=dict(codes=f.last+1, probes=checks, minpos=str(f.lo), max=str(f.top))
    return ans

def stall():
    # Coordinates measured in ticks.  Compare inverse cells to composed maps.
    count=0
    for h,q,lam,eta,tau in it.product(map(pow2,[-3,0]), map(pow2,[-4,-1,1]),
                         [F(1,4),F(1),F(3)],map(pow2,[-4,-2,-1,0,1]),
                         [None,F(0),F(1,2),F(3)]):
        for n in range(1,26):
            x=n*h
            u=rn(lam*x,q)
            d=eta*(u if tau is None else (u/(tau+u) if u else F(0)))
            even=n%2==0
            if tau is None: bound=h/(2*eta)
            elif 2*eta<h or (2*eta==h and (tau or even)): bound=None
            elif tau==0: bound=F(0)
            else: bound=h*tau/(2*eta-h)
            if bound is None:
                fixed=True
            else:
                m=math.floor(bound/q)
                if m>0 and m*q==bound and not even: m-=1
                edge=(m+F(1,2))*q
                fixed=lam*x<edge or (lam*x==edge and m%2==0)
            need(fixed == (rn(x-d,h)==x), "inverse stall")
            if 0<d<h:
                r=d/h
                need((1-r)*x+r*(x-h)==x-d and
                     (1-r)*d*d+r*(h-d)**2==d*(h-d),"SR moments")
            count+=1
    normal={}
    for key,f in formats.items():
        x=F(1)
        h=x-f.decode(f.code(x)-1)
        need(f.decode(f.code(x-h/2))==x and f.decode(f.code(f.lo/2))==0,"ties")
        need(f.code(x-h*F(3,4))!=f.code(x),"exit")
        normal[key]=[str(h),str(f.lo/2)]
    # A diagonal threshold and an off-diagonal rank failure.
    G=sp.Matrix([[1,1],[1,sp.Rational(5,4)]])
    need(G.rank()==2 and G.applyfunc(lambda z: round(F(z))).rank()==1, "rank")
    need(rn(F(1,2))==0 and rn(F(3,4))==1,"channel")
    return dict(inverse_cases=count, inward_at_one_and_half_min=normal,
                rank_pair=[2,1],lost_gradient=str(rn(F(1,4))))

def orbit(T,x,cap=500):
    seen={}
    while x not in seen:
        need(len(seen)<cap, "orbit bound")
        seen[x]=len(seen)
        x=T(x)
    return list(seen),seen[x]

# method, format, target, step, damping, initial point, preperiod, entry
cases=[
 ("GD","e2m1",6,"49/192",None,"3/2",1,"3"),
 ("GD","e4m3fn",1,"51/32",None,"1/4",2,"5/4"),
 ("GD","bf16",1,"19/16",None,"1/4",11,"73/64"),
 ("GD","binary16",1,"39/32",None,"1/2",22,"1171/1024"),
 ("P","e2m1",2,"79/32","2","3",1,"1/2"),
 ("P","e4m3fn",1,"77/64","1/2","1/4",2,"9/8"),
 ("P","bf16",1,"7/8","1/2","1/4",3,"143/128"),
 ("P","binary16",1,"13/16","1/2","1/4",5,"567/512")]

def cycles():
    rows=[]
    for method,key,m,step,tau,start,pre,entry in cases:
        f=formats[key]
        def direction(x):
            g=x*(x*x-m)
            return g/(abs(g)+F(tau)) if tau else g
        def T(k):
            x=f.decode(k)
            return state(f,f.code(x-F(step)*direction(x)))
        seq,i=orbit(T,f.code(F(start)))
        need(i==pre and len(seq)==i+4 and f.decode(seq[i])==F(entry),"period four")
        # Full itinerary step window, including all endpoint ownership.
        lower,upper=F(0),None
        closed=[False,True]
        for a,b in zip(seq,seq[1:]+[seq[i]]):
            x,y=f.decode(a),f.decode(b)
            g=direction(x)
            if not g:
                need(x==y,"zero direction")
                continue
            (l,il),(u,iu)=sorted(((x-z)/g,owned) for z,owned in cell(f,b))
            incl=[il,iu]
            if l>lower: lower,closed[0]=l,incl[0]
            elif l==lower: closed[0]&=incl[0]
            if upper is None or u<upper: upper,closed[1]=u,incl[1]
            elif upper==u: closed[1]&=incl[1]
        need(0<lower<F(step)<upper,"window")
        def works(s):
            try:
                return all(state(f,f.code(f.decode(a)-s*direction(f.decode(a))))==b
                           for a,b in zip(seq,seq[1:]+[seq[i]]))
            except ValueError as exc:
                if str(exc)!="out of finite hull": raise
                return False
        need([works(lower),works(upper)]==closed and works((lower+upper)/2)
             and not works(lower-F(1,10**9)) and not works(upper+F(1,10**9)), "boundary")
        rows.append(dict(rule=method,format=key,m=m,eta=step,tau=tau,pre=i,
                         codes=[hex(k) for k in seq], cycle=[str(f.decode(k)) for k in seq[i:]],
                         endpoints=list(map(str,(lower,upper))),inclusive=list(closed)))
        check_window(json.loads(json.dumps(rows[-1])))
    return rows

def prediction(q,a,b,n):
    N=1 << q
    d=(a-1)*n+b
    if d%N==0: return (0,1)
    if a%2==0:
        return (1 if not a else math.ceil((q-val(d))/val(a)),1)
    return (0,1 << max(1,q-val(d)-val(a+1)+1))

def dynamics():
    aff=quad=flip=rejected=valid=0
    for q in range(1,6):
        N=1 << q
        for a,b,n in it.product(range(-8,9),range(-3,4),range(N)):
            seq,t=orbit(lambda i:(a*i+b)%N,n)
            need((t,len(seq)-t)==prediction(q,a,b,n),"affine")
            perturb=F(1,2*N)
            need(round((a+perturb)*n+b)%N==seq[1%len(seq)] if len(seq)>1
                 else round((a+perturb)*n+b)%N==n, "cell stability")
            aff+=1
    for a,b,c in it.product(range(-2,3),repeat=3):
        def clip(v): return min(2,max(-2,round(F(v,2))))
        def T(pair):
            x,y=pair
            return clip(a*x+b*y+1),clip(b*x+c*y-1)
        for u in it.product(range(-2,3),repeat=2):
            seq,t=orbit(T,u)
            need(len(seq)-t<=2,"symmetric quadratic")
            quad+=1
            def partial(z):
                x,y=z
                r=(F(a*x+b*y+1,2),F(b*x+c*y-1,2))
                if max(map(abs,r))>2: return None
                return tuple(map(round,r))
            seen=set()
            z=u
            while z is not None and z not in seen:
                seen.add(z)
                z=partial(z)
            if z is None: rejected+=1
            else:
                need(partial(partial(z))==z,"indefinite period")
                valid+=1
    need((rejected,valid)==(1885,1240),"hull partition")
    for h,n,j in it.product([F(1),F(1,16)],range(1,33),range(-16,17)):
        e=F(j,32)
        z=n*h
        d=abs(n*e)
        hit=d<F(1,2) or (d==F(1,2) and n%2==0)
        need((rn((-1+e)*z,h)==-z)==hit, "edge")
        if d==F(1,2): need(val(n)+val(e)==-1,"tie valuation")
        flip+=1
    with mp.workdps(80):
        drift=mp.sqrt(2)
        need(1 < drift < mp.mpf("1.5") and 1 < 2 < F(9,4),"irrational enclosure")
        seq,t=orbit(lambda x:int(mp.nint(x+drift-(8 if x>=mp.mpf("7.5")-drift else 0))),0)
        need(seq==list(range(8)) and not t,"irrational rotation")
    for q in range(2,6):
        N=1 << q
        for b,n in it.product(range(N),range(N)):
            seq,t=orbit(lambda x:round(x+F(2*b+1,2))%N,n)
            need(t==n%2 and len(seq)-t==N//math.gcd(N,b+b%2),"tie rotation")
    return dict(affine=aff,quadratic=quad,rejected=rejected,defined=valid,flip=flip,irrational_period=8)

def demands(channels):
    # Each channel = (prefix lower/upper lists, per-step compulsory list)
    L=len(channels[0][2])
    R={(i,j):0 for i in range(L) for j in range(i+1,L+1)}
    for low,high,r in channels:
        H=list(it.accumulate(r,initial=0))
        a=[x-y for x,y in zip(low,H)]
        b=[x-y for x,y in zip(high,H)]
        if any(a[i]>b[j] for j in range(L+1) for i in range(j+1)): return None
        for i,j in R:
            R[i,j]=max(R[i,j],H[j]-H[i]+max(0,a[j]-b[i]))
    S=[0]
    for j in range(1,L+1):
        S.append(max(S[i]+R[i,j] for i in range(j)))
    p=[v-u for u,v in zip(S,S[1:])]
    # Compare the independent prefix-maximum scan to all interval demands.
    scan=[0]
    best=[-hi[0] for lo,hi,r in channels]
    for j in range(1,L+1):
        scan.append(max([scan[-1]+max(r[j-1] for lo,hi,r in channels)]+
                        [lo[j]+b for (lo,hi,r),b in zip(channels,best)]))
        best=[max(b,scan[-1]-hi[j]) for (lo,hi,r),b in zip(channels,best)]
    need(scan==S,"scan optimum")
    return R,p,max(math.ceil(F(r,j-i)) for (i,j),r in R.items())

def paths(channel,p):
    lo,hi,r=channel
    for d in it.product(*(range(u,v+1) for u,v in zip(r,p))):
        s=list(it.accumulate(d, initial=0))
        if all(a<=z<=b for a,z,b in zip(lo,s,hi)):
            return d
    return None

def depth():
    A=([0,3,3,3,3],[0,3,3,3,3],[0]*4)
    B=([0,0,0,0,2],[0,0,0,0,2],[0]*4)
    C=([0,0,1,2,4],[0,2,3,4,4],[0,1,0,0])
    example=demands([A,B,C])
    checks=0
    for D,i,j,g in it.product(range(1,4),range(4),range(4),range(2)):
        ch=([0,i,0,D],[0,D,j,D],[0,g,0])
        second=([0,0,1,2],[0,1,2,2],[0,0,1])
        family=[ch,second]
        sol=demands(family)
        opts=[]
        for p in it.product(range(4),repeat=3):
            ok=all(paths(c,p) is not None for c in family)
            calc=sol is not None and all(sum(p[l:r])>=w for (l,r),w in sol[0].items())
            need(ok==calc,"interval equivalence")
            if ok: opts.append(p)
            checks+=1
        if opts:
            need(tuple(sol[1]) in opts and sum(sol[1])==min(map(sum,opts))
                 and sol[2]==min(map(max,opts)),"optimal cost")
        else: need(sol is None,"infeasible")
    _,p,u=example
    need(all(paths(c,p) is not None for c in [A,B,C]),"routing")
    weights=[paths(c,p) for c in [A,B,C]]
    mats=[]
    for i,pi in enumerate(p):
        diag=[pow2(-d[i]) for d in weights]+[F(1)]
        need(all(rn(x,pow2(-pi))==x for x in diag),"weight signs")
        mats.append(sp.diag(*map(sp.Rational,diag)))
    out=math.prod(mats)
    need(out==sp.diag(sp.Rational(1,8),sp.Rational(1,4),sp.Rational(1,16),1),"matrix")
    for i in range(4):
        grad=math.prod(mats[:i]+mats[i+1:])
        need(grad*mats[i]==out,"leave one out")
    for z,E,P in it.product(range(-12,13),[-3,0,2],range(7)):
        if z:
            y=abs(z)*pow2(E-P)
            need(P>=E+val(z)-lg(y) and (val(z)!=lg(abs(z)) or P==E+val(z)-lg(y)),
                 "product formula")
    return dict(budgets_tested=checks,adaptive=p,uniform=u,allocations=weights)

def vvec(x):
    return min(val(F(i)) for i in x)

def master():
    x,m=sp.symbols("x m")
    grad=sp.diff((x*x-m)**2/4,x)
    need(sp.expand(grad-x*(x*x-m))==0,"factor derivative")
    need(sp.factor((1-x+grad.subs(m,1)/4)/(1-x)-(1-x*(x+1)/4))==0,"rate")
    z=F(3,4)
    growth=[]
    for t in range(7):
        growth.append(-val(z))
        need(-val(z)==3**(t+1)-1 and F(3,4)<=z<1,"quartic budget")
        nxt=z-z*(z*z-1)/4
        need(rn(z,pow2(val(z)))==z and rn(z,pow2(val(z)+1))!=z,"one bit short")
        z=nxt
    scalar=0
    for s,T,b in it.product(range(1,5),range(1,7),range(1,8)):
        r=F(2**s-1,2**s)
        z0=F(b,8)
        need(max(-val(z0*r**i) for i in range(T+1))==s*T-val(z0),"scalar price")
        scalar+=1
    # Symmetric two-dimensional iteration with half-bit slope.
    M=sp.Matrix([[1,1],[1,-1]])/2
    need(M**2==sp.eye(2)/2,"Krylov polynomial")
    w=sp.Matrix([1,0])
    debt=[]
    for t in range(16):
        debt.append(-vvec(w))
        need(debt[-1]==(t+1)//2,"alternation")
        w=M*w
    # General cyclic companion, independent exact recurrence vs. weighted bound.
    count=0
    for d in [1,2,3]:
        for c in it.product([F(0),F(1,4),F(-1,2),F(2),F(1)],repeat=d):
            alpha=max([F(0)]+[F(-val(y),d-j) for j,y in enumerate(c) if y])
            z=[F(1)]+[F(0)]*(d-1)
            for t in range(20):
                w=min([val(y)-j*alpha for j,y in enumerate(z) if y] or [math.inf])
                need(w>=-t*alpha and (not alpha or w==-t*alpha),"weighted degree")
                z=[a+z[-1]*b for a,b in zip([F(0)]+z[:-1],c)]
                count+=1
    # Endpoint contraction floor and finite SR coin threshold.
    for j in range(1,17):
        a=F(j,16)
        fixed=[n for n in range(33) if round((1-a)*n)==n]
        D=F(1,2)/a
        K=math.floor(D)-int(D.denominator==1 and int(D)%2==1)
        need(max(fixed)==K,"residual floor")
        for bits in range(5):
            prob=rn(a,pow2(-bits))
            need((prob==0)==(a<=pow2(-bits-1)),"coin loss")
    return dict(quartic=growth,scalar=scalar,companion=count,half_slope=debt)

def rates():
    ntest=0
    for a,b in it.combinations(range(16),2):
        r,rho=F(a,16),F(b,16)
        cap=math.floor(F(1,2)/(rho-r))
        K=max(n for n in range(cap+1) if n==0 or round(r*n)>rho*n)
        for tol in (F(1,32),F(1,5),F(1),F(5)):
            p=max(0,-lg(tol/K)) if K else 0
            trial=next(k for k in range(12) if all(round(r*n)<=rho*n
                       for n in range(1,65) if n*pow2(-k)>tol))
            need(p==trial,"rate threshold")
            ntest+=1
    for e,r,rho,tol in it.product([-3,-1,0,2,4],[F(2,5),F(1,3),F(5,9)],
                                 [F(3,5),F(7,9)],[F(1,7),F(4,3),F(1,6),F(2,5)]):
        K=max([0]+[n for n in range(1,math.floor(1/(2*(rho-r)))+1) if round(n*r)>rho*n])
        p=max(0,e - lg(tol/K)) if K else 0
        trial=next(k for k in range(16) if all(abs(round(r*n))<=rho*abs(n)
                   for n in range(-40,41) if abs(n)*pow2(e-k)>tol))
        need(p==trial,"shifted rate")
        ntest+=1
    # Scalar ideal SR recursion: verify geometric exit by exact transition masses.
    for j in range(1,8):
        p=F(j,8)
        mass=F(1)
        for t in range(1,9):
            mass*=1-p
            need(mass==(1-p)**t,"waiting time")
    # A block exponent shift and complete loss by cancellation.
    need(rn(F(1,8),1)==0 and rn(F(1,8),F(1,8))==F(1,8),"separation")
    V=sp.Matrix([[1,-1]])
    need((V*sp.Matrix([1,1]))[0]==0,"cancellation")
    for f in formats.values():
        a,b,c=(f.code(F(k,2)) for k in (3,1,-1))
        for kind,y in [("add",2),("mul",F(3,4)),("div",3),("fma",F(1,4))]:
            need(f.op(kind,a,b,c)==f.code(y),"finite operation")
            need(f.op(kind,a,b,c,F(3,4))==f.code(y,F(3,4)), "SR operation")
    return dict(rate_cases=ntest)

def extra():
    # The transport and energy identities; rational slopes for the rotation.
    x,y,z,a,b,t,g,m=sp.symbols("x y z a b t g m")
    need(sp.expand((a*(x+y+z)+b)-(a*x+b)-a*y-a*z)==0,"transport")
    u,v,w=sp.symbols("u v w")
    A=sp.Matrix([[a,b],[b,t]])
    U,V=sp.Matrix([x,y]),sp.Matrix([u,v])
    need(sp.expand(U.dot(A*V)-V.dot(A*U))==0,"pair energy")
    need(sp.simplify(a*(t*x/(a-x))/(t+t*x/(a-x))-x)==0,"inverse polar")
    need(sp.simplify((g/(t+g)-x/(2*a)).subs(g,x*t/(2*a-x)))==0,"polar threshold")
    pairs={}
    for name,f in formats.items():
        X=pow2(-f.p)
        eta=2*(1+X)
        gap=1-f.decode(f.code(1)-1)
        def polar(z): return z-eta*z/(1+abs(z))
        def grad(z): return z-(2-gap/4)*z
        for func,start in ((polar,X),(grad,F(1))):
            for j in [start,-start]:
                need(f.decode(f.code(func(j)))==-j,"binary pair")
        pairs[name]=dict(polar_x=str(X),polar_eta=str(eta),gd_eta=str(2-gap/4))
    need(rn(2-F(4)*2/3)==-1 and rn(1-F(4)/2)==-1,"polar basin")
    for n in range(-16,17):
        for k in range(-4,5):
            for r in (F(-1,2),F(1,2),F(1,3)):
                need(round(n+8*k+r)==round(n+r)+8*k,"even lifts")
    # A constructive channel routing independent of the brute-force oracle.
    def reconstruct(ch,p):
        lo,hi,r=ch
        H=list(it.accumulate(r,initial=0))
        W=list(it.accumulate((i-j for i,j in zip(p,r)),initial=0))
        S=[H[i]+max(lo[j]-H[j]-max(0,W[j]-w) for j in range(len(W)))
           for i,w in enumerate(W)]
        need(all(l<=s<=u for l,s,u in zip(lo,S,hi)) and
             all(a<=y-x<=b for x,y,a,b in zip(S,S[1:],r,p)),"envelope")
    for j,k in it.product(range(4),repeat=2):
        ch=([0,0,j,3],[0,k,3,3],[0,1,0])
        sol=demands([ch])
        if sol: reconstruct(ch,sol[1])
    # Compare an actual running budget with every tested grid replay.
    A=sp.Matrix([[1,1],[1,-1]])/2
    x=sp.zeros(2,1)
    for T in range(17):
        price=min(p for p in range(10) if all(rn(F(c),pow2(-p))==F(c) for c in x))
        if not T: peak=0
        peak=max(peak,price)
        need(peak==T//2, "prefix replay")
        x=A*x+sp.Matrix([1,0])
    for j in range(1,8):
        r=F(j,8)
        mass=F(1)
        for T in range(1,13):
            mass*=r
            need(mass-mass**2==r**T*(1-r**T),"SR variance")
    return pairs


def state(f,k):
    return 0 if k%f.sign==0 else k

def rejects(fn,expected):
    try:
        fn()
    except ValueError as exc:
        need(str(exc)==expected,"wrong rejection: "+expected)
    else:
        raise ValueError("missing rejection: "+expected)

def division_grid():
    # Independent E2M1 magnitude table in raw-code order, one real zero.
    mag = [F(j,2) for j in (0,1,2,3,4,6,8,12)]
    grid = {i:x for i,x in enumerate(mag)}
    grid.update({8+i:-x for i,x in enumerate(mag) if i})
    f = formats["e2m1"]
    admitted = exterior = zero = 0
    for (i,x),(j,y) in it.product(grid.items(),repeat=2):
        if not y:
            expected = "zero"
            zero += 1
        elif abs(x) > 6*abs(y):
            expected = "exterior"
            exterior += 1
        else:
            # Compare distances to the exact quotient; break ties by code parity.
            q = x/y
            expected = min(grid,key=lambda k:(abs(grid[k]-q),k%2))
            admitted += 1
        try:
            actual = state(f,f.op("div",i,j))
        except ZeroDivisionError:
            actual = "zero"
        except ValueError as exc:
            need(str(exc)=="out of finite hull","division rejection")
            actual = "exterior"
        need(actual==expected,"E2M1 division")
    need((admitted,exterior,zero)==(202,8,15),"division partition")
    return dict(admitted=admitted,exterior=exterior,zero_divisor=zero)

def boundaries():
    reserved=shifted=nonuniform=0
    for f in formats.values():
        for s in (0,f.sign):
            for k in range(f.last+1,f.sign):
                rejects(lambda:f.decode(s+k),"exceptional input")
                reserved+=1
        for z in (-1,2*f.sign):
            rejects(lambda:f.decode(z),"width")
        for s in (-1,1):
            rejects(lambda:f.code(s*(f.top+f.lo/7)),"out of finite hull")
            need(f.decode(f.code(s*f.top))==s*f.top,"closed hull")
        for draw in (F(-1,100),1,F(101,100)):
            rejects(lambda:f.code(F(1,4),draw),"uniform")
        need(f.decode(f.sign)==f.decode(0)==0 and f.sign%2==0 and
             f.code(-f.lo/2)==f.sign and f.code(f.lo/2)==0 and
             state(f,f.sign)==state(f,0)==0,"zero parity")
        for i,j in it.product((-3,3),(-2,2)):
            need(f.decode(f.op("div",f.code(i),f.code(j)))==F(i,j),"signed operation")
        for op,a,b,c,y in [('add',-2,1,0,-1),
                           ('mul',-2,F(3,2),0,-3),('fma',-1,2,F(1,2),F(-3,2))]:
            need(f.decode(f.op(op,*map(f.code,(a,b,c))))==y,"signed operation")
    need(reserved==2306,"reserved count")
    for f in formats.values():
        need(cell(f,0)==cell(f,f.sign)==[(-f.lo/2,True),(f.lo/2,True)] and
             cell(f,f.sign+f.last)[0]==(-f.top,True) and
             cell(f,f.last)[1]==(f.top,True),"signed cells")
    f=formats["e2m1"]
    axis=sorted(set(f.decode(i) for i in range(16)))
    mag=axis[7:]
    def Q(x):
        return f.decode(f.code(x))
    for x,a,lam,eta in it.product(axis,[F(1,3),F(-5,4),F(0)],
                                  [F(1,2),F(1),F(6)],[F(1,24),F(1,4),F(1)]):
        g=lam*(x-a)
        if not g or abs(g)>6: continue
        h=abs(axis[axis.index(x)-(1 if g>0 else -1)]-x)
        bound=h/(2*eta)
        last=max(i for i,y in enumerate(mag) if y<bound or
                 (y==bound and not f.code(x)%2))
        if last==len(mag)-1:
            predicted=True
        else:
            cut=(mag[last]+mag[last+1])/2
            predicted=abs(g)<cut or abs(g)==cut and last%2==0
        prop=x-eta*Q(g)
        if abs(prop)<=6:
            need((Q(prop)==x)==predicted,"floating inverse")
            shifted+=1
    need(Q(1-Q(6)*F(1,24))==1,"last finite gradient")
    for c in (F(-1,2),F(1,2)):
        def step(z):
            x,y=z
            return tuple(Q(min(6,max(-6,v))) for v in (x/2+c*y,c*x-y/2))
        for start in it.product(axis,repeat=2):
            word,j=orbit(step,start)
            need(len(word)-j<=2,"nonuniform period")
            nonuniform+=1
    for scale in (F(3),F(9,4)):
        for x in (-1,1):
            z=(1-scale)*x
            need(abs(z)>1 and max(-1,min(1,round(z)))==-x and
                 (round(z)==-x)==(scale==F(9,4)),"domain split")
    need(1-F(6,2)==-2,"polar extreme")
    def drift(i):
        z=i+F(1,2)
        return round(z-3 if z>=F(5,2) else z)
    need(list(map(drift,range(3)))==[0,2,0],"odd modulus")
    return dict(reserved=reserved,floating_inverse=shifted,projected=nonuniform)

def cell(f,k):
    # The real index, unlike the raw code, runs from -last through +last.
    i=-(k-f.sign) if k>=f.sign else k
    def val_at(j):
        return f.decode(j if j>=0 else f.sign-j)
    y=val_at(i)
    return [(y,True) if abs(i+t)>f.last else ((y+val_at(i+t))/2,i%2==0)
            for t in (-1,1)]

def check_window(row):
    # Rebuild from the serialized word, without cell(), using comparisons
    # of squared distances and the two independent hull constraints.
    f=formats[row["format"]]
    ks=[int(k,16) for k in row["codes"]]
    need(len(set(ks))==len(ks)==row["pre"]+4,"serialized period")
    tau=row["tau"]
    lo,hi=F(0),None
    probes=[]
    for a,b in zip(ks,ks[1:]+ks[-4:-3]):
        x,y=f.decode(a),f.decode(b)
        g=x*(x*x-row["m"])
        v=g/(abs(g)+F(tau)) if tau else g
        probes.append((x,y,v))
        if not v:
            need(x==y,"constant edge")
            continue
        left,right=sorted(((x+f.top)/v,(x-f.top)/v))
        lo=max(left,lo)
        hi=min(hi,right) if hi is not None else right
        mag=b%f.sign
        for j in [mag-1,mag+1]:
            if j<0: z=-f.lo
            elif j>f.last: continue
            else: z=f.decode(j)*(-1 if y<0 else 1)
            # (x-s*v-y)^2 <= (x-s*v-z)^2
            c=(z-y)*(2*x-y-z)
            slope=2*v*(z-y)
            if slope>0: lo=max(lo,c/slope)
            else: hi=min(hi,c/slope)
    need([str(lo),str(hi)]==row["endpoints"],"serialized window")
    def good(s):
        for x,y,v in probes:
            w=x-s*v
            if abs(w)>f.top or f.decode(f.code(w))!=y: return False
        return True
    need([good(lo),good(hi)]==row["inclusive"],"serialized flags")

def two_store():
    f=formats["e2m1"]
    def Q(x):
        return f.decode(f.code(x))
    w=[F(6),F(3,2),F(4),F(2)]
    g=[F(3,2),F(-1),F(1,2),F(-1)]
    s=F(49,16)
    a=F(7,2)
    def grad(x): return F(9,16)*(x-a)
    def margin(x,y):
        return min(abs(x-z) for z,_ in cell(f,f.code(y)))
    need(min(margin(grad(x),y) for x,y in zip(w,g))==F(1,32),"gradient slack")
    need(orbit(lambda x:Q(x-s*grad(x)),w[0])==([6,F(3,2),4,3],2),"one store")
    margins=[]
    for i,x in enumerate(w):
        y=w[(i+1)%4]
        prop=x-s*g[i]
        need(Q(grad(x))==rn(grad(x),F(1,2))==g[i] and Q(prop)==y,"scalar word")
        margins.append(margin(prop,y))
    for t in [3,F(19,6),F(49,16),F(25,8)]:
        need(all(Q(x-t*y)==z for x,y,z in zip(w,g,w[1:]+w[:1]))==
             (3<t<F(19,6)),"open step")
    for c in (F(1,128),F(-1,128)):
        need(0<F(9,16)-abs(c) and s*(F(9,16)+abs(c))<2,"spectrum")
        for i in range(4):
            x,y=w[i],w[(i+1)%4]
            for j,(u,v) in enumerate(((x,y),(y,x))):
                r=grad(u)+c*(v-a)
                need(Q(r)==g[(i+j)%4] and Q(u-s*Q(r))==w[(i+j+1)%4]
                     and margin(r,Q(r))>=F(3,256),"coupled word")
    alt=[4,F(-3,2),3,-2]
    need([Q(x-F(11,4)*Q(F(3,4)*x-F(1,2))) for x in alt]==alt[1:]+alt[:1],
         "unstable scalar control")
    return dict(weight_slack=str(min(margins)),gradient_slack="1/32",
                off_diagonal=["1/128","-1/128"],step_open=["3","19/6"])

def transport():
    # Fresh errors in [-1/4,1/4], initial register spacing 8.
    widths=[]
    for t in range(1,7):
        eps=sum(pow2(-j)/4 for j in range(t))
        delta=pow2(3-t)
        need((2*eps<delta)==(t<=3),"split horizon")
        widths.append([str(eps),str(delta)])
    # Matrix with 4h common eigenvalue before storage; centered register of eight ticks.
    phases=[]
    for v in [F(1,2),F(1),F(3,2),F(7,2),F(9,2),F(6),F(15,2)]:
        def store(x): return (round(x)+4)%8-4
        z,w=store(2+v),store(2-v)
        j=round(v)
        need(z==store(2+j) and w==store(2-j),"matrix phase")
        need((z-w==0)==(j%4==0),"matrix rank phase")
        phases.append([str(v),z+w,z-w])
    need(phases[:3]==[["1/2",4,0],["1",4,2],["3/2",-4,-4]],"matrix signs")
    # At the Weyl boundary all four entries are ties to even.
    G=sp.Matrix([[sp.Rational(5,2),sp.Rational(3,2)],[sp.Rational(3,2),sp.Rational(5,2)]])
    need(set(G.eigenvals())=={1,4} and G.applyfunc(lambda x:round(F(x))).rank()==1,
         "sharp Weyl")
    # Newton--Schulz in a non-diagonal physical basis.
    z=F(3,4)
    ns=[]
    for t in range(6):
        A=sp.Matrix([[1+z,1-z],[1-z,1+z]])/2
        cost=-vvec(A)
        need(cost==(5*3**t+1)//2,"polar price")
        ns.append(cost)
        w=z*(3-z*z)/2
        need(A*(3*sp.eye(2)-A.T*A)/2==sp.Matrix([[1+w,1-w],[1-w,1+w]])/2,
             "polar step")
        z=w
    # Exact split prefix cap and odd-part readout on a dyadic grid.
    for S in range(9):
        r=pow2(-S)/2+F(3,8)
        need((2*r<pow2(2-S))==(S<=1),"split cut")
        for M in range(1,16,2):
            for bits in range(5):
                y=M*pow2(-S)
                h=pow2(-bits)
                need((rn(y,h)!=0)==(S<=bits+(M-1).bit_length()) and
                     (rn(y,h)==y)==(S<=bits),"odd readout")
    # Closed extreme cells versus interior cells; test reflection too.
    for m,n in it.product(range(1,6),range(1,6)):
        if n>m: continue
        for w in [F(j,4) for j in range(-8,9)]:
            z=-n+w
            for sign in (-1,1):
                flip=max(-m,min(m,round(sign*z)))==-sign*n
                hit=(w<F(1,2) or w==F(1,2) and n%2==0)
                hit=hit and (n==m or w>F(-1,2) or w==F(-1,2) and n%2==0)
                need(hit==flip,"extreme flip")
                if abs(z)<=m: need(flip==(round(sign*z)==-sign*n),"admitted flip")
    return dict(budgets=widths,polar_phases=phases,newton_schulz=ns,prefix_cap=1)

def fractional_cutoff():
    # A^2 = I/2 + A. The two phases differ and the initial state sets C.
    A = sp.Matrix([[0,sp.Rational(1,4)],[2,1]])
    x0 = sp.Matrix([sp.Rational(1,1024),0])
    u0 = sp.Matrix([1,0])
    b = x0+u0-A*x0
    K = u0.row_join(A*u0)
    J = K.inv()
    c = list(map(F,J*A**2*u0))
    d,e = len(c),0
    gamma = max(F(-val(a),d-j) for j,a in enumerate(c) if a)
    B0 = gamma.denominator
    M = math.floor((d-1)*gamma-vvec(J)-vvec(K))
    N = B0*d*(M+1)
    def shift(t): return math.floor(t*gamma)
    B = sp.eye(d)
    for t in range(B0):
        row = [a*pow2(shift(t+d)-shift(t+j)) for j,a in enumerate(c)]
        need(all(z.denominator==1 for z in row),"integral phase")
        B = sp.Matrix([[0,1],row])*B
    need(gamma==F(1,2) and B==sp.Matrix([[1,2],[1,3]]),"phase product")
    # Characteristic polynomial mod 2 is (X+1)^2; X has order 1 mod X+1.
    need([int(z)%2 for z in B.charpoly().all_coeffs()]==[1,0,1],"phase factors")
    mult,order = 2,1
    k = (1 << (mult-1).bit_length())*order
    for j in range(M+1):
        lift = B**(d*(j+1))*(B**(k*2**j)-sp.eye(d))
        need(vvec(lift)>=j+1,"phase lift")
    H = B0*k*2**M
    C = max(0,e-vvec(x0),e-vvec(K)+shift(N+H))
    T0 = 1+max(N+H,math.ceil((C-e+vvec(K)+M)/gamma))
    need((M,k,N,H,C,T0)==(1,2,8,8,10,23),"fractional cutoff")
    x = x0
    prices = [max(0,e-vvec(x))]
    peak = prices[0]
    residues = []
    for t in range(T0+3*H):
        new = A*x+b
        y = (new-x)*pow2(shift(t)-vvec(K))
        need(0<=vvec(y)<=M,"residue valuation")
        residues.append([int(z)%(2**(M+1)) for z in y])
        peak = max(peak,e-vvec(new-x))
        prices.append(max(prices[-1],e-vvec(new)))
        need(prices[-1]==peak,"fractional prefix")
        x = new
    need(residues[N:-H]==residues[N+H:],"phase return")
    for T in range(T0,T0+2*H+1):
        need(prices[T+H]==prices[T]+H*gamma,"prefix shift")
    return dict(gamma=str(gamma),B0=B0,B=[[int(z) for z in row] for row in B.tolist()],
                M=M,k=k,N=N,H=H,C=C,T0=T0,shifts=2*H+1)

def physical():
    # Direct state prices vs increments vs modular predictions.
    S=sp.Matrix([[1,1],[1,-1]])
    H=sp.kronecker_product(S,S)
    residuals=[]
    for b in (sp.Matrix([1,0,0,0]),sp.Matrix([1,1,0,0])):
        A=H/4
        need(A*A==sp.eye(4)/4 and b.row_join(A*b).rank()==2,"Sylvester cyclic")
        x=sp.zeros(4,1)
        peak=0
        for T in range(1,65):
            x=A*x+b
            peak=max(peak,-vvec(x))
            need(peak==(T-1 if b[1] else 2*(T//2)),"Sylvester price")
            if T==6: residuals.append(peak)
    need(residuals==[6,5],"physical design")
    A=sp.Matrix([[0,0,sp.Rational(1,8)],[1,0,sp.Rational(1,4)],[0,1,0]])
    b=sp.Matrix([1,0,0])
    need(A**3==A/4+sp.eye(3)/8 and b.row_join(A*b).row_join(A*A*b)==sp.eye(3),
         "cubic cyclic")
    y=[[1,0,0],[0,2,0],[0,0,4]]
    x=sp.zeros(3,1)
    peak=inc=0
    correction=[]
    for t in range(84):
        y.append([(i+j)%8 for i,j in zip(y[t],y[t+1])])
        new=A*x+b
        need([int(v)%8 for v in (new-x)*2**t]==y[t],"reduced coordinates")
        inc=max(inc,t-vvec(y[t]))
        peak=max(peak,-vvec(new))
        need(inc==peak,"physical maximum")
        correction.append(peak-t-1)
        x=new
    need(y[28:31]==y[:3],"state return")
    first=correction[:14]
    need(first==[-1,-2,-3,-1,-2,-1,-1,-1,-2,-2,-1,-2,-1,-1] and
         correction==first*6 and all(first!=first[j:]+first[:j] for j in [1,2,7]),
         "least period fourteen")
    for k in range(1,10):
        need(val(3**(1<<k)-1)==k+2,"scalar contrast")
    return dict(sylvester_at_six=residuals,period=14,correction=first,modular_return=28)

def real_controls(rows):
    # Closed rational intervals. Each image widened to a fixed rational mesh.
    def mul(X,Y):
        v=[i*j for i in X for j in Y]
        return min(v),max(v)
    def sub(X,Y):
        return X[0]-Y[1],X[1]-Y[0]
    def inside(X,Y):
        return Y[0]<X[0]<=X[1]<Y[1]
    def separate(X,Y):
        return X[1]<Y[0] or Y[1]<X[0]
    def dec(a,b,k=10000): return F(a,k),F(b,k)
    def expand(X):
        r=10**40
        return F(math.floor(r*X[0]),r),F(math.ceil(r*X[1]),r)
    traps={2:(11320,11430,7270,7537,11,-571,-570),
           3:(11400,11440,7135,7238,20,-846,-845),
           6:(11160,11270,7958,8063,3,-328,-327),
           7:(11070,11090,8346,8365,5,-199,-198)}
    brackets={0:[(4,1182),(3,664)],1:[(4,103),(3,246)],
              4:[(4,619),(5,566)],5:[(4,559)]}
    out=[]
    for i,row in enumerate(rows):
        _,name,m,s,t,start,_,_=cases[i]
        f=formats[name]
        s,t=F(s),F(t or 0)
        def G(x): return x*(x*x-m)
        def fun(x):
            g=G(x)
            return x-s*(g/(abs(g)+t) if t else g)
        def image(X):
            g=mul(X,sub(mul(X,X),(m,m)))
            # z/(tau+|z|) increases on the entire real line.
            if t: g=tuple(z/(t+abs(z)) for z in g)
            return expand(sub(X,mul((s,s),g)))
        def deriv(X):
            a,b=X
            need(a>0,"positive interval")
            L=3*a*a-m
            R=3*b*b-m
            if not t: return 1-s*R,1-s*L
            need((L>0 or R<0) and G(a)*G(b)>0,"smooth branch")
            small,big=sorted([abs(G(a)),abs(G(b))])
            return sub((1,1),mul((L,R),(s*t/(big+t)**2,s*t/(small+t)**2)))
        word=list(map(F,row["cycle"]))
        if i not in traps:
            basin=set(word)
            axis={f.decode(k+sign) for sign in (0,f.sign) for k in range(f.last+1)}
            while True:
                more={x for x in axis if abs(fun(x))<=f.top and
                      f.decode(f.code(fun(x))) in basin}
                if basin==more:break
                need(basin<more,"basin nesting")
                basin=more
            need(len(basin)=={0:5,1:52,4:7,5:65}[i],"signed basin")
            for k,n in brackets[i]:
                a,b=dec(n,n+1,1000)
                def miss(x):
                    z=x
                    for _ in range(k): z=fun(z)
                    return z-x
                need(miss(a)*miss(b)<0,"return bracket")
                # Refine, retaining a sign change. Exact rational endpoint tests.
                for _ in range(12):
                    c=(a+b)/2
                    if miss(a)*miss(c)<0: b=c
                    else: a=c
                need(miss(a)*miss(b)<0,"bisected bracket")
                I=X=(a,b)
                P=(1,1)
                for j in range(k):
                    if j: need(separate(X,I),"proper return")
                    if i==5: P=mul(P,deriv(X))
                    X=image(X)
                if i==5: need(inside(P,(0,1)),"real four attracting")
            out.append(dict(real_periods=brackets[i],basin=len(basin)))
            continue
        A,B,C,D,n,l,r=traps[i]
        I,J=dec(A,B),dec(C,D)
        U,V=deriv(I),deriv(J)
        bound=F({2:76,3:93,6:40,7:21}[i],100)
        need(U[1]<0<V[0] and inside(mul(U,V),(-bound,0)) and
             inside((fun(I[1]),fun(I[0])),J) and inside(tuple(map(fun,J)),I),
             "return contraction")
        X=(F(start),F(start))
        for _ in range(n): X=image(X)
        need(inside(X,I),"same real seed")
        a,b=I
        for _ in range(48):
            c=(a+b)/2
            if fun(fun(c))>c: a=c
            else: b=c
        need(fun(fun(a))>=a and fun(fun(b))<=b,"fixed bracket")
        P=mul(deriv((a,b)),deriv((fun(b),fun(a))))
        need(inside(P,dec(l,r,1000)),"Floquet interval")
        if not t:
            x=sp.Symbol("X")
            p=sp.Poly(x,x,domain=sp.QQ)
            g=sp.Poly(fun(x),x,domain=sp.QQ)
            L=g.compose(g)
            h=(L.compose(L)-p).exquo(L-p)
            need(h.degree()==72 and not h.intervals(),"real four exclusion")
            need(P[0]<=9-2*(1+s)**2<=P[1],"exact multiplier")
        # Strict form of the phase test; the unknown multiplier cancels
        # exactly when the two signed misses are added/subtracted.
        u,v=sorted(x for x in word if I[0]<x<I[1])
        h=pow2(-f.p)
        y,z=[f.decode(f.code(fun(x))) for x in (u,v)]
        need(J[0]<z<y<J[1] and set([u,v,y,z])==set(word),"two branches")
        L,R=fun(y)-v,fun(z)-u
        slack=(h-abs(L+R)-abs(R-L))/2
        need(slack>0 and all(abs(fun(x)-w)<h/4 for x,w in [(u,y),(v,z)]),
             "phase lock")
        out.append(dict(floquet_milli=[l,r],entry=n,return_slack=str(slack),
                        high_ticks=str((v-u)/h),low_ticks=str(2*(y-z)/h)))
    return out

def fine_windows():
    # A fixed rational pair, with recurring phases at p congruent to p0.
    p0=10
    den=(1<<20)-1
    def center(x,p):
        return F(round((math.floor(x*2**p)+F(1,2))*den/2**p),den)
    u,v=center(F(8,7),p0),center(F(5,7),p0+1)
    m=u*u-u*v+v*v
    eta=1/(u*v)
    A=1-eta*(3*u*u-m)
    B=1-eta*(3*v*v-m)
    need((u,v)==(F(1198591,den),F(748799,den)) and -1<A*B<0,"fine multiplier")
    for p in [10,30,50,70]:
        h=pow2(-p)
        a=math.floor(u/h)*h
        c=math.floor(2*v/h)*h/2
        def step(x):
            z=x-eta*x*(x*x-m)
            gap=h if z>1 else h/2
            need(F(1,2)<z<2 and z!=1 and abs(z-rn(z,gap))<gap/2,"fine interior")
            return rn(z,gap)
        word=[a,c+3*h/2,a+h,c-h]
        need(list(map(step,word))==word[1:]+word[:1] and step(c+h)==a+h,"fine word")
    return dict(pair=[str(u),str(v)],p=[10,30,50,70])


def bind_table(data,rows):
    # Reject a stale printed orbit even if a fresh certificate was requested.
    labels={"e2m1":"E2M1","e4m3fn":"E4M3FN","bf16":"BF16","binary16":"binary16"}
    lines=["".join(line.split()) for line in data.decode("ascii").splitlines()]
    for row,case in zip(rows,cases):
        fields=[labels[row["format"]],str(row["m"]),row["tau"] or "--",
                row["eta"],case[5],str(row["pre"]),", ".join(row["cycle"])]
        need(lines.count("&".join(fields).replace(" ","")+r"\\")==1,"printed itinerary")
    need(data.count(br"\begin{theorem}")==4,"theorem count")
    for expr in [br"\begin{doubling}",br"\begin{twostore}",br"\begin{splitlaw}",
                 br"\begin{polarcase}",br"0,1,2,0,1,0,0,0,1,1,0,1,0,0",
                 br"(1+\mu)D+r_+-r_-",br"F'(u)<0<F'(v)",br"s\in\Z_{>0}",
                 br"3<\eta<19/6",br"0<|\xi|<1/80",br"1198591,748799"]:
        need(expr in data,"printed control: "+expr.decode())
    for expr in [br"-\nu(x_T)=3^{T+1}-1=P_T",br"P_{T+H}=P_T+H\gamma",
                 br"\ceil{(T-1)/2}",br"(5\cdot3^T+1)/2",br"2\floor{T/2}"]:
        need(expr in data,"printed price: "+expr.decode())

def faults(src):
    # Execute a changed algorithm, not a changed expected digest.
    mutants=[
        ("ties","r == F(1,2) and a % 2","r == F(1,2) and not a % 2","stall"),
        ("sr","uniform < r else a","uniform <= r else a","probe"),
        ("polar","h*tau/(2*eta-h)","h*tau/(2*eta+h)","stall"),
        ("period","q-val(d)-val(a+1)+1","q-val(d)-val(a+1)","dynamics"),
        ("quartic","g=x*(x*x-m)","g=x*(x*x+m)","cycles"),
        ("path","a[j]-b[i]","a[j]-b[i]-1","depth"),
        ("debt","F(-val(y),d-j)","F(-val(y),d-j+1)","master"),
        ("rate","-lg(tol/K)","-lg(tol/K)-1","rates")]
    mutants.extend([
        ("reserved","m <= self.last","m <= self.last+1","boundaries"),
        ("hull",'need(y <= self.top, "out of finite hull")','y=min(y,self.top)',"boundaries"),
        ("draw","0 <= uniform < 1","0 <= uniform <= 1","boundaries"),
        ("division","v = a/b","v = abs(a/b)","boundaries"),
        ("flags","inclusive=list(closed)","inclusive=[not closed[0],closed[1]]","cycles"),
        ("zero","return 0 if k%f.sign==0 else k","return k","boundaries"),
        ("partial","if max(map(abs,r))>2:","if max(map(abs,r))>=2:","dynamics"),
        ("physical","inc=max(inc,t-vvec(y[t]))","inc=max(inc,t)","physical"),
        ("divisor","v = a/b","v = a/abs(b)","division_grid"),
        ("reciprocal","v = a/b","v = a*self.decode(self.code(1/b))","division_grid"),
        ("product","v = a/b","v = a*b if abs(b)==3 else a/b","division_grid")])
    expected=["ties","SR endpoint","inverse stall","affine","period four",
              "scan optimum","weighted degree","rate threshold",
              "missing rejection: exceptional input","missing rejection: out of finite hull",
              "missing rejection: uniform","signed operation","serialized flags",
              "zero parity","hull partition","physical maximum",
              "E2M1 division","E2M1 division","E2M1 division"]
    need(len(mutants)==len(expected),"mutation count")
    killed=[]
    for label,old,new,fn in mutants:
        impl=src.split("def faults(")[0]
        need(impl.count(old)==1,"mutant anchor "+label)
        scope={"__name__":"mutation"}
        exec(compile(impl.replace(old,new),"<variant>","exec"),scope)
        try:
            if fn=="probe":
                f=scope["formats"]["e2m1"]
                need(f.code(F(1,4),F(1,2))==0,"SR endpoint")
            else:
                scope[fn]()
        except ValueError as e:
            need(str(e)==expected[len(killed)],"unexpected kill: "+label+" "+str(e))
            killed.append([label,str(e)])
        else: raise ValueError("survivor "+label)
    return killed

def sha(data):
    return hashlib.sha256(data).hexdigest()

def bundle_paths(origin):
    # Never mix a partial flat bundle with files from another layout.
    root = origin.parent
    for folder in (origin,root):
        tex,cert = folder/"paper.tex",folder/"t02_certificate.json"
        if tex.is_file() or cert.is_file():
            return tex,cert
    # Explicit split-layout convention also fixes the destination on a clean write.
    return root/"blind"/"paper.tex",root/"evidence"/"t02_certificate.json"

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    flags=ap.add_mutually_exclusive_group(required=True)
    for name in ("write","check","check-numeric","red-team"):
        flags.add_argument("--"+name,action="store_true")
    args=ap.parse_args()
    script=Path(__file__).resolve()
    origin=script.parent
    src=script.read_bytes()
    result=dict(schema=2, arithmetic=codecs(), T1=stall(), T2=dynamics(),
                quartic=cycles(), T3=depth(), T4=master(), progress=rates(), pairs=extra())
    result.update(domains=boundaries(),two_store=two_store(),split=transport(),
                  replay=physical(),real=real_controls(result["quartic"]),fine=fine_windows())
    result.update(division=division_grid(),fractional=fractional_cutoff())
    result["kills"]=faults(src.decode("ascii"))
    if args.red_team:
        print(json.dumps(result,sort_keys=True))
        return
    tex,cert=bundle_paths(origin)
    if args.check_numeric:
        received=json.loads(cert.read_bytes())
        for key in ("manuscript","verifier"): received.pop(key)
        # JSON encodings distinguish true, 1 and 1.0; Python equality does not.
        def canonical(body):
            return json.dumps(body,sort_keys=True,allow_nan=False)
        need(canonical(received)==canonical(result),"numeric mismatch")
        print("NUMERIC OK; excluding source digests; kills",len(result["kills"]))
        return
    data=tex.read_bytes()
    need(data.isascii() and data.count(br"\author{Anonymous}")==1,"anonymous source")
    bind_table(data,result["quartic"])
    result.update(manuscript=sha(data),verifier=sha(src))
    payload=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode("ascii")
    if args.write:
        cert.parent.mkdir(exist_ok=True)
        cert.write_bytes(payload)
    need(cert.read_bytes()==payload,"certificate or source mismatch")
    print(("WRITE" if args.write else "CHECK"),"OK",sha(payload),
          "bytes",len(payload),"first",cert.read_text().splitlines()[0],
          "kills",len(result["kills"]))

if __name__=="__main__":
    main()
