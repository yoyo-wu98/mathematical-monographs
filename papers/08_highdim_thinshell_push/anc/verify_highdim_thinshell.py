#!/usr/bin/env python3
"""Reproduce the finite checks. Analytic arguments are in the TeX, not inferred from samples."""
import os, sys
sys.dont_write_bytecode=True
THREADS=('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in THREADS:
    os.environ[key]='1'
import json, hashlib, math
from pathlib import Path
from fractions import Fraction as Q
import sympy as sy
import mpmath as mp

ROOT=Path(__file__).resolve().parents[1]
BLIND=ROOT/'blind/paper.tex'
OUT=ROOT/'evidence/highdim_certificate.json'
mp.mp.dps=60
R=mp.mpf
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def req(cond, tag):
    if not cond: raise ArithmeticError(str(tag))
def small(x,tag,tol='1e-40'):
    req(abs(x)<R(tol),(tag,mp.nstr(x,15)))
def n(x): return mp.nstr(x,18)
def rise(x,r): return math.prod(range(x,x+r))

def cutoff(d):
    return Q(1,80*d)

def loss_budget(m,r,a):
    return 2*(r+1)*m*a+m*a*a

def symbolic():
    d=sy.Symbol('d',positive=True)
    c=(d+1)*(d+2)/2; b=d+(d*d+5*d+10)/((d+3)*(d+4))
    u=(d+2)/(2*d)
    def face(j):
        return 2*c/(j+1),4*c*c*(j+5)/((j+1)*(j+2)*(j+3))
    x,y=face(d); X,Y=face(d-1)
    q=2*u*(y+c*x)+4*c*x/d-6*u**2*d*b*(d+3)/(d+5)-2*b*u**2*d*(d+3)-(2*b+2*d+4)*c/d-y+2*b*x
    r=-2*(y-b*x)+d*(d-1)/4*(Y-2*b*X+d*b)
    f=3*(d+1)*(d+2)/(2*(d+3)*(d+4))
    b0=d+4*(d+1)**2/((d+3)*(d+4))
    z=sy.Symbol('z')
    s=2*c*z-d-2
    tests=[y-2*b*x+d*b, q-2*f*(d*d+5*d+10)/d,r-f*(d*d+d-18),
        (s*s-2*b0*s+d*b0)/(4*c*c)-z*z+4*(d+7)*z/((d+3)*(d+4))-4*(d+8)/((d+2)*(d+3)*(d+4))]
    # Check the differential-operator cancellation, independently in 1..5 variables.
    for m in range(1,6):
        xs=sy.symbols('x:'+str(m)); l=sum(xs); q=sum(x*x for x in xs)
        op=0
        for i in xs:
            for j in xs:
                v=i*i*j*j+(4*i**3 if i==j else 0)
                w=sy.diff(v,j)-v
                op+=sy.diff(w,i)-w
        tests.append(op-(q*q-4*l*q+4*l*l-16*q+24*l))
    # Face layers: polynomials valid in (d,m), not fitted to sampled dimensions.
    m,r,x,a=sy.symbols('m r x a',positive=True)
    k=m-1; cod=d+1-m
    v=2/(m+1); w=4*(m+5)/rise_expr(m+1,3)
    N=2*c
    def avg(s1,s2):
        return N**2*s2-2*N*(d+2+b0)*s1+(d+2)**2+(3*d+4)*b0
    lead=4*(d+1)**2*(d+2)*cod*(cod-1)*(d*k+6*d+8*k+36)/(d*(d+3)*(d+4)*rise_expr(k+2,3))
    t=-4*N*(N*w-(d+2+b0)*v)
    tests.extend([avg(v,w)-d*lead,
                  sy.diff(avg(v*(1-x)**2,w*(1-x)**4),x).subs(x,0)-t,
                  lead.subs(m,1)-(d-1)*(d+1)**2*(d+2)*(d+6)/((d+3)*(d+4))])
    pi=a/(a+x)
    def L(z): return x*sy.diff(z,x)+(1-x)*z
    tests.extend([L(pi)-pi**2+x*pi,
                  (2*r-1)*L(pi)+L(L(pi))-(2*(r-1)*pi**2+2*pi**3-2*r*x*pi-2*x*pi**2+x*x*pi),
                  4*a*a*N*N/(3*rise_expr(d+1,4))-4*a*a*N/(3*(d+3)*(d+4))])
    # Exact slack after discarding the square of the sum, one coordinate
    # at a time. Here y=x*pi <= a, 0<pi<1 and r>=1.
    y=x*pi
    single=(2*r-1)*L(pi)+L(L(pi))
    slack=(2*(r-1)*pi**2+pi**3*(1-pi)+2*r*(a-y)+2*(a-y*pi)
           +x*y+(a-y)*(a+y)+2*y*pi**2)
    tests.append(single-L(pi)**2-pi**3+loss_budget(1,r,a)-slack)
    # The budget envelope at m=d; its worst last term uses d>=2.
    ad=sy.Rational(1,80)/d
    envelope=2*(r+1)/80+1/(6400*d)
    tests.extend([envelope-loss_budget(d,r,ad),
                  envelope-loss_budget(m,r,ad)-(d-m)*(2*(r+1)*ad+ad**2)])
    worst=envelope.subs(d,2)
    facet_margin=sy.Rational(1,16)-worst.subs(r,1)
    t=sy.Symbol('t',nonnegative=True)
    margin=sy.Poly((r*(r-1)-worst-1).subs(r,t+2),t)
    req(facet_margin>0 and all(c>0 for c in margin.all_coeffs()),'budget margins')
    slope=4*ad**2*N**2/(3*rise_expr(d+1,4))/(2*d)
    tests.append(slope-N/(9600*d**3*(d+3)*(d+4)))
    req(sy.limit(d**3*slope,d,sy.oo)==sy.Rational(1,9600),'scaled slope')
    # Independent beta observation via a rotational fourth moment.
    k=sy.Symbol('k',positive=True)
    tests.append(k*(k+2)/((d+2)*(d+4))*(d+4)/(d+2)**2-k*(k+2)/(d+2)**3)
    f2=(105*d+9*d*(d-1))/(d*(d+2)*(d+4)*(d+6))
    tests.append(f2-9/(d+2)**2-24*(d-1)/((d+2)**2*(d+4)*(d+6)))
    for i,z in enumerate(tests): req(sy.cancel(z)==0,('symbolic',i))
    return len(tests)

def rise_expr(x,n): return math.prod(x+i for i in range(n))

def mask_checks():
    # Enumerate the omission masks. Differentiate whole products before
    # evaluation, independently of the separated adjoint formula.
    rows=[]
    for m,r in ((1,2),(2,1),(3,2),(4,1),(4,3)):
        d=m+r-1; a=sy.Rational(cutoff(d))
        xs=sy.symbols('z:'+str(m))
        pts=[dict(zip(xs,[a/3]+[sy.Rational(i+1,3) for i in range(m-1)])),
             {x:a*2 for x in xs},{x:sy.Integer(2) for x in xs}]
        totals=[0]*len(pts)
        for bits in product((0,1),repeat=m):
            omitted=[x for x,t in zip(xs,bits) if t]
            W=math.prod((a if t else x)/(a+x) for x,t in zip(xs,bits))
            def adj(z,j):
                return (r-j)*z+sum(x*sy.diff(z,x)+(1-x)*z for x in omitted)
            val=adj(adj(W,1),0)
            for j,pt in enumerate(pts): totals[j]+=val.subs(pt)
        for j,pt in enumerate(pts):
            z=list(pt.values()); p=[a/(a+x) for x in z]
            u=[v*v-x*v for x,v in zip(z,p)]
            compact=r*(r-1)+sum(2*(r-1)*v*v+2*v**3-2*r*x*v-2*x*v*v+x*x*v for x,v in zip(z,p))
            cross=sum(u)**2-sum(t*t for t in u)
            req(totals[j]==compact+cross,'mask identity')
            req(cross>=-sum(v**4 for v in p)-m*a*a,'mixed square')
            lower=r*(r-1)+sum(v**3 for v in p)-loss_budget(m,r,a)
            req(totals[j]>=lower,'mask lower bound')
            if r>=2: req(lower>1,'lower face')
            else: req(lower>sy.Rational(1 if min(z)<=a else -1,16),'facet mass')
            rows.append([m,r,j,str(totals[j])])
    return rows

def coefficients(d,r):
    m=d+1-r; k=m-1; N=(d+1)*(d+2)
    b=d+Q(4*(d+1)**2,(d+3)*(d+4))
    A=Q(4*(d+1)**2*(d+2)*r*(r-1)*(d*k+6*d+8*k+36),
        d*(d+3)*(d+4)*rise(k+2,3))
    T=-4*N*(N*Q(4*(m+5),rise(m+1,3))-(d+2+b)*Q(2,m+1))
    return comb(d,r)*A,comb(d,r)*Q(r,r+1)*(T/d-(m-1)*A)

def layer(d,r):
    # Retain sum(x_1,...,x_r)>=h in the standard simplex, slack in group two.
    # Integrate each monomial on transverse slices and then the axial polynomial.
    raw={}
    for e in multi(d):
        p=r+sum(e[:r]); q=d-r+sum(e[r:])
        cap=sy.Rational(math.prod(map(fac,e)),fac(p-1)*fac(q))*sum(
            (-1)**j*comb(q,j)*H**(p+j)/(p+j) for j in range(q+1))
        raw[e]=sy.expand(simplex(e)-cap)
    return raw

def check_loss(observed,target,tag):
    req(sy.cancel(observed-target)==0,(tag,observed,target))

def layers(mut):
    rows=[]
    for d in range(2,6):
        for r in range(1,d+1):
            raw=layer(d,r); z=whiten(raw,d)
            loss=sy.cancel(sy.Rational(4*(d+1)**2,(d+3)*(d+4))-z)
            got=loss.series(H,0,r+2).removeO().expand()
            expected=sy.S.Zero
            if r==1: req(loss==0,'parallel simplex')
            else:
                a,b=map(sy.Rational,coefficients(d,r))
                expected=H**r*(a+b*H)
            check_loss(got,expected,'layer next')
            if (d,r)==(4,2):
                mut['drop_layer_jacobian']=reject(lambda:check_loss(got,expected+2*a*r*H**3/(r+1),'layer next'),'layer next')
            rows.append(dict(d=d,r=r,raw_monomials=len(raw),loss=str(got),S_second=str(-2*got.coeff(H,2))))
        # Single box facet: one interval [0,1-h] instead of [0,1].
        raw={e:(1-H)**(1+e[0])/math.prod(i+1 for i in e) for e in multi(d)}
        req(whiten(raw,d)==sy.Rational(4,5),'parallel box')
    return rows

def geometry(d):
    a=cutoff(d); N=(d+1)*(d+2)
    kap=4*a*a*N/(3*(d+3)*(d+4))
    G=Q(4*(d+1)**2,(d+3)*(d+4))
    M=(d*(d+2)+d+G)**2+d*(d+G)
    req(80*d*a==1 and kap/(2*d)==Q(N,9600*d**3*(d+3)*(d+4)),'slope constant')
    for m in range(1,d+1):
        r=d+1-m
        B=loss_budget(m,r,a)
        req(B<=Q(2*(r+1),80)+Q(1,6400*d),'adjoint loss')
        if r==1:
            req(B<Q(1,16) and Q(1,8)-B>Q(1,16),'facet budget')
            req(16*m*a<=Q(1,5) and 16*m/a+2/a**2<3/a**2,'facet core')
        else:
            req(r*(r-1)-B>1 and m/a<3/a**2,'lower face budget')
            first,nxt=coefficients(d,r)
            avg=d*first/comb(d,r)
            req(kap<=avg<=M and avg==N*N*hface(d,m,0),'slope')
            # Derivative of the face average from tilted q moments:
            # q tilting reweights one coordinate by its square.
            mean=Q(2,m+1)
            second=mean*Q(12+2*(m-1),rise(m+2,2))
            T=-4*N*(N*second-(2*d+2+G)*mean)
            req(nxt==Q(comb(d,r)*r,d*(r+1))*(T-(m-1)*avg),'next face')
    h=Q(1,4*d)
    req((1-h**d)>(1-h) and (1-h**d)*(1-h)**(d-1)<=1,'sandwich')
    # Determinants of truncated vertices: in barycentric coordinates the
    # d original columns and 1 moved column give 1-h. Repeating the first
    # limiting vertex j times gives (1-h)*h^(j-1) or zero by column subtraction.
    if d<=5:
        from itertools import combinations
        I=sy.eye(d+1); E=[I[:,j] for j in range(1,d+1)]
        cols=E+[(1-h)*I[:,0]+h*x for x in E]
        det=max(abs(sy.Matrix.hstack(*c).det()) for c in combinations(cols,d+1))
        req(det==1-h,'maximal simplex')
    return str(kap)

def mixed_tangent(mut):
    # Base triangle plus a tent of height h at the midpoint, minus a
    # vertex cap of depth sqrt(h) at the opposite vertex: t=|diff|=h.
    # Test both the affine fit and the skeleton term; use h=z^2.
    z=sy.Symbol('z',positive=True)
    raw={}
    for i,j in multi(2):
        added=z**2*(-z**2)**j*sum(comb(i,k)*sy.Rational(1,2)**k*simplex((i-k,j+k))
                                  for k in range(i+1))
        removed=z**(2+i)*sum(comb(j,k)*(-z)**k*simplex((i,k)) for k in range(j+1))
        raw[i,j]=sy.expand(simplex((i,j))+added-removed)
    loss=sy.Rational(6,5)-whiten(raw,2)
    slope=sy.limit(loss/z**2,z,0,dir='+')
    check_loss(slope,sy.Rational(48,5)+sy.Rational(6,5),'tent slope')
    fits=[]
    for b in map(Q,['0','1/4','1/2','1']):
        # Compare to triangle with base y=-bh and other two lines fixed.
        # Intersection with tent has area h*(b-b^2/2) by horizontal slices.
        # Integrate the absolute difference of the two graph heights separately.
        x=sy.Symbol('x')
        graph=2*(sy.integrate(b-2*x,(x,0,b/2))+sy.integrate(2*x-b,(x,b/2,sy.S.Half)))
        h=z*z
        actual=(sy.S.Half+(1+b*h)**2/2-2*(sy.S.Half-h/2+h*(b-b*b/2)))/h
        ratio=sy.limit(actual,z,0,dir='+')
        check_loss(ratio,graph+sy.S.Half,'fit')
        if not b: mut['lose_skeleton']=reject(lambda:check_loss(ratio,graph,'skeleton'),'skeleton')
        fits.append([str(b),str(ratio)])
    # Core identity for U=(x-y)_+, hyperplane Hessian on the diagonal.
    # Centering by the mean gradient leaves |x-y|/2 on independent shifted exponentials.
    t=sy.Symbol('t',positive=True)
    mass=sy.integrate(t*sy.exp(-t)/2,(t,0,sy.oo))
    diag=sy.integrate(2*t*sy.exp(-2*t),(t,0,sy.oo))
    check_loss(diag,mass,'core')
    return dict(loss_per_h=str(slope),fits=fits,core_hinge=str(diag))


def hface(d,m,j):
    # q=sum lambda_i^2 after tilting a uniform face with m vertices by lambda_1^j.
    a=j+1; t=m+j
    v=Q(rise(a,2)+2*(m-1),rise(t,2))
    w=Q(rise(a,4)+24*(m-1)+4*(m-1)*rise(a,2)+4*(m-1)*(m-2),rise(t,4))
    N=(d+1)*(d+2); b=d+Q(4*(d+1)**2,(d+3)*(d+4))
    return w-2*(d+2+b)*v/N+Q(1,N*N)*((d+2)**2+(3*d+4)*b)

def wide(d):
    N=rise(d+1,2); c=Q(N,2)
    G=Q(4*(d+1)**2,(d+3)*(d+4)); B=Q(d*d+5*d+10,(d+3)*(d+4))
    req(hface(d,d+1,0)==0 and hface(d,d,0)==hface(d,d,1)==0 and hface(d,d,2)>0,('affine',d))
    for m in range(1,d+1):
        r=d+1-m
        # F=x_1^r. Divide Hessian integral by int exp(-l)F and (d+1)_4.
        rhs=Q(r*(r-1)*((r+1)*(r+2)+4*(r+1)),rise(d+1,4))
        req(hface(d,m,r)==rhs and (rhs>0)==(r>1),('hessian',d,m))
        k=m-1
        old=Q(4*(d+1)**2*(d+2)*r*(r-1)*(d*k+6*d+8*k+36),
              d*(d+3)*(d+4)*rise(k+2,3))
        req(hface(d,m,0)*N*N/d==old,('face',d,m))
    vertices=[]
    for label,(value,b,P,slope) in enumerate([(N-d-2,d+G,Q(1),2*N),(3*d,d+Q(4,5),Q(1,2**d*math.factorial(d)),6),
                            (c,d+B,Q(1,2),2*c)]):
        # Independent section areas in standard simplex coordinates,
        # deficit coordinates of the box and oriented transverse l1 sections.
        factor=math.factorial
        area=[Q(1,factor(d-1)),Q(1,factor(d-1)),Q(2**(d-1),factor(d-1))][label]
        volume=[Q(1,factor(d)),2**d,Q(2**d,factor(d))][label]
        beta=[Q(d+1,d),Q(1,d),Q(1)][label] # relative axial drop per depth
        req(area/(d*volume)==P and slope==2*beta*value,('sections',label,d))
        lead=P*(value**2-2*b*value+d*b)/d
        nxt=-2*P*(value-b)*slope/(d+1)
        req(value>2*b and lead>0 and nxt<0,('vertex',d))
        vertices.append([str(lead),str(nxt)])
    if d==2:
        req(Q(vertices[2][0])==4*Q(vertices[1][0]) and Q(vertices[2][1])==8*Q(vertices[1][1]),'diamond versus square')
    req(Q(4,d+4)<Q(4,5)<=B<G and B-Q(4,5)==Q((d-1)*(d-2),5*(d+3)*(d+4)),('order',d))
    return {'hessian_faces':d,'vertex_loss_h_d_and_next':vertices}


from functools import lru_cache
from itertools import product
from math import factorial as fac, comb
from sympy.polys.matrices import DomainMatrix

H=sy.Symbol('h')
def multi(d):
    return [e for e in product(range(5),repeat=d) if sum(e)<=4]

@lru_cache(None)
def simplex(e):
    # Volume monomial integral on x>=0, sum(x)<=1 by iterated beta integration.
    return sy.Rational(math.prod(map(fac,e)),fac(len(e)+sum(e)))

def cut_moments(d,case):
    """Exact raw retained moments, before centering. No influence or small-h inputs."""
    exps=multi(d)
    signs=list(product((-1,1),repeat=d))
    @lru_cache(None)
    def slab(P,N):
        # In this orthant let s=sum positive, t=sum negative magnitudes.
        # Fixed-s monomial slice = prod(e_i!) s^(P-1)/(P-1)!; similarly t.
        # Deleted: 0<t<h/2, 1-h+t<s<1-t. P,N include group sizes.
        if not P: return sy.S.Zero
        if not N: return (1-(1-H)**P)/fac(P)
        # Integrate s first, then t exactly, without discarding ANY power.
        return sum(comb(P,j)*((-1)**j-(1-H)**(P-j))*(H/2)**(N+j)/(N+j)
                   for j in range(P+1))/(fac(P)*fac(N-1))
    def integral(e):
        if case in ('simplex','cube'):
            # Simplex vertex 0: sum x<h. Box: y=1-x lies in h times simplex.
            if case=='simplex': return simplex(e)*(1-H**(d+sum(e)))
            whole=math.prod(sy.Rational(1+(-1)**j,j+1) for j in e)
            cap=sum(math.prod(comb(j,i) for j,i in zip(e,m))*(-H)**sum(m)*simplex(m)
                    for m in product(*(range(j+1) for j in e)))
            return whole-H**d*cap
        total=0
        for s in signs:
            sign=math.prod(x**a for x,a in zip(s,e))
            if case=='facet':
                P=sum(a+1 for x,a in zip(s,e) if x==1)
                cap=math.prod(map(fac,e))*slab(P,d+sum(e)-P)
            elif s[0]<0:
                cap=0
            else:
                # x1=1-u, sum of transverse magnitudes <= u, 0<u<h.
                a=d+sum(e[1:])
                cap=simplex(e[1:])*sum(comb(e[0],j)*(-1)**j*H**(a+j)/(a+j)
                                         for j in range(e[0]+1))
            total+=sign*(simplex(e)-cap)
        return total
    return {e:sy.expand(integral(e)) for e in exps}

def whiten(raw,d):
    # Form full covariance numerator z M2 - M1 M1^T, invert over a polynomial
    # domain and integrate the squared centered covariance-normalized form.
    x=sy.Matrix(sy.symbols('x:'+str(d)))
    def moment(*idx): return raw[tuple(idx.count(i) for i in range(d))]
    z=moment()
    a=sy.Matrix([moment(i) for i in range(d)])
    cov=sy.Matrix(d,d,lambda i,j:moment(i,j))*z-a*a.T
    domain=DomainMatrix.from_Matrix(cov.applyfunc(sy.expand))
    inv,den=domain.inv_den()
    den=domain.domain.to_sympy(den)
    w=z*x-a
    quad=sy.Poly((w.T*inv.to_Matrix()*w)[0],*x)
    num=sum(v*raw[e] for e,v in (quad*quad).terms())
    return sy.cancel(num/(d*z*den**2)-d)

def exact(d):
    cases=['simplex','cube','cross','facet'] if d<=4 else ['facet']
    vals=[]
    for case in cases:
        raw=cut_moments(d,case)
        loss0=whiten(raw,d)
        base=loss0.subs(H,0)
        loss=sy.cancel(base-loss0)
        if case=='facet':
            j=sy.Rational(3*(d+1)*(d+2),2**(d+1)*(d+3)*(d+4))*(d*d+d-18+sy.Rational(2*(d*d+5*d+10),2**d))
            predicted=j*H**2; last=2
            req(base==sy.Rational(d*d+5*d+10,(d+3)*(d+4)) and
                (loss==0 if d==2 else j>0),('facet baseline',d))
        else:
            i=cases.index(case)
            target=wide(d)
            req(base==[sy.Rational(4*(d+1)**2,(d+3)*(d+4)),sy.Rational(4,5),
                       sy.Rational(d*d+5*d+10,(d+3)*(d+4))][i],('base',case,d))
            a,b=map(sy.Rational,target['vertex_loss_h_d_and_next'][i])
            predicted=H**d*(a+b*H); last=d+1
        got=loss.series(H,0,last+1).removeO()
        req(sy.expand(got-predicted)==0,('direct cut',case,d,got,predicted))
        vals.append(dict(d=d,body=case,S_second=str(-2*got.expand().coeff(H,2)),raw_monomials=len(raw),loss=str(got),
                         orthants=2**d if case in ('cross','facet') else 0))
    return vals

def face():
    x,y,u=sy.symbols('x y u')
    def poly(d,q):
        b=d+sy.Rational(4*(d+1)**2,(d+3)*(d+4))
        s=(d+1)*(d+2)*q-d-2
        return (s**2-2*b*s+d*b).expand()
    rows={}
    for d in (2,3,4,5,10):
        r=d-1
        P=poly(d,x*x+(1-x)**2)
        # Integral x^i(-log x)^r via r derivatives of 1/(i+1).
        sing=sum(a*sy.Rational(fac(r),(i+1)**(r+1)) for (i,),a in sy.Poly(P,x).terms())
        hinge=sy.integrate(P*(x-sy.Rational(3,10))**r,(x,sy.Rational(3,10),1))
        if r==1:
            for shift in (-10*x+5,-5):
                req(sy.integrate(P*shift,(x,0,1))==0,'affine edge')
            hinge+=sy.integrate(P*(-10*x+5),(x,0,1))
            sing-=5*sy.integrate(P,(x,0,1))
        req(hinge>0 and sing>0,('singular or hinge',d))
        rows[str(d)]=[str(hinge),str(sing)]
    P=poly(3,x*x+y*y+(1-x-y)**2)
    # The affine part is not symmetric; integrate it over the WHOLE triangle.
    affine=2*sy.integrate(P*(-50*x+20*y-10),(x,0,1-y),(y,0,1))
    shifted=4*sy.integrate(P*(x-y),(x,y,1-y),(y,0,sy.S.Half))+affine
    req(affine==0 and shifted>0,'shifted |u-v| facet')
    # Added triangle with vertices (0,0), (1,0), (u,-h).
    raw={(i,j):simplex((i,j))+H*(-H)**j*sum(comb(i,k)*u**k*simplex((i-k,j+k))
           for k in range(i+1)) for i,j in multi(2)}
    loss=sy.factor(sy.Rational(6,5)-whiten(raw,2))
    slope=sy.Rational(48,5)*u*(1-u)*(2*u*u-2*u+1)
    req(sy.cancel(loss.diff(H).subs(H,0)-slope)==0,'triangle slope')
    gap=H*u/((1-u)*(1+H))
    for k in (1,2,5):
        req(sy.limit((loss/gap).subs(u,H**k),H,0,dir='+')==sy.Rational(48,5),('near affine',k))
    return dict(edge_hinge_log=rows,shifted_abs=str(shifted),triangle_slope=str(slope),
                enclosing_gap_powers=[1,2,5],gap_limit='48/5')

def g_gate(err,t,old=False):
    cap=80*t if old else 64*t+16
    req(err<=cap<=80,('g remainder',n(t),n(err),n(cap)))

def reject(fn,tag):
    try: fn()
    except ArithmeticError as exc:
        req(tag in str(exc),('unexpected mutation failure',str(exc)))
        return str(exc)
    raise ArithmeticError('surviving mutant: '+tag)

def power(d,mut):
    ts={R(0),R(1)/(20*d),R(1)/d,R(1)/20,R(1)/4,R(1)/2,R(2)/3,R(1),R('1e-8')}
    if d in (2,3,5,10,11,20,50,100,200,1000,10000):
        ts.update(R(i)/100 for i in range(1,101))
        ts.update(10**(-R(i)/8) for i in range(73))
    prev=None; bound=R(0); curve=[]; old_fail=0
    for t in sorted(ts):
        v=d*t
        A=R(9)/5 if not t else mp.gamma(5*t)*mp.gamma(t)/mp.gamma(3*t)**2
        g=mp.loggamma(1+v)+mp.loggamma(1+v+4*t)-2*mp.loggamma(1+v+2*t)
        S=(d+A-1)*mp.exp(-g)-d
        if not t: val=R(4)/5; L=R(0)
        else:
            def moment(r,s):
                return (mp.beta((r+1)*t,(s+1)*t)/mp.beta(t,t)
                        *mp.beta((r+s+2)*t,1+(d-2)*t)/mp.beta(2*t,1+(d-2)*t))
            val=(moment(4,0)+(d-1)*moment(2,2))/moment(2,0)**2-d
            f=mp.psi(1,1+v); fp=mp.psi(2,1+v)
            L=4*v*(1-v*f)
            rem=g-4*t*t*f-8*t**3*fp
            req(0<L<2 and 1-2*v*f-v*v*fp>0 and 0<=rem<=64*t**4/v**3,('Taylor',d,t))
            req(0<=fp+1/v**2<=2/v**3 and 0<=4*t/d-g<=(L+8*t)/d**2,('trigamma',d,t))
        small(val-S,('p moment',d,t))
        err=d**3*abs(g-4*t/d+(L+8*t)/d**2)
        g_gate(err,t)
        old_fail+=int(err>80*t)
        if (d==100 and t==R(1)/100) or (d==20 and t==R(1)/400):
            mut['old_g_'+str(d)]=reject(lambda:g_gate(err,t,True),'g remainder')
        if d==10000 and t==R(1)/d:
            small(err-8*(3-2*mp.zeta(3)),'fixed v obstruction','.002')
        parts=[abs(g*g/2-8*t*t/d**2)*d**3,abs(mp.expm1(-g)+g-g*g/2)*d**3,
               abs((A-1)*(mp.expm1(-g)+4*t/d))*d*d]
        req(all(x<=b for x,b in zip(parts,(40,R(64)/6,90))),('component',d,t))
        approx=A-1-4*t+(L+8*t+8*t*t-4*t*(A-1))/d
        bound=max(bound,abs(S-approx)*d*d)
        if prev is not None: req((S-prev)*(1 if t>R('.5') else -1)>0,('p monotone',d,t))
        if t==0: small(S-R(4)/5,'cube')
        if t==R('.5'): small(S-R(4)/(d+4),'ball')
        if t==1: small(S-R(d*d+5*d+10)/((d+3)*(d+4)),'cross')
        prev=S; curve.append([n(t),n(S),n(err)])
    req(bound<=256,('uniform remainder',d))
    return dict(d=d,scaled_power_error=n(bound),powers=curve,old_failures=old_fail)

@lru_cache(None)
def gl(order):
    X,W=mp.gauss_quadrature(order)
    return list(zip(X,W))

def block(order,a,b):
    for x,w in gl(order):
        yield (a+b+(b-a)*x)/2,w*(b-a)/2

def ball(d):
    h=R(1)/(100*d); z=1-h; b=R(d-1)/2
    def decrement(j):
        # Decrement FROM ONE in the spherical mean of rho^(d+2j).
        t=1-z*z
        return d*(mp.betainc(b,R('.5'),0,t)-z**(d+2*j)*mp.betainc(b,R(1-d-2*j)/2,0,t))/mp.beta(b,R('.5'))
    a0,a1,a2=map(decrement,range(3)); scale=mp.sqrt((1-a0)/(1-a1))
    eps=(2*a1-a0-a2+a0*a2-a1*a1)/(1-a1)**2
    eta=max(scale-1,1-scale*z)
    C=mp.gamma(R(d)/2)/mp.gamma(b)/mp.sqrt(mp.pi)/(d-1)*(2/mp.pi)**(d-2)
    req(0<eta<R('.25') and eps>=C/4*eta**(R(d+3)/2)*(R(3)/5)**d*R(40)**(1-d),('cap',d))
    outer=2**(1+R(d)/2); inner=1/((d+2)*outer)
    for radius,value in [(mp.sqrt(d),R(4)*(d+1)**2/((d+3)*(d+4))),
                         (mp.sqrt(R(3)*d/(d+2)),R(4)/5)]:
        # Inradius 1/sqrt(d) or sqrt(3/(d+2)); compare both deviations.
        rin=1/mp.sqrt(d) if radius==mp.sqrt(d) else mp.sqrt(R(3)/(d+2))
        dist=max(radius-1,1-rin)
        var=(d+4)*(value-4/R(d+4))/(d+2)**2
        ang=mp.sqrt(dist)*inner/(4*outer**2)
        factor=(inner/outer)**d*ang**(d-1) if dist>=R('.25') else (R(3)/5)**d*(mp.sqrt(dist)/40)**(d-1)
        req(ang<1 and var>=C/4*dist**2*factor,('simplex/cube cap',d))
    return [n(eps),n(eta)]

def projection(d,k):
    # 1e-17 is an absolute integration tolerance for mass and second moment:
    # split beta supports and crossings, 64 quadrature nodes per sin^2 panel, not 60-digit exactness.
    a=R(k)/2; beta=R(d-k)/2; b=a+beta
    h0=mp.beta(a,1+beta); h1=mp.beta(a,beta)
    D=2+2*b; alpha=min(2,1+beta)
    small(h1/h0-b/beta,'derivative beta ratio')
    row=dict(d=d,k=k,fourD=n(4*D))
    if beta>=1:
        J=1 if beta==1 else beta*(beta-1)*mp.beta(a,beta-1)
        C=4*(b*(b+1)*h0+2*b*beta*h1+J)/h0
        small(C-4*d*d,'C2')
        small(max(4*D,C)/2-2*d*d,'Cdk')
        row['C2']=n(C)
    else:
        N=R('1.5')**a/a
        D1=4*N+4*max(R('.25')**(a-1),R('1.5')**(a-1))
        W0=2**b; W1=2*b*W0; W2=2*(b+1)*W1
        C=(W2*h0+W1*N+(W1*h1+W0*D1)/2)/h0
        row.update(C1=n(C),D1=n(D1))
    row['Cdk']=n(max(4*D,C)/2)
    def pos(t,p): return t**p if t>0 else R(0)
    def density(y,t): return y**(a-1)*pos(t-y,beta)*t**(-b)/h0
    def prime(y,t): return y**(a-1)*t**(-b)*(beta*pos(t-y,beta-1)-b*pos(t-y,beta)/t)/h0
    samples=[]
    for t in map(R,('.2','.55','.95','1.05','1.45','2.5')):
        q=abs(t-1)
        # Split at every sign change of the Taylor remainder. On the
        # common support divide by g_1, set z=1/(1-y): the ratio is
        # t^-b (1+(t-1)z)^beta -1+b(t-1)-beta(t-1)z. Its sole possible
        # turning point is inserted first. Above t<1 the ratio is affine.
        cuts={R(0),t,R(1),max(R(0),2-t)}
        if beta!=1:
            turn=1-(t-1)/mp.expm1(b*mp.log(t)/(beta-1))
            if 0<turn<min(t,1): cuts.add(turn)
        def residual(y):
            return density(y,t)-density(y,R(1))-(t-1)*prime(y,R(1))
        def crossings(fn,panels):
            points=sorted(cuts)
            for l,r in zip(points,points[1:]):
                for j in range(panels):
                    u=l+(r-l)*(R(j)+R('1e-30')*(j==0))/panels
                    v=l+(r-l)*(j+1-R('1e-30')*(j+1==panels))/panels
                    fu,fv=fn(u),fn(v)
                    if fu==0 and j: cuts.add(u)
                    if fu*fv>=0: continue
                    for _ in range(112):
                        mid=(u+v)/2
                        if fu*fn(mid)>0: u=mid
                        else: v=mid
                    cuts.add((u+v)/2)
        crossings(residual,1)
        local=beta<1 and q<R('.5')
        mixture=t>1 and q<1
        if local: crossings(lambda y:prime(y,t)-prime(y,R(1)),16)
        if mixture: crossings(lambda y:density(y,t)+density(y,2-t)-2*density(y,R(1)),16)
        # Subdivide a long panel ending just short of a square-root
        # singularity, without moving any root or loosening a tolerance.
        for edge in (t,R(1)):
            last=max(x for x in cuts if x<edge)
            gap=edge-last
            while 4*gap<edge:
                gap*=4
                cuts.add(edge-gap)
        cuts=sorted(cuts)
        def primitive(y):
            def F(s):
                return mp.betainc(a,beta+1,0,min(1,y/s),regularized=True)
            return F(t)-F(R(1))+(t-1)*y**a*pos(1-y,beta)/h0
        cdf=mp.fsum(abs(primitive(r)-primitive(l)) for l,r in zip(cuts,cuts[1:]))
        def integrate(order):
            rem=ds=dh=mass=m1=m2=tv=R(0)
            for l,r in zip(cuts,cuts[1:]):
                for x,w in trig_panel(order):
                    y=l+(r-l)*x; wt=w*(r-l)
                    gt=density(y,t); g1=density(y,R(1)); p1=prime(y,R(1))
                    rem+=wt*abs(gt-g1-(t-1)*p1)
                    mass+=wt*gt; m1+=wt*gt*y; m2+=wt*gt*y*y
                    if local:
                        ds+=wt*abs(prime(y,t)-p1)
                        dh+=wt*y**(a-1)*abs(pos(t-y,-beta)-pos(1-y,-beta))
                    if mixture: tv+=wt*abs((gt+density(y,2-t))/2-g1)/2
            return rem,ds,dh,mass,m1,m2,tv
        lo=integrate(32); hi=integrate(64)
        rem,ds,dh,mass,m1,m2,tv=hi
        change=max(abs(x-y) for x,y in zip(hi,lo))
        small(change,('panel refinement',d,k,t),'1e-10')
        small(cdf-rem,('primitive cross-check',d,k,t),'1e-16')
        small(m1-t*k/(d+2),'scale first moment','1e-17')
        if (d,k)==(7,3) and t==R('.95'):
            small(rem-R('.00494214334639'),'crossing witness','1e-14')
        small(mass-1,'density mass','1e-17')
        M2=R(k)*(k+2)/((d+2)*(d+4))
        small(m2-t*t*M2,'scale moment','1e-17')
        req(0<rem<=(4*D if q>=R('.5') else C)*q**alpha,('L1 remainder',d,k,t))
        if beta<1 and q<R('.5'):
            req(0<ds<=C*mp.sqrt(q) and 0<dh<=D1*mp.sqrt(q),('C1 D1',d,k,t))
        if t>1 and q<1:
            req(M2*q*q/2**(4+2*d)<=tv<=max(4*D,C)*q**alpha/2,('mixture TV',d,k,t))
        samples.append([n(t),mp.nstr(cdf,12),mp.nstr(ds,8) if local else None,
                        mp.nstr(dh,8) if local else None,mp.nstr(tv,8) if mixture else None,
                        n(change),n(abs(cdf-rem))])
    return dict(**row,samples=samples)

def smooth():
    rows=[]; prev=None
    for h in map(R,('.01','.0001','.000001')):
        # Positive curvature rho^2 + 2 rho'^2 - rho rho'' >= 1-4h(1+h).
        req(1>4*h*(1+h),'strict convexity')
        def rho(u): return 1+h*(3+mp.cos(u))/4
        def mean(j): return mp.fsum(w*rho(u)**j for u,w in block(80,0,mp.pi))/mp.pi
        mass=mean(2); scale=mean(4)/mass; eps=mean(6)/mass/scale**2-1
        cut=mp.acos(4*(mp.sqrt(scale)-1)/h-3)
        leak=R(0)
        for x,w in block(80,0,1):
            sq=rho(cut*(1-x*x))**2
            leak+=2*cut*x*w*sq*mp.betainc(R('1.5'),R('.5'),0,1-scale/sq,regularized=True)
        leak/=mp.pi*mass
        req(R('.19')<leak/eps**R('.75')<R('.21') and R('.12')<eps/h**2<R('.13'),'smooth rate')
        if prev is not None: req(9<leak/eps/prev<11,'nonlinear leakage')
        prev=leak/eps
        rows.append(dict(h=n(h),epsilon=n(eps),leakage=n(leak),over_three_quarters=n(leak/eps**R('.75')),over_linear=n(prev)))
    return rows


# The pairs are fingerprints of the actual displayed mathematics. They
# complement the algebra; the text scanner does not interpret proofs.
PINS={
 'simplex':r'\frac{\kappa_d}{2d}\delta(K)\le\Delta(K)\le\frac{2M_d}{d}\delta(K)',
 'metric':r'B_d(D(K)-1)^d\le\delta(K)',
 'cutoff':r'a_d&=\frac1{80d},',
 'kappa':r'\kappa_d&=\frac{4a_d^2N}{3(d+3)(d+4)},',
 'lower slope':r'\frac{\kappa_d}{2d}=\frac{(d+1)(d+2)}{9600d^3(d+3)(d+4)}\sim\frac1{9600d^3}.',
 'square':r'2\sum_{i<j}l_il_j=\left(\sum_il_i\right)^2-\sum_il_i^2\ge-\sum_i\pi_i^4-ma^2',
 'loss':r'B&=2(r+1)ma+ma^2\le\frac{2(r+1)}{80}+\frac1{6400d}',
 'budget':r'B\le\frac4{80}+\frac1{12800}<\frac1{16}.',
 'lower face':r'r(r-1)-B\ge2-\frac6{80}-\frac1{12800}>1',
 'recovery':r'(16m/a+2/a^2)\mathcalE\le3a^{-2}\mathcalE',
 'influence':r'H_T(s)=s^2-2b_Ts+db_T',
 'matrix':r'x_i^2x_j^2+4\ind_{i=j}x_i^3',
 'energy':r'\frac{\Gamma(d+5)}{(m-1)!\,N^2}',
 'core':r'(x_i-a-1)\partial_iU',
 'adjoint':r'2(r-1)\pi_i^2+2\pi_i^3-2rx_i\pi_i-2x_i\pi_i^2+x_i^2\pi_i',
 'fit':r'\int_F|g_F-l_F|\ddV_F+|\mu|(\mathcalS),',
 'allcuts':r'\fracr{r+1}\left(\frac{T_m}{d}-(m-1)A_m\right)h',
 'slope':r'T_m=-4N\{N\overline{q^2}-(d+2+b_T)\barq\}',
 'face leading':r'4(d+1)^2(d+2)r(r-1)(dk+6d+8k+36)',
 'cut':r'H_K(s_0)-2(s_0-b)\Delta_{\rmcut}h',
 'box':r'1/(2^dd!)&3d&6d/(d+1)',
 'cross':r'1/2&c&2cd/(d+1)',
 'vertex':r'&1&d(d+2)&2d(d+2)',
 'facet':r'd^2+d-18+\frac{2(d^2+5d+10)}{2^d}',
 'center':r'-(2b+2d+4)|v|^2',
 'cube':r'\frac{L(v)+8t+8t^2-4t(A(t)-1)}{d}',
 'g bound':r'\le\frac{64t+16}{d^3}\le\frac{80}{d^3}',
 'ball':r'm=(d+3)/2',
 'cap':r'(3/5)^d\,40^{1-d}',
 'cone':r'\epsilon=\VZ=\frac{d+4}{(d+2)^2}',
 'proj':r'\alpha=\min(2,1+\beta)',
 'atom':r'\beta(\beta-1)\|H_2\|_1,&\beta>1,\\1,&\beta=1',
 'TV':r'C_{d,k}=2d^2',
 'smooth':r'|\Ef(Y)-\Ef(Y_B)|=M_2\epsilon/2',
 'bridge':r'L_k(T)-L_k(K)=\frac{M_2(d+4)}{2(d+2)^2}\Delta(K)',
 'observable':r'\frac{M_2(d+4)}{R^4(d+2)^2}\Delta(K)'
}
def check_sources():
    import re
    labels=['simplex','matrix','fit','allcuts','cut','cube','ball','proj','observable']
    def guard(flat):
        for key,token in PINS.items():
            req(flat.count(token)==1,'display '+key)
    text=BLIND.read_bytes().decode('ascii')
    req(text.splitlines()[0]==r'\ifx\XeTeXversion\undefined\pdfoutput=1\fi','engine line')
    req(text.count(r'\begin{document}')==text.count(r'\end{document}')==1,'document')
    front=text.split(r'\title[',1)[1].split(r'\begin{document}',1)[0]
    req(re.findall(r'^\\([A-Za-z]+)',front,re.M)==['date','subjclass','keywords'],'front matter')
    req(re.findall(r'\\begin\{(?:thm|lem|prop|cor)\}\\label\{([^}]+)\}',text)==labels,'theorem inventory')
    flat=''.join(text.split())
    guard(flat)
    changes={'cutoff':('80d','10d'),'budget':('{16}','{15}'),'kappa':('4a_d','5a_d')}
    mutants={}
    for key,token in PINS.items():
        altered=re.sub(r'[0-9]',lambda m:str((int(m[0])+1)%10),token,count=1)
        if key in changes: altered=token.replace(*changes[key],1)
        if altered==token: altered=token.replace('+','-').replace(r'\le',r'\ge')
        if altered==token: altered=token.replace('-', '+',1)
        req(altered!=token,'no mutant '+key)
        mutants[key]=reject(lambda:guard(flat.replace(token,altered)),'display '+key)
    return labels,mutants

@lru_cache(None)
def trig_panel(order):
    return [(mp.sin(x)**2,w*mp.sin(2*x)) for x,w in block(order,0,mp.pi/2)]

def controls(mut,results):
    # Use independent retained moments, not the theoretical expression, as oracle.
    for row in results['cuts']:
        d=row['d']; body=row['body']
        if d!=3: continue
        got=sy.sympify(row['loss'],locals={'h':H})
        if body=='facet':
            b=d+Q(d*d+5*d+10,(d+3)*(d+4)); c=Q((d+1)*(d+2),2)
            # Omit the -(2b+2d+4)|v|^2 contribution in the inverse expansion.
            bad=sy.Rational(25,112)+(2*b+2*d+4)*c/4**d
            mut['omit_center']=reject(lambda:check_loss(got,bad*H**2,'facet center'),'facet center')
        else:
            i=['simplex','cube','cross'].index(body)
            a,b=map(sy.Rational,wide(d)['vertex_loss_h_d_and_next'][i])
            mut['reverse_next_'+body]=reject(lambda:check_loss(got,H**d*(a-b*H),'vertex next'),'vertex next')
    # Dropping the boundary atom at beta=1 breaks C2; a linear exponent
    # in codimension one fails the tenfold growth regression for leakage/eps.
    d=3; b=R(d)/2
    mut['drop_atom']=reject(lambda:small(4*(b*(b+1)+2*b*b)-4*d*d,'endpoint atom'),'endpoint atom')
    leak=results['body_leakage']
    mut['linear_leakage']=reject(lambda:req(R(leak[-1]['over_linear'])<=2*R(leak[0]['over_linear']),'linear leakage'),'linear leakage')
    # F=x_1^2 in dimension 3, edge. Omitting 4 diag(x_i^3) loses curvature.
    mut['rank_one_only']=reject(lambda:req(hface(3,2,2)==Q(2*3*4,rise(4,4)),'diagonal weight'),'diagonal weight')
    # A linear loss in depth would have nonzero derivative in d=3.
    v=next(row for row in results['layers'] if (row['d'],row['r'])==(3,3))
    z=sy.sympify(v['loss'],locals={'h':H})
    mut['linear_sandwich']=reject(lambda:req(z.coeff(H,1)>0,'vertex power'),'vertex power')

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--check',action='store_true',help='compare every byte in memory without writing (default)')
    modes.add_argument('--write',action='store_true',help='replace the certificate only after all checks pass')
    opt=parser.parse_args()
    labels,guards=check_sources()
    files=[BLIND,Path(__file__)]
    bindings={str(p.resolve().relative_to(ROOT)):sha(p) for p in files}
    mut={}
    results=dict(kind='Affine shell: exact identities and finite CPU diagnostics, not a proof of compactness or universal bounds',
                 sources=bindings,versions=[sys.version.split()[0],sy.__version__,mp.__version__],mp_dps=mp.mp.dps,
                 threads={k:os.environ[k] for k in THREADS},cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                 statements=labels,display_mutations_rejected=guards,
                 quadrature='Sine-squared 32/64 point quadrature panels split at support ends and sign changes; L1 also via beta primitive. No enclosures. Smooth leakage: 80 nodes.',
                 keys={'powers':'t, S, d^3 absolute g residual',
                       'samples':'t, L1, derivative and inverse-root changes, two-scale TV, max absolute 32/64 change, abs L1 primitive discrepancy. null = inapplicable',
                       'cap':'clipped ball epsilon, eta',
                       'vertex_loss_h_d_and_next':'simplex, cube, cross',
                       'masks':'m, r, probe, summed adjoint'},
                 symbolic_zero_residuals=symbolic(),masks=mask_checks(),faces=face())
    results['mixed_tangent']=mixed_tangent(mut)
    results['layers']=layers(mut)
    results['cuts']=[row for d in range(2,6) for row in exact(d)]
    print('Exact masks, nonsmooth faces, retained layer, vertex and facet moments passed',flush=True)
    results['body_leakage']=smooth()
    results['dilation']=[projection(d,k) for d in range(2,9) for k in range(1,d)]
    samples=[s for row in results['dilation'] for s in row['samples']]
    results['max_abs_refinement']=n(max(R(s[-2]) for s in samples))
    results['max_abs_primitive_error']=n(max(R(s[-1]) for s in samples))
    print('Refined dilation panels passed:',len(samples),results['max_abs_refinement'],flush=True)
    rows=[]; beta_pairs=0
    for d in range(2,201):
        for k in range(1,d):
            for j in range(1,5):
                angle=math.prod(Q(k+2*i,d+2*i) for i in range(j))
                target=math.prod(Q(k+2*i,d+2+2*i) for i in range(j))
                req(angle*Q(d,d+2*j)==target,('beta product',d,k,j))
            # Difference of fourth moments from rotation vs cone variance.
            delta=Q(4*(d+1)**2,(d+3)*(d+4))-Q(4,d+4)
            gap=Q(d+4,(d+2)**2)*delta
            M2=Q(k*(k+2),(d+2)*(d+4))
            req(0<M2*gap==Q(k*(k+2),d*(d+2))*d*delta/(d+2)**2,'TV observation')
            beta_pairs+=1
        rows.append(dict(**wide(d),kappa=geometry(d),cap=ball(d),**power(d,mut)))
    results.update(rows=rows,extended_power=[power(d,mut) for d in (1000,10000)])
    powers=rows+results['extended_power']
    controls(mut,results)
    counts=dict(wide_dimensions=len(rows),face_indices=sum(r['hessian_faces'] for r in rows),
                beta_pairs=beta_pairs,cut_bodies=len(results['cuts']),layer_bodies=len(results['layers']),
                parallel_boxes=4,facet_orthants=sum(r['orthants'] for r in results['cuts'] if r['body']=='facet'),
                power_points=sum(len(r['powers']) for r in powers),
                old_g_violations=sum(r['old_failures'] for r in powers),
                L1=len(samples),leakage=len(results['body_leakage']),numeric_mutant_witnesses=len(mut),tex_mutations=len(guards))
    req(list(counts.values())==[199,20099,19900,13,14,4,60,3613,1245,168,3,12,36],('loop coverage',counts))
    results.update(loop_counts=counts,mutations_rejected=mut,
                   max_scaled_power_error=n(max(R(r['scaled_power_error']) for r in powers)),status='PASS')
    req(all(bindings[str(p.resolve().relative_to(ROOT))]==sha(p) for p in files),'source drift')
    data=(json.dumps(results,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('ascii')
    if opt.write:
        import tempfile
        with tempfile.NamedTemporaryFile(dir=OUT.parent,delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(OUT)
    req(OUT.read_bytes()==data,'certificate byte comparison')
    print('WRITE read back' if opt.write else 'CHECK byte-identical',OUT.relative_to(ROOT),chr(data[0]),len(data),sha(OUT))
    print('PASS',counts,'maximum sampled scaled power error:',results['max_scaled_power_error'])

if __name__=='__main__': main()
