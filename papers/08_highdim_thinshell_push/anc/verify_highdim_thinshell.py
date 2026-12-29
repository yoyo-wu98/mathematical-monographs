#!/usr/bin/env python3
"""Reproduce the finite checks. Analytic arguments are in the TeX, not inferred from samples."""
import os
for key in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, hashlib, math
from pathlib import Path
from fractions import Fraction as Q
import sympy as sy
import mpmath as mp

ROOT=Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'highdim_thinshell_push.tex'
if not SOURCE.is_file():
    SOURCE = ROOT / 'theory/highdim_thinshell_push.tex'
OUT = ROOT / ('anc/highdim_certificate.json' if (ROOT / 'anc').is_dir() else 'evidence/highdim_certificate.json')
mp.mp.dps=60
R=mp.mpf
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def req(cond, tag):
    if not cond: raise ArithmeticError(str(tag))
def small(x,tag,tol='1e-40'):
    req(abs(x)<R(tol),(tag,mp.nstr(x,15)))
def n(x): return mp.nstr(x,18)
def rise(x,r): return math.prod(range(x,x+r))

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
    # Eliminate m at the exponentially tilted limiting law.
    g,u,v,w,z=sy.symbols('g u v w z')
    A1=g*(1+g)*w+g*g*z
    tests.append((u*u-v)*A1-z*(g*(1-g)*u+g*g*(u*u-v))-g*((1+g)*(u*u-v)*w-(1-g)*u*z))
    # Exact difference of second coefficients using truncated-normal recurrence.
    z,w=sy.symbols('z w')
    m=[1,w]
    for i in range(2,5): m.append(w*z**(i-1)+(i-1)*m[i-2])
    def C(i,j): return m[i+j]-m[i]*m[j]
    def slope(i,j): return w*(C(i,j)-(z**i-m[i])*(z**j-m[j]))
    def linear(i,j): return C(i+j,1)-m[i]*C(j,1)-m[j]*C(i,1)
    tests.extend([linear(1,1)+slope(1,1),linear(1,2)-2*C(1,1)+slope(1,2),
                  (2-linear(1,2)-2*(1-C(1,1)))*slope(1,1)+slope(1,2)*linear(1,1)])
    for i,x in enumerate(tests): req(sy.cancel(x)==0,('symbolic',i))
    return len(tests)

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
        # deficit coordinates of the box and signed transverse l1 sections.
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
PS=('1.01','1.5','2','5','20','100')
def multi(d):
    return [e for e in product(range(5),repeat=d) if sum(e)<=4]

@lru_cache(None)
def simplex(e):
    # Lebesgue monomial integral on x>=0, sum(x)<=1 by iterated beta integration.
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
    # domain and integrate the squared centered Mahalanobis form.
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
        vals.append(dict(d=d,body=case,raw_monomials=len(raw),loss=str(got),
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
    signed=4*sy.integrate(P*(x-y),(x,y,1-y),(y,0,sy.S.Half))+affine
    req(affine==0 and signed>0,'signed |u-v| facet')
    # Added triangle with vertices (0,0), (1,0), (u,-h).
    raw={(i,j):simplex((i,j))+H*(-H)**j*sum(comb(i,k)*u**k*simplex((i-k,j+k))
           for k in range(i+1)) for i,j in multi(2)}
    loss=sy.factor(sy.Rational(6,5)-whiten(raw,2))
    slope=sy.Rational(48,5)*u*(1-u)*(2*u*u-2*u+1)
    req(sy.cancel(loss.diff(H).subs(H,0)-slope)==0,'triangle slope')
    gap=H*u/((1-u)*(1+H))
    for k in (1,2,5):
        req(sy.limit((loss/gap).subs(u,H**k),H,0,dir='+')==sy.Rational(48,5),('near affine',k))
    return dict(edge_hinge_log=rows,signed_abs=str(signed),triangle_slope=str(slope),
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
    X,W=mp.gauss_quadrature(order,'legendre')
    return list(zip(X,W))

def block(order,a,b):
    for x,w in gl(order):
        yield (a+b+(b-a)*x)/2,w*(b-a)/2

def nodes(g,order,end):
    # Composite Legendre: log time up to 1, sqrt(time) thereafter.
    grid=[]
    bounds=(-160,-80,-40,-20,-10,-5,-2,0)
    for l,r in zip(bounds,bounds[1:]):
        for z,w in block(order,l,r):
            t=mp.exp(z)
            grid.append((t,mp.exp(g*z),w*t*mp.exp(-t)))
    for i in range(1,end,2):
        for x,w in block(order,i,i+2):
            t=x*x
            grid.append((t,t**g,2*w*x*mp.exp(-t)))
    return grid

def shape(g,L):
    def D(q): return mp.exp(L)*mp.gammainc(q+1,L,mp.inf)
    a=g*(D(g+1)-2*L*D(g)+L*L*D(g-1))
    V=D(2*g)-D(g)**2
    return a,V,V/a**2

def curvature(g):
    a,V,_=shape(g,R(0)); M=mp.gamma(1+g)
    c=M*M-(3-g)*V/(1+g)
    req(c>0,('switch denominator',g))
    def ratio(t): return shape(g,t)[2]
    for t in map(R,('.0001','1','10')):
        req(mp.diff(ratio,t)<0<mp.diff(ratio,t,2),('R signs',g,t))
    # Differentiate the same gamma moments by D'=D-L^q, D''=D'-q L^(q-1).
    # Differentiate a using integration by parts; avoid subtracting divergent D terms.
    L=mp.power(10,-mp.ceil(8/min(g,1-g)))
    def moments(q):
        b=mp.exp(L)*mp.gammainc(q+1,L,mp.inf)
        return b,b-L**q,b-L**q-q*L**(q-1)
    m,m1,m2=moments(g); z,z1,z2=moments(2*g)
    v=z-m*m; v1=z1-2*m*m1; v2=z2-2*m1*m1-2*m*m2
    b=shape(g,L)[0]
    b1=b-2*g*(m-L*moments(g-1)[0])
    b2=b1-2*g*(m-L*moments(g-1)[0])+2*g*moments(g-1)[0]
    small(-a*a*(v1/b**2-2*v*b1/b**3)-c,('origin from positive L',g),'1e-6')
    cur=v2/b**2-4*v1*b1/b**3-2*v*b2/b**3+6*v*b1*b1/b**4
    ratio_limit=L**(1-g)*cur/(2*g*M/a**2)
    small(ratio_limit-1,('weighted singular limit',g),'1e-5')
    return a*mp.sqrt(2/g/c),mp.sqrt(2/g/c),dict(L=n(L),ratio=n(ratio_limit),C=n(c))

def axis(d,g,lam,grid):
    k=d*g
    Z=T=T2=T3=J=J2=TJ=TJJ=P=TP=TTP=JP=JJP=R(0)
    for t,z,w in grid:
        v=1+lam*z/d; j=d*mp.log(v); b=w*v**d; s=z/v
        bt=b*t; bj=b*j; bs=b*s
        Z+=b; T+=bt; T2+=bt*t; T3+=bt*t*t; J+=bj; J2+=bj*j
        TJ+=bj*t; TJJ+=bj*j*t
        P+=bs; TP+=bs*t; TTP+=bs*t*t; JP+=bs*j; JJP+=bs*j*j
    a=T/Z; D=J/Z; A=T2/Z-a*a; B=J2/Z-D*D
    dA=(TTP-2*a*TP+(a*a-A)*P)/Z
    dB=(JJP-2*D*JP+(D*D-B)*P+2*(JP-D*P))/Z
    ua=T3/Z-3*a*A-a**3-2*A
    ub=(TJJ-a*J2-2*D*(TJ-a*J))/Z
    errors=[abs(x-y)/(1+abs(x)) for x,y in
            [(ua,g*lam*dA),(ub,g*lam*dB),(a-1,g*lam*P/Z)]]
    req(dA>0 and 1<A<1+k and B>0,('axis',d,g,lam))
    small(max(errors),('independent slopes',d,g,lam),'1e-18')
    h=D*D-B-dB/dA*(a*a-A)-2*D/(1+k)-2*k/(1+k)**2
    return dict(H=h,A=A,B=B,dA=dA,dB=dB,raw=(Z,T,T2,J,J2),slope_error=max(errors))

def split_gap(d,g,lam,L,dl):
    """Independent tanh-sinh moments: no solver grid, prefix series or axis()."""
    def integrate(fn,points):
        # Share only evaluations at the same abscissa across the five columns.
        sample=lru_cache(None)(fn)
        return [mp.quad(lambda t:sample(t)[i],points) for i in range(5)]
    def raw(t,j):
        w=mp.exp(j-t)
        return w,w*t,w*t*t,w*j,w*j*j
    def plateau(t,x): return d*mp.log1p(x*t**g/d)
    def variances(m):
        z,t,tt,j,jj=m
        return tt/z-(t/z)**2,jj/z-(j/z)**2

    base=integrate(lambda t:raw(t,plateau(t,lam)),[0,1,mp.inf])
    a,b=variances(base)
    # t=L*x: the prefix here is already divided by L.
    f=plateau(L,lam+dl)
    prefix=integrate(lambda x:raw(L*x,f+d*g*mp.log(x)),[0,1])
    if L==R('.05'):
        tail=integrate(lambda t:raw(t,plateau(t,lam+dl)),[L,1,mp.inf])
        A,B=variances([L*u+v for u,v in zip(prefix,tail)])
        return (A-a)/L,d*(B-b)/L

    # Tiny L reaches 1e-800. Difference the two densities only on [L,inf)
    # and center at the old means, never subtract nearly equal variances.
    old=integrate(lambda x:raw(L*x,plateau(L*x,lam)),[0,1])
    def change(t):
        z=t**g; j=d*mp.log1p(lam*z/d)
        h=d*mp.log1p(dl*z/(d+lam*z))
        dw=mp.exp(j-t)*mp.expm1(h)/L
        r=mp.exp(j+h-t)*h/L
        return dw,t*dw,t*t*dw,j*dw+r,j*j*dw+(2*j+h)*r
    # Resolve the fractional powers near L in log time, without truncation.
    def log_change(u):
        t=mp.exp(u)
        return tuple(t*w for w in change(t))
    tail=[x+y for x,y in zip(integrate(log_change,[mp.log(L),0]),integrate(change,[1,mp.inf]))]
    dz,dt,dtt,dj,djj=[u-v+w for u,v,w in zip(prefix,old,tail)]
    mass=base[0]+L*dz
    def delta(mu,var,m1,m2):
        return (m2-2*mu*m1+(mu**2-var)*dz)/mass-L*((m1-mu*dz)/mass)**2
    return delta(base[1]/base[0],a,dt,dtt),d*delta(base[3]/base[0],b,dj,djj)

def knot(d,g,lam,grid,base,L,*,stale=False):
    # Keep the new lambda as the compensated pair (lam,L*b). Compute exact
    # finite differences /L with expm1, not a linearization at L=0.
    k=d*g; z0,*r0=base['raw']; r0=[x/z0 for x in r0]
    saved=[]
    for t,z,w in grid:
        v=1+lam*z/d; j=d*mp.log(v)
        saved.append((t,z/v,w*v**d,j))
    # Exact new prefix via the uniformly convergent exponential series.
    coef=[R(0)]*5
    for i in range(48):
        c=(-L)**i/fac(i); a=1+k+i
        for j in range(3): coef[j]+=c*L**j/(a+j)
        coef[3]-=c*k/a**2; coef[4]+=2*c*k*k/a**3
    def gap(b):
        dl=L*b
        # The whole-axis update below already shifts [0,L]. Subtract
        # that shifted prefix in all five columns, once per trial.
        removed=[R(0)]*5
        for t,z,w in grid:
            if t<1:
                f=d*mp.log1p((lam+dl)*L**g*z/d)
                if stale: f=d*mp.log1p(lam*L**g*z/d)  # R2 mutant only
                mass=w*mp.exp(t*(1-L)+f)
                for i,x in enumerate((1,L*t,(L*t)**2,f,f*f)): removed[i]+=mass*x
        f=d*mp.log1p((lam+dl)*L**g/d)
        u,v,w,j,jj=coef
        added=[u,v,w,u*f+j,u*f*f+2*f*j+jj]
        Z,T,T2,J,J2=[mp.exp(f)*x-y for x,y in zip(added,removed)]
        for t,s,wt,j in saved:
            dj=d*mp.log1p(dl*s/d)/L
            dm=wt*mp.expm1(L*dj)/L
            W=wt+L*dm
            Z+=dm; T+=t*dm; T2+=t*t*dm
            J+=dm*j+W*dj; J2+=dm*j*j+W*dj*(2*j+L*dj)
        dt,dt2,dj,dj2=[(x-r*Z)/(z0+L*Z) for x,r in zip((T,T2,J,J2),r0)]
        return dt2-dt*(2*r0[0]+L*dt),dj2-dj*(2*r0[2]+L*dj)
    # Explicit bracket at nonnegative intercept parameters; no skipped rows.
    b0=-gap(R(0))[0]/base['dA']
    lo=max(-lam/L,b0-2*abs(b0)-1); hi=b0+2*abs(b0)+1
    req(gap(lo)[0]<0<gap(hi)[0],('unbracketed knot',d,g,L,lam))
    b=mp.findroot(lambda b:gap(b)[0],(b0,b0+R('.01')),tol=R('1e-29'))
    da,db=gap(b)
    req(lo<b<hi and lam+L*b>0,('infeasible match',d,g,L))
    small(da,'solver time variance / L','1e-50')
    split_a,split_b=split_gap(d,g,lam,L,L*b)
    small(split_a,'split common time variance / L','1e-26')
    small(split_a,'split match precision','1e-50')
    small(split_b-d*db,'split log variance / L','1e-50')
    req(n(split_b)==n(d*db),'split d_delta_B_per_L parity')
    s=mp.sqrt(d)*(base['A']-1); a,V,r=shape(g,L)
    u=mp.sqrt(d)*(lam+L*b)
    fd=d*(base['B']+L*db)
    errs=[abs(s-u*a)/(1+s),abs(fd-u*u*V-2*L/g)/(1+fd),
          abs(fd-s*s*r-2*L/g)/(1+fd)]
    req(max(errs)<(R('.30') if g>R('.98') else R('.05')),('chart and objective',d,g,L,errs))
    if L<R('1e-4'):
        derivative=-k*base['H']/((1+k)*z0)
        req(db*derivative>0,('loss sign at matched knot',d,g,lam))
        small((db-derivative)/derivative,('matched origin derivative',g),'0.002')
    digits=mp.mp.dps+4  # Preserve the compensated pair for certificate replay.
    return dict(L=n(L),plateau_lambda=mp.nstr(lam,digits),lambda_increment=mp.nstr(L*b,digits),
                A=n(base['A']),solver_error_per_L=n(da),match_error_per_L=n(split_a),
                d_delta_B_per_L=n(d*db),split_d_delta_B_per_L=n(split_b),
                split_B_discrepancy=n(split_b-d*db),F=n(fd),relative_chart_errors=list(map(n,errs)))

def switches(p,mut=None):
    g=1/R(p); sstar,ustar,cur=curvature(g)
    grids=[nodes(g,o,17) for o in (32,56)]
    rows=[]; knots=[]; errors=[]
    for d in (2000,8000):
        seed=ustar/mp.sqrt(d)
        def sign(x): return axis(d,g,x,grids[0])['H']
        lo=seed/2; hi=seed*R('1.6')
        req(sign(lo)<0<sign(hi),('unbracketed root',p,d))
        root=mp.findroot(sign,(seed,seed*R('1.1')),tol=R('1e-29'))
        req(lo<root<hi,('root bracket',p,d))
        z=axis(d,g,root,grids[1]); coarse=axis(d,g,root,grids[0])
        err=max(abs(a-b) for a,b in zip(coarse['raw'],z['raw']))
        small(err,('time and log refinement',p,d),'1e-19')
        small(z['H'],('refined H',p,d),'1e-19')
        sums=[R(0)]*3; c=R(1)
        for i in range(d+1):
            a=1+i*g; w=c*mp.gamma(a)
            sums[0]+=w; sums[1]+=a*w; sums[2]+=a*(a+1)*w
            c*=root/d*(d-i)/(i+1)
        rawerr=max(abs(a-b) for a,b in zip(sums,z['raw']))
        small(rawerr,('binomial time moments',p,d),'1e-30')
        x=(z['A']-1)/d; s=d*mp.sqrt(d)*x
        scaled=mp.sqrt(d)*(s-sstar)
        req(abs(scaled)<dict(zip(PS,(520,8,4,2,2,2)))[p],('switch scale',p,d))
        errors.append(abs(s-sstar))
        rows.append(dict(d=d,root=n(root),x_sw_numeric=n(x),s=n(s),scaled_error=n(scaled),
                         H_refined=n(z['H']),slope_residual=n(z['slope_error']),
                         max_raw_change=n(err),gamma_sum_error=n(rawerr)))
        if d==8000:
            for side in (-1,1):
                lam=root*(1+R('.05')*side)
                base=axis(d,g,lam,grids[1])
                req(side*base['H']>0,'switch side')
                for L in (mp.power(10,-mp.ceil(8/g)),R('.05')):
                    row=knot(d,g,lam,grids[1],base,L)
                    knots.append(dict(side=side,**row))
                    if mut is not None and p=='100' and side==1 and L==R('.05'):
                        mut['stale_prefix']=reject(
                            lambda:knot(d,g,lam,grids[1],base,L,stale=True),
                            'split common time variance / L')
    req(errors[1]<errors[0],'switch approach')
    # Separate finite- and large-lambda probes, with longer right tail.
    grid=nodes(g,56,33); probes=[]
    for lam in map(R,('2','10','1e5')):
        t=axis(200,g,lam,grid)
        req(t['H']>0,('remote H',p,lam))
        probes.append([n(lam),n(t['H']),n(t['slope_error'])])
    return dict(p=p,s_star=n(sstar),curvature=cur,roots=rows,matched_knots=knots,probes_d200=probes)

def decreasing(f,l,r,x):
    req(f(l)>x>f(r),('unbracketed rank',x))
    for _ in range(150):
        z=(l+r)/2
        if f(z)>x: l=z
        else: r=z
    small(f(z)-x,'matched cutoff','1e-38')
    return z

@lru_cache(None)
def coefficients(x,e):
    def hazard(z): return mp.sqrt(2/mp.pi)*mp.exp(-z*z/2)/mp.erfc(z/mp.sqrt(2))
    def normal(z):
        m=hazard(z)
        return 1+z*m-m*m
    z=decreasing(normal,R(-12),4/mp.sqrt(x),x)
    m=[R(1),hazard(z)]; j=(1+e)//2
    for i in range(2,7): m.append(m[1]*z**(i-1)+(i-1)*m[i-2])
    def C(a,b): return m[a+b]-m[a]*m[b]
    def deriv(a,b): return m[1]*(C(a,b)-(z**a-m[a])*(z**b-m[b]))
    def D(a,b):
        def T(i): return C(a+b,i)-m[a]*C(b,i)-m[b]*C(a,i)
        return T(3)/3+(j-1)*T(1)
    req(deriv(1,1)<0,'normal derivative')
    return -e*C(1,2),2*j+C(2,2)/4+2*C(1,3)/3-D(1,2),deriv(1,2)*D(1,1)/deriv(1,1)

def rank(d,e,x,edge=False,flip=False):
    j=(e+1)//2; a=d+j; s=mp.sqrt(d)
    def G(q,r): return mp.gammainc(q,r,mp.inf) if e==1 else mp.gammainc(q,0,r)
    def v(z):
        r=d+e*s*z
        b=e*r**a*mp.exp(-r)/G(a,r)
        return (a+b*(1+r-a-b)-j)/d
    z=decreasing(v,-s/2 if e==1 else -s,3*s if e==1 else s*R('.999'),x)
    r=d+e*s*z
    small((G(a+2,r)/G(a,r)-(G(a+1,r)/G(a,r))**2-j)/d-x,'gamma variance','1e-36')
    y=d*mp.diff(lambda q:mp.log(G(q,r)),R(a),2)+R(j)/d
    one,base,shift=coefficients(x,e)
    c2=base-shift if flip else base+shift
    approx=x+one/s+c2/d
    residual=(y-approx)*s*d
    if edge:
        req(abs(d*y-2)<3/R(d) and abs(d*approx-(6-2*mp.sqrt(3)))<9/R(d)
            and d*(approx-y)>R('.3'),('edge mismatch',d))
    else:
        req(abs(residual)<2,('rank residual',d,e,n(x),n(residual)))
    return dict(d=d,e=e,x=n(x),cutoff=n(r),y=n(y),c2=n(c2),scaled=n(residual),
                d_y=n(d*y),d_approx=n(d*approx))

def ranks(mut):
    rows=[]
    for x in map(R,('.1','.25','.5','.75','.9')):
        plus,minus=(sum(coefficients(x,e)[1:]) for e in (1,-1))
        small(plus-minus-2*(1-x),'second coefficient invariant','1e-36')
        for d in (50,200,800):
            for e in (1,-1): rows.append(rank(d,e,x))
    mut['cutoff_shift']=reject(lambda:rank(800,1,R('.5'),flip=True),'rank residual')
    return rows,[rank(d,1,R(3)/d,edge=True) for d in (50,200,800,4000)]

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
    # split beta supports, 64 Legendre nodes per sin^2 panel, not 60-digit exactness.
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
        # Split supports and flatten integrable square-root singularities at both ends.
        rem=ds=dh=mass=m2=tv=R(0)
        cuts=sorted({R(0),t,R(1),max(R(0),2-t)})
        for l,r in zip(cuts,cuts[1:]):
            for x,w in block(64,0,mp.pi/2):
                y=l+(r-l)*mp.sin(x)**2; wt=w*(r-l)*mp.sin(2*x)
                gt=density(y,t); g1=density(y,R(1)); p1=prime(y,R(1))
                rem+=wt*abs(gt-g1-(t-1)*p1)
                mass+=wt*gt; m2+=wt*gt*y*y
                if beta<1 and q<R('.5'):
                    ds+=wt*abs(prime(y,t)-p1)
                    dh+=wt*y**(a-1)*abs(pos(t-y,-beta)-pos(1-y,-beta))
                if t>1 and q<1: tv+=wt*abs((gt+density(y,2-t))/2-g1)/2
        small(mass-1,'density mass','1e-17')
        M2=R(k)*(k+2)/((d+2)*(d+4))
        small(m2-t*t*M2,'scale moment','1e-17')
        req(0<rem<=(4*D if q>=R('.5') else C)*q**alpha,('L1 remainder',d,k,t))
        if beta<1 and q<R('.5'):
            req(0<ds<=C*mp.sqrt(q) and 0<dh<=D1*mp.sqrt(q),('C1 D1',d,k,t))
        if t>1 and q<1:
            req(M2*q*q/2**(4+2*d)<=tv<=max(4*D,C)*q**alpha/2,('mixture TV',d,k,t))
        samples.append([n(t),n(rem),n(ds),n(dh),n(tv)])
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


def check_displays(tex):
    # A TeX-only regression must not be hidden by a correct Python formula.
    # Guard these pinned displays only, ignoring whitespace, not the whole proof.
    flat=''.join(tex.split())
    def section(start,stop):
        req(start in flat and stop in flat,('missing section',start,stop))
        return flat.split(start,1)[1].split(stop,1)[0]
    proof=section(r'\label{cube}',r'\label{ball}')
    statement=section(r'\label{rank}',r'\end{thm}')
    req(r'\le16t^3/v^3=16/d^3' in proof and
        r'\right|\le\frac{64t+16}{d^3}\le\frac{80}{d^3}' in proof,'TeX g display')
    req(r"-D_{12}+C'_{12}D_{11}/v'" in statement,'TeX cutoff shift')

def display_mutants():
    tex=SOURCE.read_text(encoding='utf-8')
    check_displays(tex)
    bad_g=tex.replace(r'\le\frac{64t+16}{d^3}\le\frac{80}{d^3}',r'\le80t/d^3')
    bad_rank=tex.replace(r"-D_{12}+C'_{12}",r"-D_{12}-C'_{12}")
    return [reject(lambda:check_displays(bad_g),'TeX g display'),
            reject(lambda:check_displays(bad_rank),'TeX cutoff shift')]

def main():
    mut={}
    results=dict(kind='R3 finite CPU regression; no enclosures, no effective d0, no optimizer certification',
                 author='Shuang (Yoyo) Wu (吴双), Bank of China',
                 source_sha256=sha(SOURCE),verifier_sha256=sha(Path(__file__)),
                 versions=[sys.version.split()[0],sy.__version__,mp.__version__],mp_dps=mp.mp.dps,
                 threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
                 quadrature='Legendre panels 32 / 56 on log time [-160,0] then sqrt time [1,17] (remote [1,33]); split knots: independent tanh-sinh; L1 order 64, sin^2 panels (absolute mass and second moment tolerance 1e-17); leakage 80',
                 keys={'powers':'t, S, d^3 absolute g residual',
                       'samples':'t, L1 remainder, derivative change and inverse-root change (only local beta=1/2), TV of symmetric two-scale mixture (only 1<t<2); zero placeholders elsewhere',
                       'slope_residual':'maximum normalized IBP error in mean and both derivatives',
                       'probes_d200':'lambda, H, slope residual',
                       'cap':'clipped ball epsilon, eta',
                       'vertex_loss_h_d_and_next':'simplex, cube, cross; direct retained integration in cuts only',
                       'matched_knots':'d=8000; lambda represented by plateau_lambda + lambda_increment; side +/-1 means 0.95 or 1.05 root; match_error_per_L is independent split Delta A/L; split_B_discrepancy is split minus solver d*Delta B/L',
                       'edge':'x=3/d is an intentional obstruction, not an interior residual test'},
                 tex_mutations_rejected=display_mutants(),symbolic_zero_residuals=symbolic())
    results['rank'],results['edge']=ranks(mut)
    results['faces']=face()
    results['cuts']=[row for d in range(2,6) for row in exact(d)]
    print('Exact cuts, faces and matched ranks passed',flush=True)
    results['switches']=[]
    for p in PS:
        results['switches'].append(switches(p,mut))
        print('Matched roots and knots p =',p,flush=True)
    knots=[k for s in results['switches'] for k in s['matched_knots']]
    results['max_abs_delta_A_per_L']=n(max(abs(R(k['match_error_per_L'])) for k in knots))
    # R2 sign-reversal witness, outside the 24-row grid.
    g=1/R('1.01'); lam=R('0.1571910366906804106558'); grid=nodes(g,56,17)
    witness=knot(8000,g,lam,grid,axis(8000,g,lam,grid),R('.05'))
    small(R(witness['d_delta_B_per_L'])-R('.00106667875930'),'off-grid knot','1e-9')
    results['off_grid_p1_01']=witness
    results['body_leakage']=smooth()
    results['dilation']=[projection(d,k) for d in range(2,9) for k in range(1,d)]
    rows=[]; beta_pairs=0
    for d in range(2,201):
        for k in range(1,d):
            # All first four moments of the independent radial and angular factors.
            for j in range(1,5):
                angle=math.prod(Q(k+2*i,d+2*i) for i in range(j))
                target=math.prod(Q(k+2*i,d+2+2*i) for i in range(j))
                req(angle*Q(d,d+2*j)==target,('beta product',d,k,j))
            beta_pairs+=1
        rows.append(dict(**wide(d),cap=ball(d),**power(d,mut)))
    results.update(rows=rows,extended_power=[power(d,mut) for d in (1000,10000)],mutations_rejected=mut)
    powers=rows+results['extended_power']
    counts=dict(wide_dimensions=len(rows),face_indices=sum(r['hessian_faces'] for r in rows),
                beta_pairs=beta_pairs,cut_bodies=len(results['cuts']),
                facet_orthants=sum(r['orthants'] for r in results['cuts'] if r['body']=='facet'),
                power_points=sum(len(r['powers']) for r in powers),
                old_g_violations=sum(r['old_failures'] for r in powers),
                interior_rank=len(results['rank']),edge=len(results['edge']),
                roots=sum(len(r['roots']) for r in results['switches']),
                knots=sum(len(r['matched_knots']) for r in results['switches']),
                L1=sum(len(r['samples']) for r in results['dilation']),
                leakage=len(results['body_leakage']),numeric_mutant_witnesses=len(mut),tex_mutations=len(results['tex_mutations_rejected']))
    req(set(mut)=={'cutoff_shift','old_g_20','old_g_100','stale_prefix'} and counts['tex_mutations']==2,'mutation coverage')
    req([counts[k] for k in ('wide_dimensions','face_indices','beta_pairs','cut_bodies','facet_orthants',
                              'interior_rank','edge','roots','knots','L1','leakage')]==
        [199,20099,19900,13,60,30,4,12,24,168,3],'loop coverage')
    req(sum(R(k['L'])==R('.05') for k in knots)==12,'finite split coverage')
    results.update(loop_counts=counts,unbracketed=0,
                   max_scaled_power_error=n(max(R(r['scaled_power_error']) for r in powers)),status='PASS')
    req(sha(SOURCE)==results['source_sha256'] and sha(Path(__file__))==results['verifier_sha256'],'source drift')
    OUT.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    req(json.loads(OUT.read_text(encoding='utf-8'))==results,'certificate readback')
    print(OUT,OUT.open().readline().strip(),OUT.stat().st_size,sha(OUT))
    print('Max independent |Delta A/L|:',results['max_abs_delta_A_per_L'])
    print('PASS loop counts:',counts,'maximum sampled scaled power error:',results['max_scaled_power_error'])
if __name__=='__main__': main()
