#!/usr/bin/env python3
"""Portable numerical and exact checks. Needs Python 3.10+, SymPy and mpmath."""
import os
os.environ.update(OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import argparse
import stat
import sys
from tempfile import NamedTemporaryFile
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import comb as C, factorial as fac, sqrt, prod, lcm
from pathlib import Path
from random import Random
import mpmath as m
import sympy as s

m.mp.dps = 80
here = Path(__file__).absolute()
CERT = 't03_certificate.json'
TEX = 'paper.tex'


def need(ok, name):
    if not ok:
        raise ValueError(name)

def fmt(x):
    return m.nstr(x, 52, strip_zeros=False)

def equal(a,b,tag):
    need(abs(a-b)<m.mpf('1e-57'),tag)

def symbolic():
    d,k,u,t,z,v,x = s.symbols('d k u t z v x', positive=True)
    a,b = s.symbols('a b', real=True)
    h = 1+t*z
    ell = s.sqrt((h+s.sqrt(h*h-2*v*t*t))/2)
    n=d+1
    R=(n*24+4*n*(n-1))/(n*(n+1)*(n+2)*(n+3))-4/(n+1)**2
    g=(1+s.erf(x/s.sqrt(2*v)))/2
    f=s.exp(-x*x/2)/s.sqrt(2*s.pi)
    ang=[a,b,s.pi-a-b]
    J=s.Matrix([1-2*u*u*s.sin(w)**2 for w in ang]).jacobian([u,a,b])
    var=(u+2)/2
    cov=u/4
    mid=(var+2*cov)/3
    spread=var-mid
    # Independent coordinates B11, B22, B12, with T,r positive.
    T,r = s.symbols('T r',positive=True)
    theta = s.symbols('theta',real=True)
    B = T*s.Matrix([1+r*s.cos(theta),1-r*s.cos(theta),r*s.sin(theta)])/2
    jac = B.jacobian([T,r,theta]).det()
    tests={
      'Gram':(k*(k-1)**2*u+4*k*(k-1)/2)/(2*k*(k-1))**2-(u+2/(k-1))/(4*k),
      'Chi':s.diff(g,v,2).subs(v,1)+f*(x**3-3*x)/4,
      'Steiner':ell.series(t,0,3).removeO()-(1+t*z/2-t*t*(z*z/8+v/4)),
      'Steiner loss':mid/8+spread/4-var/8-(u+4)/48,
      'gap loss':spread/18-(u+4)/108,
      'shell simplex':R*(n*(n+1))**2/d-4*(d+1)**2/((d+3)*(d+4)),
      'shell octahedron':(24*d+4*d*(d-1))*(d+1)*(d+2)/(4*d*(d+3)*(d+4))-d-(d*d+5*d+10)/((d+3)*(d+4)),
      'shell ball':(d+2)**2/(d+4)-d-4/(d+4),
      'sphere Jacobian':s.trigsimp(J.det()/prod(s.sin(w)**2 for w in ang))+64*u**5,
      'cube':s.integrate(x**4/2,(x,-1,1))*9-1-s.Rational(4,5),
      'H3':s.diff(f*(x**3-3*x),x)+f*(x**4-6*x*x+3),
      'H2':s.diff(f*(x*x-1),x)+f*(x**3-3*x),
      'weighted entropy':s.diff(t*s.log(1+s.exp(-x/t)),t)-s.log(1+s.exp(-x/t))-x/t/(1+s.exp(x/t)),
      'lattice':s.integrate(x*x,(x,-t/2,t/2))/t-t*t/12,
      'Wishart trace':B[0]+B[1]-T,
      'Wishart determinant':B[0]*B[1]-B[2]**2-T**2*(1-r**2)/4,
      'Wishart absolute Jacobian':jac**2-(T**2*r/4)**2,
      'bridge coefficient':spread/18-s.Rational(4,9)*(mid/8+spread/4-var/8),
      'triple variance':2*s.pi*(3/(2*s.sqrt(s.pi)))**2*(u+1)/12-3*(u+1)/8}
    for key,val in tests.items():
        need(s.simplify(val)==0,key)
    return sorted(tests)

def sign_cert():
    # Integrate truncated series on [0,4]. Polynomial in x^2; no floating arithmetic.
    def mul(a,b):
        v=[0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                v[i+j]+=x*y
        return v
    N=120
    # Clear denominators once per polynomial, then convolve integers.
    da=fac(N)
    db=da*2**N*lcm(*range(1,2*N+2,2))
    A=[(-1)**i*(da//fac(i)) for i in range(N+1)]
    B=[(-1)**i*(db//(fac(i)*2**i*(2*i+1))) for i in range(N+1)]
    need(F(16**(N+1),fac(N+1))<F(1,10**50),'Taylor error')
    AB=mul(A,B)
    AB2=mul(AB,B)
    AB4=mul(mul(AB2,B),B)
    def integ(v,j):
        def term(i):
            return 4**(2*i+1)*(den//(2*i+1))
        den=lcm(*range(1,2*(len(v)+j)+2,2))
        num=sum(c*(term(i+j+1)-term(i+j)) for i,c in enumerate(v))
        return F(num,den*da*db**(2*j))
    moments=[integ(A,0),integ(AB2,1),integ(AB4,2)]
    # 333/106 < pi < 355/113, with independent Machin enclosure
    def atan(b):
        return sum(F((-1)**i,(2*i+1)*b**(2*i+1)) for i in range(50))
    pi0=16*atan(5)-4*atan(239)
    need(F(333,106)<pi0-F(1,10**65)<pi0+F(1,10**65)<F(355,113),'pi')
    out={}
    for r in (4,5):
        pair=[]
        for p in (F(333,106),F(355,113)):
            pair.append(sum(2*C(r,2*j)*moments[j]/(2**(r-2*j)*(2*p)**j) for j in range(3)))
        need(moments[1]>0 and moments[2]>0,'monotone')
        lo,hi=sorted(pair)
        lo-=F(1,10**6)
        hi+=F(1,10**6)
        need((-21<1000*lo<1000*hi<-19) if r==4 else (13<1000*lo<1000*hi<15),'phase sign')
        out[str(r+2)]=[str(lo*10**6//1),str(-(-hi*10**6//1))]
    return out

def simplex(d,N=48):
    n=d+1
    H=[[1]+[0]*N]
    for _ in range(1,n):
        H.append([sum(C(i,t)*fac(2*t)*H[-1][i-t] for t in range(i+1)) for i in range(N+1)])
    for j in range(1,n):
        H[j]=[F(x*fac(j-1),fac(j+2*i-1)) for i,x in enumerate(H[j])]
    total=gap=w=0
    for r in range(1,n//2+1):
        z=n-r
        wt=C(n,r)*C(n-2,r-1)*(1+(r<z))
        w+=wt
        B=[sum(C(i,t)*H[r][t]*H[z][i-t] for t in range(i+1))/(-2)**i for i in range(N+1)]
        V=[sum(C(i,t)*B[t] for t in range(i+1)) for i in range(N+1)]
        need(all(0<=x<=1 for x in V),'simplex moments')
        total+=wt*(1-sum(F(C(2*i,i),(2*i-1)*4**i)*V[i] for i in range(1,N+1)))
        gap+=wt*V[-1]
    need(0<total-gap<=total,"positive endpoints")
    need(w==C(2*d,d),'sectors')
    # Squared endpoints, exact. Lower truncation by V_N.
    scale=F(n*(n+1)*d,(2*d+1)**2*w*w)
    return [scale*(total-gap)**2,scale*total**2]

def bodies():
    I=m.iv
    I.dps=60
    two=I.mpf(2)
    s2,s3,pi=I.sqrt(two),I.sqrt(3),I.pi
    c2,c3=I.ln(1+s2),I.ln((1+s3)/s2)
    cube=s2*(I.mpf(4)/105+17*s2/105-2*s3/35-pi/15+c2/5+4*c3/5)
    octa=I.sqrt(I.mpf(5)/3)*(I.mpf(4)/105+13*s2/105-4*pi/45+109*I.ln(3)/(630*s2)
             +16*I.atan2(1,s2)/315+158*s2*c2/315)
    square=s3*(2+s2+5*c2)/15
    tri=I.sqrt(6)*(4+3*I.ln(3))/20
    out={}
    for d in [2,3,4,8]:
        l,h=simplex(d)
        # Compare squared endpoints with the Gaussian using pi > 333/106.
        if d==3:
            need(l>F(8,3)/F(333,106),'simplex above Gaussian')
        if d==4:
            need(h<F(9,32)*F(333,106),'simplex below Gaussian')
        def iv(x):
            return I.mpf(x.numerator)/x.denominator
        S=I.sqrt(I.mpf([iv(l).a,iv(h).b]))
        if d==2:
            need(S.a<tri.a and tri.b<S.b,'triangle check')
        def gh(j):
            return I.sqrt(pi)*fac(j-1)/(4**((j-1)//2)*fac((j-1)//2)) if j%2 else I.mpf(fac(j//2-1))
        Ga=s2/I.sqrt(d)*gh(d+1)/gh(d)
        Sp=s2*gh(d)*gh(2*d-2)/gh(2*d-1)/gh(d-1)
        B=2**(d+1)*d*gh(d+2)**2/(I.sqrt(pi)*(d+1)*gh(2*d+3))*I.sqrt((d+two)/(2*d))
        R=I.exp(I.ln(d)*(1/(two-1/(two/2*d**12))-1/two))
        values={'Gaussian':Ga,'simplex':S,'sphere':Sp,'ball':B,
                'power_lower':B/R**(2*d+1)}
        if d==2:
            values.update(cube=square,cross=square)
            order='Gaussian simplex sphere cube power_lower ball'
        elif d==3:
            values.update(cube=cube,cross=octa)
            order='Gaussian simplex cross cube power_lower ball sphere'
        else:
            order='simplex Gaussian power_lower sphere'
            need(values['power_lower'].b<B.a<Sp.a,'precise power lower')
        def box(x):
            return [int((x*10**6).a),int((x*10**6).b)+1]
        boxes={k:box(v) for k,v in values.items()}
        keys=order.split()
        need(all(boxes[i][1]<boxes[j][0] for i,j in zip(keys,keys[1:])), 'ordering')
        out[str(d)]=boxes
    return out

def normal():
    P=m.pi
    out={}
    for d in [2,3,4,8,32]:
        h=m.mpf(d)/2
        chi=m.sqrt(2)*m.gamma(h+m.mpf('.5'))/m.gamma(h)
        price=3*chi/m.sqrt(2)
        V=3*(d-chi**2)/2+3*chi**2*(m.hyp2f1(-.5,-.5,h,.25)-1)
        need(V>0 and V<1.13,'variance')
        u=chi*m.gamma(d)/m.gamma(d+m.mpf('.5'))
        # Consecutive partial sums of the alternating expansion.
        nmax=300
        J=[P/3,m.sqrt(3)/2]
        b=m.mpf(1)
        vals=[]
        for j in range(nmax+1):
            if j>=2:
                J.append((m.sqrt(3)/2**j+(j-1)*J[-2])/j)
            vals.append(b*m.beta(1+m.mpf(j)/2,h-.5)*(h-.5)*3*J[j]/P)
            b*=(m.mpf('.5')-j)/(j+1)
        pair=sorted([2-2*m.fsum(vals[:i])/(3*u) for i in (300,301)])
        need(1<pair[0]<pair[1]<m.mpf(4)/3,'gaussian MST')
        out[str(d)]={'price':fmt(price),'var':fmt(V),'mst_bracket_1e6':
                     [int(pair[0]*10**6),1+int(pair[1]*10**6)]}
    for k in (2,3,6,7):
        # Integrate entire products by the exact polynomial method at 4
        # for signs; these decimals are numerical, not sign certificates.
        with m.workdps(64):
            # Symmetrize the integrals after integration by parts.
            r=k-2
            def H(x):
                p=m.ncdf(x)
                return m.exp(-x*x)*(p**r+(1-p)**r)
            coeff=k*(k-1)/(2*P)
            a=coeff*m.quad(H,[0,2,5,13])
            b=coeff*m.quad(lambda x:(x*x-1)*H(x),[0,2,5,13])
        if k in (2,3):
            equal(a,k/(2*m.sqrt(P)),'expected maximum')
            equal(b/a,-m.mpf('.5'),'small k')
        need((b>0)==(k>6),'numerical sign')
        out['k'+str(k)]=[fmt(a),fmt(b/(8*a))]
    return out

def spherical():
    # Fourier convolution for integral of sin^m(x) sin^n(y) sin^p(x+y).
    j=m.j
    def series(h):
        return [(h-2*t,(-1)**t*C(h,t)/(2*j)**h) for t in range(h+1)]
    def cell(a,b,l,r):
        # x in [a,b] and y between affine lines l and r
        def term(q):
            if not q:
                return b-a,(b*b-a*a)/2
            w=j*q
            v=m.exp(w*b); u=m.exp(w*a)
            return (v-u)/w,(b*v-a*u)/w-(v-u)/w**2
        def one(k,h,line):
            slope,intercept=line
            if h==0:
                A,B=term(k)
                return slope*B+intercept*A
            return m.exp(j*h*intercept)*term(k+h*slope)[0]/(j*h)
        def integrate(k,h):
            return one(k,h,r)-one(k,h,l)
        return integrate
    P=m.pi
    big=cell(0,P,(0,0),(-1,P))
    left=cell(P/3,P/2,(-2,P),(1,0))
    right=cell(P/2,P,(0,0),(-1,P))
    ans={}
    for d in [2,3,4,5]:
        den=num=0
        for (a,A),(b,B),(c,D) in product(series(d-1),series(d-2),series(d-2)):
            den+=A*B*D*big(a+c,b+c)
            num+=A*B*D*(left(a+c,b+c)+right(a+c,b+c))
        x=2-2*num/den
        equal(x.imag,0,'Fourier reality')
        if d==2:
            equal(x,2-(8-3*m.sqrt(3))/P,'circle MST')
        if d==3:
            equal(x,m.mpf(371)/320,'sphere MST')
        ans[str(d)]=fmt(x.real)
    return ans

def spectra():
    def ranks(words):
        out=[]
        for j in range(len(words[0])):
            rows=sorted(set(w[j] for w in words))
            cols=sorted(set(w[:j]+w[j+1:] for w in words))
            B=s.Matrix([[int(c[:j]+(r,)+c[j:] in words) for c in cols] for r in rows])
            out.append(B.rank())
        return out
    W=[(0,0,1),(0,1,0),(1,0,0)]
    need(ranks(W)==[2]*3 and ranks(W[::2])==[2,1,2],'W endpoint')
    need(ranks([(i,i,i) for i in range(5)])==[5]*3,'diagonal')
    for n in (3,4):
        graph=[tuple(2*a[i-1]+a[i] for i in range(n)) for a in product(range(2),repeat=n)]
        need(ranks(graph)==[4]*n,'cycle')
    for D in [2,3,5]:
        oneline=[(i,i,0) for i in range(D)]+[(D,D+i,i+1) for i in range(D)]
        allthree=oneline+[(D+1+i,2*D,D+1+i) for i in range(D)]
        need(ranks(oneline)==[D+1,2*D,D+1],'line sum')
        need(ranks(allthree)==[2*D+1]*3,'triangle sum')
        need((2*D+1)**3>27*D**2,'strict')
    ans={}
    for n in range(2,10):
        for D in (2,3,5,17):
            B=[F((n+j*(D-1))**n,n**n*D**j) for j in range(n+1)]
            h=max(range(n+1),key=B.__getitem__)
            for i in range(n):
                q=n+i*(D-1)
                step=(q+D-1)**n-D*q**n
                need((B[i+1]>B[i])==(step>0) and (B[i+1]==B[i])==(step==0),'threshold')
            if n<=3:
                A=list(product([1,D],repeat=n))
                for rows in product(A,repeat=n):
                    if len(set(map(prod,rows)))==1:
                        G=F(prod(map(sum,zip(*rows))),n**n*prod(rows[0]))
                        need(G<=B[h],'upper')
            row=[D]*h+[1]*(n-h)
            cyclic=[row[i:]+row[:i] for i in range(n)]
            need(F(prod(map(sum,zip(*cyclic))),n**n*D**h)==B[h],'sharp')
            ans['%s:%s'%(n,D)]=[h,str(B[h])]
    return ans

def stress():
    # Python stdlib generator. Only test outcomes, not platform libm values, go on disk.
    r=Random(3019)
    for d in [2,3,4,8]:
        b=sum(sqrt(d-(d+i)//3) for i in range(3))/2
        if d<=4:
            top=max(sum(sqrt((x^y).bit_count()) for x,y in ((0,i),(0,j),(i,j)))/2
                    for i in range(2**d) for j in range(2**d))
            need(abs(top-b)<1.e-12,'balanced corners')
        def edges(y):
            return [sqrt(sum((x-z)**2 for x,z in zip(y[i],y[i-1]))) for i in range(3)]
        samples=[]
        for _ in range(1200):
            y=[[r.gauss(0,1) for _ in range(d)] for _ in range(3)]
            L=edges(y)
            h=sum(L)/2
            M=2*h-max(L)
            S=M if 3*max(L)**2>=sum(x*x for x in L)+M*M else sqrt((sum(x*x for x in L)+4*sqrt(3*h*prod(h-x for x in L)))/2)
            need(h<=S+1e-10 and S<=M+1e-10,'Steiner')
            need(3*3**(2/3)-1e-12 <=sum(3**(x/h) for x in L)<=7+1e-12,'triangle spectrum')
            snapped=[[round(8*x)/8 for x in z] for z in y]
            need(abs(sum(edges(snapped))/2-h)<=b/8+1e-12,'snapping')
            samples.append(h)
        mu=3*m.gamma(m.mpf(d+1)/2)/m.gamma(m.mpf(d)/2)
        need(abs(sum(samples)/len(samples)-mu)<.2,'Monte Carlo')
    for p in [2,3,7]:
        def D(w):
            return w*m.log(3/(1+2*m.power(p,-1/w)))
        for x in ['0.2','2','5']:
            need(0<m.diff(D,m.mpf(x))<m.log(3),'adelic derivative')
    return {'gaussian_trials':4800,'seed':3019,'checks':'pass'}

def additional_checks():
    # Kernel, Lipschitz and entropy identities, independently of the table.
    d,u,v,z=s.symbols('d u v z',positive=True)
    L=s.symbols('L0:3')
    mu=sum(L)/3
    spread=sum((x-mu)**2 for x in L)/3
    need(s.simplify(2*sum(L[i]*L[i-1] for i in range(3))-sum(x*x for x in L)
                    -3*(mu**2-2*spread))==0,'Heron')
    need(s.simplify(sum((L[i]-L[i-1])**2 for i in range(3))-9*spread)==0,'centered')
    X=[s.sqrt(1+z*x) for x in L]
    need(all(s.simplify(s.diff(2*x/sum(X),z).subs(z,0)-(l-mu)/3)==0 for l,x in zip(L,X)),'shares')
    need(s.simplify(s.diff(s.log(sum(s.exp(z*(x-mu)/3) for x in L)),z,2).subs(z,0)/2-spread/18)==0,'softmax')
    # Check the cubic bridge along every ray in the share plane.
    a,b=s.symbols('a b',real=True)
    ray=[a,b,-a-b]
    shares=[s.Rational(2,3)+z*y for y in ray]
    tree2=s.Rational(3,8)*(sum(x*x for x in shares)
              +4*s.sqrt(3*prod(1-x for x in shares)))
    gap=s.log(sum(s.exp(u*z*y) for y in ray)/3)
    delta=gap-s.Rational(4,9)*u**2*(1-s.sqrt(tree2))
    for j in range(1,4):
        term=u**2*(u-9)*prod(ray) if j==3 else 0
        need(s.expand(s.diff(delta,z,j).subs(z,0)-term)==0,'cubic shape bridge')
    need(s.simplify(s.diff(z*s.log(3/(1+2*s.exp(-u/z))),z)
        -s.log(3/(1+2*s.exp(-u/z)))+2*u/z/(s.exp(u/z)+2))==0,'defect')
    need(sum(F(16**i,fac(i)) for i in range(45))>5000000,'phase tail')
    for j in range(1,30):
        need(F(C(2*j,j),4**j)+F(C(2*j,j),(2*j-1)*4**j)==F(C(2*j-2,j-1),4**(j-1)),'tail')
    for r in [2,3,4,8,32]:
        for p in [1,2,m.mpf('1.5'),2-m.mpf(r)**-12]:
            t=1/m.mpf(p)
            z=1+r*t
            A=m.gamma(5*t)*m.gamma(t)/m.gamma(3*t)**2
            T=m.gamma(z+2*t)**2/(m.gamma(z)*m.gamma(z+4*t))
            V=(A+r-1)*T-r
            need(0<V<8,'power shell')
            if p==1:
                equal(V,m.mpf(r*r+5*r+10)/((r+3)*(r+4)),'power1')
            if p==2:
                equal(V,m.mpf(4)/(r+4),'power2')
        h=m.mpf(r)/2
        equal(m.hyp2f1(-.5,-.5,h,.25),m.mpf('.75')**(h+1)*
              m.hyp2f1(h+.5,h+.5,h,.25),'Gaussian product')
        chi=m.sqrt(2)*m.gamma(h+.5)/m.gamma(h)
        equal(chi,m.sqrt(2)*m.gamma(h+1.5)/(m.gamma(h)*(h+.5)),'chi moment')
        kappa=lambda j:m.pi**(m.mpf(j)/2)/m.gamma(1+m.mpf(j)/2)
        lens=r*kappa(r-1)/kappa(r)*2**(r+1)/(r+1)*m.beta(h+1,h+.5)
        equal(lens,2**(r+1)*r*m.gamma(1+h)**2/(m.sqrt(m.pi)*(r+1)*m.gamma(r+1.5)),'lens')
    for r in (2,3,4):
        for cross in (True,False):
            def moment(w):
                if cross:
                    return F(fac(r)*prod(fac(2*i) for i in w),fac(r+2*sum(w)))
                return F(1,prod(2*i+1 for i in w))
            for j in (1,2):
                val=0
                for a in product(range(j+1),repeat=r):
                    if sum(a)!=j:
                        continue
                    for b in product(*[range(i+1) for i in a]):
                        y=[v-i for i,v in zip(b,a)]
                        val+=fac(j)*moment(b)*moment(y)*prod(F(C(2*i,2*z),fac(i)) for i,z in zip(a,b))
                val*=(F((r+1)*(r+2),2) if cross else 3)**j
                shell=F(r*r+5*r+10,(r+3)*(r+4)) if cross else F(4,5)
                need(val==(2*r if j==1 else 4*r*r+2*r*(2+shell)),'body moments')
    need(F(3,2)<F(2) and F(2)/F(3,2)==F(4,3),'unit triangle')
    for q in range(8):
        b=F(1,2**q)
        need((b**3)**4==F(1,2**(12*q)),'volume')
    for n in (2,3,5):
        for h in (1,2,11):
            w=m.mpf(1)/h
            D=w*m.log(n/(1+(n-1)*m.power(5,-h)))
            need(0<D<m.log(5)*(n-1)/n,'local product')

def output():
    additional_checks()
    return {'format':2,'checks':symbolic(),'sign_1e6':sign_cert(),
            'mean_distance_1e6':bodies(),'normal':normal(),'sphere_mst':spherical(),
            'ratio_powers':spectra(),'stress':stress()}

def canonical(data):
    return (json.dumps(data,sort_keys=True,indent=2,ensure_ascii=True)+'\n').encode('ascii')

def present(path):
    # A dangling link or a non-regular entry is evidence, not an absent file.
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def bundle(args, base):
    """Choose the pair once. Only a fully explicit pair bypasses discovery."""
    if args.tex is not None and args.cert is not None:
        return 'explicit', args.tex.absolute(), args.cert.absolute()
    local = (base/TEX, base/CERT)
    structured = (base.parent/'blind'/TEX, base.parent/'evidence'/CERT)
    # Neither a child blind/ nor an incomplete sibling is a fallback source.
    shadows = [base/'blind'/TEX, base/'evidence'/CERT]
    choices = []
    if any(map(present,local)) or present(base/'paper.pdf'):
        choices.append(('adjacent',*local))
    if base.name == 'code':
        shadows.extend([base.parent/TEX,base.parent/CERT])
        if any(map(present,structured)):
            choices.append(('structured',*structured))
    conflicts = [str(p) for p in shadows if present(p)]
    need(not conflicts and len(choices)<=1,
         f'ambiguous bundle: {choices}, shadows={conflicts}; specify --tex and --cert')
    if not choices and (args.tex or args.cert):
        choices.append(('adjacent',*local))
    need(choices,'no bundle: need adjacent files or code/ with sibling blind/ and evidence/')
    label,tex,cert = choices[0]
    if label=='structured':
        need(not tex.parent.is_symlink() and not cert.parent.is_symlink(),
             'linked bundle directory')
    if args.tex or args.cert:
        label += '+override'
    return label, (args.tex or tex).absolute(), (args.cert or cert).absolute()


def digest(b):
    return sha256(b).hexdigest()


def regular(path):
    need(stat.S_ISREG(path.lstat().st_mode),f'not a regular file: {path}')


def calculate():
    result=output()
    need(digest(canonical(result))==RESULT_HASH,'numeric fingerprint')
    return result


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--write',action='store_true',help='regenerate a missing or matching certificate')
    group.add_argument('--check',action='store_true',help='bind source, verifier, certificate and recomputation')
    group.add_argument('--check-numeric',action='store_true',help='recompute only; no file authentication or writes')
    p.add_argument('--cert',type=Path,help='certificate input/output path (relative to cwd)')
    p.add_argument('--tex',type=Path,help='anonymous TeX path (relative to cwd)')
    args=p.parse_args()
    if args.check_numeric:
        if args.tex or args.cert:
            p.error('--check-numeric takes no file bindings; use --check')
        calculate()
        print('PASS check-numeric',RESULT_HASH,'recomputation only; no files authenticated')
        return

    regular(here)
    base = here.parent.resolve(strict=True)
    layout,tex,cert=bundle(args, base)
    print(f'layout={layout} tex={tex} cert={cert}',flush=True)
    print('relative to verifier:',os.path.relpath(tex,base),
          os.path.relpath(cert,base),flush=True)
    regular(tex)
    need(digest(tex.read_bytes())==BLIND_HASH,'blind source fingerprint')
    script_hash=digest(here.read_bytes())
    exists=present(cert)
    if exists:
        regular(cert)
        need(not any(cert.samefile(p) for p in (tex,here)),'aliased certificate')
    if args.check:
        need(exists,'missing certificate')
        stored=json.loads(cert.read_bytes())
        need(isinstance(stored,dict),'object required')
        need(stored.pop('verifier_sha256',None)==script_hash,'verifier mismatch')
        need(stored.pop('blind_source_sha256',None)==BLIND_HASH,'source binding')
        need(digest(canonical(stored))==RESULT_HASH,'certificate fingerprint')

    result=calculate()
    result.update(verifier_sha256=script_hash,blind_source_sha256=BLIND_HASH)
    raw=canonical(result)
    need(digest(tex.read_bytes())==BLIND_HASH and digest(here.read_bytes())==script_hash,
         'input changed during replay')
    if args.write:
        need(not present(cert) or cert.read_bytes()==raw,
             'refusing to replace conflicting certificate; use a new --cert path')
        if layout.startswith('structured') and args.cert is None:
            cert.parent.mkdir(exist_ok=True)
        f=NamedTemporaryFile(dir=cert.parent,delete=False)
        tmp=Path(f.name)
        try:
            with f:
                f.write(raw)
            tmp.replace(cert)
        finally:
            tmp.unlink(missing_ok=True)
    regular(cert)
    need(cert.read_bytes()==raw,'certificate mismatch')
    print('PASS','write' if args.write else 'check',digest(raw),'source checked')


RESULT_HASH='c4c421e371dbd6b2f7355b266439459a565a11eff7b5cca802e641c27da5fb87'
BLIND_HASH='f8f5451c40139c3e1afac6777b62516a035dda36281cfcf5574cd6520034aab0'
if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as exc:
        sys.exit(f'FAIL: {exc}')
