#!/usr/bin/env python3
"""R2 CPU checks. Use --check for a read-only replay."""
import os
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
from fractions import Fraction as Rat
from math import comb, factorial
import numpy as np
import scipy
from scipy import special as sc
from scipy.optimize import brentq
from scipy.integrate import dblquad
import hashlib
import itertools
import json
from pathlib import Path
import sys
import sympy as sp
import mpmath as mp

mp.mp.dps = 65
F, lg, log, exp, sqrt = mp.mpf, mp.loggamma, mp.log, mp.exp, mp.sqrt
ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "nonconvex_highdim_geometry.tex"
if not TEX.is_file():
    TEX = ROOT / "theory/nonconvex_highdim_geometry.tex"
PDF = TEX.with_suffix(".pdf")
OUT = ROOT / ("anc/nonconvex_certificate.json" if (ROOT / "anc").is_dir() else "evidence/nonconvex_certificate.json")
checks = {}
metrics = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test(name, condition):
    if not condition:
        raise AssertionError(name)
    checks[name] = checks.get(name, 0) + 1


def near(name, a, b, tol="1e-42"):
    if (not all(mp.isfinite(x) for x in (a,b,F(tol))) or F(tol)<0
            or abs(a-b)>F(tol)*max(F(1),abs(b))):
        raise AssertionError((name, str(a), str(b), tol))
    test(name, True)


def zero(name, expression):
    test(name, sp.simplify(expression) == 0)


def symbolic():
    d, a, n, k, z, x, y, b = sp.symbols("d a n k z x y b", positive=True)
    for args in [(0,mp.nan,1),(mp.inf,0,1),(0,mp.inf,1),(1,1,mp.nan),(1,1,mp.inf)]:
        try:
            near("invalid reference",*args)
        except AssertionError:
            test("nonfinite rejected",True)
        else:
            raise AssertionError("nonfinite accepted")
    zero("sharp oscillation square",
         (y-x)**2/(4*x*y)-(y-z)*(z-x)/z**2-((x+y)*z-2*x*y)**2/(4*x*y*z**2))
    zero("hollow shell moments", sp.limit(d*(1-b**(d+k))/((d+k)*(1-b**d)), b, 1)-1)
    zero("spike cone weight", x**(d+2)*y**d/(x**(d+2)*y**d+y**(d+2)*x**d)-x**2/(x**2+y**2))
    t,m = sp.symbols("t m",positive=True)
    zero("Borell conversion", (-1/b)/(1+d/b)+1/(d+b))
    zero("layer exponential centering", sp.integrate(((t+z)**2-2*(t+z))*sp.exp(-t),(t,0,sp.oo))-z**2)
    w = t**2-2*t
    zero("log projection mean", sp.integrate((w-2*(t-1))*sp.exp(-t),(t,0,sp.oo)))
    zero("log projection orthogonality", sp.integrate((w-2*(t-1))*t*sp.exp(-t),(t,0,sp.oo)))
    zero("projected inflection", sp.diff(sp.diff(w,t)*sp.exp(-t/m),t)*sp.exp(-t/m)-
         2*sp.exp(-2*t/m)*(1+(1-t)/m))
    zero("upper edge projection", 2/d/(1+1/d)**3/sp.sqrt(d/(d+2)-(d/(d+1))**2)-
         2*d*sp.sqrt(d*(d+2))/(d+1)**2)
    zero("gradient of H", d*(1+x/m)/(x+b) - d/m - (1-b/m)*d/(b+x))
    zero("bounded mixture uniform radial moment", sp.integrate(d*t**(d-1+k),(t,0,1))-d/(d+k))

def logG(d,a):
    # Second difference loses about 2 log10(d) digits at fixed a.
    with mp.extradps(2*len(str(int(d)))+20):
        d,a=F(d),F(a)
        v=lg(1+d*a)+lg(1+(d+4)*a)-2*lg(1+(d+2)*a)
    return +v


def D(a):
    return F(9)/5*exp(logG(1,a))


def S(d,a):
    # At the ball the numerator is itself O(1/d).
    with mp.extradps(len(str(int(d)))+12):
        q=logG(d,a)
        value=(D(a)-1-d*mp.expm1(q))*exp(-q)
    return +value


def mom(d,a,*b):
    if a == 0:
        return mp.fprod(1/(F(1)+i) for i in b)
    return exp(lg(1+d*a)-lg(1+(d+sum(b))*a)+sum(lg((1+i)*a)-lg(a) for i in b))


def radial_series(d,a,N):
    """Binomial expansion via exponential generating functions, no tensor grid."""
    B = max(1,F(d)**(1-2*a))
    with mp.extradps(2*N+20):
        coeff = [1/mp.factorial(i)/(2*i+1) if not a else
                 exp(lg((1+2*i)*a)-lg(a)-lg(1+i)) for i in range(N+1)]
        h = [F(1)]+[F(0)]*N
        for _ in range(d):
            h = [mp.fdot(h[:i+1],coeff[i::-1]) for i in range(N+1)]
        q = [h[i]*mp.factorial(i)*exp(lg(1+d*a)-lg(1+(d+2*i)*a))/B**i for i in range(N+1)]
        res = F(1)
        weight = F(1)
        for n in range(1,N+1):
            q = [x-y for x,y in zip(q,q[1:])]
            weight *= F(2*n-1)/(2*n)
            res -= weight*q[0]/(2*n-1)
        return sqrt(B)*res, sqrt(B)*weight*q[0]


def radial2(a):
    if not a:
        return (sqrt(2)+mp.asinh(1))/3
    return F(4)/3/mp.beta(a,a)*mp.quad(
        lambda t: 2*sqrt(t**(4*a)+(1-t*t)**(2*a))*t**(2*a-1)*(1-t*t)**(a-1), [0,sqrt(F('.5'))])


def mb2(a):
    def integrand(t):
        s = F(".25")+1j*t
        return mp.re(mp.gamma(s)*mp.gamma(F(".5")-s)*mom(2,a,2-2*s,2*s-1))
    return 2/(mp.pi*sqrt(mp.pi))*mp.quad(integrand,[0,1,4,12,40,80])


def barnes3(a,step):
    """2D contour trapezoid, s3 dependent. The three summands coincide."""
    t = step*np.arange(-int(9/step),int(9/step)+1)
    s1 = 1/6+1j*t[:,None]
    s2 = 1/6+1j*t[None,:]
    s3 = .5-s1-s2
    integrand = sc.gamma(s3)*sc.gamma((3-2*s3)*a)
    for s in (s1,s2):
        integrand *= sc.gamma(s)*sc.gamma((1-2*s)*a)
    return 3*(step/(2*np.pi))**2*integrand.sum()*sc.gamma(1+3*a)/(
        np.sqrt(np.pi)*sc.gamma(a)**3*sc.gamma(1+4*a))


def nc1():
    for a in map(F,[".25","1.5","2.5"]):
        # Cartesian slices after x=sin(theta)^(2a)
        def area(i,j):
            return mp.quad(lambda t:2*a*mp.sin(t)**(2*a*(i+1)-1)*
                abs(mp.cos(t))**(2*a*(j+1)+1)/(j+1),[0,mp.pi/4,mp.pi/2])
        near("area moments vs S",(area(4,0)+area(2,2))*area(0,0)/area(2,0)**2-2,S(2,a),"1e-26")
    for a in map(F,["0",".5","1","2"]):
        r=radial2(a)
        approx,err=radial_series(2,a,44)
        test("radial series remainder",0<approx-r<err)
        near("Barnes vs independent cone or cube",mb2(a),r,"1e-34")
    # Uniform octahedron: orthant radial factor mean 3/4, constant simplex density 2.
    simplex,quad_err=dblquad(lambda y,x:1.5*np.sqrt(x*x+y*y+(1-x-y)**2),
                             0,1,lambda x:0,lambda x:1-x,epsabs=2e-13,epsrel=2e-13)
    test("simplex quadrature error estimate",quad_err<1e-11)
    for a,ref in [(.5,.75),(1.,simplex)]:
        coarse,fine=(barnes3(a,h) for h in (.075,.036))
        test("multivariate contour refinement",abs(fine-ref)<min(1e-9,abs(coarse-ref)/100))
        approx,err=radial_series(3,F(a),64)
        test("three dimensional series independent bounds",0<approx-ref<err)
        metrics.setdefault('Barnes_3',[]).append(dict(p=1/a,reference=ref,
            coarse=coarse.real,fine=fine.real,abs_error=abs(fine-ref),series=approx,bound=err))
    c,h=log(F(5)**5/3**6),2-log(3)
    for d in (10**40,10**90):
        near("tiny ball relative",S(d,F('.5'))*(d+4)/4,1)
        near("large d cross-polytope",S(d,F(1)),F(d*d+5*d+10)/((d+3)*(d+4)))
    for a in map(F,[".48",".5",".52","2"]):
        v=mp.diff(lambda t:S(13,t),a)
        test("turning derivative",abs(v)<F('1e-50') if a==F('.5') else (a-F('.5'))*v>0)
    for d in (2,13):
        g=lambda k:k*log(k)
        K=g(d)+g(d+4)-2*g(d+2)
        near("fixed d Stirling", S(d,F(1000))/exp(1000*(c-K)),3*(d+2)/sqrt(5*d*(d+4)),".001")
    for d in (10**50,10**150):
        for b in (-2,0,2,None):
            a=sqrt(log(d)) if b is None else (log(d)+b)/c
            val=S(d,a)
            with mp.workdps(100):
                refined=S(d,a)
            near("precision convergence",val/refined,1,"1e-57")
            near("moving second moment",val/exp(c*a),3/sqrt(5),".009")
            if b is None:
                test("slow inverse exponent",val>1e5 and val/d<F("1e-30"))
            metrics.setdefault("moving",[]).append([str(d),b,a,val/d])
    for d in (70,200):
        a=F(d*d)
        test("nonuniform gamma regime",logG(d,a)>d and abs(1-S(d,a)*exp(logG(d,a))/D(a))<F("1e-44"))
        near("extreme joint limit",log(S(d,a))+logG(d,a)-c*a,log(3/sqrt(5)),".00005")
    for a in map(F,["30","320","1280"]):
        for z in (-1,0,1):
            ld=h*a+2*sqrt(a/3)*z
            cut=exp((ld+lg(3*a)-lg(a))/(2*a))
            trunc=mp.gammainc(3*a,0,cut,regularized=True)
            out=exp(ld)*mp.gammainc(a,cut,mp.inf,regularized=True)
            second=exp(lg(5*a)+lg(a)-2*lg(3*a)-ld)*mp.gammainc(5*a,0,cut,regularized=True)
            metrics.setdefault("tilt",[]).append([a,z,trunc,mp.ncdf(z),out,second])
            test("tilted CLT",abs(trunc-mp.ncdf(z))<1/sqrt(a))
            test("rare and truncated second terms",0<out<1/sqrt(a) and 0<second<1/sqrt(a))
    for a in map(F,['15','120']):
        for r in map(F,['.95','1.4','2.9']):
            z=a*r
            ratio=exp(lg(3*a)-lg(a)-2*a*log(z))*mp.gammainc(3*a,0,z,regularized=True)
            test("conditional spike bound",0<ratio<=exp((a-1)*log(z)-z-lg(a))*z/(3*a-z))


def simulation():
    """Direct simplex draws. Not an estimate of divergent fourth moments."""
    seed,d,N = 214343,8192,1536
    rng = np.random.default_rng(seed)
    ld = np.log(d)
    rows = {}
    for name,gamma in [('L2',3.),('typical',1.16),('window',2-np.log(3)),
                       ('frozen',.32),('spike',1/ld**2)]:
        a = ld/gamma
        norm = sc.gammaln(3*a)-sc.gammaln(a)+sc.gammaln(1+d*a)-sc.gammaln(1+(d+2)*a)
        logs,top,ratios,ipr = [],[],[],[]
        for _ in range(N//32):
            sample = rng.dirichlet(np.r_[np.full(d,a),1.],size=32)[:,:d]
            energies = 2*a*np.log(sample)
            pair = np.partition(energies,-2,axis=1)[:,-2:]
            sums = sc.logsumexp(energies,axis=1)
            logs.extend(sums-ld-norm)
            top.extend(np.exp(pair[:,1]-sums))
            ratios.extend(np.exp(pair[:,0]-pair[:,1]))
            ipr.extend(np.exp(sc.logsumexp(2*energies,axis=1)-2*sums))
        med = exp(F(float(np.median(logs))))
        # Known E Q=1; report the untrimmed plug-in for 1-(E sqrt Q)^2.
        radius = np.exp(np.array(logs)/2)
        rv = 1-radius.mean()**2
        rows[name] = dict(gamma=gamma,a=a,median_Q=med,median_logQ=np.median(logs),mean_sqrt_Q=radius.mean(),
                          radial_plugin=rv,MC_se_mean_sqrt=radius.std(ddof=1)/np.sqrt(N),
                          median_share=np.median(top),mean_IPR=np.mean(ipr),
                          median_ratio=np.median(ratios),fraction_ratio_above_point1=np.mean(np.array(ratios)>.1))
        if name=='frozen':
            r = brentq(lambda u:u-1-np.log(u)-gamma,1,3)
            alpha = (r-1)/2
            rows[name].update(alpha=alpha,PD_mean_IPR=1-alpha,PD_median_ratio=2**(-1/alpha))
            test("Dirichlet PD concentration index",abs(np.mean(ipr)-(1-alpha))<.17)
            test("Dirichlet PD ratio",abs(np.mean(np.array(ratios)<=2**(-1/alpha))-.5)<.09)
        if name in ('L2','typical','window','frozen'):
            test("Dirichlet spike converse",np.mean(np.array(ratios)>.1)>.45)
    def values(metric):
        return [x[metric] for x in rows.values()]
    u,v,w,x,y = values('median_Q')
    test("simplex relative scales",abs(u-1)<.08 and .46<v<1.15 and .23<w<.85 and 0<y<x<.18 and y<1e-10)
    u,v,w,x,y = values('radial_plugin')
    test("simplex radial variance scales",abs(u)<.08 and -.12<v<.32 and .1<w<.8 and .75<x<=y and y>.999)
    u,v,w,x,y = values('median_share')
    test("simplex ranked share separation",u<v<w<x<.93 and y>.95)
    metrics["Dirichlet_MC"] = dict(seed=seed,d=d,N=N,rows=rows)
    # Independent two-order-statistic sampler; no vector of length exp(180).
    n=12000
    for gamma in (.32,.6,1.2):
        r=brentq(lambda t:t-1-np.log(t)-gamma,1,5)
        a=180/gamma
        size=int(np.exp(180.))
        s2=rng.beta(2.,float(size-1),size=n)
        s1=s2*rng.random(n)
        first,second = sc.gammainccinv(a,s1),sc.gammainccinv(a,s2)
        spacing=np.log(s2/s1)
        scaled=(r-1)*a*np.log(first/second)
        test("gamma order spacing transfer",np.mean(abs(scaled-spacing))<.045)
        test("exponential ratio CDF",max(abs(np.mean(scaled<t)+np.exp(-t)-1)
                                             for t in (.25,.7,1.5,3))<.03)
        r0=(1+r)/2
        on=(second>=r0*a)&(spacing<=1)
        test("hazard converse positive probability",np.mean(on)>.58 and
             np.all((first-second)[on]<=r0/(r0-1)) and
             np.all((2*a*np.log(first/second))[on]<=2/(r0-1)))
        metrics.setdefault("top_two_MC",[]).append([gamma,r,a,float(np.mean(on)),
              float(np.median(np.exp(-2*scaled/(r-1)))),2**(-2/(r-1))])


def xm(t,m):
    return t if m==mp.inf else m*mp.expm1(t/m)


def layer(d,m,r,breaks=()):
    def g(t,j):
        if t==0: return F(0)
        R=r(xm(t,m))
        H=d*log(R)
        return exp(H-t)*(1,t,t*t,H,H*H)[j]
    knots = [0]+sorted(set([F(1),F(8)]+list(breaks)))+[mp.inf]
    z,i,ii,y,yy = [mp.quad(lambda t:g(t,j),knots) for j in range(5)]
    return ii/z-(i/z)**2-1,1+yy/z-(y/z)**2


def clipped_regression(m):
    m=F(m)
    # Integrate t^n exp(-(1-j/m)t) exactly via incomplete gamma.
    def fit(b):
        def u(j,n=0):
            r=1-F(j)/m
            if n==0:
                return -mp.expm1(-r*b)/r if r else b
            return mp.gammainc(n+1,0,r*b)/r**(n+1)
        z=u(0)
        x=m*(u(1)-u(0))
        xx=m*m*(u(2)-2*u(1)+u(0))
        w=u(0,2)-2*u(0,1)
        xw=m*(u(1,2)-2*u(1,1)-w)
        a=(xw*z-x*w)/(xx*z-x*x)
        return a,(w-a*x)/z
    def diff(b):
        a,c=fit(b)
        return b*b-2*b-a*xm(b,m)-c
    lo=m+1
    hi=2*lo
    while diff(hi)>0: hi*=2
    test("regression sign bracket",diff(lo)>0>diff(hi))
    for _ in range(210):
        mid=(lo+hi)/2
        if diff(mid)>0: lo=mid
        else: hi=mid
    b=(lo+hi)/2
    a,c=fit(b)
    test("slope drop",a>2*(b-1)*exp(-b/m)>0)
    near("fit joins",diff(b),0)
    w=lambda t:t*t-2*t
    g=lambda t:a*xm(t,m)+c if t<b else w(t)
    norm2=mp.quad(lambda t:g(t)**2*exp(-t),[0,b,mp.inf])
    for j in range(2):
        near("projection orthogonality",mp.quad(lambda t:(w(t)-g(t))*exp(-t)*xm(t,m)**j,[0,b]),0)
    shiftco=(1-1/m)**4/(4*(1-2/m)) if m>2 else None
    test("strict projection advantage",1/norm2<min(F(".25"),shiftco if m>2 else mp.inf))
    return b,a,c,norm2,shiftco


def mix(weights):
    def part(x,z):
        if z==0: return F(1)
        if z==mp.inf: return x
        return min(x,z)/min(1,z)
    return lambda x:sum(w*part(x,z) for z,w in weights if w)


def project(weights,n):
    rounded={}
    for z,w in weights:
        t=F(0) if z<F(1)/n else mp.inf if z>n else mp.ceil(z*n**3)/n**3
        rounded[t]=rounded.get(t,0)+w
    q={z:mp.floor(w*n**6)/n**6 for z,w in rounded.items()}
    q[F(0)]=q.get(F(0),0)+1-sum(q.values())
    return list(q.items())


def rho(k,left,right):
    points={F(1)/k,F(1),F(k)}|{z for z,w in left+right if 1<=k*z<=k*k}
    f,g=mix(left),mix(right)
    return max(abs(f(x)-g(x))/max(1,x) for x in points)


def omega(d,m,k,eta):
    tx=lambda x:x if m==mp.inf else m*mp.log1p(x/m)
    def cost(t):
        if t==0: return F(0)
        x=xm(t,m)
        return exp(-t)*max(1,x)**d*(1+t*t+(d*log(x))**2)
    low,mid,high = tx(F(1)/k),tx(F(1)),tx(F(k))
    tails=mp.quad(cost,[0,low])+mp.quad(cost,[high,mp.inf])
    C=tails+mp.quad(cost,[low,mid,high])
    return (1+2*mp.e*C)*(mp.e+C*mp.e**2)*(2*tails+4*d*C*eta)


def mesh_diagnostics():
    # Auxiliary *complete* affine grid, d=2,m=3, r=1-h+h x.
    # e^-t r^2 = sum c_i exp(-(1-i/3)t); all information moments rational.
    def information(h):
        a,b=1-4*h,3*h
        def integral(j):
            return sum(c*Rat(2 if j==2 else 1,1)/Rat(3-i,3)**(j+1)
                       for i,c in enumerate([a*a,2*a*b,b*b]))
        z=integral(0)
        return integral(2)/z-(integral(1)/z)**2-1
    pairs=[(i,j) for i in range(13) for j in range(13) if i+j==12]
    vals=sorted(information(Rat(j,12)) for i,j in pairs)
    test("auxiliary weak compositions",len(set(pairs))==comb(13,1) and len(set(vals))==13
         and vals[0]==0 and vals[3]==8 and vals[-1]==Rat(45,4))
    # Target v=8 at h=1/4 gives T~Exp(1/3), H=2T/3 (drop common additive constant) and V_R=5.
    # Independent outward rational bounds for omega. In x:
    # on x<=1 cost <=2+4 log^2 x; on x>=1 <=81(3+22 log^2 x)/x^2.
    C=10+81*(3+44)
    previous=1
    for n in (24,28,32):
        K=10**n
        l=3*n  # log K <=3n
        tail=Rat(2+4*(l*l+2*l+2)+81*(3+22*(l*l+2*l+2)),K)
        inc=Rat(1,K)
        a,b=Rat(1,4)-inc,Rat(1,4)+inc
        test("exact strict straddle",information(a)<8<information(b))
        # sup |r_a-r_b|/max(1,x) <=2/K, e<3.
        modulus=(1+6*C)*(3+9*C)*(2*tail+8*C*2*inc)
        # At either endpoint |r/r0-1|<=4/K, |H-H0|<=16/K and
        # |q/q0-1|<=24/K. E H0=2, E H0^2=8. Bound both raw errors.
        dm=24*inc*2+16*inc
        ds=24*inc*8+(1+24*inc)*16*inc*(4+16*inc)
        err=ds+dm*(4+dm)
        lo,hi=5-err-modulus,5+err+modulus
        test("both inner bounds converge",1<lo<5<hi<6 and 0<hi-lo<previous)
        previous=hi-lo
        metrics.setdefault("inner_v8_rational",[]).append([n,str(lo),str(hi)])
    # Independently evaluate the actual modulus at nonvacuous scales.
    vals=[omega(2,F(3),10**n,F(6)/10**(2*n)) for n in (14,16,18)]
    test("two-tail modulus decay",0<vals[2]<vals[1]/40<vals[0]/1600<F(1)/1600)
    metrics["epsilon_1e14_16_18"]=vals
    row=list(zip([F(0),mp.inf,F('.002'),F('.56789'),F('3.478'),F(42)],
                 [F(i)/21 for i in range(1,7)]))
    for n in (3,12,100):
        p=project(row,n)
        test("rounded probability and approximation",abs(sum(w for z,w in p)-1)<F("1e-58")
             and rho(n,row,p)<=F(6)/n**2)


def boundary():
    # Exact observation moments divided by eps and layer log moments divided
    # by eps^j. Avoid subtracting 1 from V_R even for eps=10^-150.
    m=F("2.05")
    B=2/(1-1/m)**3
    limit=(1-1/m)**4/(4*(1-2/m))
    def kernel(s):
        u=exp(s)
        # r^2 log^2 r - u^2 = u^3(1+O(u)).
        if s < -85:
            return exp((3-m)*s)
        g=(1+u)*mp.log1p(u)
        return (g-u)*(g+u)*exp(-m*s)
    const=m**(m+1)*mp.quad(kernel,[-mp.inf,-85,-8,0,10,100,mp.inf])/B**2
    beta_form=m**m*mp.beta(3-m,m-2)*(6+4*(mp.psi(0,1)-mp.psi(0,m-2)))/((m-1)*(m-2)*B**2)
    near("Mellin constant by parts",const/beta_form,1,"1e-36")
    rows=[]
    for n in (9,20,50,100,150):
        e=F(10)**(-n)
        # dA(t)=d(1+eps*x)^2 on t>0, plus unit core.
        def obs(k):
            return 2*mp.factorial(k)*((1-m*e)/(1-1/m)**(k+1)+m*e/(1-2/m)**(k+1))
        Z=1+e*obs(0)
        vi=obs(2)/Z-e*(obs(1)/Z)**2
        t0=m*log(1/(m*e))
        def moment(k):
            def f(t):
                u=e*xm(t,m)
                return exp(-t)*(1+u)**2*(2*mp.log1p(u)/e)**k
            return mp.quad(f,[0,10,t0,t0+50,t0+250,mp.inf])/Z
        coeff=(moment(2)-moment(1)**2)/vi**2
        scaled=(coeff-limit)/e**(m-2)
        test("shift anomaly positive",coeff>limit>F(".25"))
        rows.append([n,coeff,scaled,scaled/log(1/e)**2])
    near("positive power constant",rows[-1][2]/const,1,"1e-21")
    test("pure power vs log squared",abs(rows[-2][2]/const-1)<F('1e-17')
         and rows[-1][3]<rows[-2][3]/2 and rows[0][1]>100)
    metrics['m2.05_n_coeff_power_logscaled']=rows
    metrics['m2.05_limit_and_const']=[limit,const]


def matched(fit):
    """Stieltjes observation law, not the layer. Core is uniform on volume 1."""
    b,a,c,_,_=fit
    m=F(3)
    target=F('.001')
    vals=[]
    for joined in (False,True):
        def u(t):
            if not joined: return xm(t,m)
            return a*xm(t,m) if t<b else t*t-2*t-c
        def du(t):
            if not joined: return exp(t/m)
            return a*exp(t/m) if t<b else 2*t-2
        def integral(h):
            return mp.quad(lambda t:2*exp(-t)*du(t)*h(t),[0,b,mp.inf])
        co=[(integral(lambda t:t**k),integral(lambda t:t**k*u(t))) for k in range(3)]
        def info(e):
            z,y,y2=[e*(p+e*q) for p,q in co]
            z+=1
            return z,y2/z-(y/z)**2
        e=mp.findroot(lambda e:info(e)[1]-target,(F(0),F(".0002")))
        z,v=info(e)
        R=lambda t:1+e*u(t)
        y,y2=[(core+e*integral(lambda t:R(t)*(2*log(R(t)))**j))/z for j,core in [(1,-1),(2,2)]]
        rank=y2-y*y
        near("matched information target",v,target,"1e-52")
        vi,vr=layer(2,m,lambda x:1+e*u(m*mp.log1p(x/m)),[b])
        near("layer vs observation VI",v,vi)
        near("layer vs randomized core VR",rank,vr)
        vals.append([e,v,rank])
    test("equal information strict improvement",vals[0][2]-vals[1][2]>F('4e-9'))
    metrics["matched_affine_joined"]=vals


def nc2():
    root=mp.findroot(lambda m:(1-1/m)**4-(1-2/m),(F("2.15"),F("2.5")))
    near("critical equation",(1-1/root)**4,1-2/root,"1e-60")
    half_gap=lambda m:(1-1/m)**4-(1-2/m)
    test("rational critical bracket",half_gap(Rat(2191487883953,10**12))>0>
         half_gap(Rat(2191487883954,10**12)))
    metrics["mcrit"]=root
    fits={}
    for m in map(F,["1.15","1.5","2","2.05","2.1","2.15","2.5","3","6","10"]):
        fits[m]=clipped_regression(m)
        b,a,c,p2,shift=fits[m]
        if m>2:
            test("critical slope sign",(shift-F(".25"))*(m-root)<0)
        metrics.setdefault("projection_m_b_slope_intercept_opt_shift",[]).append([m,b,a,c,1/p2,shift])
    for d,m in [(2,F("2.05")),(2,F(3)),(3,F(6)),(3,mp.inf)]:
        vi,vr=layer(d,m,lambda x:x)
        near("endpoint information",vi,mp.fsum((1-F(j)/m)**(-2) for j in range(1,d+1)))
        near("endpoint log rank",vr,d*d*(mp.psi(1,d)+(mp.psi(1,m-d) if m!=mp.inf else 0)))
        b=F(".0001")
        vi,vr=layer(d,m,lambda x:min(x,xm(b,m)),[b])
        near("cap upper coefficient",(vr-1)/sqrt(vi),2*d*sqrt(d*(d+2))/(d+1)**2,".0003")
        e=F("1e-10")
        if m!=mp.inf:
            b,a,c,p2,shift=fits[m]
            def curve(x):
                t=m*mp.log1p(x/m)
                return 1+e*(a*x if t<b else t*t-2*t-c)
            vi,vr=layer(d,m,curve,[b])
            near("joined lower coefficient",(vr-1)/vi**2,1/p2,"1e-7")
        if m>=3:
            vi,vr=layer(d,m,lambda x:1+e*x)
            near("shift including log case",(vr-1)/vi**2,
                 F(".25") if m==mp.inf else shift,"1e-6")
    matched(fits[F(3)])
    boundary()
    mesh_diagnostics()


def step_rank(j):
    """Nondecreasing information quantiles, on equiprobable cells."""
    n=len(j)
    P=lambda z: z*(log(z)-1) if z else F(0)
    Q=lambda z: z*(log(z)**2-2*log(z)+2) if z else F(0)
    z=r=s=F(0)
    for t in j:
        y=z+exp(t)/n
        r+=(P(y)-P(z))*exp(-t)
        s+=(Q(y)-Q(z))*exp(-t)
        z=y
    return s-r*r


def unrestricted():
    rows=[]
    for v in map(F,[".01","1","4","16"]):
        h=sqrt(v)
        L=step_rank([-h,h])
        near("dyadic repetition",step_rank([-h]*4+[h]*4),L)
        near("rank translation",step_rank([log(2),log(2)+2*h]),L)
        # Direct uniform-on-each-component rank mixture, volumes 1 and exp(2h).
        p=lambda j:(mp.quad(lambda t: log(t)**j,[0,1])+
                    mp.quad(lambda t:mp.log1p(t*exp(2*h))**j,[0,1]))/2
        near("disjoint pair same as concentric",p(2)-p(1)**2,L)
        test("arbitrary rank bounds",1<L<=(1+sqrt(5)*h)**2)
        rows.append([v,L])
    metrics["two_uniform_balls_VI_VR"]=rows
    for n in (2,4,8):
        vals=[]
        for a in itertools.combinations_with_replacement(range(-2,3),n):
            if a[0]==a[-1]: continue
            avg=F(sum(a))/n
            sd=sqrt(sum((x-avg)**2 for x in a)/n)
            vals.append(step_rank([(x-avg)/sd for x in a]))
        if n!=2:
            test("nested step sublists lower",min(vals)<=before[0]+F("1e-52"))
            test("nested step sublists upper",max(vals)>=before[1]-F("1e-52"))
        before=(min(vals),max(vals))


def nc3():
    records=[]
    for d in (2,9,64):
        old=F(0)
        for r in map(F,["2","80"]):
            # Positive two-level radii 1 and r, angular cap fraction 1/(1+r^(d+2)).
            p=1/(1+r**(d+2))
            M=lambda j:1-p+p*r**j
            D0=M(d)*M(d+4)/M(d+2)**2
            near("sharp oscillation",D0-1,(r*r-1)**2/(4*r*r))
            test("star excess grows",D0>old)
            old=D0
            cone=p*r**d/M(d)
            near("cone variance identity",D0-1,cone*(1-cone)*(r*r-1)**2/(1+cone*(r*r-1))**2)
            test("spherical stability", D0-1>=4*r**(-d)*p*(1-p)*(r**d-1)**2/(d*d*r**(2*d)))
            iso2=(d+2)*M(d)/M(d+2)
            rad=d-(F(d)/(d+1)*M(d+1)/M(d))**2*iso2
            near("radial variance deficit",rad,F(d)/(d+1)**2+
                 (F(d)/(d+1))**2*iso2*cone*(1-cone)*(r-1)**2)
            records.append([d,r,F(4)/(d+4)+F(d+2)**2/(d+4)*(D0-1)])
        previous=F(4)/(d+4)
        for e in map(F,[".01","1e-8"]):
            b=1-e
            H=lambda j:F(d)*(1-b**(d+j))/((d+j)*(1-b**d))
            shell=d*(H(4)/H(2)**2-1)
            test("hollow shell collapse",0<shell<previous and 0<d*(1-H(1)**2/H(2))<F(d)/(d+1)**2)
            previous=shell
        for e in (sp.Rational(1,1000),sp.Rational(1,10000)):
            # Uniform-sphere radius^d variance tends to 1/4 despite vanishing cone gap.
            test("no unconditional stability",(1-e**d)**2/4>sp.Rational(24,100) and
                 (1+e**d)*(1+e**(d+4))/(1+e**(d+2))**2-1<sp.Rational(1,10000))
    metrics["sharp_spike_d_ratio_S"]=records
    p=sp.Rational(1,100)
    def deficit(vals):
        M=lambda i:sum(w*z**i for w,z in vals)
        return sp.cancel(M(1)*M(3)/M(2)**2)
    before=deficit([(p,4),((1-p)/2,1),((1-p)/2,sp.Rational(1,16))])
    after=[deficit([(p,4),(1-p,z)]) for z in (sp.Rational(25,64),sp.Rational(17,32))]
    test("reflection increases exact rationals",before<sp.Rational(3,2) and min(after)>2)
    metrics["reflection_exact_D"]=[str(x) for x in [before]+after]
    for j in (1,2):
        test("valley chord",(F(1)/2)**(F(1)/j)<(F(3)/2)**(F(1)/j)/sqrt(2))


def angular_controls():
    for name,r,t,expected in [
            ("ellipse",lambda x:2/sqrt(F(2)/3*mp.cos(x)**2+2*mp.sin(x)**2),2,1),
            ("whitened",lambda x:F(2),2,F(2)/3),
            ("translated",lambda x:mp.cos(x)+sqrt(3+mp.cos(x)**2),3,F(32)/27)]:
        M={k:mp.quad(lambda x:r(x)**k,[0,mp.pi/2,mp.pi])/mp.pi for k in range(2,7)}
        near("angular raw moment",M[4]/(2*M[2]),t)
        near("angular scalar normalization",F(8)*M[2]*M[6]/(3*M[4]**2)-2,expected)
        scale=F(2)/t
        v=2-scale*(F(2)*M[3]/(3*M[2]))**2
        near("angular radial companion",v,F(2)/9+F(4)/9*scale*(M[4]/M[2]-(M[3]/M[2])**2))
    # Continuous positive, symmetric axis ramps and reflection-swap arcs.
    t=np.arange(400000)/400000
    def D(r):
        return np.mean(r**2)*np.mean(r**6)/np.mean(r**4)**2
    def ramp(t):
        w=np.clip((.0051-np.minimum(t,1-t))/.0002,0,1)
        return 2*w+(1-w)*(.25+.75*np.clip((.5001-t)/.0002,0,1))
    left,right=ramp(t),ramp(1-t)
    for j in (1,2):
        test("smoothed reflection sign",D(((left**j+right**j)/2)**(1/j))>2>D(left))
    for u in (3,6,10):
        p=1/(1+u**4)
        r=1+(u-1)*np.clip((p*1.05-2*np.minimum(t,1-t))/(p*.1),0,1)
        test("continuous axial blowup sample",D(r)-1>.8*(u*u-1)**2/(4*u*u))
    for d in (2,5):
        # 2d disjoint congruent sectors in signed coordinate directions.
        M=lambda k:Rat(1,3)*Rat(2)**k
        test("null rays attain both floors",
             M(d)*M(d+4)==M(d+2)**2 and M(d)*M(d+2)==M(d+1)**2)


def hull(points):
    """Strict CCW hull; delete collinear breakpoints."""
    pts = sorted(set(points))
    def chain(items):
        out = []
        for x, y in items:
            while len(out) >= 2:
                (a,b),(c,d) = out[-2:]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                out.pop()
            out.append((x,y))
        return out
    return chain(pts)[:-1]+chain(reversed(pts))[:-1]


def edges(poly):
    return zip(poly, poly[1:]+poly[:1])


def polar(poly):
    ans = []
    for (x,y),(u,v) in edges(poly):
        det = x*v-y*u
        if det <= 0:
            raise ValueError("need CCW polygon containing zero in its interior")
        ans.append(((v-y)/det,(x-u)/det))
    return hull(ans)


def steiner(poly):
    points = []
    for x in sorted({x for x,y in poly}):
        heights = [y for a,y in poly if a == x]
        for (a,b),(c,d) in edges(poly):
            if min(a,c) < x < max(a,c):
                heights.append(b+(x-a)*(d-b)/(c-a))
        h = (max(heights)-min(heights))/2
        points.extend(((x,h),(x,-h)))
    return hull(points)


def raw(poly,i,j):
    # Green: integral x^i y^j dA = boundary integral x^(i+1)y^j dy/(i+1).
    return sum((v-y)*sum(Rat(comb(i+1,k)*comb(j,l),(i+1)*(1+k+l))*
                         x**(i+1-k)*y**(j-l)*(u-x)**k*(v-y)**l
                         for k in range(i+2) for l in range(j+1))
               for (x,y),(u,v) in edges(poly))


def triangle(poly,i,j):
    # Independent barycentric integral on each (0,v_k,v_{k+1}).
    # Integral of s^p t^q on the reference simplex: p! q!/(p+q+2)!.
    return sum((x*v-y*u)*sum(
        Rat(comb(i,k)*comb(j,l)*factorial(k+l)*factorial(i+j-k-l),factorial(i+j+2))*
        x**k*y**l*u**(i-k)*v**(j-l)
        for k in range(i+1) for l in range(j+1))
        for (x,y),(u,v) in edges(poly))


def center(poly):
    area = raw(poly,0,0)
    x0,y0 = raw(poly,1,0)/area,raw(poly,0,1)/area
    return [(x-x0,y-y0) for x,y in poly],(x0,y0)


def whitened_S(poly):
    P,mu = center(poly)
    moment = lambda i,j: raw(P,i,j)/raw(P,0,0)
    a,b,c = (moment(2-i,i) for i in range(3))
    coeff = (c,-2*b,a)
    fourth = sum(x*y*moment(4-i-j,i+j)
                 for i,x in enumerate(coeff) for j,y in enumerate(coeff))
    return fourth/(2*(a*c-b*b)**2)-2


def polygons():
    cases = [('square',[(3,-1),(1,3),(-3,1),(-1,-3)],6,-1),
             ('pentagon',[(13,2),(-1,9),(-6,9),(-5,-2),(0,-6)],8,1)]
    result = {}
    for label,points,n,sign in cases:
        K,center0 = center(hull((Rat(x),Rat(y)) for x,y in points))
        A = polar(K)
        B = steiner(A)
        L = polar(B)
        test("centered convex bipolar",len(K)==len(points) and center(K)[1]==(0,0) and polar(A)==K)
        test("active chord centering",A!=B and len(B)==len(L)==n and steiner(B)==B
             and raw(A,0,0)==raw(B,0,0))
        for poly in (K,L):
            test("Green vs triangles through degree four",all(
                raw(poly,i,j)==triangle(poly,i,j) for i in range(5) for j in range(5-i)))
        s,t = whitened_S(K),whitened_S(L)
        test("rational dual Steiner sign",sign*(t-s)>0 and isinstance(t,Rat))
        if sign>0:
            test("octagon enclosures",9253822<10**7*s<9253823 and 9343716<10**7*t<9343717)
        else:
            test("square value and strict gap",s==Rat(4,5) and t<Rat(71,100))
        result[label]=dict(centroid=list(map(str,center0)),polar=[[str(x),str(y)] for x,y in A],
                           centered_chords=[[str(x),str(y)] for x,y in B],
                           output=[[str(x),str(y)] for x,y in L],
                           S=list(map(str,(s,t,t-s))),decimal=list(map(float,(s,t,t-s))))
    metrics['polar_steiner_exact']=result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",
                        help="recompute and compare the complete certificate without writing")
    args=parser.parse_args()
    for group in (symbolic,nc1,simulation,nc2,unrestricted,nc3,angular_controls,polygons):
        before=sum(checks.values())
        group()
        print(group.__name__,sum(checks.values())-before,flush=True)
    result={"status":"PASS","scope":"Analytic diagnostics, exact rational controls and seeded CPU sampling. No formal proof, exhaustive envelope or priority claim.",
            "dps":mp.mp.dps,"python":sys.version.split()[0],"sympy":sp.__version__,"mpmath":mp.__version__,
            "numpy":np.__version__,"scipy":scipy.__version__,
            "cpu":{k:os.environ[k] for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")},
            "inputs":{str(p.relative_to(ROOT)):sha(p) for p in (TEX,PDF,Path(__file__).resolve())},
            "assertions":sum(checks.values()),"groups":len(checks),"checks":checks,"metrics":metrics}
    def encode(v):
        if isinstance(v,mp.mpf) and mp.isfinite(v):
            return mp.nstr(v,50)
        raise TypeError(repr(v))
    data=(json.dumps(result,indent=2,default=encode,allow_nan=False,ensure_ascii=False)+"\n").encode()
    if not args.check:
        OUT.write_bytes(data)
    if OUT.read_bytes()!=data:
        raise AssertionError("certificate bytes differ")
    print("PASS",result["assertions"],"checks in",len(checks),"groups")
    print(OUT,len(data),sha(OUT),repr(data.splitlines()[0]))


if __name__=="__main__":
    main()
