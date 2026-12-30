#!/usr/bin/env python3
"""Single-threaded CPU diagnostics for the accompanying manuscript.

Keep the three relative paths intact. Run with --check for a read-only
byte comparison, or --write to regenerate the certificate. Exact replay
uses the Python and package versions listed in the certificate.
"""
import os
import sys
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import numpy as np
import scipy
from scipy import special as sc
from scipy.optimize import brentq
import hashlib
import json
from pathlib import Path
import sympy as sp
import mpmath as mp

mp.mp.dps = 65
F, lg, log, exp, sqrt = mp.mpf, mp.loggamma, mp.log, mp.exp, mp.sqrt
ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "blind/paper.tex"
OUT = ROOT / "evidence/nonconvex_certificate.json"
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
    for args in [(0,mp.nan,1),(mp.inf,0,1),(0,mp.inf,1),(1,1,mp.nan),(1,1,mp.inf)]:
        try:
            near("invalid reference",*args)
        except AssertionError:
            test("nonfinite rejected",True)
        else:
            raise AssertionError("nonfinite accepted")
    k, v, z, w = sp.symbols("k v z w", positive=True)
    I = v-k-k*sp.log(v/k)
    Dv = I-2*sp.log(v)+(k+2)*sp.log(k+2)-k*sp.log(k)-2
    zero("saddle at the typical window", sp.expand_log(Dv.subs(v,k+2)))
    zero("variance window slope", sp.diff(Dv,v)/sp.diff(I,v)-1+2/(v-k))
    zero("normalization gap slope", sp.diff(2*Dv-I,v)-1+(k+4)/v)
    correction = (1-z**2)/3-(k+2)*w
    zero("tilted density integral", sp.diff(correction,z)-z*correction
         -(z**3/3-z+(k+2)*z*w))


def _digits(x):
    # Parse integers only after opening the guard context in the caller.
    if isinstance(x, int):
        return 1+abs(x).bit_length()*30103//100000
    if not mp.isfinite(F(x)):
        raise ValueError("finite parameter required")
    return max(1, int(mp.floor(mp.log10(max(1, abs(F(x))))))+1)


def _logG(d,a):
    return lg(1+d*a)+lg(1+(d+4)*a)-2*lg(1+(d+2)*a)


def logG(d,a):
    with mp.extradps(2*_digits(d)+_digits(a)+24):
        d,a=F(d),F(a)
        if d<1 or a<0:
            raise ValueError("logG: d >= 1, a >= 0")
        return _logG(d,a)


def D(a):
    with mp.extradps(_digits(a)+24):
        val=F(9)/5*exp(_logG(1,F(a)))
    return +val


def _shell(d,a,extra):
    # Errors in log Gamma must be small ABSOLUTELY. The ball loses
    # another log10(d) digits in the final numerator.
    with mp.extradps(3*_digits(d)+_digits(a)+extra):
        d,a=F(d),F(a)
        if d<2 or d!=mp.floor(d) or a<0:
            raise ValueError("S: integral dimension >= 2, inverse power >= 0")
        q=_logG(d,a)
        return (D(a)-1-d*mp.expm1(q))*exp(-q)


def S(d,a):
    """Relative precision checked at two budgets; supply exact ints/strings
    for huge inputs. Previously rounded inputs cannot regain digits."""
    x,y=_shell(d,a,20),_shell(d,a,44)
    if not (mp.isfinite(x) and mp.isfinite(y) and y>0 and
            abs(x/y-1)<=mp.eps*64):
        raise ArithmeticError("S unresolved at requested precision")
    return +y


def volume_moments():
    for a in map(F,[".25","1.5","2.5"]):
        # Cartesian slices after x=sin(theta)^(2a)
        def area(i,j):
            return mp.quad(lambda t:2*a*mp.sin(t)**(2*a*(i+1)-1)*
                abs(mp.cos(t))**(2*a*(j+1)+1)/(j+1),[0,mp.pi/4,mp.pi/2])
        near("area moments vs S",(area(4,0)+area(2,2))*area(0,0)/area(2,0)**2-2,S(2,a),"1e-26")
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
        midpoint=(1+r)/2
        on=(second>=midpoint*a)&(spacing<=1)
        test("hazard converse positive probability",np.mean(on)>.58 and
             np.all((first-second)[on]<=midpoint/(midpoint-1)) and
             np.all((2*a*np.log(first/second))[on]<=2/(midpoint-1)))
        metrics.setdefault("top_two_MC",[]).append([gamma,r,a,float(np.mean(on)),
              float(np.median(np.exp(-2*scaled/(r-1)))),2**(-2/(r-1))])


def precision_sweep():
    for d,a in ((2,10**80),(13,10**100),(127,10**150)):
        baseline=S(d,a)
        with mp.workdps(245):
            ref=S(d,a)
            near("huge exact shape precision",baseline/ref,1,"1e-60")
            k=lambda j:j*log(j)
            rate=k(5)-2*k(3)-k(d)-k(d+4)+2*k(d+2)
            err=log(ref)-a*rate-log(3*(d+2)/sqrt(5*d*(d+4)))
            near("absolute huge log vs Stirling",err,0,"1e-65")
            metrics.setdefault("huge_log_error",[]).append([d,str(a),log(baseline/ref),err])
    for d in (10**120,10**200):
        near("extreme dimension relative",S(d,F('.5'))*(d+4)/4,1,"1e-58")


def cost_constants(k,eps):
    # w(x)=1+eps*exp(-x), including the geometric case.
    k,eps=F(k),F(eps)
    w=lambda v:1+eps*exp(-v)
    K=lambda t:(k+2*t)*log(k+2*t)-k*log(k)-2*t
    l,n=k+2,k+4
    h=2-k*mp.log1p(2/k)
    c=K(2)-2*K(1)
    return h,c,2/sqrt(l),l*w(k)*w(n)/(sqrt(k*n)*w(l)**2)


def small_jump_limit(alpha, eta):
    """Integral of x^2 on (0,eta] against the stable intensity, if finite."""
    return alpha*eta**(2-alpha)/(2-alpha) if 0 < alpha < 2 else None


def quantile_data(a,d,k=1,eps=0):
    """Gamma diagnostics with w(v)=1+eps*exp(-v); integer dimension.
    small2 is finite; small2lim is unavailable (None) for alpha >= 2.
    Use upper_over_B, not subtraction from a rounded H, for the shift.
    """
    if not (a>=10 and d>=2 and int(d)==d and k>0 and -1<eps<=1):
        raise ValueError("invalid modulated gamma row")
    a,k,eps=map(F,(a,k,eps))
    ld=log(d)
    l=k+2
    h,c,sigma,C=cost_constants(k,eps)
    I=lambda x:x-k-k*log(x/k)
    w=lambda v:1+eps*exp(-v)
    A=lambda v:sqrt(k/(2*mp.pi))*w(v)/((v-k)*w(k))
    rate=1+1/a
    weight=lambda shape:eps*rate**(-shape)
    def prob(shape,y,upper):
        def p(x):
            return (mp.gammainc(shape,x,mp.inf,regularized=True) if upper else
                    mp.gammainc(shape,0,x,regularized=True))
        return (p(y)+weight(shape)*p(y*rate))/(1+weight(shape))
    def moment(t):
        v=(k+2*t)*a
        return exp(lg(v)-lg(k*a))*(1+weight(v))/(1+weight(k*a))
    M=moment(1)
    r=mp.findroot(lambda x:I(x)-ld/a,(k+F('.1'),k+8),solver='anderson')
    if not r>k:
        raise ArithmeticError("upper root required")
    alpha=(r-k)/2
    b=a*r+(log(A(r))-log(a)/2)/(1-k/r)
    for _ in range(20):
        tail=prob(k*a,b,True)
        density=exp((k*a-1)*log(b)-b-lg(k*a))*w(b/a)/(1+weight(k*a))
        if abs(tail*d-1)<F("1e-51"):
            break
        b+=log(tail*d)*tail/density
    else:
        raise ArithmeticError("upper quantile did not converge")
    B=b**(2*a)/(d*M)
    H=prob(l*a,b,False)
    upper_over_B=prob(l*a,b,True)/B
    y=exp((ld+log(M))/(2*a))
    v=y/a
    tau=d*prob(k*a,y,True)
    tau0=A(v)*exp(ld-a*I(v))/sqrt(a)
    saddle=(a*r)**(2*a)/(d*M)*(A(r)/sqrt(a))**(1/alpha)
    z=(ld-h*a)/(sigma*sqrt(a))
    phi=exp(-z*z/2)/sqrt(2*mp.pi)
    Delta=l/2*(log(A(l))-log(a)/2-k*z*z/(2*l))
    H0=mp.ncdf(z)+phi/sqrt(l*a)*(Delta+(1-z*z)/3+l*eps*exp(-l)/w(l))
    # Mean measure and its integrated small-jump moments; the density
    # check is separate from the survival root.
    eta=F(".05")
    cut=b*eta**(1/(2*a))
    small2=d*moment(2)*prob((k+4)*a,cut,False)/b**(4*a)
    return dict(a=a,k=k,eps=eps,b=b,r=r,B=B,H=H,upper_over_B=upper_over_B,z=z,H0=H0,alpha=alpha,
                variance_ratio=(moment(2)/M**2-1)/(C*exp(c*a)),
                h_scale=phi/(sigma*sqrt(a)),B_saddle=saddle,
                tau=tau,tau_saddle=tau0,small2=small2,
                small2lim=small_jump_limit(alpha,eta))


def oscillatory_window():
    """Test both derivative signs at z near zero, outside exponential mixtures.

    For w(v)=1+e sin(v), use the imaginary part of the gamma integral
    at complex rate 1-i/a. This computes the tilted cdf independently
    of the local slope correction being tested.
    """
    k, l = 2, 4
    for e in (F(".4"), F("-.4")):
        w=lambda v: 1+e*mp.sin(v)
        A=sqrt(k/(2*mp.pi))*w(l)/((l-k)*w(k))
        slope=-l*e*mp.cos(l)/w(l)
        errors=[]
        for a in (400,1600):
            rate=1-mp.j/a
            def upper(shape,y):
                tail=lambda u: mp.gammainc(shape,u,mp.inf,regularized=True)
                mass=rate**(-shape)
                return (tail(y)+e*mp.im(mass*tail(rate*y)))/(1+e*mp.im(mass))
            h=2-k*log(F(l)/k)
            d=int(mp.nint(exp(h*a)))
            z=(log(d)-h*a)*sqrt(l)/(2*sqrt(a))
            delta=l/2*(log(A)-log(a)/2-k*z*z/(2*l))
            guess=l*a+sqrt(l*a)*z+delta
            b=mp.findroot(lambda y: log(d*upper(k*a,y)),(guess-1,guess+1))
            near("oscillatory quantile residual",d*upper(k*a,b),1,"1e-46")
            H=1-upper(l*a,b)
            phi=exp(-z*z/2)/sqrt(2*mp.pi)
            empirical=(H-mp.ncdf(z))*sqrt(l*a)/phi-delta-(1-z*z)/3
            errors.append(abs(empirical-slope))
            test("oscillatory derivative sign",errors[-1]<abs(empirical+slope)/5)
            metrics.setdefault("oscillatory_h",[]).append(
                dict(a=a,k=k,eps=e,b=b,H=H,slope_term=slope,observed=empirical))
        test("oscillatory slope convergence", errors[1]<errors[0] and errors[1]<F(".1"))


def windows():
    outside=quantile_data(100, 10**300, 1, 0)
    test("stable small-jump domain",outside["alpha"]>2 and outside["small2lim"] is None
         and mp.isfinite(outside["small2"]) and outside["small2"]>0
         and small_jump_limit(F(2),F(".05")) is None)
    metrics["outside_stable_range"]={key:outside[key] for key in ("alpha","small2","small2lim")}
    oscillatory_window()
    for k,e in [(F(1),F(0)),(F("1.5"),F(".6")),(F(1),F("-.6"))]:
        h,c,sig,C=cost_constants(k,e)
        for window in ("h","c"):
            for offset in (-1,0,1):
                rows=[]
                for a in (80,320,1280):
                    ld=h*a+sig*sqrt(a)*offset if window=="h" else c*a-offset
                    d=int(mp.nint(exp(ld)))
                    row=quantile_data(a,d,k,e)
                    with mp.workdps(115):
                        refined=quantile_data(a,d,k,e)
                        test("positive tilted survival ratio", row["upper_over_B"]>0 and
                             refined["upper_over_B"]>0)
                        for name in ("B","H","upper_over_B","tau","small2"):
                            near("window refinement "+name,row[name]/refined[name],1,"1e-46")
                        # Keep H itself resolvable on the smallest certified B scale.
                        row["H"]=refined["H"]
                        near("refined tilted mass closure",(1-row["H"])/refined["B"],
                             refined["upper_over_B"],"1e-46")
                    if not e:
                        # Exact integer shape: finite Poisson series, not a cdf call.
                        b=row["b"]
                        s=t=F(1)
                        for j in range(1,a):
                            t*=b/j
                            s+=t
                        near("inverse vs independent Erlang survival",d*exp(-b)*s,1,"1e-46")
                        near("second moment correction",a*(row["variance_ratio"]-1),F(2)/45,".0001")
                    else:
                        test("nonconstant modulation prefactor",abs(row["variance_ratio"]-1)<1/a)
                    test("local tail prefactor",abs(row["tau"]/row["tau_saddle"]-1)<3/a)
                    test("powered quantile saddle",abs(row["B"]/row["B_saddle"]-1)<3*log(a)**2/a)
                    if window=="h":
                        test("tilted Edgeworth remainder",abs(row["H"]-row["H0"])<log(a)**2/a)
                        test("Gaussian fluctuation scale",abs(row["B"]/row["h_scale"]-1)<2*log(a)/sqrt(a))
                    rows.append(row)
                last=rows[-1]
                test("finite small jump second moment",abs(last["small2"]/last["small2lim"]-1)<F(".08"))
                if window=="h":
                    test("critical log displacement",
                         abs(last["H"]-last["H0"])<abs(last["H"]-mp.ncdf(last["z"]))/10)
                    test("critical rare tail",abs(last["tau"]/last["h_scale"]-1)<F(".09"))
                else:
                    near("stable c centering shift",last["upper_over_B"],
                         last["alpha"]/(last["alpha"]-1),".01")
                    test("stable c noise much smaller than mean",
                         1<last["alpha"]<2 and last["B"]<F("1e-10") and
                         last["tau"]<last["B"] and last["H"]>F(".99"))
                metrics.setdefault("windows",[]).append([window,offset,rows])


def verify_centers(groups):
    """Reparse disk values. Compare shifts in B units, never relative to H."""
    with mp.workdps(115):
        for (window,offset,stored),(kind,u,computed) in zip(groups,metrics["windows"],strict=True):
            if (window,offset)!=(kind,u):
                raise AssertionError("window order changed")
            for row,ref in zip(stored,computed,strict=True):
                ratio=F(row["upper_over_B"])
                reconstructed=(1-F(row["H"]))/F(row["B"])
                if not (ratio>0 and abs(ratio/ref["upper_over_B"]-1)<F("1e-46")
                        and abs(reconstructed/ratio-1)<F("1e-46")):
                    raise AssertionError(("unresolved serialized shift",window,offset,row["a"]))


def compensated_exponent(a,d,b):
    """Truncated compensated Levy integral, not a simulated variance.
    Work in log jump units so that very small coordinates are represented."""
    from scipy.integrate import quad
    from math import exp as ex, expm1
    scale=float(exp(a*log(b)-b-lg(a)+log(d))/(2*a))
    b=float(b)
    def integrand(t):
        x=ex(t)
        if t>0:
            kernel=expm1(-x)
        elif t<-5:
            kernel=x*x*(.5+x*(-1/6+x*(1/24+x*(-1/120+x/720))))
        else:
            kernel=expm1(-x)+x
        return kernel*scale*ex(t/2-b*expm1(t/(2*a)))
    return sum(quad(integrand,x,y,epsabs=1e-11,epsrel=1e-11)[0]
               for x,y in [(-96,-5),(-5,0),(0,30)])


def fluctuation_checks():
    # The limiting compensated exponent at unit Laplace argument is
    # alpha/(1-alpha)-Gamma(1-alpha), extended by Euler-1 at one.
    h,c,sigma,_=cost_constants(1,0)
    for speed in (h,c):
        r=mp.findroot(lambda t:t-1-log(t)-speed,3)
        alpha=(r-1)/2
        target=mp.euler-1 if speed==h else alpha/(1-alpha)-mp.gamma(1-alpha)
        diag=[]
        for a in (80,320,1280):
            d=int(mp.nint(exp(speed*a)))
            row=quantile_data(a,d)
            number=compensated_exponent(a,d,row["b"])
            diag.append([a,number,target])
            if speed==c:
                # Diagonal tilt at c: exact centered marked log-energy cdf.
                mu=a*(2*log(5)-3*log(3)+2)-log(d)
                lnM=lg(3*a)-lg(a)
                for x in (-1,0,1):
                    y=exp((mu+2*sqrt(F(a)/5)*x+log(d)+lnM)/(2*a))
                    mass=mp.gammainc(5*a,0,y,regularized=True)
                    test("variance tilt normal coordinates",abs(mass-mp.ncdf(x))<1/sqrt(a))
        errors=[abs(v-w) for _,v,w in diag]
        test("compensated Laplace convergence",errors[2]<errors[1]<errors[0] and errors[2]<F(".04"))
        metrics.setdefault("compensated_Laplace_cutoffs_minus96_30",[]).append(diag)


def area_weight(t,a):
    """Density relative to cone, up to its normalizer, in simplex coordinates."""
    return sqrt(mp.fsum(x**(-2*(a-1)) for x in t))


def area_log_ratio(y,a):
    # Area relative to the one-exponential proposal; rows are gamma samples.
    z=(1-a)*np.log(y)
    return .5*sc.logsumexp(2*z,axis=1)-sc.logsumexp(z,axis=1)


def area_checks():
    for a in (2,4,12):
        # Quadrant arc length vs weighted beta simplex. Symmetry lets us
        # integrate away from the singular endpoint at 1.
        def arc(t):
            return a*sqrt(t**(2*a-2)+(1-t)**(2*a-2))
        def area(t):
            return area_weight((t,1-t),a)*(t*(1-t))**(a-1)
        for j in (0,1,2):
            def integral(g):
                return mp.quad(lambda t:g(t)*(t**(2*a)+(1-t)**(2*a))**j,[0,F('.5')])
            near("arc vs tilted moment",integral(area)*a/integral(arc),1)
    for d in (80,240,720):
        a=F(d)**2
        def logfactor(t):
            return lg(t)+lg(t+4*a)-2*lg(t+2*a)
        u=logfactor(d*a)-logfactor((d-1)*a+1)
        test("fine variance split",abs(u+4)<24/F(d))
        metrics.setdefault("log_area_cone_G_ratio",[]).append([d,u])
    # Density comparison in a joint regime where a plain exponential
    # replacement fails: d*F_a(1) is large. Integrate against min law.
    for a in (12,24):
        d=10**(2*a)
        def survival(t):
            return (d-1)*mp.log1p(-mp.gammainc(a,0,t,regularized=True))
        def expectation(g):
            return mp.quad(lambda t:exp(-t+survival(t))*g(t),[0,F(".01"),F(".1"),1])
        J=expectation(lambda t:1)
        # Omitted tail is <= survival(1) exponentiated for bounded integrands.
        loss=expectation(lambda t:-mp.expm1(survival(t)))
        test("minimum conditioning vs total variation",exp(survival(1))<F("1e-50") and
             0<loss/J<2/F(a) and J<F(".2"))
        metrics.setdefault("min_tilt_quadrature",[]).append([a,d,J,loss/J])
    # Ordinary vs L1 proposal corrected to L2; test the lower order statistic
    # and the upper order statistic separately. No estimate of fourth moments.
    seed,d,count=743902,2048,2048
    rng=np.random.default_rng(seed)
    for gamma in (2.1,1.16,2-np.log(3),.4,.04):
        a=np.log(d)/gamma
        top=[]; minima=[]; weights=[]
        for _ in range(count//32):
            y=rng.gamma(a,size=(32,d))
            def observables():
                low=d*sc.gammainc(a,d*a*y.min(axis=1)/y.sum(axis=1))
                z=2*a*np.log(y)
                return low,np.exp(z.max(axis=1)-sc.logsumexp(z,axis=1))
            l,t=observables()
            y[:,0]=rng.exponential(size=32)
            k,v=observables()
            weights.extend(np.exp(area_log_ratio(y,a)))
            top.extend(zip(t,v))
            minima.extend(zip(l,k))
        c,s=np.array(top).T
        l,m=np.array(minima).T
        w=np.array(weights)
        test("proposal norm bounds",np.all((w>=1/np.sqrt(d))&(w<=1+1e-13)))
        low=np.mean(l<.1),np.average(m<.1,weights=w)
        test("coordinate separation diagnostic",low[1]>low[0]+.05)
        stats=np.mean(c),np.average(s,weights=w)
        test("upper share diagnostic",abs(stats[0]-stats[1])<.04)
        metrics.setdefault("area_MC",[]).append(dict(d=d,N=count,seed=seed,gamma=gamma,
            ESS=w.sum()**2/(w@w),mean_top=stats,minimum_event=low))


def energy_shares(y,a):
    z=2*a*np.log(y)
    return np.exp(z-sc.logsumexp(z,axis=-1,keepdims=True))


def group_energy(shares,labels):
    by_label=np.bincount(labels,weights=shares)
    return np.sort(by_label[by_label>0])[::-1]


def leading_rows(shares,labels):
    """Two largest group masses and their within-group collision rates.

    Break ties by label. Empty ranks give zero mass and zero collision.
    """
    shares=np.asarray(shares)
    totals=np.bincount(labels,weights=shares)
    squares=np.bincount(labels,weights=shares**2)
    order=np.argsort(-totals,kind="stable")[:2]
    masses=np.zeros(2)
    marks=np.zeros(2)
    for rank,j in enumerate(order):
        if totals[j]>0:
            masses[rank]=totals[j]
            marks[rank]=squares[j]/totals[j]**2
    return masses,marks


def fragmentation():
    # Finite-paintbox controls and the two-sample collision identity.
    p=energy_shares(np.array([1.,2.,3.,4.]),2)
    grouped=group_energy(p,[0,1,0,2])
    near("label sums vs fourth powers",max(abs(grouped-np.array([256,82,16])/354)),0,"1e-14")
    # Poisson arrival coupling: finite truncation, not a test for infinite tails.
    rng=np.random.default_rng(74180)
    alpha,beta=.2,.45
    delta=alpha/beta
    masses,marks=leading_rows(p,[0,0,0,0])
    test("empty row padded",masses[1]==marks[1]==0 and abs(marks[0]-p@p)<1e-14)
    fine=[]; coarse=[]; same=[]; pairs=[]
    for _ in range(2500):
        def jumps(index):
            w=rng.exponential(size=512).cumsum()**(-1/index)
            return w/w.sum()
        v,c=jumps(beta),jumps(delta)
        labels=rng.choice(len(c),len(v),p=c)
        g=group_energy(v,labels)
        fine.append(v@v);coarse.append(g@g);same.append(c@c)
        masses,marks=leading_rows(v,labels)
        if masses[1]>0:
            pairs.append((masses[0],marks[0],marks[1]))
    obs=np.array([np.mean(fine),np.mean(coarse),np.mean(same)])
    test("two-level Poisson collisions",np.max(abs(obs-[1-beta,1-alpha,1-delta]))<.04)
    test("independent label collision conditioning",
         abs(obs[1]-obs[0]-(1-obs[0])*obs[2])<.015)
    # At finite truncation condition the mark diagnostic on two occupied
    # ranks. Correlations and collisions probe, but do not prove, independence.
    top,first,second=np.asarray(pairs).T
    target=(1-beta)/(1-alpha)  # PD(beta,-alpha), not PD(beta,0)
    corr=np.corrcoef([top,first,second])
    test("occupied pair count",len(pairs)>2000)
    test("within-group PD collisions",max(abs(x.mean()-target) for x in (first,second))<.04)
    test("within-group joint collisions",abs((first*second).mean()-target**2)<.04)
    test("mark dependence diagnostics",np.max(abs(corr-np.eye(3)))<.10)
    metrics["truncated_fragmentation"]=dict(seed=74180,arrivals=512,draws=len(fine),
        alpha=alpha,beta=beta,fine_coarse_label_IPR=obs.tolist(),two_occupied=len(pairs),
        within_IPR_target=target,within_IPR=[first.mean(),second.mean()],
        joint_IPR=(first*second).mean(),correlation_top_first_second=corr.tolist())


def mutations():
    """Compile one edit of a real function per row; the identical witness
    must pass on production and fail by value, never just by an exception."""
    witnesses=[
        (_shell,"mp.expm1(q)","mp.exp(q)",
         lambda f: abs(f(13,F('.5'),20)-F(4)/17)<F("1e-48")),
        (cost_constants,"2-k*mp.log1p","2+k*mp.log1p",
         lambda f: abs(f(1,0)[0]-(2-log(3)))<F("1e-50")),
        (cost_constants,"K(2)-2*K(1)","K(2)-K(1)",
         lambda f: abs(f(1,0)[1]-log(F(3125)/729))<F("1e-50")),
        (quantile_data,"B=b**(2*a)","B=b**a",
         lambda f: F(".01")<f(80,int(exp(80*(2-log(3)))))["B"]<F(".1")),
        (quantile_data,"H=prob(l*a,b,False)","H=prob(k*a,b,False)",
         lambda f: F(".25")<f(80,int(exp(80*(2-log(3)))))["H"]<F(".6")),
        (area_weight,"-2*(a-1)","2*(a-1)",
         lambda f: abs(f((F(1)/4,F(3)/4),2)**2-F(160)/9)<F("1e-50")),
        (area_log_ratio,".5*sc.logsumexp","1.*sc.logsumexp",
         lambda f: abs(np.exp(f(np.ones((1,4)),3))[0]-.5)<1e-14),
        (energy_shares,"2*a*np.log","a*np.log",
         lambda f: abs(f(np.array([1.,2.]),2)[0]-1/17)<1e-14),
        (group_energy,"weights=shares","weights=None",
         lambda f: np.allclose(f([.2,.3,.5],[0,1,0]),[.7,.3])),
        (quantile_data,"upper_over_B=prob(l*a,b,True)/B","upper_over_B=F(0)",
         lambda f: 3 < f(1280,int(mp.nint(exp(1280*cost_constants(1,0)[1]))))["upper_over_B"] < 4),
        (small_jump_limit,"alpha < 2","alpha != 2",
         lambda f: f(F(3),F(".05")) is None),
        (leading_rows,"totals[j]**2","totals[j]",
         lambda f: np.allclose(f(np.array([.2,.3,.5]),[0,1,0])[1],[29/49,1.])),
    ]
    check_mutations(witnesses)


def check_mutations(witnesses):
    import inspect
    rows=[]
    for function,old,new,witness in witnesses:
        original=inspect.getsource(function)
        if original.count(old)!=1 or not witness(function):
            raise AssertionError(("bad mutation setup",function.__name__,old))
        source=original.replace(old,new)
        namespace=dict(function.__globals__)
        exec(compile(source,"<mutant:"+function.__name__+">","exec"),namespace)
        candidate=namespace[function.__name__]
        test("production mutation killed: "+function.__name__,not witness(candidate))
        rows.append([function.__name__,old,new,hashlib.sha256(source.encode()).hexdigest()])
    metrics["killed_mutations"]=rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true",help="regenerate and verify the certificate")
    mode.add_argument("--check",action="store_true",
                      help="recompute and compare the complete certificate without writing")
    args=parser.parse_args()
    checks.clear()
    metrics.clear()
    for group in (symbolic,volume_moments,precision_sweep,windows,fluctuation_checks,
                  area_checks,fragmentation,simulation,mutations):
        before=sum(checks.values())
        group()
        print(group.__name__,sum(checks.values())-before,flush=True)
    result={"status":"PASS",
            "scope":("Analytic diagnostics and seeded CPU sampling; not a proof. "
                     "upper_over_B is the direct tilted survival divided by B. "
                     "small2lim is null at index >= 2."),
            "dps":mp.mp.dps,"python":sys.version.split()[0],"sympy":sp.__version__,"mpmath":mp.__version__,
            "numpy":np.__version__,"scipy":scipy.__version__,
            "cpu":{k:os.environ[k] for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OPENBLAS_NUM_THREADS","CUDA_VISIBLE_DEVICES")},
            "inputs":{str(p.relative_to(ROOT)):sha(p) for p in (TEX,Path(__file__).resolve())},
            "assertions":sum(checks.values()),"groups":len(checks),"checks":checks,"metrics":metrics}
    def encode(v):
        if isinstance(v,mp.mpf) and mp.isfinite(v):
            return mp.nstr(v,50)
        raise TypeError(repr(v))
    # Give H extra digits without changing the other scalar encodings.
    exported=[[kind,u,[dict(r,H=mp.nstr(r["H"],105)) for r in rows]]
              for kind,u,rows in metrics["windows"]]
    result["metrics"]=dict(metrics,windows=exported)
    data=(json.dumps(result,indent=2,default=encode,allow_nan=False,ensure_ascii=False)+"\n").encode()
    if args.write:
        verify_centers(json.loads(data)["metrics"]["windows"])
        OUT.write_bytes(data)
    actual=OUT.read_bytes()
    if actual!=data:
        raise SystemExit("certificate bytes differ")
    verify_centers(json.loads(actual)["metrics"]["windows"])
    print("PASS",result["assertions"],"checks in",len(checks),"groups")
    print(OUT.relative_to(ROOT),len(data),sha(OUT),repr(data.splitlines()[0]))


if __name__=="__main__":
    main()
