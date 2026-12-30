"""Exact MP bulk identities, direct SVD, activation and scaling controls (CPU)."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(k,'1')
import json, hashlib, sys, warnings, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import quad, IntegrationWarning
from scipy.stats import t as student
import sympy as sy
import math, mpmath as mp
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def haar(rng,m,r):
    q,t=np.linalg.qr(rng.normal(size=(m,r)))
    return q*np.where(np.diag(t)<0,-1.,1.)

def integrate(f,a,b):
    # QUADPACK tests endpoint separation in absolute abscissae. Near
    # pi, map tiny nonempty panels to unit length with the Jacobian inside.
    if 0<b-a<1e-8:
        w=b-a
        return quad(lambda u:w*f(a+w*u),0.,1.,epsabs=3e-14,epsrel=4e-14,limit=300)[0]
    return quad(f,a,b,epsabs=3e-14,epsrel=4e-14,limit=300)[0]
def _angular(t,g,sig,phi,M,integral):
    """Equation (10), reversed. M is math or mpmath; same subtraction in both."""
    if t == 0:
        return 0.
    root=M.sqrt(g)
    gap=(1-g)/(1+root)
    tau=sig*M.sqrt(root)
    d=abs(t-tau)/tau*(1+tau/t)
    D=M.sqrt(4+d*d)
    edge=1+root
    # Away from the transition the scaled positive kernel needs no
    # subtraction. Avoid subtracting two comparable integrals in the tails.
    F0=phi(sig*edge)/(sig*edge) if d<1 else 0
    # q=4 sin^2(v/2)/(d^2+4 sin^2(v/2)).
    # mean(q) = 1-d/D = (4/D^2)/(1+d/D); factor out 4/D^2
    # to keep the residual at unit scale even for weak signals.
    def residual(v):
        z,c=M.sin(v/2),M.cos(v/2)
        s=sig*M.sqrt(gap*gap+4*root*c*c)
        F=phi(s)*c*c/s
        if d<1:
            return (F-F0)*(1 if d==0 else 4*z*z/(d*d+4*z*z))
        return F*(D*z)**2/(d*d+4*z*z)
    # Resolve also the O(d^3) layer remaining after constant subtraction.
    cuts=[0]
    if 0<d<1:
        x=d
        while x<M.pi/2:
            cuts.append(x)
            x*=6
    # The lower singular edge has its own scale, independent of d.
    # Rationalize the gap and deduplicate any cuts rounded onto pi.
    x=gap/M.sqrt(root)
    while 0<x<1:
        cuts.append(M.pi-x)
        x*=6
    if M is mp:
        cuts.extend([M.pi*3/4,M.pi*15/16])
    cuts=sorted(set(cuts+[M.pi]))
    area=integral(residual,cuts)/M.pi
    mean=M.fsum([F0,-F0*(d/D),area]) if d<1 else (2/D)**2*area
    return 2*sig*sig*root*mean

def bulk(theta,g,sig=1.,phi=lambda x:1.):
    def panels(f,x):
        return math.fsum(integrate(f,a,b) for a,b in zip(x,x[1:]))
    # Change units of the integration variable, not the physical response.
    return sig*_angular(theta/sig,g,1.,lambda x:phi(sig*x),math,panels)

def closed(t,sig):
    if not t:return 0.
    z=min(t/sig,sig/t)
    if z<.125:
        # 1-(1/z-z)atan z = sum_{k>=1} (-1)^(k-1) 4k z^(2k)/(4k^2-1)
        q=z*z
        return 2*sig/math.pi*math.fsum((-1)**(k-1)*4*k/(4*k*k-1)*q**k for k in range(1,12))
    return 2*sig/math.pi*(1-(1/z-z)*math.atan(z))

def spike(t,g,sig=1.):
    # Compute the small difference 1-g*(sig/t)^4 before rounding.
    # Integer ratios preserve the actual binary inputs even at adjacent floats.
    atom=0.;y=None
    if t:
        a,b=float(t).as_integer_ratio()
        c,d=float(sig).as_integer_ratio()
        e,f=float(g).as_integer_ratio()
        den=f*(a*d)**4
        num=den-e*(b*c)**4
        if num>0:
            y=math.hypot(t,sig)*(math.hypot(t,sig*math.sqrt(g))/t)
            atom=t*(t/y)*(num/den)
    B=bulk(t,g,sig)
    return dict(theta=t,atom=atom,bulk=B,total=atom+B,y=y)

def population_hard_pairing(atom):
    """At the population outlier, h(y)=theta*A; no observed gate is evaluated."""
    return atom*min(1.,atom)

def transition():
    """Population identities: binary64 error vs independent totals/overlaps, then direct MP secants.
    Reference totals: negative-axis transform (polar and ridge), Laurent
    moments (linear and edge-zero cubic). No reciprocal values are used.
    """
    with mp.workdps(55):
        return _transition()

def _transition():
    offsets=['1e-12','1e-9','1e-6','1e-4','1e-2']
    rows=[];slopes=[];tiny=[]
    nodes,weights=mp.gauss_quadrature(44,'legendre')
    GL=list(zip(nodes,weights))
    def panels(f,x):
        return mp.fsum((b-a)/2*w*f((a+b+(b-a)*z)/2)
                       for a,b in zip(x,x[1:]) for z,w in GL)
    for z in (1e-12,1e-9,1e-6,1e-4,.01):
        u=mp.mpf(z)
        ref=2/mp.pi*(1-(1/u-u)*mp.atan(u))
        rel=float(abs(closed(z,1)/ref-1))
        assert rel<1e-15
        tiny.append(dict(z=z,closed=closed(z,1),relative=rel))
    for gamma in (.25,.5,1.):
        g=mp.mpf(gamma);tau=mp.sqrt(mp.sqrt(g));edge=1+mp.sqrt(g)
        # Atom from the product of left/right overlap formulas.
        def reference(t,kind,phi):
            p=t*t
            if kind in ('polar','soft','negative'):
                def kernel(x):
                    u=x*x+int(kind=='soft')
                    a=u+1+g
                    return 2/(a+mp.sqrt(a*a-4*g)+2*p)
                total=2*p/mp.pi*mp.quad(kernel,[0,1,mp.inf])
                if kind=='negative':total=-total
            elif kind=='linear':total=p
            elif kind=='edge-zero':total=p*(p-2*mp.sqrt(g))
            else:total=mp.mpf(0)
            a=mp.mpf(0)
            if t>tau:
                y=mp.sqrt((p+1)*(p+g)/p)
                u=t*(1-g/p**2)/mp.sqrt((1+g/p)*(1+1/p))
                if kind=='hard':
                    a=u*mp.sqrt((y*y-edge**2)*(y*y-(1-mp.sqrt(g))**2))/y
                    total=a
                else:a=u*phi(y,mp,edge)
            return total-a,a,total
        for kind,phi in [
            ('polar',lambda s,M,e:1),('soft',lambda s,M,e:s/M.sqrt(1+s*s)),
            ('linear',lambda s,M,e:s),('edge-zero',lambda s,M,e:s*(s*s-e*e)),
            ('negative',lambda s,M,e:-1),('hard',lambda s,M,e:0)]:
            c=2*tau*phi(edge,mp,edge)/edge
            def evaluate(t,M,G,T,E):
                f=lambda s:phi(s,M,E)
                if M is math:
                    sp=spike(t,G)
                    B=sp['bulk'] if kind=='polar' else bulk(t,G,phi=f)
                    u=sp['atom'];y=sp['y']
                else:
                    B=_angular(t,G,mp.mpf(1),f,mp,panels)
                    y=M.sqrt((t*t+1)*(t*t+G))/t
                    u=(t-T)*(t+T)*(1+(T/t)**2)/y if t>T else 0
                # The rounded y can fall on either side of the computed edge.
                a=population_hard_pairing(u) if kind=='hard' else (u*f(y) if u else 0)
                return B,a,B+a
            t0=float(tau)
            center=evaluate(tau,mp,g,tau,edge)
            for sign in (-1,1):
                sec=[]
                for h0 in offsets:
                    delta=sign*mp.mpf(h0)*tau
                    x=tau+delta
                    t=float(x)
                    val=evaluate(t,math,gamma,t0,float(edge))
                    ref=reference(mp.mpf(t),kind,phi) # exact binary input
                    err=[float(abs(z-v)) for z,v in zip(ref,val)]
                    hi=evaluate(x,mp,g,tau,edge)
                    dq=[(v-v0)/delta for v,v0 in zip(hi,center)]
                    sec.append(dq)
                    rows.append(dict(gamma=gamma,filter=kind,offset=sign*float(h0),theta=t,
                        binary=list(val),abs_error=err,secant=[float(q) for q in dq]))
                    # Direct test of the actual float implementation, allowing
                    # subtraction error O(eps/h) and first-order bias O(h).
                    if kind=='polar' and gamma==1.:
                        rows[-1]['square_error']=float(abs(closed(t,1.)-ref[0]))
                        assert rows[-1]['square_error']<1e-15
                    base=evaluate(t0,math,gamma,t0,float(edge))
                    ds=[(a-b)/(t-t0) for a,b in zip(val,base)]
                    assert max(abs(a-b) for a,b in zip(ds,dq)) < 2e-15/float(h0),(kind,ds,dq)
                    rows[-1]['binary_secant']=ds
                want=[-sign*c,(1+sign)*c,c]
                # Quadratic interpolation of three one-sided secants to h=0.
                steps=list(map(mp.mpf,offsets[:3]))
                def intercept(q):
                    return mp.fsum(v*mp.fprod(b/(b-a) for b in steps if b!=a)
                                   for a,v in zip(steps,q))
                got=[intercept(q) for q in zip(*sec[:3])]
                e=max(abs(a-b) for a,b in zip(want,got))
                row=dict(gamma=gamma,filter=kind,side=sign,c=float(c),
                         derivative=[float(q) for q in got],max_abs=float(e))
                if kind=='hard':
                    coeff=intercept([sec[i][2]/(sign*h*tau) for i,h in enumerate(steps)])
                    expected=16*tau**2/edge**2 if sign>0 else 0
                    row.update(quadratic=float(coeff),quadratic_error=float(abs(coeff-expected)))
                    assert abs(coeff-expected)<mp.mpf('1e-15')
                slopes.append(row)
    maxima=[max(r['abs_error'][i] for r in rows) for i in range(3)]
    worst=max(r['max_abs'] for r in slopes)
    assert max(*maxima,worst)<1e-15,(maxima,worst)
    return dict(order=['bulk','atom','total'],sigma=1,dps=55,offsets=offsets,
        max_abs=maxima,slope_max_abs=worst,small_z=tiny,ladder=rows,slopes=slopes)

def endpoint_checks():
    """Independent negative-axis integral; all references use the actual floats."""
    offsets=[0.,*[s*h for h in (1e-12,1e-9,1e-6,1e-4,1e-2) for s in (-1,1)]]
    pairs=[(.999995,1.),(.999982,20.),(.999999,1.),(.99999,1.)]
    pairs.extend((1.-2.**(-k),1.) for k in (2,4,8,12,16,20,24,28,32,36,40,44,48,52,53))
    rows=[];slopes=[];scales=[]
    with warnings.catch_warnings(), mp.workdps(65):
        warnings.simplefilter('error',IntegrationWarning)
        def probe(g,s,t):
            G,S,T=map(mp.mpf,(g,s,t))
            r=mp.sqrt(G)
            a=S**2*(1-r)**2;b=S**2*(1+r)**2;p=T*T
            def kernel(u):
                return 1/(u*u+(a+b)/2+mp.sqrt((u*u+a)*(u*u+b))+2*p)
            total=4*p/mp.pi*mp.quad(kernel,[0,mp.sqrt(a),S,mp.inf])
            atom=max(0,p*p-G*S**4)/mp.sqrt(p*(p+S*S)*(p+G*S*S))
            obs=spike(t,g,s)
            err={}
            for k,z in [('bulk',total-atom),('atom',atom),('total',total)]:
                if not z:
                    assert obs[k]==0
                else:
                    err[k]=float(abs(obs[k]/z-1))
            rows.append(dict(gamma=g,sigma=s,theta=t,relative=err))
            return obs
        for g,s in pairs:
            c=s*g**.25
            for h in offsets:
                t=c*(1+h)
                obs=probe(g,s,t)
                if h==0:
                    center=obs['total']
                elif abs(h)==1e-12:
                    slope=(obs['total']-center)/(t-c)
                    assert abs(slope-2*g**.25/(1+math.sqrt(g)))<.002
                    slopes.append([g,s,h,slope])
        for t in (.001,1000.):
            probe(.01,1.,t)
        for g in (.01,.5,.999982,.999995,.999999,1.):
            for ratio in (.7,1.,1.000000000001,1.3):
                t=g**.25*ratio
                # Scale both the spectrum and the response's ridge.
                def pair(s):
                    return (spike(t*s,g,s)['total']/s,
                            bulk(t*s,g,s,lambda x:x/math.hypot(s,x))/s)
                ref=pair(1.)
                for s in (2.**-300,.73,20.,2.**300):
                    scales.append(max(abs(x/y-1) for x,y in zip(pair(s),ref)))
    worst={k:max(x['relative'].get(k,0.) for x in rows) for k in ('bulk','atom','total')}
    assert max(*worst.values(),*scales)<1e-15,(worst,max(scales))
    return dict(dps=65,probes=rows,max_relative=worst,secants=slopes,
                scale_checks=len(scales),scale_relative=max(scales),integration_warnings=0)

def algebra():
    u,x,c,r=sy.symbols('u x c r',positive=True)
    d=1/u-u
    K=lambda z:z/(1+2*z*c+z*z)
    check={'duality':K(r)-K(1/r),
           'square_primitive':sy.diff(x-d/2*sy.atan(2*x/d),x)-4*x**2/(d*d+4*x*x),
           'double_angle':sy.tan(2*sy.atan(u)).expand(trig=True)-2/d,
           'soft_stationarity':x-(x/sy.sqrt(1+x*x))/sy.sqrt(1-(x/sy.sqrt(1+x*x))**2),
           'MP_residue':((x*x+1)*(x*x+r)/x**2-1-r)**2-4*r-(x*x-r/x**2)**2}
    for k,v in check.items():assert sy.simplify(v)==0,k
    res=[]
    for g in [.01,.1,.25,.5,.8,1.]:
        for sig in [.4,1.,1.7]:
            tau=sig*g**.25
            for ratio in [.15,.4,.72,.97,1.,1.03,1.4,2.,4.]:
                t=tau*ratio;sp=spike(t,g,sig);b=sp['bulk']
                dual=bulk(sig*(math.sqrt(g)/(t/sig)),g,sig)
                first=bulk(t,g,sig,lambda s:s)+sp['atom']*(sp['y'] or 0)
                # Direct negative-axis resolvent, no atom identification.
                def kernel(z):
                    a=z*z+sig*sig*(1+g)
                    return 2/(a+np.sqrt((z*z+sig**2*(1-np.sqrt(g))**2)*(z*z+sig**2*(1+np.sqrt(g))**2))+2*t*t)
                total=2*t*t/np.pi*integrate(kernel,0,np.inf)
                res.append(dict(gamma=g,sigma=sig,ratio=ratio,B=b,dual=abs(b-dual),
                    square=abs(b-closed(t,sig)) if g==1 else None,
                    first=abs(first-t*t),axis=abs(total-sp['total'])))
    errors={k:max(h[k] for h in res if h[k]!=None) for k in ('dual','square','first','axis')}
    assert max(errors['dual'],errors['square'])<1.e-13 and max(errors.values())<1.e-11,errors
    rng=np.random.default_rng(119)
    uv=np.array([[haar(rng,m,3)[0,0] for m in (64,128)] for _ in range(4096)])
    a=uv[:,0]*uv[:,1];se=a.std(ddof=1)/np.sqrt(len(a))
    assert abs(a.mean())<5*se
    return dict(symbolic={k:'0' for k in check},max_abs=errors,comparisons=res,
                haar=dict(seed=119,n=len(a),negative=(uv[:,0]<0).mean(),product=a.mean(),se=se))

def rms(x,m):
    peak=float(np.max(np.abs(x)))
    return peak*(np.linalg.norm(x/peak)/np.sqrt(m)) if peak else 0.

def h(s,g,scale=1.):
    """Observed gate: strict > rounded hi. A tie is inactive, even if exact s_+ differs."""
    s=np.asarray(s,dtype=float)
    if scale==0:return s[()] if not s.ndim else s.copy()
    hi,lo=scale*(1+np.sqrt(g)),scale*(1-np.sqrt(g))
    active=s>hi
    x=s[active]
    out=np.zeros_like(s)
    out[active]=x*np.sqrt(((x-hi)/x)*(1+hi/x)*((x-lo)/x)*(1+lo/x))
    return out[()] if not s.ndim else out
def b8(s):
    """Schatten-8 norm by scaling; s contains nonnegative singular values."""
    s=np.asarray(s,dtype=float)
    peak=s.max(initial=0.)
    return peak*np.sum((s/peak)**8)**.125 if peak else 0.

def old(s,g):
    s=np.asarray(s,dtype=float)
    norm=b8(s)
    if not norm or norm<=1+np.sqrt(g):
        return np.zeros_like(s)
    x=s/norm
    w=np.clip(2*(1+np.sqrt(g))/norm-.5,0,1)
    return min(1.,h(norm,g))*((1-w)*(35*x**3-42*x**5+15*x**7)/8+w*(7*x**5-5*x**7)/2)
def power_index(m):return 2**int(np.ceil(np.log2(max(1.,np.log(m)))))
def polysoft(G,K=16):
    """No spectral decomposition. Scale by rms, bound normalized top using trace powers."""
    if len(G)>G.shape[1]:return polysoft(G.T,K).T
    m=len(G);a=rms(G,m)
    if a==0:return G.copy()
    X=G/a;C=X@X.T;D=C;p=power_index(m)
    for _ in range(p.bit_length()-1):D=D@D
    R=np.trace(D)**(1/p);I=np.eye(m);Z=(R*I-C)/(1+R)
    H=I
    for j in range(K,0,-1):H=I+(1-.5/j)*(Z@H)
    return (H@X)/np.sqrt(1+R)
def scalar(x,K):
    p=power_index(len(x));R=np.sum(x**(2*p))**(1/p)
    q=(R-x*x)/(1+R);v=1.
    for j in range(K,0,-1):v=1.+(1.-.5/j)*q*v
    return x*v/np.sqrt(1+R)
def rational(x,N=8):
    # Midpoint quadrature of (2/pi) integral of x/(1+x² cos² t).
    t=(np.arange(N)+.5)*np.pi/(2*N)
    return np.mean(x[:,None]/(1+x[:,None]**2*np.cos(t)**2),axis=1)
def row(m,n,ts,law,seed,scaling=False):
    rg=np.random.default_rng(seed);g=m/n;r=len(ts);theta=np.asarray(ts)
    U=haar(rg,m,r);V=haar(rg,n,r)
    z=rg.normal(size=(m,n)) if law=='normal' else (rg.choice([-1.,1.],size=(m,n)) if law=='sign'
        else rg.standard_t(5,size=(m,n))*np.sqrt(.6))
    G=(U*theta)@V.T+z/np.sqrt(n)
    L,s,R=np.linalg.svd(G,full_matrices=False)
    a=theta@((U.T@L)*(V.T@R.T))
    k=int(np.sum(theta>g**.25));e=1+np.sqrt(g)
    f=h(s,g);cap=np.minimum(f,1.);est=rms(s,m)
    z=dict(seed=seed,bulk=a[k:].sum(),total=a.sum(),atom=a[:k].sum(),
        k_hat=int(np.sum(s>e)),s_next=s[k],cap_energy=cap@cap,bulk_leak=cap[k:]@cap[k:],
        false_saturation=int(np.sum(cap[k:]==1)),scale=est,clean_signal_energy=theta@theta)
    if scaling:
        x=s/est;soft=x/np.hypot(1,x);q=scalar(x,16)
        plug=np.minimum(1.,h(s,g,est))*(np.arange(m)<r)
        weights={'RawGradient':s,'Muon':np.ones_like(s),'GD':f,'Hard-OptPolar':cap,
                 'HardGuard':plug,'SoftPolar':soft,'Poly-SoftPolar':q,'Poly7':old(s,g)}
        z['B8']=b8(s);z['scores']={}
        for key,w in weights.items():
            A=a@w;B=w@w;z['scores'][key]=[A,B,w.max(),A-.5*B]
        z['approx']={}
        for key,w in [('d7',scalar(x,3)),('d15',scalar(x,7)),('d33',q),('d65',scalar(x,32)),('rational8',rational(x))]:
            z['approx'][key]=dict(rel=np.linalg.norm(w-soft)/np.linalg.norm(soft),cos=w@soft/(np.linalg.norm(w)*np.linalg.norm(soft)),maximum=w.max())
        if seed[-1]==0:
            P=polysoft(G)
            err=np.linalg.norm(P-(L*q)@R)/np.linalg.norm(P)
            assert err<1e-11
            z['matrix_check']=dict(rel=err)
    return z
def summary(rows):
    out={}
    for key in ('total','atom','bulk','bulk_leak','cap_energy','k_hat'):
        x=np.array([v[key] for v in rows]);out[key]=[x.mean(),x.std(ddof=1)/np.sqrt(len(x))]
    out['any_leak']=int(sum(v['bulk_leak']>0 for v in rows))
    out['any_saturation']=sum(v['false_saturation']>0 for v in rows)
    out['max_leak']=max(v['bulk_leak'] for v in rows)
    if 'scores' not in rows[0]:return out
    out['directions']={}
    for k in rows[0]['scores']:
        a,b,w,y=np.array([v['scores'][k] for v in rows]).T
        def fit(x,z):return max(0.,x.mean())/z.mean() if z.mean()>0 else 0.
        eta=fit(a,b);j=len(a)//2;et=fit(a[:j],b[:j]);step=np.minimum(et,1/np.maximum(w[j:],1.e-100))
        out['directions'][k]=dict(A=a.mean(),B=b.mean(),eta=eta,Q=eta**2*b.mean(),fixed=y.mean(),
            active=int((b>0).sum()),eta_train=et,held_free=(et*a[j:]-.5*et*et*b[j:]).mean(),
            held_step_cap=(step*a[j:]-.5*step**2*b[j:]).mean(),cap_violations=int((et*w[j:]>1).sum()))
    return out
def main(path=None):
    warnings.filterwarnings('error',category=IntegrationWarning)
    data=dict(source_sha256=sha(__file__),python=sys.version.split()[0],numpy=np.__version__,
              scipy=scipy.__version__,sympy=sy.__version__,cpu=platform.machine(),mpmath=mp.__version__,algebra=algebra(),transition=transition(),endpoints=endpoint_checks(),groups=[],
              protocol='Direct SVD. r true rank; k true separated count; k_hat observed crossings. sigma=L=1. Muon = exact polar of one fresh noisy input, not a trajectory. Scores = [pairing, energy, maximum, gain at 1]. SE of mean, no rare-event Gaussian intervals. Free scale fitted in-sample and on first half for second-half gain. Per-draw step cap on latter. No failed draws omitted.')
    print('endpoints',data['endpoints']['max_relative'],data['endpoints']['scale_relative'])
    print('population-identity ladder',data['transition']['max_abs'],data['transition']['slope_max_abs'])
    print(data['algebra']['max_abs'],data['algebra']['haar'],flush=True)
    def group(tag,m,g,ts,law,N):
        n=round(m/g);i=len(data['groups'])
        pred=[spike(t,g) for t in ts]
        rows=[row(m,n,ts,law,[10672,i,j],tag=='scale') for j in range(N)]
        a=summary(rows);b={k:sum(x[k] for x in pred) for k in ['atom','bulk','total']}
        data['groups'].append(dict(case=tag,m=m,n=n,gamma=g,r=len(ts),k=sum(t>g**.25 for t in ts),
                                   spikes=ts,law=law,limit=b,estimate=a,raw=rows))
        if tag!='sweep':print(i,tag,m,law,'bulk',a['bulk'],'cross',a['any_leak'],'sat',a['any_saturation'],flush=True)
    for m in (64,128,256,512,1024):
        group('scale',m,.5,[2.5,1.35,.55],'normal',24 if m<1024 else 12)
    for m in (64,128,256,512):
        for law in ('normal','t5'):group('null',m,.5,[],law,48)
    for law in ('normal','t5','sign'):
        for g in (.5,1.):
            for ratio in (.625,1.,1.6):
                group('dual',256,g,[ratio*g**.25]*3,law,24)
            group('mixed',256,g,[2.5,1.35,.55],law,24)
    for m in (128,256,512):
        for g in (.25,.5,1.):
            for r in ([1,3,10] if m!=512 else [10]):
                for ratio in (.65,.97,1.,1.03,1.6):
                    group('sweep',m,g,[ratio*g**.25]*r,'normal',12)
            print('sweep',m,g,flush=True)
    if path is None:path=Path('replay.json')
    path.write_text(json.dumps(data,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
    b=path.read_bytes();print(path,len(b),sha(path),b.splitlines()[0],len(json.loads(b)['groups']))
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,help='standalone replay (default: replay.json)')
    main(cli.parse_args().output)
