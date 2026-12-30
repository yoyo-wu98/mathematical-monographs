#!/usr/bin/env python3
"""Fixed-input falsification screens and independent finite algebra checks."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "COPYFILE_DISABLE"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import itertools as it
import json
import math
import platform
from fractions import Fraction as F
from pathlib import Path
import mpmath as mp
import numpy as np
import scipy
from scipy.spatial import ConvexHull
import sympy as sp

DIMS = (3, 4, 5, 7, 10, 20)
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "evidence/symmetric_thinshell_certificate.json"
mp.mp.dps = 65

def C(d):
    return F(d*d+5*d+10, (d+3)*(d+4))

def simplex4(G):
    # Fourth moment numerator of the sum of independent Exp(1) vertex vectors.
    r, a = G.sum(-1), G.diagonal(axis1=-2, axis2=-1)
    return ((r.sum(-1)+a.sum(-1))**2 + (4*r*r+8*a*r+6*a*a).sum(-1)
            + 2*(G*G).sum((-2,-1)))

def poly(p):
    # Central symmetry only. Cone over Qhull's triangulated boundary.
    d = p.shape[1]
    v = p[ConvexHull(p).simplices]
    w = abs(np.linalg.det(v))
    w /= w.sum()
    s = v.sum(1)
    M = (s.T*w)@s + np.einsum("n,nki,nkj->ij", w, v, v)
    G = v@np.linalg.inv(M)@v.transpose(0,2,1)
    return float(w@simplex4(G)*(d+1)*(d+2)/(d*(d+3)*(d+4))-d)

def zonotope(v, c):
    # Project [-1,1]^m along generators v; expose upper tiles by heights c.
    m,d = v.shape
    tiles = []
    for ids in it.combinations(range(m),d):
        a = v[list(ids)]
        u = c-v@np.linalg.solve(a,c[list(ids)])
        u[list(ids)] = 0
        assert (abs(u)>1.e-10).sum()==m-d
        tiles.append((abs(np.linalg.det(a)),np.sign(u)@v,a))
    w = np.array([t[0] for t in tiles])
    w /= w.sum()
    H = np.linalg.inv(sum(z*(np.outer(x,x)+a.T@a/3)
                          for z,(_,x,a) in zip(w,tiles)))
    ans = 0.
    for z,(_,x,a) in zip(w,tiles):
        G = a@H@a.T
        ans += z*((x@H@x+G.trace()/3)**2+4/3*((a@H@x)**2).sum()
                  +2/9*(G*G).sum()-2/15*(G.diagonal()**2).sum())
    return ans/d-d

def exchange(d, gram):
    # One permutation/sign chamber, vertices rows of a triangular matrix.
    ratio = simplex4(gram)/(gram.sum()+gram.trace())**2
    return d*ratio*(d+1)*(d+2)/((d+3)*(d+4))-d

def shift(d, t):
    # Pair mode. In sum/difference coordinates the widths are 1+-t-r.
    n = d-2
    def raw(i,j,k):
        return sum((-1)**(a+b)*math.comb(i,a)*math.comb(j,b)
                   *(1+t)**(i-a)*(1-t)**(j-b)*(1-t)**(n+k+a+b)/(n+k+a+b)
                   for a in range(i+1) for b in range(j+1))
    V = raw(1,1,0)
    def moment(i,j,k):
        return raw(i+1,j+1,k)/V/((i+1)*(j+1))
    u,v,r = moment(2,0,0),moment(0,2,0),moment(0,0,2)
    L = (moment(4,0,0)/u**2+moment(0,4,0)/v**2+2*moment(2,2,0)/(u*v)
         +2*n*(moment(2,0,2)/u+moment(0,2,2)/v)/r
         +n*n*moment(0,0,4)/r**2*F((n+1)*(n+5),(n+2)*(n+3)))
    return L/d-d

def section(d):
    # sum x_i=0 in B_1^(d+1), sum of positive coordinates = half radius
    n = d+1
    mass = s = ss = F(0)
    def q(k):
        return F(2,k+1)
    def qq(k):
        return F(4*(k+5),(k+1)*(k+2)*(k+3))
    for k in range(1,n):
        l = n-k
        w = F(math.comb(n,k),math.factorial(k-1)*math.factorial(l-1))
        mass += w
        s += w*(q(k)+q(l))
        ss += w*(qq(k)+qq(l)+2*q(k)*q(l))
    return F((d+2)**2,d+4)*ss*mass/s**2-d

def intersection_body(d,e):
    # Equatorial average of 1+e*u_1^2; exact beta moments on the sphere.
    def M(k,j):
        return sum(math.comb(j,l)*(e/(d-1))**l
                   *F(math.prod(range(1,2*k,2))*math.prod(range(d-1,d-1+2*l,2)),
                      math.prod(range(d,d+2*(k+l),2))) for l in range(j+1))
    V = M(0,d)
    a = F(d,d+2)*M(1,d+2)/V
    b = F(d,d+2)*(M(0,d+2)-M(1,d+2))/V/(d-1)
    return sum(math.comb(2,k)*(1/a-1/b)**k*(1/b)**(2-k)*M(k,d+4)
               for k in range(3))/V/(d+4)-d

def radial(d,rng):
    # i.i.d. cone directions; only use for fully signed-permutation invariant bodies.
    # Importance correction: rho(K)^d/rho(proposal)^d.
    out = {}
    def measure(name,L,w):
        q = L*L
        s = w.mean()*(w*q*q).mean()/(w*q).mean()**2
        out.setdefault(name,[]).append((d+2)**2/(d+4)*s-d)
    for _ in range(6):
        x = rng.exponential(size=(8192,d))
        x /= x.sum(1,keepdims=True)
        norm = np.linalg.norm(x,axis=1)
        u = x/norm[:,None]
        for a in (.25,1.,4.):
            L = 2*norm/(1+np.sqrt(1+4*a*norm**2))
            measure("Orlicz_l1_plus_a_l2sq_"+str(a),L,(L/norm)**d)
        for a in (1.06,1.25,1.5):
            L = np.minimum(norm,a/math.sqrt(d))
            measure("B1_intersect_aB2/sqrtd_"+str(a),L,(L/norm)**d)
        # Maximize u.w subject to |w|_infty<=1, |w|_2<=1/r.
        for a in (1.05,1.28,1.56):
            r = a/math.sqrt(d)
            if a>1.35:
                u = abs(rng.standard_normal(size=x.shape))
                u /= np.linalg.norm(u,axis=1)[:,None]
            v = -np.sort(-u,axis=1)
            sq = np.cumsum((v*v)[:,::-1],axis=1)[:,::-1]
            pre = v.cumsum(1)-v
            b = 1/r**2-np.arange(d)
            k = (sq<v*v*b).sum(1)
            # Once the scale drops below saturation, it cannot rise again:
            # sum_{j>=k} (v_j/v_k)^2 + k is nondecreasing.
            rows = np.arange(len(k))
            L = 1/(pre[rows,k]+np.sqrt(sq[rows,k]*b[k]))
            measure("conv_B1_aB2/sqrtd_"+str(a),L,(L/norm if a<1.35 else L)**d)
    return {k:{"mean":round(float(np.mean(v)),7),
               "range_of_batch_estimates":[round(float(f(v)),7) for f in (min,max)]}
            for k,v in out.items()}

def retest_hull(d):
    # A fresh independent stream. Integrate B1 exactly, sample only added shells.
    rng = np.random.Generator(np.random.PCG64(601700+d))
    estimates = []
    for _ in range(16):
        y = rng.exponential(size=(8192,d))
        y /= y.sum(1,keepdims=True)
        q = (y*y).sum(1)
        v = -np.sort(-y,axis=1)
        b = d/1.05**2-np.arange(d)
        tail = (v[:,::-1]**2).cumsum(1)[:,::-1]
        k = (tail<v*v*b).sum(1)
        i = np.arange(len(y))
        scale = 1/((v.cumsum(1)-v)[i,k]+np.sqrt(b[k]*tail[i,k]))
        assert scale.min()>=1-1e-12
        m0 = 1+(scale**d-1).mean()
        m2 = 2/(d+1)+((scale**(d+2)-1)*q).mean()
        m4 = 4*(d+5)/((d+1)*(d+2)*(d+3))+((scale**(d+4)-1)*q*q).mean()
        estimates.append(round(float((d+2)**2/(d+4)*m4*m0/m2**2-d),9))
    return {"a":1.05,"seed":601700+d,"batch_size":8192,"batch_estimates":estimates,
            "mean":round(float(np.mean(estimates)),9),"above":sum(x>float(C(d)) for x in estimates)}

def independent_planes():
    from scipy.spatial import HalfspaceIntersection
    vals = {}
    for d in (3,4,5):
        signs = np.array(list(it.product((-1,1),repeat=d)))
        for t in (F(1,10),F(1,3)):
            H = np.c_[signs,-1.-float(t)*signs[:,0]*signs[:,1]]
            val = poly(HalfspaceIntersection(H,np.zeros(d)).intersections)
            assert abs(val-float(shift(d,t)))<1.e-10
            vals[str((d,str(t)))] = round(val,12)
    return vals

def hostile(scores=None):
    rng = np.random.Generator(np.random.PCG64(170042))
    result = {}
    for d in DIMS:
        target = float(C(d))
        report = {"target":str(C(d))}
        def collect(label,values):
            assert np.isfinite(values).all()
            # Retain unrounded scores only in memory to adjudicate floating ties.
            if scores is not None:
                scores[str(d),label] = values
            report[label] = {"n":len(values),"max":round(float(max(values)),10),
                             "argmax_index":int(np.argmax(values)),
                             "above_by_1e-8":int(sum(x>target+1.e-8 for x in values))}
        if d<=10:
            assert abs(poly(np.vstack([np.eye(d),-np.eye(d)]))-target)<1e-10
            for label in ("extra_pairs","weighted_pairs","near_splits"):
                values = []
                for i in range({3:450,4:240,5:100,7:28,10:5}[d]):
                    m = int(rng.integers(1,4))
                    v = rng.normal(size=(m,d))
                    if label=="near_splits":
                        v = np.eye(d)[:m]+v*rng.uniform(.001,.08)/d
                    else:
                        v *= rng.uniform(1.005,2.9,(m,1))/abs(v).sum(1)[:,None]
                    p = np.vstack([np.eye(d),v])
                    if label=="weighted_pairs":
                        p *= np.exp(rng.uniform(-.4,.4,(d+m,1)))
                    values.append(poly(np.vstack([p,-p])))
                collect(label,values)
        zones = []
        for i in range(12):
            v,c = rng.normal(size=(d+2,d)),rng.normal(size=d+2)
            zones.append(zonotope(v,c))
            if d<=4 and i<2:
                assert abs(zones[-1]-poly(np.array(list(it.product((-1,1),repeat=d+2)))@v))<1e-9
        collect("zonotopes",zones)
        # Includes top-k sums; optimize random monotone weight profiles.
        w = np.vstack([np.tril(np.ones((d,d))),
                       -np.sort(-np.exp(rng.normal(size=(320,d))*rng.uniform(.01,4,(320,1))),axis=1)])
        w = w.cumsum(1)
        G = np.minimum.outer(np.arange(1,d+1),np.arange(1,d+1))/(w[:,:,None]*w[:,None,:])
        ordered = [exchange(d,g) for g in G]
        assert abs(ordered[-321]-target)<1e-10
        collect("ordered_norms_no_B1",ordered[:d-1]+ordered[d:])
        assert shift(d,F(0))==C(d)
        exact = {"diagonal_section_B1_next_dim":section(d)}
        for t in (F(1,1000),F(1,100),F(1,10),F(1,3),F(2,3),F(9,10)):
            exact["opposite_pair_shifts_"+str(t)] = shift(d,t)
        for t in (F(-1,5),F(1,5)):
            exact["intersection_body_"+str(t)] = intersection_body(d,t)
        report["rational"] = {k:str(x) for k,x in exact.items()}
        report["rational_exceedances"] = [k for k,x in exact.items() if x>C(d)]
        report["exploratory_only"] = radial(d,rng)
        report["hull_retest"] = retest_hull(d)
        result[str(d)] = report
    return result

def identities():
    passed, rejected = [], []
    def eq(label,expr):
        assert sp.cancel(expr)==0,(label,sp.factor(expr))
        passed.append(label)
    def mutation(label,expr):
        try:
            eq("BAD:"+label,expr)
        except AssertionError:
            rejected.append(label)
        else:
            raise AssertionError("undetected mutation: "+label)
    d,m,k,Y,x,y,l,q,z,w,U,T,I,O = sp.symbols("d m k Y x y l q z w U T I O")
    A = (d+1)*(d+2)/2
    D = (d+3)*(d+4)
    b = 2*A*(d+5)/D
    B = 2*A/(d*D)
    H = lambda s:s**2-2*b*s+d*b
    eq("cross fourth from Dirichlet", A**2*(24+4*(d-1))/((d+1)*(d+2)*D)-b)
    eq("influence via quotient", z*z-d*b-2*b*(z-d)-H(z))
    eq("S2",b-d-(d*d+5*d+10)/D)
    eq("cube gap",b-d-sp.Rational(4,5)-(d-1)*(d-2)/(5*D))
    eq("step",b-d-(d*d+3*d+6)/((d+2)*(d+3))-2*(d-2)/((d+2)*D))
    facet = (d-1)*2*A*(d**3-d**2-34*d-24)/(4*d*d*D)
    eq("barycenter",H(A/d)-facet)
    assert all((facet.subs(d,n)>0)==(n>=7) for n in range(2,51))
    assert 7**3-7**2-34*7-24==32
    P = d*d*m*(d-m)+5*d*(d*d-m*m)+5*d*d*m+38*d*d+4*d*m+85*d+20*m+76
    face = 4*A*A*(m+5)/((m+1)*(m+2)*(m+3))-4*b*A/(m+1)+d*b
    eq("cross face mean",face-2*A*(d-m)*P/(D*(m+1)*(m+2)*(m+3)))
    eq("facet stationarity",face.subs(m,d))
    mutation("face 76 to 75",face-2*A*(d-m)*(P-1)/(D*(m+1)*(m+2)*(m+3)))
    # Dirichlet blend: E[Q(U) U.y]=2(d+2)/(d)_3; E[(U.y)^2]=(1+Y)/(d)_2.
    q1 = (2*d+2+2*Y)/(2*A)
    q2 = (4*d*(d+5)+8*(d+2)+2*(4*d*Y+4*(1+Y))+24*Y+24*Y*Y)/(2*A*D)
    tent = A*A*q2-2*b*A*q1+d*b
    eq("tent including cubic cancellation",tent+4*A*(1-Y)*(2+3*Y)/D)
    mutation("tent extra cubic",tent+4*A*(1-Y)*(2+3*Y)/D+Y**3)
    op = lambda f:sp.diff(f,x,2)-2*sp.diff(f,x)+f
    eq("matrix diagonal", op(x**4+4*x**3+8*x**2)-(x*x-2*x)**2+8*x*x+8*x-16)
    eq("matrix off diagonal",(sp.diff(x**2,x)-x**2)*(sp.diff(y**2,y)-y**2)
       -(x**2-2*x)*(y**2-2*y))
    div = q*q-4*q/(d+4)+(4-8*q)/D-8/((d+2)*D)+16*m/(2*A*D)
    eq("orthant radial divergence",div-H(A*q)/A**2+16*(d-m)/(2*A*D))
    mutation("omit residual",div-H(A*q)/A**2)
    for same in (0,1):
        # Size bias by y_i y_j. Sum of (alpha)_2, and correction to its square.
        def pair(n,bulk):
            params = [3] if same else [2,2]
            p = 2*(n-len(params))+sum(a*(a+1) for a in params)
            r = 20*(n-len(params))+sum(a*(a+1)*((a+2)*(a+3)-a*(a+1)) for a in params)
            s = A*p/((n+2)*(n+3))
            ss = A*A*(p*p+r)/((n+2)*(n+3)*(n+4)*(n+5))
            h = ss-2*b*s+d*b
            return (1+same)/(n*(n+1))*((d+1)*h/2+2*(ss-b*s) if bulk else h)
        eq("bulk "+str(same),pair(d,True)-(4+20*same)*B)
        eq("seam "+str(same),(d-1)*pair(d-1,False)/2-(3+17*same)*B)
    Q = 20*(I+O)+4*(U+T)**2-17*((k-1)*I+k*O)-3*(k*(U+T)**2-2*U*(U+T)+I)
    eq("pair block",Q.subs({k:2,U:-T/2})+14*O+2*T*T)
    eq("singleton block",Q.subs({k:1,U:-T/2,I:T*T/4})-3*O-3*T*T)
    eq("triple block",Q.subs(k,3)+17*I+31*O-sp.Rational(9,5)*U**2+5*(T+2*U/5)**2)
    eq("parallel mode",B*(-14*(d-2)-2*(d-2)**2)+2*(d-2)*b/d)
    mutation("forget seam",20*(I+O)+4*(U+T)**2-Q)
    bc = d+sp.Rational(4,5)
    eq("cube center",9-6*bc+d*bc-(d-1)*(5*d-21)/5)
    eq("cube codimension",(d+2*k)**2-2*bc*(d+2*k)+d*bc+sp.Rational(4,5)*(d-k)-4*k*(k-1))
    p = (1-x*x)**2*(sp.Rational(3,10)*x*x+sp.Rational(7,10)+k-1)
    wx = 3*x*x-1
    eq("cube diagonal",sp.diff(p,x,2)-wx**2+sp.Rational(4,5)-(4*k-sp.Rational(8,5))*wx)
    eq("cube matrix PSD",p-(x*(1-x*x))**2-(1-x*x)**2*(k-1+sp.Rational(7,10)*(1-x*x)))
    eq("cube off diagonal",sp.diff(x*(1-x*x),x)+wx)
    mutation("cube center sign",9-6*bc+d*bc+(d-1)*(5*d-21)/5)
    avg = lambda f:sp.integrate(sp.expand(f*(1+y*x)),(x,-1,1))/2
    a = avg((1+y*x)**2/3)
    v = avg((x-y/3)**2)
    tr = avg((1+y*x)**4/5)/a**2+2*avg((1+y*x)**2*(x-y/3)**2/3)/(a*v)+avg((x-y/3)**4)/v**2
    eq("trapezoid",tr-sp.Rational(28,5)+32*y*y*(y**6-y**4+y*y-3)/(5*(y*y-3)**2*(y*y+1)**2))
    # On codimension two: mean H=8 and random part w^2-4/5+(32/5)w
    mixed = sp.integrate(x*x*(8+wx**2-sp.Rational(4,5)+sp.Rational(32,5)*wx),(x,-1,1))/2
    eq("cube mixed ridge",mixed-sp.Rational(792,175))
    eq("cube odd quadratic",4*I+mixed*(T*T-I)/2-sp.Rational(28,15)*T*T
       -sp.Rational(304,175)*I-sp.Rational(208,525)*T*T)
    eq("exponential lift",b*D/(2*A)-d-5)
    eq("block simplification",q*(m*(m+w)/x+(d-m)*(d-m+z)/y+2*m*(d-m))
       -q*(d*d+m*((m+w)/x-m)+(d-m)*((d-m+z)/y-d+m)))
    return {"zero_remainders":passed,"rejected_mutations":rejected}

def perturbations():
    out = {}
    for d in (2,)+DIMS:
        A = F((d+1)*(d+2),2)
        b = d+C(d)
        B = b/d/(d+5)
        face = lambda m:4*A*A*(m+5)/((m+1)*(m+2)*(m+3))-4*b*A/(m+1)+d*b
        assert face(d)==0 and all(face(m)>0 for m in range(1,d))
        # convex h=sum y_i^p, reweight by y_1^p
        curvature = {}
        for p in (2,3,4,8):
            n = d+p
            a = (p+1)*(p+2)
            r = a+2*(d-1)
            s = r*r+a*((p+3)*(p+4)-a)+20*(d-1)
            val = A*A*s/(n*(n+1)*(n+2)*(n+3))-2*b*A*r/(n*(n+1))+d*b
            assert val>0
            curvature[str(p)] = str(-val)
        # cap h=min(d min y_i,c); exact layer cake and truncated tent
        caps = {}
        for c in (F(1,4),F(1,2),F(1)):
            # q((1-t)U+t*1/d)=(1-t)^2(q(U)-1/d)+1/d.
            a = F(2,d+1)-F(1,d)
            v = F(4*(d+5),(d+1)*(d+2)*(d+3))-F(4,d*(d+1))+F(1,d*d)
            J = lambda k:(1-(1-c)**(d+k))/(d+k)
            val = (A/d)**2-2*b*A/d+d*b+2*A*(A/d-b)*a*J(2)/J(0)+A*A*v*J(4)/J(0)
            assert val<0
            caps[str(c)] = str(val)
        assert val==-4*A*(1-F(1,d))*(2+F(3,d))/((d+3)*(d+4))
        # Ridge roof min(y1,y2) corresponds to a boundary apex.
        roof = -4*A*F(1,2)*F(7,2)/((d+3)*(d+4))
        # Cube pyramid centered at facet center: t times uniform cube, t~Beta(d,1) by layer cake
        n = d-1
        bc = d+F(4,5)
        r = F(d,d+2)
        rr = F(d,d+4)
        cube_cap = 9+6*r*n+rr*(n*n+F(4*n,5))-2*bc*(3+r*n)+d*bc
        assert cube_cap<0
        modes = {}
        for k in range(1,d+1):
            M = 20*np.eye(d)+4*np.ones((d,d))
            for i in range(k):
                a = np.ones(d)
                a[i] = 0
                M -= 17*np.diag(a)+3*np.outer(a,a)
            P = np.eye(d)
            if k<=2:
                P = P[:,k:]
                P[:k] = -1/(2*k)
            N = P.T@M@P
            if len(N):
                eig = np.linalg.eigvalsh(N)
                assert (eig>0).all() if k==1 else (eig<0).all()
                modes[str(k)] = [round(float(eig.min()),7),round(float(eig.max()),7)]
        row = {"cross_face_means_m_1_to_d":[str(face(m)) for m in range(1,d+1)],
               "cube_face_means_codim_1_to_d":[4*k*(k-1) for k in range(1,d+1)],
               "cube_outward_tent_mean":str(cube_cap),"cross_flat_top_means":caps,
               "minus_power_weighted_means":curvature,"two_coordinate_roof":str(roof),
               "Walsh_k_reduced_matrix_eigen_ranges_before_B":modes,
               "odd_vertex_weight_S2_coefficient":str(3*B*((d-1)+(d-1)**2)*F(4,(d+1)**2))}
        if d>=3:
            t = F(1,10**12)
            residual = abs((C(d)-shift(d,t))/t**2-2*(d-2)*b/d)
            assert residual<F(1,10**7)
            row["even_pair_S2_coefficient"] = str(-2*(d-2)*b/d)
            row["exact_pair_secant_coefficient_error_at_1e-12"] = str(residual)
        out[str(d)] = row
    return out

def gamma_tests():
    out = {}
    for key in ("0.0", "0.01", "0.125", "0.25", "1/3", "0.5", "0.75", "0.99", "1.0"):
        t = mp.mpf(1)/3 if key == "1/3" else mp.mpf(key)
        def H(n):
            return mp.gamma(1+(n+2)*t)**2/(mp.gamma(1+n*t)*mp.gamma(1+(n+4)*t))
        def f(n):
            return (n+mp.mpf(C(n).numerator)/C(n).denominator)/H(n)-n
        deltas = [f(n+1)-f(n) for n in range(1,60)]
        assert min(deltas)>-mp.mpf("1e-58")
        if 0<t<1:
            assert min(deltas)>0
        if t==1:
            assert max(map(abs,deltas))<mp.mpf("1e-58")
        values = {}
        for n in DIMS:
            A = mp.gamma(5*t)*mp.gamma(t)/mp.gamma(3*t)**2 if t else mp.mpf("1.8")
            val = (A+n-1)*H(n)-n
            assert abs(A-1-f(1))<mp.mpf("1e-58")
            assert val<=(mp.mpf(C(n).numerator)/C(n).denominator+mp.mpf("1e-58"))
            values[str(n)] = mp.nstr(val,30)
        row = {"lp_S2":values, "minimum_step_n1_to59":mp.nstr(min(deltas),20)}
        if t in (0, 1):
            # Gamma recurrence at the endpoints: B_j(0)=1, B_j(1)=(j+1)_2/(j+3)_2.
            def endpoint(j):
                B = F((j+1)*(j+2), (j+3)*(j+4)) if t else F(1)
                return (j+C(j))/B-j
            exact = [endpoint(j+1)-endpoint(j) for j in range(1,60)]
            assert min(exact)==0 and exact.count(0)==(59 if t else 1)
            assert abs(min(deltas)) < mp.mpf("1e-58")
            row["minimum_step_n1_to59"] = "0"
            row["endpoint_roundoff"] = mp.nstr(min(deltas),20)
        out[key] = row
    return out

def twoscale():
    ring,N,K,s = sp.ring("N,K,s",sp.ZZ)
    def rising(a,i):
        return math.prod(a+j for j in range(i))
    out = {}
    for k,n,label in ((K+1,N+1,"k>=1"),(0,N+1,"k=0")):
        x,y = 1+s,s
        M = (k+1)*x+n*y
        D,E = M+2*x,M+2*y
        a,b = 2*x*E,2*y*D
        def H(j):
            return sum(math.comb(j,i)*rising(k+1,i)*rising(n,j-i)*x**i*y**(j-i) for i in range(j+1))
        f,g,h = H(2),H(3),H(5)
        R = lambda u: M*(3*f+9*u*M+12*u*u)-g
        # 180 D^2 E^2 h3^2 times the exponential variance deficit.
        P = (30*g**2-9*M*h)*(D*E)**2+5*(5*(k*a*a+n*b*b)+(k*a+n*b)**2)*g**2-10*(k*a*R(x)+n*b*R(y))*g*D*E
        assert min(P.values())>0
        assert P.get((0,0,2),0)==(737280 if label=="k>=1" else 32400)
        if label=="k>=1":
            assert P[(0,1,0)]==10752
        out[label] = {"terms":len(P),"min":int(min(P.values())),
                      "s2_constant_in_counts":int(P[(0,0,2)])}
    return out

def roofs(d):
    ring,*v=sp.ring(",".join("x"+str(i) for i in range(d)),sp.ZZ)
    x=list(it.accumulate(v))[::-1]
    M=sum(x)
    D=[M+2*u for u in x[1:]]
    H=[ring.one]+[ring.zero]*5
    for u in x:
        for j in range(1,6):
            H[j] += u*H[j-1]
    g=6*H[3]
    R=lambda u:M*(6*H[2]+9*u*M+12*u*u)-g
    L=math.prod(D)
    a=[2*u*math.prod(D[:i]+D[i+1:]) for i,u in enumerate(x[1:])]
    P=(30*g**2-1080*M*H[5])*L**2+5*(5*sum(b*b for b in a)+sum(a)**2)*g**2-10*sum(b*R(u) for b,u in zip(a,x[1:]))*g*L
    tests = [P.get(tuple((2 if j==i else (2*d+2 if j==d-1 else 0)) for j in range(d)),0) for i in range(d-1)]
    assert min(P.values())==3600 and min(tests)>0
    pure = int(P.get((2*d+4,)+(0,)*(d-1), 0))
    if d == 2:
        assert pure == 0 and P[(2,6)] == 3600
    else:
        assert pure > 0
    assert all(sum(exps)==2*d+4 for exps in P)
    return {"terms":len(P),"min":int(min(P.values())), "pure_x0_2d_plus_4":pure,
            "witness":[int(z) for z in tests]}


def producer():
    return {"python":platform.python_version(), "implementation":platform.python_implementation(),
            "system":platform.system(), "release":platform.release(), "machine":platform.machine(),
            "numpy":np.__version__, "scipy":scipy.__version__, "sympy":sp.__version__,
            "mpmath":mp.__version__, "dps":mp.mp.dps, "OMP_NUM_THREADS":os.environ["OMP_NUM_THREADS"],
            "backend":"CPU", "blas":getattr(np.__config__, "CONFIG", {}).get(
                "Build Dependencies", {}).get("blas", {}).get("name", "unknown")}


def compare_portable(reference, actual, scores):
    """Compare structure and exact fields strictly; relax only named diagnostics."""
    counts = dict(exact=0, numeric=0, indices=0, changed_ties=0, environment_changes=0)

    def visit(old, new, path):
        def require(ok):
            if not ok:
                raise ValueError("portable mismatch at "+"/".join(path))
        require(type(old) is type(new))
        if isinstance(new, dict):
            require(old.keys()==new.keys())
            for key, value in new.items():
                visit(old[key], value, path+(key,))
            return
        if isinstance(new, list):
            require(len(old)==len(new))
            for i, value in enumerate(new):
                visit(old[i], value, path+(str(i),))
            return
        root, leaf = path[0], path[-1]
        if root=="producer" and leaf not in ("dps", "OMP_NUM_THREADS", "backend"):
            if old != new:
                print("producer difference:", leaf, old, "->", new)
                counts["environment_changes"] += 1
            return
        if root=="screen" and leaf=="argmax_index":
            values = scores[path[1],path[2]]
            require(0 <= old < len(values) and new == int(np.argmax(values)))
            if old != new:
                require(abs(values[new]-values[old]) <= 2e-10)
                counts["changed_ties"] += 1
            counts["indices"] += 1
            return
        if root=="gamma_65digits":
            if leaf=="endpoint_roundoff":
                require(all(abs(mp.mpf(v)) < mp.mpf("1e-58") for v in (old,new)))
            elif leaf=="minimum_step_n1_to59" and path[1] in ("0.0","1.0"):
                require(old==new=="0")
                counts["exact"] += 1
                return
            else:
                tol = mp.mpf("1e-29" if path[2]=="lp_S2" else "1e-21")
                require(abs(mp.mpf(old)-mp.mpf(new)) <= tol)
            counts["numeric"] += 1
            return
        if isinstance(new, float):
            tol = None
            if root=="shift_crosscheck":
                tol = 1e-10
            elif root=="variations" and path[2]=="Walsh_k_reduced_matrix_eigen_ranges_before_B":
                tol = 2e-7
            elif root=="screen":
                if path[2]=="exploratory_only":
                    tol = 2e-7
                elif path[2]=="hull_retest" and path[3] in ("mean","batch_estimates"):
                    tol = 2e-9
                elif leaf=="max":
                    tol = 2e-10
            if tol is not None:
                require(math.isclose(old,new,rel_tol=0,abs_tol=tol))
                counts["numeric"] += 1
                return
        # Including rational strings, counts, flags, seeds, exact signs and code digest.
        require(old == new)
        counts["exact"] += 1

    visit(reference, actual, ())
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="recompute in memory; compare exact bytes")
    mode.add_argument("--check-portable",action="store_true",
                      help="recompute; exact data plus explicit diagnostic tolerances")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    scores = {}
    results = hostile(scores if args.check_portable else None)
    data = {"format":2,"producer":producer(),"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "screen":results,"shift_crosscheck":independent_planes(),"algebra":identities(),"variations":perturbations(),
            "gamma_65digits":gamma_tests(),
            "two_level_roof":twoscale(),"general_roof":{str(d):roofs(d) for d in range(2,7)},
            "scope":["PCG64 seed 170042. Numerical maxima include possible GL copies.",
                     "Qhull cones through d=10; generator tiles and ordered chambers through d=20.",
                     "rational entries are exact. Numerical thresholds are not interval bounds.",
                     "Radial screens: 6 batches of 8192, cone importance ratios. Ranges are not confidence intervals.",
                     "For a=1.05 the radial retest adds 16 fresh batches with exact B1 control moments.",
                     "Cut entries are face means. The odd tip is a substitution; the secant is even.",
                     "Mutations target five expressions, not complete algorithms.",
                     "All finite screens are falsification attempts only. No global proof by sampling."]}
    raw = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("ascii")
    if args.check_portable:
        before = TARGET.read_bytes()
        stats = compare_portable(json.loads(before),data,scores)
        assert TARGET.read_bytes()==before
        print("portable comparison passed", stats)
        return
    if args.check:
        if TARGET.read_bytes()!=raw:
            raise SystemExit("byte mismatch")
    else:
        TARGET.write_bytes(raw)
    assert TARGET.read_bytes()==raw
    print("producer",data["producer"])
    print("byte-identical" if args.check else "generated",len(raw),hashlib.sha256(raw).hexdigest())
    print("identities",len(data["algebra"]["zero_remainders"]),"mutants rejected",
          len(data["algebra"]["rejected_mutations"]))
    for d,r in results.items():
        print("raw batch flags",[k for k,v in r["exploratory_only"].items() if v["range_of_batch_estimates"][1]>float(C(int(d)))],"independent hull mean",r["hull_retest"]["mean"],"flags /16",r["hull_retest"]["above"])
        rows = [v for v in r.values() if isinstance(v,dict) and "above_by_1e-8" in v]
        print("d",d,"finite float cases",sum(v["n"] for v in rows),"flags",sum(v["above_by_1e-8"] for v in rows),
              "exact",len(r["rational"]),"flags",r["rational_exceedances"],
              "max batch mean",max(v["mean"] for v in r["exploratory_only"].values()))
if __name__=="__main__":
    main()

