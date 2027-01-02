"""Exact identities and finite witnesses, not a proof assistant."""
from fractions import Fraction as Q
import argparse
import json
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from keys import control_keys, load
import sys
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geo_minimax_opt import LowPrecisionAdapter, BWPrecondGD, audit, polar, stall_threshold

CERT = ROOT/"evidence/certificate_b.json"
TABLE = ROOT/"paper/cert.tex"


def scales():
    # Verify signs for every integer dimension >=7 via positive coefficients.
    t = sp.symbols("t", nonnegative=True)
    d = 7+t
    b = 1-3/(3*d-7)
    e = 1/(3*d-7)**3
    c = b+e
    s = (d-4)/(d-1)
    margin = [1-c,b*b-(2-b)*s,2*b-1-s,
              (d-1)*b*(1-c)-1-e,(d-2)*b*c-(d-1)*s-2*e]
    for m in margin:
        for part in sp.fraction(sp.cancel(m)):
            poly = sp.Poly(part,t)
            assert poly.nth(0)>0 and min(poly.all_coeffs())>=0
    a,z = sp.symbols("a z",positive=True)
    r = z/a
    U = a-(a-z)**3/a**2
    v = sp.Matrix([-r,1])
    assert sp.simplify(sp.diff(U,a)-r**2*(3-2*r))==0
    assert sp.simplify(sp.diff(U,z)-3*(1-r)**2)==0
    assert sp.simplify(sp.hessian(U,(a,z))+6*(1-r)/a*v*v.T)==sp.zeros(2)
    return [str(sp.factor(m)) for m in margin]


def lift():
    rng = np.random.default_rng(7)
    T = sp.eye(7)
    for i in range(6):
        T[i,i+1]=i+1
    M = T.T*T
    assert T*M.inv()*T.T==sp.eye(7)
    # Invert the trace metric independently via vec(AS+SA).
    systems = 0
    for n in (2, 3, 5, 7):
        eye = np.eye(n)
        for _ in range(8):
            a, g = rng.normal(size=(2,n,n))
            a, g = a@a.T+eye, (g+g.T)/2
            K = np.kron(a,eye) + np.kron(eye,a)
            h = BWPrecondGD(bw=a).direction(g)
            z = np.linalg.solve(K,h.ravel()).reshape(n,n)
            np.testing.assert_allclose(z/2,g,rtol=1e-11,atol=1e-12)
            np.testing.assert_allclose(np.trace(z@a@z),.5*np.trace(h@z))
            x = rng.normal(size=(n,n))
            x = x+x.T
            np.testing.assert_allclose(np.trace(x@g),.5*np.trace(x@z),atol=1e-12)
            systems += 1
    checked = 0
    for m in range(1,11):
        for n in range(1,11):
            if m*n<7:
                continue
            k = math.ceil(7/max(m,n))
            def E(x):
                a = np.zeros((min(m,n),max(m,n)))
                a.flat[:7] = x
                return a if n>=m else a.T
            for _ in range(5):
                x = rng.normal(size=7)
                y = rng.normal(size=(m,n))
                proj = (y if n>=m else y.T).ravel()[:7]
                assert np.isclose(np.sum(E(x)*y),x@proj)
                for p,q in [(1,np.inf),(2,2),(4,4/3),(np.inf,1)]:
                    a = np.linalg.norm(np.linalg.svd(E(x),compute_uv=False),ord=q)
                    h = 1/q-.5
                    assert k**min(h,0)-1e-10 <= a/np.linalg.norm(x) <= k**max(h,0)+1e-10
                    assert np.linalg.norm(proj)<=k**max(h,0)*np.linalg.norm(
                        np.linalg.svd(y,compute_uv=False),ord=p)+1e-10
            checked+=1
    return checked, systems


def separation():
    d = load(ROOT/"benchmarks/results.json")
    for r in d["recovery"]:
        k = r["k"]
        assert r["GD_strip_exit"]==3*k+1 and r["polar_strip_exit"]==4
        assert Q(1,64)==k*Q(r["GD_drop"])
        # Numerical SVD may perturb even a sparse partial isometry.
        assert abs(Q(r["polar_drop"])-Q(1,64)) < Q(1,10**14)
        assert math.isclose(r["drop_ratio"], k, rel_tol=2e-14)
        assert r["drop_ratio"] == r["polar_drop"]/r["GD_drop"]
        assert r["effective_rank"] == k
    for k in (1,4,9,16,64,100):
        g = np.diag([1.]+[1/(1+math.sqrt(k))]*(k-1))
        assert np.isclose(audit(g)["best_ray_ratio"],(1+math.sqrt(k))**2/4)
        g = np.eye(k)/k
        assert np.allclose(k*g,polar(g)*np.linalg.norm(g,ord="nuc"))
    # Kantorovich and sharp rank identities.
    a,b,u = sp.symbols("a b u",positive=True)
    assert sp.expand((a+b)**2/4-u*(a+b-u)-(u-(a+b)/2)**2)==0
    n = sp.symbols("n",positive=True)
    assert sp.simplify((1+(n*n-1)/(1+n))/(1+(n*n-1)/(1+n)**2)-(1+n)/2)==0
    # Two-point interpolation and worst-case Euclidean count.
    gx,gy,L = sp.symbols("gx gy L", positive=True)
    rhs = (gx+gy)*gx/(2*L)+(gx-gy)**2/(4*L)-gx**2/(4*L)
    assert sp.simplify(rhs-(2*gx**2+gy**2)/(4*L))==0
    for units in range(1,401):
        budget = Q(units,16)
        n = (4*budget-2)//3
        assert Q(3*(n+1)+2,4)>budget
        if n>=0:
            samples=[Q(0),Q(1)]+[Q(1,2),Q(1)]*n
            area = sum((x+y)/4 if i else (x+y)/2
                       for i,(x,y) in enumerate(zip(samples,samples[1:])))
            assert area==Q(3*n+2,4)<=budget
    return len(d["recovery"])


def grid(job):
    # Independent adjacent pairs from raw bit patterns, including signed zeros.
    fmt, start, end = job
    q = LowPrecisionAdapter(fmt)
    for lower in range(start, end, 65536):
        idx = np.arange(lower,min(end,lower+65536)+1,dtype=np.uint32)
        if fmt == "e4m3":
            levels = np.where(idx<8,idx/512,(8+idx%8)*np.exp2((idx//8).astype(int)-10))
        elif fmt == "fp16":
            levels = idx.astype(np.uint16).view(np.float16).astype(float)
        elif fmt == "bf16":
            levels = (idx<<16).view(np.float32).astype(float)
        else:
            levels = idx.view(np.float32).astype(float)
        lo, hi = levels[:-1], levels[1:]
        half = (hi-lo)*.5
        mid = lo+half
        ties = np.where(idx[:-1]%2, hi, lo)
        for sign in (-1,1):
            assert np.array_equal(stall_threshold(sign*lo,1,fmt,sign),half)
            assert np.array_equal(stall_threshold(sign*hi,1,fmt,-sign),half)
            assert np.array_equal(q.quantize(sign*mid),sign*ties)
            assert np.array_equal(q.quantize(sign*np.nextafter(mid,0)),sign*lo)
            assert np.array_equal(q.quantize(sign*np.nextafter(mid,np.inf)),sign*hi)
    return end-start


def arithmetic():
    totals = {"e4m3":126, "bf16":0x7f7f, "fp16":0x7bff, "fp32":0x7f7fffff}
    jobs = []
    for fmt, top in totals.items():
        q = LowPrecisionAdapter(fmt)
        for sign in (-1,1):
            assert np.isinf(stall_threshold(sign*q.top,1,fmt,sign))
            assert LowPrecisionAdapter(fmt,saturate=True).quantize(sign*2*q.top)==sign*q.top
        for start in range(0,top,1<<23):
            jobs.append((fmt,start,min(top,start+(1<<23))))
    with ProcessPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(grid,jobs))
    checked = {fmt:sum(c for c,job in zip(counts,jobs) if fmt==job[0]) for fmt in totals}
    assert checked == totals
    for bits in (3,7,10,23):
        h = Q(1,2**bits)
        for k in (1,2,4,8,32,100,1000,65536):
            err = min(k*h/8,Q(1,4))
            assert 2*err/k < h/2
            assert round((Q(3,2)-2*err/k)/h)*h == Q(3,2)
    data = load(ROOT/"benchmarks/results.json")
    control_keys(data)
    replayed = 0
    for r in data["river"]:
        k = r["k"] if r["method"]=="GD" else 1
        h = Q(1,2**{"fp32":23,"bf16":7,"e4m3":3}[r["fmt"]])
        x = Q(1,2)
        crossing = None
        for t in range(16001):
            if x<Q(1,8) and crossing is None:
                crossing=t
            if x<=Q(1,256):
                status="hit"
                break
            y = h*round((x-min(x,Q(1,8))/k)/h)
            if x==y:
                status="fixed"
                break
            x = y
        assert (r["strip_exit"],r["checks"],r["status"],r["endpoint"])==(crossing,t+1,status,float(x))
        assert r["exact_strip_exit"] == 3*k+1
        replayed += 1
    return checked, replayed


def freezing():
    # Density change-of-variables and a finite fixed-seed diagnostic.
    x,a,b = sp.symbols("x a b",positive=True)
    y = b*x**(1/(2*a))
    assert sp.simplify(sp.powsimp(y**(a-1)*sp.diff(y,x)*2*a*sp.sqrt(x)/b**a,force=True)-1)==0
    assert sp.simplify(sp.limit(2*a*(x**(1/(2*a))-1),a,sp.oo)-sp.log(x))==0
    rng = np.random.default_rng(73)
    n=4096
    result=[]
    for gamma in (.2,1.4):
        shape=math.log(n)/gamma
        sample=rng.gamma(shape,1.,(128,n))
        logv=2*shape*np.log(sample/sample.max(1,keepdims=True))
        energy=np.exp(logv)
        energy/=energy.sum(1,keepdims=True)
        assert np.allclose(energy.sum(1),1)
        k=1+(np.cumsum(np.sort(energy,axis=1)[:,::-1],axis=1)<.9).sum(1)
        result.append(dict(gamma=gamma,median_k90=float(np.median(k)),median_top=float(np.median(energy.max(1)))))
    return result


def generate():
    margins=scales()
    shapes, systems=lift()
    flat=separation()
    ties, replayed=arithmetic()
    shell=freezing()
    rows=[["T1","scale inequalities",len(margins)],["T1","matrix shapes",shapes],
          ["T1","BW Lyapunov solves",systems],["T2","flat recovery rows",flat],
          *[["T3",k+" intervals",v] for k,v in ties.items()],
          ["T3","rational trajectories",replayed]]
    for r in shell:
        rows.append(["T4","median K90 at "+str(r["gamma"]),r["median_k90"]])
    d=dict(status="pass",scope="symbolic identities, exact cells and finite witnesses only",
           rows=rows,scale_margins=margins,frozen=shell,seed=73,n=4096,replicates=128)
    table="".join(" & ".join(map(str,row))+r" \\"+"\n" for row in rows)
    return json.dumps(d,indent=2)+"\n",table


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    for path,body in zip((CERT,TABLE),generate()):
        if args.write or not args.check:
            path.write_text(body)
        if path.read_text()!=body:
            raise SystemExit("stale: "+str(path))
        print(path.name,len(path.read_bytes()),"OK")
