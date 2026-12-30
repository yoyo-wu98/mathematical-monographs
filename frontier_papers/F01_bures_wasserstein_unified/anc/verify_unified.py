#!/usr/bin/env python3
"""R4b CPU verification: finite witnesses, interval enclosures and summary checks. Shuang (Yoyo) Wu, Bank of China."""
import argparse
import os
import re
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np
from numpy.linalg import eigh, eigvalsh, inv, norm, svd

root = Path(__file__).resolve().parent
seed = 240529
rng = np.random.default_rng(seed)
checks, metrics = {}, {}
tr, diag, eye = np.trace, np.diag, np.eye
sys.dont_write_bytecode=True
TEX = root / "unified_flagship.tex"
CERT = root / "unified_certificate.json"
ENGINE_VERSION = "3.10.0"
RELEASE_PINS = {
    "track_c_engine/bw_precond-3.10.0.zip": "72e98335b7170b9eeaa6020b40d0d1db93900ab94ee9dd130f897c513b745868",
    "track_c_engine/bw_precond-3.10.0-py3-none-any.whl": "733c7f8167c0c966c98d179766a0a7fc26f96e7f2628af4b1c06e4a185cd29dc",
    "evidence/engine_certificate_r12.json": "e0e5f54f1a4c8fbee398fbd2afcce252396defc3304d41b55e7164083cf073d8",
    "evidence/RESPONSE_TO_REFEREES_R12.md": "7aa717f4f0399a9ce3c03bbd50e0690b23596246ec25b21fced967f33a8fff41",
}
# Geometry primitives take the transpose of the row map T_W, not T_W.
np.seterr(all="raise")


def check(name, value, tol=8e-10, *, case=None):
    err, tol = float(value), float(tol)
    if not (0 <= err < tol < float("inf")):
        raise ArithmeticError((name, err, tol, case))
    if name not in checks:
        checks[name] = dict(count=0, tolerance=tol, max_error=0., max_ratio=0.)
    row = checks[name]
    if row["tolerance"] != tol:
        raise ValueError(f"{name}: split mixed tolerances {row['tolerance']} and {tol}")
    row["count"] += 1
    ratio = err / tol
    if row["count"] == 1 or ratio > row["max_ratio"]:
        row.update(max_error=err, max_ratio=ratio,
                   worst_case=dict(index=row["count"], error=err, tolerance=tol, **(case or {})))


def eq(name, a, b, tol=8e-10):
    check(name, norm(np.asarray(a) - b)/max(1., norm(b)), tol)


def le(name, a, b):
    check(name, np.maximum(float(a-b), 0.)/max(1., abs(b)))


def yes(name, cond):
    check(name, 0. if cond else 1.)


def sym(a):
    return (a + a.T)*0.5


def spd(n):
    v = rng.normal(size=(n, n))
    return eye(n) + v @ v.T/n


def power(a, q=.5):
    w, u = eigh(sym(a))
    if min(w) <= 0:
        raise ValueError(w)
    return (u*w**q) @ u.T


def orth(n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q*np.sign(diag(r))


def mean(a, b):
    h = power(b)
    return inv(h) @ power(h @ a @ h) @ inv(h)


def geo(a, b, t):
    h = power(a)
    return h @ power(inv(h) @ b @ inv(h), t) @ h


def fidelity(a, b):
    return svd(power(a) @ power(b), compute_uv=False).sum()


def j(a, b, m):
    return tr(a @ inv(m))*tr(b @ m)


def jt(a, b, t):
    return j(a, b, t.T @ t)


def transform(a, b, t):
    h = inv(t)
    return h.T @ a @ h, t @ b @ t.T


def blocks(a, g):
    return diag(a).reshape(-1, g).sum(1)


def mx(a, b, t, g):
    c, d = transform(a, b, t)
    return blocks(c, g) @ blocks(d, g)


def balance(s):
    """Rows of a basis. One diagonalization; compare in normalized units."""
    s=np.asarray(s,dtype=float)
    n=len(s)
    if s.shape!=(n,n) or not np.isfinite(s).all() or not n: raise ValueError("shape/range")
    scale=np.max(abs(s))
    if scale==0:return eye(n)
    s=sym(s/scale)
    lam,V=eigh(s)
    h=tr(s)/n
    # Fix signs. A repeated eigenspace can use any orthonormal basis;
    # residuals, not eigenvector bytes, are the portable contract.
    V*=np.where(V[np.argmax(abs(V),axis=0),np.arange(n)]<0,-1.,1.)
    pool=[(val,i,V[:,i]) for i,val in enumerate(lam)]
    rows=[]
    while len(pool)>1:
        lo=min(pool,key=lambda z:(z[0],z[1]))
        hi=max(pool,key=lambda z:(z[0],z[1]))
        l,i,x=lo; u,k,y=hi
        if u-l <= 64*np.finfo(float).eps*max(abs(l),abs(u)):
            rows.extend(z[2] for z in pool)
            pool=[]
            break
        w=np.clip((h-l)/(u-l),0.,1.)
        p,q=np.sqrt(1-w),np.sqrt(w)
        rows.append(p*x+q*y)
        pool=[z for z in pool if z[1] not in (i,k)]+[(w*l+(1-w)*u,i,q*x-p*y)]
    o=np.array(rows+[z[2] for z in pool])
    assert norm(o@o.T-eye(n))<1e-11 and max(abs(diag(o@s@o.T)-h))<1e-11
    return o

def gain_order(nu,h):
    remaining=list(range(len(h))); out=[]
    while remaining:
        def score(i):
            idx=[k for k in remaining if k!=i]
            return h[i]*(np.sqrt(h[idx]@nu[idx]**2)-nu[i]*np.sqrt(h[idx].sum()))**2
        i=max(remaining,key=score)
        remaining.remove(i);out.append(i)
    return out

def a1_a2():
    i = eye(2)
    metrics["midpoint_violations"] = {}
    for f, end, label in [(j, diag([9., 3.]), "metric"), (jt, diag([6., 3.]), "transform")]:
        gap = f(i, i, (i+end)/2) - (4+f(i, i, end))/2
        yes("A1 nonconvex "+label, gap > .1)
        metrics["midpoint_violations"][label] = gap
    eq("A1 scalar", j(eye(1)*4, eye(1)*2, eye(1)*3), 8)
    yes("A1 BW midpoint distinction", 2 != (1.5)**2)
    for n in [1, 2, 3, 5, 6, 8, 10, 12, 16, 32, 64]:
        a, b, m, r = (spd(n) for _ in range(4))
        N, f = mean(a, b), fidelity(a, b)
        z = power(N)
        s = z @ b @ z
        eq("A1 Riccati", N @ b @ N, a)
        eq("A1 equal dual spectra matrices", inv(z) @ a @ inv(z), s)
        c = power(b) @ z @ power(s, -.5)
        eq("A1 polar orthogonality", c.T @ c, eye(n))
        eq("A1 polar similarity", c @ s @ c.T, power(power(b) @ a @ power(b)))
        q = orth(n)
        t = q @ m
        x, y = transform(a, b, t)
        eq("A1 GL invariants", eigvalsh(power(x) @ y @ power(x)), eigvalsh(s)**2)
        eq("A1 trace reduction", tr(x)*tr(y), jt(a, b, t))
        eq("A1 minimum ray", jt(a, b, q @ z*1.7), f*f)
        le("A1 full lower", f*f, j(a, b, m))
        for p, expected in [(2*N, True), (m, n == 1)]:
            h = inv(p)
            grad = b/tr(b @ p)-h @ a @ h/tr(a @ h)
            yes("A1 stationarity iff", (norm(2*power(p) @ grad) < 1e-10) == expected)
        v = sym(rng.normal(size=(n, n)))
        h = inv(t).T @ v/2
        eq("A1 submersion", t.T @ h+h.T @ t, v)
        l, u = eigh(sym(power(m, -.5) @ r @ power(m, -.5)))
        angles = np.log(l)
        ax = diag(u.T @ power(m, -.5) @ a @ power(m, -.5) @ u)
        by = diag(u.T @ power(m) @ b @ power(m) @ u)
        p = geo(m, r, .37)
        eq("A1 exponential law", j(a, b, p), (ax @ l**(-.37))*(by @ l**.37))
        le("A1 geodesic convex", np.log(j(a, b, p)), .63*np.log(j(a, b, m))+.37*np.log(j(a, b, r)))
        eq("A1 scalar geodesic", geo(m, 3*m, .37), 3**.37*m)
        for weights in (ax*l**(-.37),by*l**.37):
            mu=weights@angles/weights.sum()
            yes("A1 tilted variance", ((weights@(angles-mu)**2/weights.sum())>1e-12)==(n>1))
        yes("A1 strict variance", (np.var(angles) > 1e-12) == (n > 1))
        eq("A1 congruence isometry", geo(t @ m @ t.T, t @ r @ t.T, .37), t @ p @ t.T)
        o = balance(s)
        eq("A2 real balance orthogonal", o @ o.T, eye(n))
        eq("A2 equal diagonal", diag(o @ s @ o.T), np.full(n, f/n))
        for g in range(1, n+1):
            if n % g:
                continue
            k = n//g
            scales = np.repeat(np.linspace(1., 2., k), g)
            te = diag(scales) @ o @ z
            eq("A2 all block scales", mx(a, b, te, g), f**2/k)
            yes("A2 metric ray iff equal scales",
                (norm(te.T @ te-N) < 1e-9) == (k == 1))
            for mult in (1.7,3.1):
                m1=(te*mult).T@(te*mult)
                yes("A2 metric proportionality",(norm(m1/tr(m1)-N/tr(N))<1e-10)==(k==1))
            xb, yb = blocks(x, g), blocks(y, g)
            pp = np.sqrt(xb*yb)
            ct = diag(np.repeat((xb/yb)**.25, g)) @ t
            eq("A2 exact slack", k*mx(a, b, t, g)-f*f,
               k*((pp-pp.mean())**2).sum()+jt(a, b, ct)-f*f)
            le("A2 block bound", f*f/k, mx(a, b, t, g))
            rotation(a, b, q, g)
    eq("A2 extra gauge", mx(i, i, diag([2., 1.]), 1), 2)
    q = np.array([[1., -1.], [1., 1.]])/np.sqrt(2)
    eq("A2 wrong polar order", mx(diag([16., 1.]), i, diag([2., 1.]) @ q, 1), 17)
    eq("A2 singular strict example", mx(i, diag([1., 0.]), i, 1), 1)


def rank_test():
    n, m = 19, 3
    v = rng.normal(size=(n, m))/np.sqrt(n)
    a = spd(n)
    val = tr(power(v.T @ a @ v))
    eq("A1 skinny singular value", val, svd(power(a) @ v, compute_uv=False).sum())
    eq("A1 zero weight", j(a, np.zeros_like(a), a), 0)
    vals = []
    for eta in [1., 1e-2, 1e-4, 1e-6, 1e-8]:
        b = v @ v.T+eta*eye(n)
        # SVD of a rectangular root avoids small eigenvalue cancellation.
        f = svd(power(a) @ np.column_stack((v, np.sqrt(eta)*eye(n))), compute_uv=False).sum()
        vals.append(f)
        le("A1 singular lower", val, f)
        le("A1 regularization continuity bound", f-val, np.sqrt(eta)*tr(power(a)))
        if eta >= 1e-4:
            x = mean(a, b)
            eq("A1 regularized value", j(a, b, x), f*f)
            le("A1 singular minimizing sequence", val**2, j(a, v @ v.T, x))
            le("A1 singular sandwich", j(a, v @ v.T, x), f*f)
    yes("A1 decreasing regularization", np.all(np.diff(vals) < 0))
    metrics["singular_fidelities"] = {"eta_1_to_1e-8": vals, "limit": val}
    eta, mu = .17, .8
    alpha = eta*mu
    v = np.sqrt(1-eta)*v
    b = alpha*eye(n)+v @ v.T
    u, s, _ = svd(v, full_matrices=False)
    eq("A1 Woodbury", (eye(n)-v @ inv(alpha*eye(m)+v.T @ v) @ v.T)/alpha, inv(b))
    for t in [-1., -.5, .5, .25, -.25]:
        eq("A1 thin powers", alpha**t*eye(n)+(u*((s*s+alpha)**t-alpha**t)) @ u.T, power(b, t))
    an = spd(m)
    aa = u @ an @ u.T+2*(eye(n)-u @ u.T)
    mn = u @ mean(an, diag(s*s+alpha)) @ u.T + np.sqrt(2/alpha)*(eye(n)-u @ u.T)
    eq("A1 compressed noncommuting", mn, mean(aa, b))
    eq("A1 compressed scalar", fidelity(2*eye(n), b),
       np.sqrt(2)*((n-m)*np.sqrt(alpha)+np.sqrt(s*s+alpha).sum()))
    e = eye(n)
    e[1, 2] = e[2, 1] = .5
    y = eye(n)
    y[0, 0] = 2
    eq("A1 dense obstruction", fidelity(eye(n), y)-fidelity(e, y), 2-np.sqrt(.5)-np.sqrt(1.5))


def haar(a, b, g):
    n = len(a)
    base = tr(a)*tr(b)/n*g
    if n == 1:
        return base
    return base+2*(n-g)/((n-1)*(n+2))*(tr(a @ b)-tr(a)*tr(b)/n)


def rotation(a, b, o, g):
    n = len(a)
    k = n//g
    x, y = blocks(o @ a @ o.T, g), blocks(o @ b @ o.T, g)
    ix = y.argsort()
    x, y = x[ix], y[ix]
    l = eigvalsh(a)[::-1].reshape(k, g).sum(1)
    h = eigvalsh(b).reshape(k, g).sum(1)
    first = np.cumsum(l-x)[:-1]
    second = np.cumsum(y-h)[:-1]
    le("A3a cutoffs", -min([0., *first, *second]), 0.)
    slack = np.diff(y) @ first-np.diff(l) @ second
    eq("A3a spectral slack", x @ y-l @ h, slack)
    le("A3a majorization", l @ h, x @ y)
    le("A3a Haar lower", l @ h, haar(a, b, g))
    eq("A3a tight opposite", mx(diag(eigvalsh(a)[::-1]), diag(eigvalsh(b)), eye(n), g), l @ h)
    ratio = k*(x @ y)/fidelity(a, b)**2
    le("A3a kappa", n*tr(a)/(np.linalg.cond(b)*tr(power(a))**2), ratio)
    eq("A3a isotropic exact", k*mx(a, eye(n), o, g)/fidelity(a, eye(n))**2,
       n*tr(a)/tr(power(a))**2)


def monte_carlo():
    # Sign-corrected Gaussian QR, independent of all other streams.
    r = np.random.default_rng(seed+1)
    n, g, batches, size = 6, 2, 160, 1024
    a = diag(np.linspace(.4, 1.6, n))
    b = eye(n)+.08*a
    b[0, 1] = b[1, 0] = .03
    exact = haar(a, b, g)
    draws = []
    for _ in range(batches):
        q, t = np.linalg.qr(r.normal(size=(size, n, n)))
        q *= np.sign(np.diagonal(t, axis1=1, axis2=2))[:, None, :]
        def energies(z):
            return ((q @ z)*q).sum(2).reshape(size, -1, g).sum(2)
        draws.extend((energies(a)*energies(b)).sum(1))
    obs = np.mean(draws)
    se = np.std(draws, ddof=1)/np.sqrt(len(draws))
    yes("A3a raw Haar MC", abs(obs-exact)/exact < 4e-5 and abs(obs-exact) < 6*se)
    a2, b2 = diag([20., 1.]), diag([1., 20.])
    angles = r.uniform(0, 2*np.pi, 8192)
    def sample(th):
        u, v = np.cos(th)**2, np.sin(th)**2
        return 2*(20*u+v)*(20*v+u)
    paired = (sample(angles)+sample(angles+np.pi/4))/2
    ex2 = haar(a2, b2, 1)
    eq("A3a planar paired finite correction", paired, np.full_like(paired, ex2))
    eq("A3a opposite beats mean", ex2-mx(a2, b2, eye(2), 1), 19**2/4)
    eq("A3a opposite floor", mx(a2, b2, eye(2), 1), fidelity(a2, b2)**2/2)
    yes("A3a same spectra different minima", ex2 < tr(a2)**2/2)
    metrics["haar"] = dict(d=n, G=g, samples=len(draws), analytic=exact, raw=obs,
        standard_error=se, relative_error=abs(obs-exact)/exact, correction=exact-tr(a)*tr(b)*g/n,
        planar_paired_mean=paired.mean(), planar_exact=ex2, planar_max_error=max(abs(paired-ex2)))
    sharp = []
    for d in (100, 10000, 10**8):
        f = d**.75+1+(d-2)*2
        sharp.append((d**1.5+1+4*(d-2))/(d**1.5+d-1)*((d**.75+d-1)/f)**2)
    yes("A3a dimension sharpness", .25 < sharp[-1] < .26 and max(np.diff(sharp)) < 0)
    metrics["kappa4_multipliers"] = sharp


def diagonal_dlr():
    n = 9
    a, b = spd(n), spd(n)
    d0 = diag((diag(a)/diag(b))**.25)
    w = np.sqrt(diag(a)*diag(b))
    opt = w.sum()**2
    eq("A3b diagonal optimum", jt(a, b, d0), opt)
    le("A3b full lower", fidelity(a, b)**2, opt)
    w /= w.sum()
    for beta in (0., .5, .85, 1.):
        cx, cy = rng.uniform(1., 3., (2, n))
        d = (cx*np.sqrt(diag(a)))**beta/(cy*np.sqrt(diag(b)))**(1-beta)
        u = (d/diag(d0))**2
        eq("A3b crest", u, cx**(2*beta)/cy**(2*(1-beta))*(diag(a)*diag(b))**(beta-.5))
        eq("A3b penalty", jt(a, b, diag(d))/opt,
           1+sum(w[i]*w[k]*(u[i]-u[k])**2/(u[i]*u[k]) for i in range(n) for k in range(i)))
    eq("A3b correlation iff positive", mean(d0 @ b @ d0, b), d0)
    yes("A3b noncommuting", norm(d0 @ b @ d0 @ b-b @ d0 @ b @ d0) > 1e-6)
    e = .001
    aa = np.ones((n, n))+e*eye(n)
    eq("A3b spike", fidelity(aa, eye(n)), np.sqrt(n+e)+(n-1)*np.sqrt(e))
    t = .99
    ab = np.array([[1., t], [t, 1.]])
    eq("A3b commuting gap", 4/fidelity(ab, 2*eye(2)-ab)**2, 1/(1-t*t))
    aa, bb = transform(a, b, d0)
    nu, u = eigh(mean(aa, bb))
    ix = gain_order(nu,diag(u.T @ bb @ u))
    nu, u = nu[ix], u[:, ix]
    h = diag(u.T @ bb @ u)
    f = fidelity(a, b)
    p = nu*h/f
    path = []
    for r in range(n+1):
        c = np.sqrt(h[r:] @ nu[r:]**2/h[r:].sum()) if r < n else 1.
        ur = u[:, :r]
        def zr(q):
            return c**q*eye(n)+(ur*(nu[:r]**q-c**q)) @ ur.T
        eq("A3c inverse", zr(-.5) @ zr(.5), eye(n))
        eq("A3c transform", (zr(.5) @ d0).T @ (zr(.5) @ d0), d0 @ zr(1.) @ d0)
        vec = rng.normal(size=n)
        eq("A3c online", np.sqrt(c)*vec+ur @ ((np.sqrt(nu[:r])-np.sqrt(c))*(ur.T @ vec)),
           power(zr(1.)) @ vec)
        z = np.log(nu/c)
        z[:r] = 0.
        ratio = j(a, b, d0 @ zr(1.) @ d0)/f**2
        eq("A3c exact log tail", ratio, (p @ np.exp(z))*(p @ np.exp(-z)))
        eq("A3c exact optimal tail", ratio, (p[:r].sum()+c*h[r:].sum()/f)**2)
        le("A3c sharp log tail", ratio, np.cosh(np.ptp(z)/2)**2)
        if path:
            le("A3c monotone", ratio, path[-1])
        path.append(ratio)
    eq("A3c endpoints", [path[0], path[-2], path[-1]], [opt/f**2, 1., 1.])
    metrics["DLR_ratios"] = path
    eq("A3c sharpness", j(diag([2., .5]), diag([.5, 2.]), eye(2))/4, np.cosh(np.log(2.))**2)
    def costs(nu, h, ranks, fixed):
        nu, h = np.array(nu), np.array(h)
        ai, bi = diag(nu**2*h), diag(h)
        o = balance(ai-bi)
        eq("A3c realizable", diag(o @ (ai-bi) @ o.T), np.zeros(len(nu)))
        out = []
        for r in ranks:
            x = nu.copy()
            x[r:] = 1. if fixed else np.exp(np.log(nu[r:]).mean())
            out.append(j(ai, bi, diag(x)))
        return out
    v = costs([.25, 2., 2.], [6.4, 1., 1.], [1, 2], True)
    eq("A3c fixed counterexample", v, [34.56, 34.96])
    u = costs([1., .5, 1., 2.], [1000., 4., 100., 1.], [1, 2], False)
    yes("A3c AI distance counterexample", u[1] > u[0])
    metrics["DLR_counterexamples"] = [v, u]


def unit(a):
    return a/np.exp(np.linalg.slogdet(a)[1]/len(a))


def partial_pair(a, b, other, left=True):
    k = len(other)
    n = len(a)//k
    def partial(z, v):
        x = z.reshape(n, k, n, k) if left else z.reshape(k, n, k, n).transpose(1, 0, 3, 2)
        return np.einsum("iajb,ba->ij", x, v)
    return partial(a, inv(other)), partial(b, other)


def kron():
    p, q = 3, 4
    a, b = spd(p*q), spd(p*q)
    l, r, ll, rr = spd(p), spd(q), spd(p), spd(q)
    prod = np.kron
    x, y = prod(l, r), prod(ll, rr)
    for t in [-.2, .25, .6, 1.3]:
        m = prod(geo(l, ll, t), geo(r, rr, t))
        eq("A3d totally geodesic", m, geo(x, y, t))
        if 0 < t < 1:
            yes("A3d strict convexity", np.log(j(a, b, m)) < (1-t)*np.log(j(a, b, x))+t*np.log(j(a, b, y)))
    eq("A3d scale gauge", prod(5*l, r/5), x)
    eq("A3d left partial trace", j(*partial_pair(a, b, r), l), j(a, b, x))
    eq("A3d right partial trace", j(*partial_pair(a, b, l, False), r), j(a, b, x))
    def run(l, r):
        l, r = unit(l), unit(r)
        costs = [j(a, b, prod(l, r))]
        for count in range(150):
            l = unit(mean(*partial_pair(a, b, r)))
            costs.append(j(a, b, prod(l, r)))
            r = unit(mean(*partial_pair(a, b, l, False)))
            costs.append(j(a, b, prod(l, r)))
            if norm(l-unit(mean(*partial_pair(a, b, r)))) < 1e-12:
                break
        assert norm(l-unit(mean(*partial_pair(a,b,r))))<1e-12 and norm(r-unit(mean(*partial_pair(a,b,l,False))))<1e-12
        eq("A3d left fixed point", l, unit(mean(*partial_pair(a, b, r))))
        eq("A3d right fixed point", r, unit(mean(*partial_pair(a, b, l, False))))
        le("A3d monotone half sweeps", max(np.diff(costs)), 0.)
        metrics.setdefault("Kron_stops",[]).append(dict(sweeps=count+1,
            left_residual=norm(l-unit(mean(*partial_pair(a,b,r)))),
            right_residual=norm(r-unit(mean(*partial_pair(a,b,l,False)))),
            J=j(a,b,prod(l,r)),stop="both residuals below tolerance"))
        return prod(l, r), costs
    z, costs = run(l, r)
    eq("A3d two initializations", z, run(ll, rr)[0])
    eq("A3d combined contains diagonal", diag(np.arange(1, p*q+1)) @ prod(eye(p), eye(q)) @ diag(np.arange(1, p*q+1)),
       diag(np.arange(1, p*q+1)**2))
    eq("A3d combined contains pure", eye(p*q) @ z @ eye(p*q), z)
    h = prod(l @ l, eye(q))
    yes("A3d pure better", j(h, eye(p*q), prod(l, eye(q))) < np.sqrt(diag(h)).sum()**2)
    ratios = []
    for n in [2, 3, 6, 10]:
        h = diag((1+(n**4-1)*eye(n)).ravel())
        i = eye(n*n)
        eq("A3d separation fixed", unit(mean(*partial_pair(h, i, eye(n)))), eye(n))
        eq("A3d separation fixed right", unit(mean(*partial_pair(h, i, eye(n), False))), eye(n))
        ratios.append(j(h, i, i)/np.sqrt(diag(h)).sum()**2)
        eq("A3d separation formula", ratios[-1], n*(n**4+n-1)/(n*n+n-1)**2)
    metrics["Kronecker"] = {"half_step_costs": costs, "grid_ratios": ratios}


def sharing():
    a = spd(5)
    bs = [spd(5) for _ in range(4)]
    weights = [0., .1, 2., 1.]
    b = sum(w*z for w, z in zip(weights, bs))
    f = np.array([np.sqrt(w)*fidelity(a, z) for w, z in zip(weights, bs)])
    n = mean(a, b)
    eq("A3e sum and optimizer", sum(w*j(a, z, n) for w, z in zip(weights, bs)), fidelity(a, b)**2)
    ratio = fidelity(a, b)**2/(f @ f)
    yes("A3e strict penalty", ratio > 1)
    le("A3e upper", ratio, min(5, f.sum()**2/(f @ f)))
    eq("A3e same rays", mean(a, 4*b), n/2)
    eq("A3e lower equality", fidelity(a, 5*b)**2, fidelity(a, b)**2+fidelity(a, 4*b)**2)
    for d, k in [(5, 3), (3, 5)]:
        cnt = np.bincount(np.arange(k) % d, minlength=d)
        terms = [diag(eye(d)[i % d]/cnt[i % d]) for i in range(k)]
        def f2(c):
            return np.sqrt(eigvalsh(c)).sum()**2
        eq("A3e rank upper equality", f2(sum(terms))/sum(map(f2, terms)), min(d, k))
    metrics["sharing_ratio"] = ratio


def adversary(a, m, rho):
    if rho<=0:raise ValueError("use the nominal center directly at zero")
    h, x = inv(m), power(a)
    w, u = eigh(h)
    z = diag(u.T @ a @ u)
    def radius2(g):
        return z @ (w/(g-w))**2
    low, high = w[-1], w[-1]+1.
    while radius2(high) > rho**2:
        high = low+2*(high-low)
    for _ in range(100):
        mid = (low+high)*.5
        if radius2(mid) > rho*rho:
            low = mid
        else:
            high = mid
    g = high
    sub = g*eye(len(a))-h
    y = np.linalg.solve(sub, g*x)
    c = y @ y.T
    residuals = dict(stationarity=norm(h @ y-g*(y-x)), primal=abs(norm(y-x)-rho),
        dual_gap=abs(tr(h @ c)-g*rho**2-g*tr(a @ h @ inv(sub))),
        bw_squared=abs(tr(a)+tr(c)-2*fidelity(a, c)-rho**2),
        complementarity=abs(g*(norm(y-x)**2-rho**2)))
    yes("A4b positive dual margin", min(eigvalsh(sub)) > 0)
    for key, value in residuals.items():
        check("A4b "+key, value, 1e-10)
    return c, g, residuals


def robust():
    records = []
    for n in (1, 2, 4, 7):
        a, b = spd(n), spd(n)
        eta = .45
        c = (1-eta)*a+eta*tr(a)/n*eye(n)
        eq("A4a box collapse trace", tr(c), tr(a))
        eq("A4a box Riccati", mean(c, b) @ b @ mean(c, b), c)
        if n > 1:
            yes("A4a hull counterexample", fidelity(c, a)**2 < tr(a)**2)
            mm = mean(c, a)
            yes("A4a endpoint sign", tr((tr(a)/n*eye(n)-a) @ inv(mm)) < 0.)
        N = mean(a, b)
        f = fidelity(a, b)
        eq("A4b radius zero", j(a, b, N), f**2)
        for rho in (.02, .35, 1.2):
            t = rho/np.sqrt(tr(b))
            m = N+t*eye(n)
            c, g, res = adversary(a, m, rho)
            alt = spd(n)
            y, _, _ = adversary(a, alt, rho)
            obj = (f+rho*np.sqrt(tr(b)))**2
            res.update(riccati=norm(m @ b @ m-c), multiplier=abs(g-1/t),
                       minimax_value=abs(j(c, b, m)-obj),
                       outer_stationarity=norm(inv(m) @ c @ inv(m)-b))
            for key, val in res.items():
                check("A4b "+key, val, 1e-10)
            le("A4b saddle outer", obj, j(c, b, alt))
            le("A4b saddle inner", j(y, b, m), obj)
            le("A4b alternative worst", j(c, b, alt), j(y, b, alt))
            for _ in range(6):
                e = rng.normal(size=(n, n))
                lift = power(a)+e*rho/norm(e)
                cov = lift @ lift.T
                le("A4b random feasible BW", tr(a)+tr(cov)-2*fidelity(a, cov), rho**2)
                le("A4b random feasible payoff", j(cov, b, m), obj)
            records.append({"d": n, "rho": rho, "gamma": g, "value": obj, "absolute_errors": res})
    metrics["BW_saddles"] = records
    metrics["BW_max_absolute"] = max(row["max_error"] for k, row in checks.items()
                                    if k.startswith("A4b ") and row["tolerance"] == 1e-10)


def discrete_noise(x, alpha):
    # Uniformly select one signed coordinate; its conditional Gram is scalar.
    m, n = x.shape
    e = eye(m*n).reshape(m*n, m, n)*norm(x)*np.sqrt(alpha*n)
    return np.concatenate((e, -e))


def training():
    a, b = .17, .08
    x, w, p = (rng.normal(size=s) for s in ((3, 2), (4, 2), (3, 4)))
    for label, r, v in [("forward", x, w), ("gradient", x.T, p.T), ("input", p, w.T)]:
        n = r.shape[1]
        t = orth(n) @ spd(n)
        u, z = r @ inv(t), v @ t.T
        target = r @ v.T
        eq("A5a contraction "+label, u @ z.T, target)
        e, d = discrete_noise(u, a), discrete_noise(z, b)
        ke = (e.transpose(0, 2, 1) @ e).mean(0)
        kd = (d.transpose(0, 2, 1) @ d).mean(0)
        eq("A5a error Gram", ke, a*norm(u)**2*eye(n))
        noisy = (u+e[:, None]) @ (z+d).transpose(0, 2, 1)
        eq("A5a unbiased", noisy.mean((0, 1)), target)
        loss = ((noisy-target)**2).sum((2, 3)).mean()
        eq("A5a three traces", loss, tr(ke @ z.T @ z)+tr(kd @ u.T @ u)+tr(ke @ kd))
        eq("A5a variance law "+label, loss, (a+b+n*a*b)*jt(r.T @ r, v.T @ v, t))
    # An invertible batch example, independent of rectangular feature dimensions.
    x, p = rng.normal(size=(3, 5)), rng.normal(size=(3, 4))
    aa, bb = x @ x.T, p @ p.T
    m = mean(aa, bb)
    eq("A5a backward batch optimum", j(aa, bb, m), fidelity(aa, bb)**2)
    eq("A5a reciprocal features", (p/2).T @ (2*x), p.T @ x)
    eq("A5a raw feature obstruction", (1-.5)**2, .25)
    def quant(h):
        return np.clip(np.rint(h), -8, 7)
    def rounded(r, v, t):
        return norm(quant(r @ inv(t)) @ quant(v @ t.T).T-r @ v.T)**2
    r, v = diag([1., 2.]), eye(2)
    t = power(mean(r.T @ r, v))
    eq("A5a deterministic loss reversal", [rounded(r, v, z) for z in (v, t)], [0., 1.])
    eq("A5a surrogate reversal", [jt(r.T @ r, v, z) for z in (v, t)], [10., 9.])
    eq("A5a scale obstruction", rounded(eye(1), eye(1), eye(1)*3), 1.)


def budgets():
    for n in [2, 4]:
        h = spd(n)
        d, s = 1.6, 3.
        for candidate, opt, val in [
            (unit(spd(n))*d**(1/n), unit(h)*d**(1/n), n*(np.linalg.det(h)/d)**(1/n)),
            (eye(n)*s/n, s*power(h)/tr(power(h)), tr(power(h))**2/s),
            (eye(n)*s*.8, eye(n)*s, tr(h)/s)]:
            le("A5b budget lower", val, tr(h @ inv(candidate)))
            eq("A5b budget attained", tr(h @ inv(opt)), val)
        eq("A5b determinant iff", mean(h, inv(h)), h)
    l = diag([1., 2.])
    swap = eye(2)[::-1]
    eq("A5b marginal ambiguity", [tr(inv(l) @ g @ inv(l) @ g.T) for g in (eye(2), swap)], [1.25, 1.])
    # Enumerate centered uncorrelated unit-variance latent entries exactly.
    c, d = spd(2), spd(3)
    g = np.stack([c @ np.array(v).reshape(2, 3) @ d.T
                  for v in itertools.product((-1., 1.), repeat=6)])
    gt = g.transpose(0, 2, 1)
    hl, hr = (g @ gt).mean(0), (gt @ g).mean(0)
    eq("A5b marginal left", hl, c @ c.T*tr(d @ d.T))
    eq("A5b marginal right", hr, d @ d.T*tr(c @ c.T))
    for s in eye(9).reshape(9, 3, 3):
        eq("A5b moment identity", (g @ sym(s) @ gt).mean(0), hl*tr(sym(s) @ hr)/tr(hl))
    yes("A5b budget distinction", norm(unit(diag([4., 1.]))-unit(diag([2., 1.]))) > .1)


def descent():
    # f(x)=1-cos(x), L=1. Exact tree, not a Monte Carlo gradient estimate.
    a, b = diag([4., 1.]), diag([1., 4.])
    m, i = mean(a, b), eye(2)
    eq("A5b improved coefficient", np.sqrt(j(a, b, m)/j(a, b, i)), .8)
    eq("A5b no strict improvement", fidelity(a, 4*a)/np.sqrt(tr(a)*tr(4*a)), 1.)
    delta = 1-np.cos(2.)
    rows = []
    for mat in (i, m):
        for n in [6, 14]:
            V = .01*j(a, b, mat)
            eta = min(1., np.sqrt(2*delta/(n*V)))
            x = np.array([2.])
            avg = 0.
            for _ in range(n):
                g = np.sin(x)
                avg += np.mean(g*g)/n
                y = np.concatenate([x-eta*(g-h) for h in (-np.sqrt(V), np.sqrt(V))])
                le("A5b smooth one step", np.mean(1-np.cos(y)),
                   np.mean(1-np.cos(x))-eta*np.mean(g*g)/2+eta**2*V/2)
                x = y
            bound = 2*delta/(n*eta)+eta*V
            le("A5b nonconvex gradient average", avg, bound)
            le("A5b rate", bound, 2*delta/n+2*np.sqrt(2*delta*V/n))
            rows.append(dict(steps=n, variance=V, exact_average=avg, bound=bound))
    metrics["nonconvex"] = rows
    # Two dimensional preconditioned step, exact four-way noise tree.
    m = spd(2)
    u, v = max(eigvalsh(m)), min(eigvalsh(m))
    eta, n = .3*np.sqrt(v), 6
    x = np.array([[1., 2.]])
    delta = (1-np.cos(x)).sum()
    noise = np.vstack((eye(2), -eye(2))) @ power(a)*np.sqrt(2)
    eq("A5b noise covariance", noise.T @ noise/4, a)
    avg = 0.
    for _ in range(n):
        grad = np.sin(x)
        avg += np.mean((grad**2).sum(1))/n
        x = (x[:, None, :]-eta*(grad[:, None, :]+noise) @ power(m, -.5)).reshape(-1, 2)
    am, bm = tr(a @ inv(m)), tr(b @ m)
    le("A5b preconditioned rate", avg, np.sqrt(u)*(2*delta/(n*eta)+eta*am))
    le("A5b relaxed rate", u, bm/min(eigvalsh(b)))
    le("A5b unrelaxed factor", tr(a), u*am)



def boundaries():
    r = np.random.default_rng(seed+2)
    # Direct curvature formula in the whitened frame.
    a, b = spd(6), spd(6)
    h = a @ b-b @ a
    eq("A1 sectional numerator", -tr((h @ b-b @ h) @ a)/4, -norm(h)**2/4)
    yes("A1 negative curvature", norm(h) > 1e-6)
    eq("A1 commuting zero curvature", diag(diag(a)) @ eye(6)-eye(6) @ diag(diag(a)), np.zeros((6, 6)))
    v = np.sqrt(diag(a)*diag(b))
    d = diag((diag(a)/diag(b))**.25)
    for g in [1, 2, 3, 6]:
        opt = np.sum(v.reshape(-1, g).sum(1)**2)
        eq("A3b diagonal block optimum", mx(a, b, d, g), opt)
        dd = diag(np.repeat(np.linspace(.8, 1.8, 6//g), g)) @ d
        eq("A3b diagonal block equality", mx(a, b, dd, g), opt)
        le("A3b diagonal block lower", opt, mx(a, b, diag(r.uniform(1., 2., 6)), g))
        o = balance(d @ b @ d)
        eq("A3b postrotation envelope", mx(a, b, o @ d, g), jt(a, b, d)*g/6)
        eq("A3a symmetric isotropy", mx(eye(6), b, orth(6), g), g*tr(b))
        if g < 6:
            yes("A3a nonconstant", abs(mx(a, b, eye(6), g)-mx(a, b, orth(6), g)) > 1e-7)
    # Orthogonal equality via the eigenspace splitting, and its failure.
    n = diag([2., 2., .5, .5])
    b0 = diag([.5, .5, 2., 2.])
    a0 = n @ b0 @ n
    eq("A3a eigenspace criterion positive", mx(a0, b0, eye(4), 2), fidelity(a0, b0)**2/2)
    yes("A3a eigenspace criterion obstruction", mx(a0, b0, eye(4), 4) > fidelity(a0, b0)**2)
    h = np.ones((1, 1))
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])/np.sqrt(2)
    eq("A2 Walsh orthogonality", h @ h.T, eye(16))
    eq("A2 Walsh equal diagonal", diag(h @ diag(np.arange(16)) @ h.T), np.full(16, 7.5))
    rot = np.array([[1., -1.], [1., 1.]])/np.sqrt(2)
    eq("A5a same Grams different MSE", norm(rot-np.rint(rot))**2, 4*(1-1/np.sqrt(2))**2)
    eq("A5a preserved Grams", rot.T @ rot, eye(2))
    # Haar first column for two aligned spikes; this suffices for the full statistic.
    x = r.normal(size=(32768, 64))
    sq = x*x/np.sum(x*x, axis=1)[:, None]
    metrics["haar_block_sizes"] = []
    for g in (16, 32):
        p = sq.reshape(len(x), -1, g).sum(2)
        v = ((g+3*p)*(g+2*p)).sum(1)
        exact = haar(diag([4.]+[1.]*63), diag([3.]+[1.]*63), g)
        err = abs(v.mean()-exact)
        se = v.std(ddof=1)/np.sqrt(len(v))
        yes("A3a Haar blocks", err/exact < 4e-5 and err < 6*se)
        metrics["haar_block_sizes"].append(dict(d=64, G=g, samples=len(x), mean=v.mean(),
             analytic=exact, standard_error=se, relative_error=err/exact))
    # Interior worst covariance on a genuine segment.
    aa = diag([4., 1.])
    bb = (aa+2.5*eye(2))/2
    t = mean(bb, bb)
    eq("A4a interior segment slope", tr((2.5*eye(2)-aa) @ inv(t)), 0.)
    for z in np.linspace(0., 1., 21):
        c = (1-z)*aa+z*2.5*eye(2)
        le("A4a genuine hull saddle", fidelity(c, bb)**2, j(bb, bb, t))
        eq("A4a genuine hull affine payoff", j(c, bb, t), j(bb, bb, t))
    # Sharp structured shrinkage on a nontrivial invariant subspace.
    b1 = diag([4., 1., 1., 1.])
    a1 = diag([1., 2., 2., 2.])
    eq("A1 scalar complement", mean(a1, b1)[1:, 1:], np.sqrt(2)*eye(3))
    yes("A1 representation fails", np.linalg.matrix_rank(mean(diag([1., 2., 3., 4.]), b1)-eye(4)) > 1)


# Probability: exact rational cases and Arb, separate diagnostics.
from fractions import Fraction as F
from math import factorial
from functools import lru_cache
# python-flint is an ordinary dependency; the full checkout also ships a binding.
from importlib.util import find_spec
if find_spec("flint") is None:
    sys.path.append(str(root.parent/"track_b_probability"/".tools"/"site"))
import flint, mpmath as mp
from flint import arb as A, ctx
from scipy.special import betainc
if not __debug__: raise RuntimeError('assertions required')
ctx.prec=256
ctx.threads=1
author="Shuang (Yoyo) Wu, Bank of China"
def ball(x):
    if isinstance(x,F): return A(x.numerator)/x.denominator
    return A(x)
def out(x,n=24):
    x=ball(x)
    assert x.is_finite() and x.rad()<A('1e-16'),repr(x)
    return x.str(n)
def rnd(x,n=10):
    r=((x*10**n+A(1)/2).floor()).unique_fmpz()
    assert r is not None
    return f'{int(r)//10**n}.{int(r)%10**n:0{n}d}'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rate(R):
    return (-2*ball(R)*A(2).log()).exp()
def gap(D,R):
    ratio=D/rate(R)
    return dict(mse=out(D),ratio=out(ratio),pct_over=out(100*(ratio-1)),dB=out(10*ratio.log()/A(10).log()))
def pair(B,C,R):
    D=1+B-2*C; L=1+B**2-2*C**2; u=rate(R)
    return dict(q2=out(B),xq=out(C),bias=out(C-1),centered_plugin=out(2*D+D*D),scalar=gap(D,R),bilinear_per_lane=out(L),
                bilinear_ratio=out(L/(2*u-u*u)),bilinear_dB=out(10*(L/(2*u-u*u)).log()/A(10).log()))
def lloyd():
    # Floating seed only. A monotone 16-cell map trap plus uniqueness proves optimality.
    mp.mp.dps=85
    def seed(*x):
        e=[0]+[(a+b)/2 for a,b in zip(x,x[1:])]+[mp.inf]
        def mean(a,b):
            return mp.sqrt(2/mp.pi)*(mp.exp(-a*a/2)-mp.exp(-b*b/2))/(mp.erf(b/mp.sqrt(2))-mp.erf(a/mp.sqrt(2)))
        return tuple(x[i]-mean(a,b) for i,(a,b) in enumerate(zip(e,e[1:])))
    q=mp.findroot(seed,tuple(map(mp.mpf,['.128','.388','.657','.942','1.256','1.618','2.069','2.733'])),tol=mp.mpf('1e-72'))
    q=[A(mp.nstr(x,72)) for x in q]
    eps=A('1e-34')
    c=[-x for x in q[::-1]]+q
    def edges(z): return [None]+[(a+b)/2 for a,b in zip(z,z[1:])]+[None]
    def moments(z):
        e=edges(z); P=[A(0)]+[(1+(t/A(2).sqrt()).erf())/2 for t in e[1:-1]]+[A(1)]
        H=[A(0)]+[(-t*t/2).exp()/(2*A.pi()).sqrt() for t in e[1:-1]]+[A(0)]
        return [(P[i+1]-P[i],H[i]-H[i+1]) for i in range(16)]
    for sign in [-1,1]:
        z=[x+eps*sign for x in c]
        assert all(sign*(x-h/p)>0 for x,(p,h) in zip(z,moments(z)))
    z=[x+A(0,eps) for x in c]
    B=sum(x*x*p for x,(p,h) in zip(z,moments(z)))
    assert B.overlaps(sum(x*h for x,(p,h) in zip(z,moments(z))))
    return dict(centroids_positive=[out(x,26) for x in z[8:]],trap_radius='1e-34',**pair(B,B,4))
LEVEL=(F(0),F(1,2),F(1),F(3,2),F(2),F(3),F(4),F(6))
STEPS=[(ball((a+b)/2),ball(b-a)) for a,b in zip(LEVEL,LEVEL[1:])]
@lru_cache(None)
def const(n,prec):
    b=A(n-1)/2
    return b,2*(A(n)/2).gamma()/(A.pi().sqrt()*b.gamma())
def tail(n,x):
    # |sqrt(n) U_1| truncated moments of order 0,1,2.
    b,c=const(n,ctx.prec)
    v=1-x*x/n
    if v<=0:return A(0),A(0),A(0)
    assert v>0
    p=v.beta_lower(b,A(1)/2,regularized=True)
    h=c*A(n).sqrt()/(n-1)*v**b
    return p,h,p+(n-1)*x*h/n
def curve(n,t):
    a=b=A(0)
    for k,l in STEPS:
        p,h,_=tail(n,k*t)
        a+=2*l*k*p; b+=l*h
    return 1+t*t*a-2*t*b,2*(t*a-b),t*t*a,t*b
def bis(f,a,b,steps=112):
    a,b=ball(a).mid(),ball(b).mid()
    assert f(a)<0 and f(b)>0
    for i in range(steps):
        m=(a+b)/2; v=f(m)
        if v<0:a=m
        elif v>0:b=m
        else:raise ArithmeticError('increase precision')
    return a.union(b)
def certify_shape(n):
    # D''(t)/2 = A(t) - t sum(l*k^2*f_abs(kt)); A'=-2 sum(l*k^2*f_abs(kt)).
    b,c=const(n,ctx.prec)
    def U(t):
        return c/A(n).sqrt()*sum(l*k*k*(1-(k*t)**2/n).max(A(0))**(b-1) for k,l in STEPS)
    count=0
    def check(a,z,depth=0):
        nonlocal count
        count+=1
        assert depth<32
        m=(a+z)/2; h=(z-a)/2; d,v,B,_=curve(n,m)
        up=U(a); lo=U(z)
        # A monotone, with certified derivative majorant
        w=B/m**2+A(0,2*h*up)-a.union(z)*lo.union(up)
        if w>0: return
        if not (v+2*A(0,h)*w).contains(0): return
        check(a,m,depth+1);check(m,z,depth+1)
    check(A(1)/8,A(2))
    assert 1-tail(n,A(1)/2)[2]>A('.02')
    t=bis(lambda t:curve(n,t)[1],'.38','.55')
    return t,count
def marginal(n):
    b,c=const(n,ctx.prec)
    def density_diff(x):
        return c/A(n).sqrt()*(1-x*x/n)**(b-1)-(2/A.pi()).sqrt()*(-x*x/2).exp()
    x1=bis(density_diff,0,A(3).sqrt())
    x2=bis(lambda x:-density_diff(x),A(3).sqrt(),3)
    def err(t):return tail(n,t)[0]-(t/A(2).sqrt()).erfc()
    tv=err(x1)-err(x2)
    assert err(x1)>0>err(x2)
    J=(c/(2*A(n).sqrt()))**(A(1)/3)*A(n).sqrt()*A.pi().sqrt()*((b+2)/3).gamma()/(((b+2)/3)+A(1)/2).gamma()
    return dict(tv=out(tv),crossings=[out(x1),out(x2)],tail_at_2=out(tail(n,A(2))[0]),
                tail_difference_at_2=out(err(A(2))),kurtosis=out(A(3)*n/(n+2)),PD=out(J**3/12))
def sphere(n):
    t0,nodes=certify_shape(n);d0=curve(n,t0)[0]
    row=dict(G=n,marginal=marginal(n),critical_cover_nodes=nodes,t0=out(t0),min_mse=out(d0),
             rate=out(4+A(8)/n),energy_variance_gaussian=out(A(2)/n))
    results={}
    for kind,r,f in [('MX',A(2),8),('NV',A(9)/8,A(51)/8),('NV2',A(17)/15,A(51)/8)]:
        a=bis(lambda x:curve(n,x*r)[0]-curve(n,x)[0],t0/r,t0)
        c=f*a; worst=curve(n,a)[0]
        assert a<t0<r*a and worst<A('.02')
        if n==32 and kind=='MX':
            assert rnd(c,13)=='2.8371223993264'
        row[kind]=dict(c=out(c,25),t_range=[out(a),out(a*r)],max_mse=out(worst),
                       sawtooth=out(worst-d0),factor=out(worst/d0))
        results[kind]=(c,worst)
    row['same_G_worst_ratio']=out(results['MX'][1]/results['NV'][1])
    return row,results

def scales(kind):
    if kind=='MX':return [F(2)**i for i in range(-127,128)]
    return [F(i,512) for i in range(8)]+[F(8+m,8)*F(2)**e for e in range(-6,9) for m in range(8) if (e,m)!=(8,7)]
def cells(kind):
    grid=scales(kind)
    if kind=='MX':cuts=[4*x for x in grid[1:]]
    else:cuts=[3*(a+b) for a,b in zip(grid,grid[1:])]
    return zip(grid,[F(0)]+cuts,cuts+[None])
def moment_max(n,h,r):
    if r is None:
        return (h/A(2).sqrt()).erfc(),(2/A.pi()).sqrt()*(-h*h/2).exp()
    if r<=h:return A(0),A(0)
    P=(r/A(2).sqrt()).erf()**(n-1)
    return (P*((r/A(2).sqrt()).erf()-(h/A(2).sqrt()).erf()),
            P*(2/A.pi()).sqrt()*((-h*h/2).exp()-(-r*r/2).exp()))
# Radial integrals are calculated by an alternating Taylor polynomial with
# absolute pointwise remainder <= (R^2/2)^N/N! against Lebesgue volume.
@lru_cache(None)
def radial_params(n):
    N=464
    v=A(96)**(n//2)/factorial(n//2)
    err=v*A(96)**N/factorial(N)
    assert err<A('1e-85')
    return N,err,A(1)/(2**(n//2-1)*factorial(n//2-1))
def moment_rad(n,h,z):
    # z is the squared edge from the decision; never square sqrt(192).
    assert z>=0 and z<=192
    if z<=h*h:return A(0),A(0)
    assert z>h*h, "unresolved radial cell"
    N,err,coef=radial_params(n)
    b,c=const(n,ctx.prec)
    y=h*h; v=z-y
    assert v>0 and z<=192
    H=(2/A.pi()).sqrt()*(-y/2).exp()*(v/2).gamma_lower(b+1,regularized=1)
    U=(v/z).beta_lower(b,A(1)/2,regularized=True)
    base=v**b; J=base/(n-1)
    P=A(0); w=A(1); L=z**(n//2)*U
    for j in range(N):
        if j:
            base*=z
            J=(base+2*j*y*J)/(n-1+2*j)
            L*=z;w/=(-2*j)
        P+=w*(L-c*h*J)/(n+2*j)
    return coef*P+A(0,err),H
def gaussian(n,kind,c,rms,second=False):
    old=ctx.prec
    ctx.prec=512
    if rms:
        rho,fac=(A(2),8) if kind=='MX' else ((A(17)/15 if second else A(9)/8),A(51)/8)
        cc=fac*bis(lambda a:curve(n,rho*a)[0]-curve(n,a)[0],'.33','.44',steps=392)
        assert c.contains(cc)
        c=cc
    B=C=A(0);active=0
    cap=A(192)
    tested=above=0
    def limit(v):
        nonlocal tested,above
        if v is None:return cap
        # v is rational; cross multiply the exact squared comparison.
        lhs=ball(v*v*n); rhs=cap*c*c
        tested+=1
        if lhs<rhs:
            z=lhs/(c*c)
            assert z<cap
            return z
        if lhs>rhs or lhs==rhs:
            above+=1
            return cap
        raise ArithmeticError("unresolved cutoff")
    if rms:
        for _,l,u in cells(kind): limit(u)
        assert above>0
    for s,l,u in cells(kind):
        if not s: continue
        t=ball(s)
        if rms:
            lo=limit(l); hi=limit(u)
            if lo==cap:break
            assert lo<hi and hi<=cap
            fn=moment_rad
        else:
            lo=ball(l);hi=None if u is None else ball(u)
            fn=moment_max
            if lo>=16:break
        active+=1
        for k,j in STEPS:
            p,m=fn(n,k*t,hi); q,h=fn(n,k*t,lo)
            B+=t*t*(2*j*k)*(p-q);C+=t*j*(m-h)
    # For omitted blocks, |Q_i| <= 2|X_i|. MX/NV std-max first
    # omitted lower edge >=16. RMS cuts at ||X||^2=192.
    if rms:
        rem=A(96).gamma_upper(n//2+1,regularized=1)
    else:
        rem=n*(A(16)/A(2).sqrt()).erfc()+16*(2/A.pi()).sqrt()*A(-128).exp()
    B+=A(0,4*rem); C+=A(0,2*rem)
    assert B.rad()<A('1e-20') and C.rad()<A('1e-20')
    ctx.prec=old
    return dict(cells=active,squared_cutoff_checks=tested,at_or_above=above,unresolved=0,tail_energy_upper=out(rem),**pair(B,C,4+A(8)/n))
def uniform_bounds(n,kind,best,second=False):
    # Distinct directions: at most 15^n. Integrate a one-sided cap union bound.
    b,c=const(n,ctx.prec)
    delta=bis(lambda d:15**n*c*d**b/(2*(n-1))-(1-d).sqrt(),'.00001','.01')
    lower=delta*(n-1)/(n+1)
    # Any lane at |x|>=1.25s has relative error <=1/5 for
    # |x|<=7.5s, increased to 1/4 for the MX tail up to 8s.
    rel=A(1)/(4 if kind=='MX' else 5)
    scale=A(1)/4 if kind=='MX' else (A(8)/45 if second else A(3)/17)
    cut=bis(lambda x:1-n*tail(n,x)[0],1,3)
    p,_,e=tail(n,cut)
    EM2=cut**2+n*(e-cut**2*p)
    upper=rel**2+scale**2*EM2/16
    return dict(opt=[out(lower),out(best)],std=[out(lower),out(upper)],crest_second_upper=out(EM2))

def softmin(n,kind):
    # Entropic lower bound on Gaussian sample-optimal distortion. No gridding.
    beta,t=(9,A(1)/100) if kind=='MX' else (56,A(1)/200)
    a=1+2*beta*(1-t)
    assert beta>0 and a>2*beta
    Z=0
    for s in scales(kind):
        Y=[ball(s*y) for y in LEVEL]
        edges=[A(0)]+[(u+v)/2 for u,v in zip(Y,Y[1:])]+[None]
        M=A(0)
        for y,l,h in zip(Y,edges,edges[1:]):
            mu=2*beta*y/a
            def E(z):return A(1) if z is None else ((a/2).sqrt()*(z-mu)).erf()
            M+=(-beta*y*y*(1-2*beta/a)).exp()*(E(h)-E(l))/a.sqrt()
        Z+=M**n
    return t-Z.log()/(n*beta)
def gridtest(n,kind,c):
    g=scales(kind)
    assert len(g)==(255 if kind=='MX' else 127)
    assert (g[0],g[-1])==((F(2)**-127,F(2)**127) if kind=='MX' else (0,448))
    def nearest(y,levels):
        return min(range(len(levels)),key=lambda i:(abs(levels[i]-y),i%2))
    for tab in [LEVEL,g]:
        for i,(x,y) in enumerate(zip(tab,tab[1:])):
            assert nearest((x+y)/2,tab)==i+(i%2)
    x=[F(j,8) for j in [0,1,2,2,3,3,4,5,5,6,7,8,8,9,14,21]]*(n//16)
    assert sum(a*a for a in x)==n
    def code(i):
        s=g[i]
        ix=[nearest(a/s,LEVEL) if s else 0 for a in x]
        y=[s*LEVEL[j] for j in ix]
        B=sum(a*a for a in y)/n;C=sum(a*b for a,b in zip(x,y))/n
        return 1+B-2*C,B,C,ix
    def index(a):
        for i,(_,l,h) in enumerate(cells(kind)):
            if a>ball(l) and (h is None or a<ball(h)):return i
        raise RuntimeError('boundary')
    res={}
    vals=[code(i) for i in range(len(g))]
    for name,i in [('std',index(ball(max(x)))),('rms',index(c)),
                   ('opt',min(range(len(g)),key=lambda j:vals[j][0]))]:
        d,B,C,ix=vals[i]
        res[name]=dict(scale_byte=i,scale=str(g[i]),magnitude_codes=ix,exact_mse=str(d),
                       **pair(ball(B),ball(C),4+A(8)/n))
    return res
def shells():
    # Exhaust the Walsh signs on the support. Integer Walsh entries prior to 1/sqrt(d).
    from scipy.linalg import hadamard
    H=hadamard(64).astype(np.int64)
    signs=np.array(list(itertools.product([-1,1],repeat=8)),dtype=np.int64)
    results={}
    for label,q in [('one_spike',[8]+[0]*7),('contaminated',[8]+[1]*7),('flat_support',[1]*8)]:
        z=(signs*np.array(q))@H[[0,1,2,3,16,17,32,48]]
        energy=sum(v*v for v in q)
        e=(z*z).reshape(-1,4,16).sum(axis=2)
        assert np.all(e.sum(axis=1)==64*energy) and np.all(e.sum(axis=0)==256*16*energy)
        k=F(sum(int(r)**4 for r in z[:,0]),256*energy**2)
        assert k==3-F(2*sum(r**4 for r in q),energy**2)
        if label=='one_spike':assert np.all(e==16*energy) and k==1
        results[label]=dict(kurtosis=str(k),max_relative=str(F(int(abs(e-16*energy).max()),16*energy)))
    n=128;d=4096;x=A(1)/2;p=A(n)/d
    def bound(r):
        q=p*r
        return (-A(d)/2*(p*(p/q).log()+(1-p)*((1-p)/(1-q)).log())).exp()
    exact=0
    for r in [1-x,1+x]:
        q=p*r
        prob=q.beta_lower(n//2,(d-n)//2,regularized=1) if r<1 else (1-q).beta_lower((d-n)//2,n//2,regularized=1)
        assert prob<bound(r)
        exact+=prob
    # Independent Gaussian coordinates before rotation, compared against realized total.
    rng=np.random.default_rng(313)
    E=rng.chisquare(n,size=(32768,d//n))
    hits=int((np.abs(E/E.mean(axis=1,keepdims=True)-1)>.5).any(axis=1).sum())
    results['haar_or_gaussian']=dict(d=d,G=n,relative='1/2',single_tail=out(exact),
        union_from_beta=out(32*exact),KL_union=out(32*(bound(1-x)+bound(1+x))),
        diagnostic_hits=hits,draws=len(E))
    # A very heavy scale mixture: normalized energies invariant even if fourth moment diverges.
    E=E[:2048];Z=E*(1+rng.pareto(3,(len(E),1)))**2
    assert np.allclose(E/E.mean(1,keepdims=True),Z/Z.mean(1,keepdims=True),rtol=1e-13,atol=0)
    results['pareto3_times_gaussian_diagnostic']=len(E)
    return results
def fisher():
    # Two additive layers feeding a uniformly sampled binary head.
    models=[([1,2],[2,1],[1,3]),([2,3],[1,2],[4,1])]
    eta=F(2001,1000000); stats={}
    for weighted in [False,True]:
        amps=[]; terms=[]; rational=[]
        for u,v,s in models:
            m=[F(a,b*(w if weighted else 1)) for a,b,w in zip(u,v,s)]
            X=sum(a*a/q for a,q in zip(u,m))
            B=sum((w*b)**2*q for w,b,q in zip(s,v,m))
            rational.append(str(X*B))
            terms.append(eta*X*B/4)
            if weighted:assert X*B==sum(a*b*w for a,b,w in zip(u,v,s))**2
            amps.append([ball(eta*X*q*(b*w)**2).sqrt() for q,b,w in zip(m,v,s)])
        S=sum(terms); exact=rem=A(0)
        for i in [0,1]:
            for a,b in itertools.product([-1,1],repeat=2):
                y=a*amps[0][i]+b*amps[1][i]
                exact+=y.cosh().log()/8;rem+=y**4/96
        assert ball(S)-rem<exact<ball(S)
        stats['weighted' if weighted else 'plain']=dict(layer_products=rational,quadratic=str(S),
             delta_nll=out(exact),ppl_factor=out(exact.exp()),fourth_upper=out(rem))
    assert F(stats['weighted']['quadratic'])<F(stats['plain']['quadratic'])
    assert A(stats['weighted']['delta_nll'])<A(stats['plain']['delta_nll'])
    W=np.array([[1,0],[1,0],[0,1],[0,1]])
    assert np.array_equal(W.T@np.diag([1,3,1,3])@W,2*(W.T@W))
    stats['counterexample']='W=(e1,e1,e2,e2)^T; diag F=(1,3,1,3); B_F=2B'
    return stats
def rates():
    rr={}
    for r in [F(4),F(17,4),F(9,2)]:
        u=rate(r)
        assert 2*u-u*u+4*ball(r)*A(2).log()*u*(1-u)<1
        rr[str(r)]={'one':out(u),'two':out(2*u-u*u)}
    # Exhaust rational small budgets for the sharp spectrum-independent coefficient.
    def f(i,j):return F(1)-(1-F(1,4)**i)*(1-F(1,4)**j)
    for a,b,c,d in itertools.product(range(6),repeat=4):
        assert f(a+c,b+d)<=f(a,b)*f(c,d)
        assert 1/f(a,b)+1/f(c,d)<=1+1/f(a+c,b+d)
    return dict(gaussian=rr,scalar_PD=out(A.pi()*A(3).sqrt()/2),
                lloyd16=lloyd(),submultiplicative_checks=6**4)
def empirical(n,kind,c):
    """Seeded diagnostics; ideal independent draws assumed for statistical error only."""
    rng=np.random.default_rng(20261229+n)
    grid=np.array(list(map(float,scales(kind))))
    cuts=np.array([float(v) for s,v,u in cells(kind)][1:])
    levels=np.array(list(map(float,LEVEL)));mid=(levels[1:]+levels[:-1])/2
    # Simulated SSE is tie invariant. This is not the wire oracle.
    def distortion(x,s):
        s=s[:,None]
        e=x-levels[np.searchsorted(mid,x/s)]*s
        return (e*e).sum(axis=1)
    res=[]
    for block in range(64):
        X=np.abs(rng.standard_normal((4096,n)))
        R=np.sqrt(rng.chisquare(n+2,(len(X),1)))
        X*=R/(X**2).sum(axis=1,keepdims=True)**.5
        assert np.all((R>np.sqrt(n)/16)&(R<16*np.sqrt(n)))
        M=X.max(axis=1)
        ds=distortion(X,grid[np.searchsorted(cuts,M)])
        dr=distortion(X,grid[np.searchsorted(cuts,float(c)*R[:,0]/np.sqrt(n))])
        best=np.minimum(ds,dr)
        for t in grid:
            if t==0:continue
            take=(M>t/4)&(M<=6*t+np.sqrt(best))
            if not take.any():continue
            err=distortion(X[take],np.full(int(take.sum()),t))
            best[take]=np.minimum(best[take],err)
        res.append(np.column_stack((ds,dr,best))/R**2)
    data=np.vstack(res);ans={}
    for key,y in zip(['std','rms','opt'],data.T):
        # Pair variance one-sided Chernoff inversion followed by two-sided Bernstein.
        # [0,1] for all three policies, all radii, even with clipping.
        m=len(y)//2; T=np.log(3000.)
        v=np.mean((y[:m]-y[m:])**2)/2
        sigma_upper=(np.sqrt(T/m)+np.sqrt(T/m+4*v))/2
        radius=sigma_upper*np.sqrt(2*T/len(y))+2*T/(3*len(y))
        ans[key]=dict(samples=len(y),mean=float(y.mean()),stat_halfwidth=float(radius),
                      ratio_estimate=float(y.mean()*2**(8+16/n)))
    return ans

# R1 regression panel. Externally all paired transforms use rows.
def validate(h):
    x=np.asarray(h)
    if (x.dtype.kind!='f' or x.ndim!=2 or x.shape[0]!=x.shape[1] or not len(x)
        or not np.isfinite(x).all() or not np.array_equal(x,x.T)):
        raise ValueError("require a finite symmetric floating Gram")
    # Fail closed at unresolved rank; exact binary entries, no ridge.
    h=x.astype(float)
    scale=np.max(abs(h))
    if not scale or eigvalsh(h/scale)[0] <= 16*len(h)*np.finfo(float).eps:
        if len(h)>64:
            raise ValueError("indeterminate SPD rank")
        with mp.workdps(90):
            if not scale or mp.eigsy(mp.matrix(h.tolist())/float(scale),eigvals_only=True)[0] <= mp.mpf('1e-65'):
                raise ValueError("singular, indefinite or indeterminate")
            return h
    try: np.linalg.cholesky(h)
    except np.linalg.LinAlgError as e:raise ValueError("require SPD; no silent floor") from e
    return x.astype(float)

def scored(a,b,tw,G):
    tx=inv(tw).T
    x=blocks(tx.T@a@tx,G);y=blocks(tw.T@b@tw,G)
    eq("C1 duality",tx@tw.T,eye(len(a)))
    raw=j(a,b,tw@tw.T)
    eq("C1 raw",raw,x.sum()*y.sum())
    eq("C1 covariance",x@y,raw/len(x)+(x-x.mean())@(y-y.mean()))
    return dict(J=raw,proxy=raw/len(x),actual=x@y,x=x.tolist(),y=y.tolist())

def reversal():
    I=eye(32)
    a=diag(np.repeat([16.,1.],32))
    t=np.kron(np.array([[1.,1.],[1.,-1.]])/np.sqrt(2),I)
    before=scored(a,a,eye(64),32);after=scored(a,a,t,32)
    eq("C1 missing rotation",[before['proxy'],before['actual'],after['actual']],[147968,263168,147968])
    a,b=[np.kron(v@v.T+.01*eye(2),I) for v in np.random.default_rng(3).normal(size=(2,2,2))]
    full=power(mean(a,b));cs=diag((diag(a)/diag(b))**.25)
    result=dict(identity=scored(a,b,eye(64),32),CS=scored(a,b,cs,32),Full=scored(a,b,full,32))
    result['Full_balanced']=scored(a,b,full@balance(full.T@b@full).T,32)
    for label,ref in [('CS',(4992.364074241101,5017.850718184944)),('Full',(4923.389031224898,5502.075895968713))]:
        for key,target in zip(('proxy','actual'),ref):
            check('C1 seed3 '+label+key,abs(result[label][key]/target-1),1e-9)
    assert result['Full']['actual']>result['CS']['actual'] and result['Full']['proxy']<result['CS']['proxy']
    eq('C1 balance',result['Full_balanced']['actual'],result['Full']['proxy'])
    return dict(aligned=[before,after],seed3=result)

def nested():
    from scipy.linalg import hadamard
    n=32;H=hadamard(n)/np.sqrt(n);P=np.ones((n,n))/n
    a=4*eye(n)+2.2*P;b=eye(n)+98.2*P
    nu=np.array([.25]+[2.]*(n-1));h=diag(H.T@b@H)
    values=[]
    for r in range(n+1):
        c=np.sqrt(h[r:]@nu[r:]**2/h[r:].sum()) if r<n else 1.
        U=H[:,:r].copy()
        if r==0:assert U.base is None and U.nbytes==0
        def op(q):return c**q*eye(n)+(U*(nu[:r]**q-c**q))@U.T
        eq("C2 dual",op(-.5)@op(.5),eye(n))
        value=scored(a,b,op(.5),32)['J']
        eq("C2 all ranks",value,7534.24 if r else 16952.04)
        fixed=j(a,b,eye(n)+(U*(nu[:r]-1))@U.T)
        values.append([r,c,value,fixed])
    eq("C2 fixed one",[v[-1] for v in values[1:3]],[8303.04,8338.24])
    nu=np.array([100.,3.,.5,.5]);h=np.array([1e-6,1.,8.009999*2/3,8.009999*2/3])
    eq("C2 equal diagonals",diag(hadamard(4)@diag(h*(nu**2-1))@hadamard(4).T),np.zeros(4))
    gain=gain_order(nu,h)
    paircost=[]
    for i in range(4):
        ids=np.arange(4)!=i
        paircost.append((h[i]*nu[i]+np.sqrt(h[ids].sum()*(h[ids]@nu[ids]**2)))**2)
    assert gain[0]==np.argmin(paircost)==1 and np.argmax(abs(np.log(nu)))==0
    closed=(h.sum()**2-np.array(paircost))/(h.sum()**2-(h@nu)**2)
    assert closed[0]<.002 and closed[1]>.997
    return dict(projector=values,gain_order_zero_based=gain,rank_one=paircost,closed=closed.tolist())

def wush_ball():
    from scipy.linalg import block_diag,hadamard
    def published(x,w):
        # WUSH (5)-(8), Algorithm 1 at damping zero, not a raw data SVD.
        d=x.shape[1]
        lx=np.linalg.cholesky(x.T@x/len(x))
        lw=np.linalg.cholesky(w.T@w/len(w))
        u,s,vt=svd(lw.T@lx)
        h=hadamard(d)/np.sqrt(d)
        tx=(lw@u/np.sqrt(s))@h.T
        tw=(lx@vt.T/np.sqrt(s))@h.T
        eq("WUSH duality",tx@tw.T,eye(d))
        eq("WUSH mean W",tw.T@(w.T@w/len(w))@tw,(h*s)@h.T)
        eq("WUSH mean X",tx.T@(x.T@x/len(x))@tx,(h*s)@h.T)
        return tx,tw
    x=eye(2);w=np.vstack((x,np.zeros((6,2))))
    tx,tw=published(x,w)
    eq("WUSH 2 vs 8",[tw@tw.T,tx.T@tx,tw.T@tw],[2*x,.5*x,2*x])
    eq("WUSH raw witness",tw@tw.T/2,mean(x.T@x,w.T@w))
    for d in (2,4,8,16,32):
        x=rng.normal(size=(d+3,d));w=rng.normal(size=(d+5,d))
        a,b=x.T@x,w.T@w
        tx,tw=published(x,w)
        scale=(len(x)/len(w))**.25
        eq("WUSH mean metric",tw@tw.T,mean(a,b)/scale**2)
        raw=tw*scale
        eq("WUSH raw metric",raw@raw.T,mean(a,b))
        eq("WUSH raw dual",tx/scale@raw.T,eye(d))
        eq("WUSH raw balance",raw.T@b@raw,(tx/scale).T@a@(tx/scale))
        for G in range(1,d+1):
            if not d%G:
                for t in (tw,raw):
                    eq("WUSH grouping",scored(a,b,t,G)['actual'],fidelity(a,b)**2*G/d)
        tw=raw
        for rho in [0.,.01,.4,3.]:
            m=tw@tw.T+rho/np.sqrt(tr(b))*eye(d)
            C=m@b@m;Y=m@inv(tw@tw.T)@power(a)
            eq("A4 lift",Y@Y.T,C)
            eq("A4 polar",Y.T@power(a),power(power(a)@C@power(a)),2e-8)
            eq("A4 original center",tr(a)+tr(C)-2*fidelity(a,C),rho*rho,2e-8)
            if rho==0:
                eq("A4 center",C,a)
                continue
            aa=block_diag(a,rho**2);bb=block_diag(b,tr(b))
            z=mean(aa,bb)
            eq("A4 augmented metric",z[:-1,:-1]+z[-1,-1]*eye(d),m)
            eq("A4 augmented minimum",j(aa,bb,z),j(C,b,m))
    val=j(diag([1.,4.]),eye(2),diag([2.,1.]))
    assert val==13.5>(2+np.sqrt(2))**2
    return val

def stress():
    # High precision against actual FP32 and FP64 inputs; no certified FP bounds.
    mp.mp.dps=90
    I=mp.eye(2);rows=[]
    def trace(x):return x[0,0]+x[1,1]
    def sqrtm(x):
        det=mp.sqrt(mp.det(x));return (x+I*det)/mp.sqrt(trace(x)+2*det)
    def fid(x,y):return mp.sqrt(trace(x*y)+2*mp.sqrt(mp.det(x)*mp.det(y)))
    for dtype in (np.float32,np.float64):
        aligned=diag(np.array([1]+[1e-8]*31,dtype=dtype))
        b=validate(aligned)
        for rho in (0,.1):
            actual=mean(b,b)+rho*eye(32)/np.sqrt(tr(b))
            eq("C3 aligned radius",norm((actual-eye(32))@power(b)),rho)
            eq("C3 aligned lower",fidelity(b,b)**2,j(b,b,eye(32)))
        for eps in (1.,.1,1e-8,1e-14):
            Q=np.array([[.8,-.6],[.6,.8]])
            b=diag([1.,eps])
            a=sym(Q@b@Q.T)
            x,y=[mp.matrix(z.astype(dtype).astype(float).tolist()) for z in (a,b)]
            if mp.det(x)<=0 or mp.det(y)<=0:
                rows.append(dict(dtype=dtype.__name__,eps=eps,status="cast non-SPD: rejected"))
                continue
            R=sqrtm(y);base=R**-1*sqrtm(R*x*R)*R**-1
            for rad in (0,.1,10):
                r=mp.mpf(rad);m=base+I*r/mp.sqrt(trace(y));C=m*y*m
                dist=mp.sqrt(abs(trace(x)+trace(C)-2*fid(x,C)))
                value=(fid(x,y)+r*mp.sqrt(trace(y)))**2
                X=sqrtm(x); lo=mp.mpf(0);hi=mp.eigsy(m,eigvals_only=True)[0]
                if rad:
                    for _ in range(245):
                        t=(lo+hi)/2
                        if mp.norm(t*(m-t*I)**-1*X)<r:lo=t
                        else:hi=t
                Y=m*(m-lo*I)**-1*X
                residuals=dict(radius=abs(dist-r),riccati=mp.norm(base*y*base-x),
                    inverse=mp.norm(m*m**-1-I),payoff=abs(trace(C*m**-1)*trace(y*m)-value),
                    inner=abs(trace(Y*Y.T*m**-1)*trace(y*m)-value))
                assert fid(x,y)**2<=trace(x)*trace(y)+mp.mpf("1e-65")
                assert max(residuals.values())<mp.mpf('1e-33')
                rows.append(dict(dtype=dtype.__name__,eps=eps,rho=rad,errors={k:float(v) for k,v in residuals.items()}))
    return rows

def boundaries_r2():
    for s in (1e-200,1e-16,1.,1e120):
        for z in ([1.,2.,3.,6.],[3.,3.,3.,3.],[1.,1.,1.+1e-13,1.]):
            t=diag(z)*s;o=balance(t)
            check('A2 relative scale',max(abs(diag(o@(t/s)@o.T)/np.mean(z)-1)),1e-12)
    for x in [diag([-1e-2,1.]),diag([1.,0.]),diag([np.nan,1.]),np.array([[1.,.9],[0.,1.]]),eye(2,dtype=int)]:
        try:validate(x)
        except ValueError:continue
        raise AssertionError("invalid input accepted")
    h=diag([1.,0.])
    eq("A1 simultaneous singular",j(h,h,eye(2)),1.)
    for n in [16,32]:
        x=diag(np.repeat([4.,1.],n//2));y=5*eye(n)-x
        eq("A3 weighted sharing",j(eye(n),9*x+y,mean(eye(n),9*x+y)),(n/2*(np.sqrt(37)+np.sqrt(13)))**2)
        for terms,target in [([(1,(x-eye(n))/3),(1,(y-eye(n))/3)],2),([(1,eye(n)),(0,0*x)],1)]:
            ks=[w*B for w,B in terms if w>0 and np.any(B)]
            eq("A3 inactive/PSD sharing",tr(power(sum(ks)))**2/sum(np.sqrt(eigvalsh(B)).sum()**2 for B in ks),target)
    signs=np.array([-1.,1.])
    eq("A5 zero product error",np.mean((signs*1)**2),1.)
    assert np.var(signs*0)==0 and np.mean(signs*0)!=1 and 1>2*.5/(100*.1)+.1
    eq("B4 dependence",np.mean((2*signs+1)**2),5)
    eq("B4 cancellation",norm(signs-signs),0)
    return dict(A5_covariance_only=[1.,.2],A5_zero_input=[1.,0.],B4_dependent=[5.,3.])


def codec_checks():
    # Exact rational tie tests; reference bytes do not emulate floating kernels.
    from bisect import bisect_right
    def nearest(x,tab):
        return min(range(len(tab)),key=lambda k:(abs(x-tab[k]),k%2))
    for tab in (LEVEL,scales('NV')):
        for i,(x,y) in enumerate(zip(tab,tab[1:])):
            m=(x+y)/2; delta=(y-x)/2**32
            assert [nearest(m+t,tab) for t in (-delta,0,delta)]==[i,i+i%2,i+1]
    grid=scales('MX')
    def mxbyte(x):return max(0,bisect_right(grid,x/4)-1)
    for i,s in enumerate(grid[1:],1):
        assert [mxbyte(4*s*(1+F(k,2**32))) for k in (-1,0,1)]==[i-1,i,i]
    assert mxbyte(F(0))==0 and mxbyte(F(2)**140)==254
    def nvbyte(z):return nearest(z,scales('NV'))
    assert nvbyte(F(15,1024))==nvbyte(F(751,51200))==8
    assert nvbyte(F(17,16)+F(1,10**10))==57
    def decode(code):
        if type(code)!=int or not 0<=code<=126:raise ValueError
        return scales('NV')[code]
    try:decode(1.9)
    except ValueError:pass
    else:raise AssertionError
    def pack(x,s):
        codes=[((8 if t<0 else 0)+nearest(abs(t)/s,LEVEL)) if s else 0 for t in x]
        wire=bytes(i+16*j for i,j in zip(codes[::2],codes[1::2]))
        rec=[q for b in wire for q in (b&15,b>>4)]
        assert codes==rec
        return [(-1 if q>=8 else 1)*s*LEVEL[q%8] for q in rec]
    def errs(x,grid):
        return [sum((a-b)**2 for a,b in zip(x,pack(x,s))) for s in grid]
    e=errs([4]+[F(1,4)]*16+[0]*15,grid)
    assert [k for k,v in enumerate(e) if v==min(e)]==list(range(126,131))
    e=errs([6]+[8]*15,scales('NV'))
    assert min(e[55:64])==F(19,16) and e.index(min(e))==64 and min(e)==0
    assert [nvbyte(F(9,10)*F(c)/6) for c in ('2.55','2.6202729976050')]==[44,45]
    def dynamic(x,c,protect):
        a=max(map(abs,x))
        # Constant block: RMS equals peak. Widened exact rational reference.
        ref=a*(max(c,1) if protect else 1)
        g=F(2688)/ref if ref else F(1)
        raw=g*c*a/6
        return pack(x,decode(nvbyte(raw))/g),raw>448
    for exp in (-40,-38,-37,-36,0,36):
        x=[F(10)**exp]*16
        assert dynamic(x,1,False)==(x,False)
        assert dynamic(x,F("2.6202729976050"),False)[1]
        assert not dynamic(x,F("2.6202729976050"),True)[1]
    assert dynamic([0]*16,1,False)==([0]*16,False)
    assert pack([1]*16,decode(nvbyte(F(1,6))))[0]==F(33,32)
    small=np.full(32,2.8e-23,dtype=np.float32).astype(float)
    a=max(abs(small));r=a*np.sqrt(np.mean((small/a)**2))
    assert mxbyte(F(float(r*2.8371223993264)))==51
    from scipy.linalg import hadamard
    y=np.full(32,3000.,np.float16).astype(float)@hadamard(32)/np.sqrt(32)
    assert max(abs(y))<65504 and np.isfinite(y.astype(np.float16)).all()
    return dict(MX_thresholds=254,NV_midpoints=126,E2M1_midpoints=7,NV_window_SSE=1.1875,
                NV_exhaustive_byte=64,MX_tie_lowest=126,scope="exact rational examples; no device test")

def messages():
    v=rates()
    rootR=bis(lambda x:1-rate(x)*(1+4*x*A(2).log()),'.8','1')
    assert A('.90632353')<rootR<A('.90632354')
    v['transition']=out(rootR)
    def f(r,s):return 1-(1-F(1,2)**r)*(1-F(1,2)**s)
    allocations=[z for z in itertools.product(range(9),repeat=3) if sum(z)<=8]
    cases=0
    for x,y in itertools.product(allocations,repeat=2):
        d=2+1/f(sum(x),sum(y))-sum(1/f(i,j) for i,j in zip(x,y))
        assert d>=0
        if sum(x)*sum(y):assert (d==0)==any(i==sum(x) and j==sum(y) for i,j in zip(x,y))
        cases+=1
    assert cases==27225
    v['half_bit_tests']=cases
    v['total_flat']={}
    for n in (32,4096):
        u=rate(F(17,4));w=rate(F(17*n,4))
        v['total_flat'][str(n)]=[out(n*(2*u-u*u)),out(n*n/(n-1+1/(2*w-w*w)))]
    # Heterogeneous spectrum: bound continuous allocation from both sides by
    # floor rounding each rate to the mesh (partial derivative <= 2 log(2)).
    lamb=np.array([9.,2.,1.]); h=1/12
    def mesh(k):
        return np.array([(i,j,k-i-j) for i in range(k+1) for j in range(k-i+1)])*h
    r=mesh(36);s=mesh(48)
    U=2**(-2*r);V=2**(-2*s)
    vals=U@lamb[:,None]+(V@lamb)[None,:]-(U*lamb)@V.T
    L=min(U@lamb)+min(V@lamb)
    assert vals.min()<=L+1e-12
    v['heterogeneous_grid_only']=dict(budgets=[3,4],spectrum_squared=lamb.tolist(),mesh=h,upper=vals.min(),
        lower=max(0.,vals.min()-4*np.log(2)*h*lamb.sum()),note="mesh arithmetic floating, not an interval certificate")
    return v

def probability():
    cert=dict(B1=messages(),B2=shells(),B3={},B4=fisher(),spheres={},diagnostics={})
    sets={k:[] for k in ('MX','NV','NV2')}
    for n in (16,32,64,128):
        s,v=sphere(n);cert['spheres'][str(n)]=s
        for k in sets:sets[k].append((n,v[k][1]))
        if n>32:continue
        k='MX' if n==32 else 'NV'
        c,w=v[k]
        phase=uniform_bounds(n,k,w)
        gauss={key:gaussian(n,k,c,mode) for key,mode in [('std',False),('rms',True)]}
        if k=='NV':
            c2,w2=v['NV2']
            assert rnd(c,13)=='2.6202729976050' and rnd(c2,10)=='2.6130210752'
            assert rnd(w,10)=='0.0121785737' and rnd(w2,10)=='0.0121856819'
            edge={y:curve(n,c*8/(6*A(y)))[0] for y in ('7.5','7.51','8','8.5')}
            assert edge['7.5']>edge['7.51']>w and edge['8']<w
            cert['byte8']={y:out(z) for y,z in edge.items()}
            cert['NV2_phase']=uniform_bounds(n,k,w2,True)
            gauss['rms2']=gaussian(n,k,c2,True,True)
        else:assert rnd(w,10)=='0.0153702837'
        D={key:A(q['scalar']['mse']) for key,q in gauss.items()}
        assert (D['rms']<D['std'] if k=='MX' else D['std']<D['rms2']<D['rms'])
        for q in gauss.values():
            assert A(q['centered_plugin'])>A(q['bilinear_per_lane']) and A(q['bias'])<0
            assert A(q['scalar']['mse']).rad()<A('1e-22')
            for key in ('q2','xq','bilinear_per_lane'):
                assert A(q[key]).rad()<abs(A(q[key]))*A('1e-20')
        lo=softmin(n,k);up=min(D.values())
        assert A(phase['opt'][0])<lo<up
        gauss['opt_bounds']=[gap(t,4+A(8)/n) for t in [lo,up]]
        cert['B3'][k]=dict(G=n,gaussian=gauss,all_interior_phases=phase,orbit=gridtest(n,k,c))
        cert['diagnostics'][k]=empirical(n,k,c)
        print(k,{name:out(value) for name,value in D.items()},flush=True)
    cert['price']={}
    for k,vals in sets.items():
        sl=[(y-x)/(A(8)/i-A(8)/j) for (i,x),(j,y) in zip(vals,vals[1:])]
        assert 0<sl[0]<sl[1]<sl[2]
        cert['price'][k]=[out(z) for z in sl]
    return cert

# The sole accepted native table grammar is intentionally smaller than TeX.
NATIVE_ROWS = (
    ("MX32 RMS", "MX", "32", "rms", "MX"),
    ("NV16 RMS (1)", "NV", "16", "rms", "NV"),
    ("NV16 RMS (2)", "NV", "16", "rms2", "NV2"),
    ("MX32 std", "MX", "32", "std", None),
    ("NV16 std", "NV", "16", "std", None),
)
CAPTION = r"""Each numeric cell denotes its printed center $\pm 10^{-EXP}$.
Here $D$ integrates the full Gaussian
grid including exceptional phase cells; $D_{\max}$ is the spherical
interior supremum, not a Gaussian quantile. The JSON holds tighter balls."""


def decimal_field(field):
    token = field.strip()
    if token.startswith("$") and token.endswith("$"):
        token = token[1:-1].strip()
        if token.startswith(r"\mathrm{") and token.endswith("}"):
            token = token[len(r"\mathrm{"):-1].strip()
    if not re.fullmatch(r"[+-]?[0-9]*\.[0-9]{21}", token):
        raise ValueError(f"invalid whole decimal field: {field!r}")
    return F(token)


def native_table(prob, tex):
    start, end = "% NATIVE_BALLS\n", "\n% END_NATIVE_BALLS"
    if tex.count(start) != 1 or tex.count(end) != 1:
        raise ValueError("expected one delimited native table")
    section = tex.split(start)[1].split(end)[0]
    head = "\\claim{Reading the enclosure}\n"
    body = r"""
\begin{center}\small
\begin{tabular}{lrr}
\hline
Policy & $D_{\max}$ & $D$\\\hline
"""
    foot = r"""\hline
\end{tabular}
\end{center}"""
    if not (section.startswith(head) and section.endswith(foot) and section.count(body) == 1):
        raise ValueError("native table framing or column headings")
    caption, data = section[len(head):-len(foot)].split(body)
    pattern = re.escape(CAPTION).replace("EXP", r"([1-9][0-9]{0,2})")
    match = re.fullmatch(pattern, caption)
    if not match:
        raise ValueError("missing or ambiguous displayed radius")
    exponent = int(match[1])
    radius = F(1, 10**exponent)
    rows = data.split(r"\\")
    if len(rows) != len(NATIVE_ROWS)+1 or rows.pop().strip():
        raise ValueError("wrong number of native rows or missing terminator")
    cells = {}
    for row, (label, kind, n, mode, phase) in zip(rows, NATIVE_ROWS, strict=True):
        fields = [x.strip() for x in row.split("&")]
        if len(fields) != 3 or fields[0] != label:
            raise ValueError(f"expected exactly {label!r} and two fields, got {row!r}")
        values = (prob["spheres"][n][phase]["max_mse"] if phase else None,
                  prob["B3"][kind]["gaussian"][mode]["scalar"]["mse"])
        for col, field, value in zip(("D_max", "D"), fields[1:], values, strict=True):
            if value is None:
                if field not in ("--", "---"):
                    raise ValueError(f"{label}: literal missing marker required")
                continue
            center = decimal_field(field)
            # Arb's strict order separates the complete outward-rounded balls,
            # including rounding of the exact rational displayed endpoints.
            actual = A(value)
            if not (ball(center-radius) < actual < ball(center+radius)):
                raise ValueError(f"{label} {col}: {value} not strictly inside {field} +/- {radius}")
            cells[f"{label} {col}"] = field
    if len(cells) != 8:
        raise ValueError("expected eight enclosures")
    return dict(radius=f"1e-{exponent}", cells=cells)


def paper_balls(prob):
    return len(native_table(prob, TEX.read_text(encoding="ascii"))["cells"])


def self_test():
    """Mutate actual TeX in memory, bypassing file hashes to exercise the predicate."""
    from copy import deepcopy
    tex = TEX.read_text(encoding="ascii")
    prob = json.loads(CERT.read_bytes())["probability"]
    baseline = native_table(prob, tex)
    mx, nv = ".012693177699677844274", ".009045262796679519272"
    first = ".015370283724889364186 & "+mx
    edits = [
        ("minus", mx, "-"+mx), ("integer prefix", mx, "1"+mx),
        ("extra digit", nv, nv+"9"),
        ("too narrow", r"\pm 10^{-21}", r"\pm 10^{-30}"),
        ("duplicate label", "NV16 RMS (1)&", "MX32 RMS &"),
        ("swapped columns", first, mx+" & .015370283724889364186"),
        ("wrong digit", mx, ".112693177699677844274"),
        ("extra column", first, first+" & --"),
        ("false missing marker", "MX32 std & ---", "MX32 std & -"),
        ("swapped headings", r"Policy & $D_{\max}$ & $D$", r"Policy & $D$ & $D_{\max}$"),
        ("trailing TeX", nv, nv+r"\relax"),
        ("unpaired delimiter", mx, "$"+mx),
        ("duplicate row", "MX32 RMS & "+first, "MX32 RMS & "+first+"\\\\\nMX32 RMS & "+first),
    ]
    def reject(name, text, data):
        try:
            native_table(data, text)
        except ValueError as exc:
            print("REJECT", name, ":", exc)
        else:
            raise AssertionError(f"accepted invalid mutation: {name}")
    for name, old, new in edits:
        assert tex.count(old) == 1, (name, old)
        reject(name, tex.replace(old, new), prob)
    wide = deepcopy(prob)
    wide["B3"]["MX"]["gaussian"]["rms"]["scalar"]["mse"] = "["+mx+" +/- 2e-21]"
    reject("center inside but ball escapes", tex, wide)
    decorated = tex.replace(mx, r"$\mathrm{ +"+mx+" }$").replace("MX32 std & ---", "MX32 std & --")
    assert len(native_table(prob, decorated)["cells"]) == len(baseline["cells"]) == 8
    assert native_table(prob, tex.replace(r"\pm 10^{-21}", r"\pm 10^{-20}"))["radius"] == "1e-20"
    # Exercise the same parser and exact predicate as summaries(), without file hashes.
    genuine = dlr_rows(tex)
    assert len(genuine) == 4 and genuine[0][5:7] == [".9320", ".8686"]
    pair = ".9320&.8686&"
    assert tex.count(pair) == 1
    try:
        dlr_rows(tex.replace(pair, ".9320&.8688&"))
    except ValueError as exc:
        if str(exc) != "MX/EN: disjoint rounded r^2 and OLS intervals":
            raise
        print("REJECT MX/EN OLS .8686 -> .8688 at r=.9320:", exc)
    else:
        raise AssertionError("accepted impossible MX/EN OLS mutation")
    print(f"PASS: {len(edits)} invalid native TeX edits, one escaping ball and one OLS edit rejected; "
          "native controls and all 4 genuine OLS rows passed")



def replay_reference():
    # An in-memory, typed mathematical plan; not a library state_dict.
    from scipy.linalg import hadamard
    R=np.random.default_rng(345)
    x=R.normal(size=(64,32)); w=R.normal(size=(40,32))
    a=x.T@x/64; b1=w[:20].T@w[:20]/20; b2=w[20:].T@w[20:]/20
    b=9*b1+b2
    tw=power(mean(a,b))@(hadamard(32)/np.sqrt(32))
    config=dict(version='R3-example-1',codec='MX',G=32,mode='std',seed=345,
        dtype='float64',shape=[32,32],weights=[9,1],gain=1,Fisher_normalization=1)
    def q(v):
        levels=np.array(LEVEL,float)
        peak=np.max(abs(v),axis=1,keepdims=True)
        assert (peak>0).all()
        scale=np.exp2(np.clip(np.frexp(peak)[1]-3,-127,127))
        d=abs(abs(v)[:,:,None]-scale[:,:,None]*levels)
        # On a tie choose the unique even neighbor.
        idx=np.argmin(d,axis=2)
        up=np.minimum(7,idx+1)
        idx+=((idx%2==1)&(np.take_along_axis(d,up[:,:,None],axis=2)[:,:,0]==d.min(axis=2))&(idx<7))
        return np.sign(v)*scale*levels[idx]
    def run(t):
        tx=inv(t).T
        pred=q(x@tx)@q(w@t).T
        return scored(a,b,t,32),pred
    obj,y=run(tw)
    raw=json.dumps(dict(config=config,tw=tw.tolist(),scores=obj),allow_nan=False).encode()
    def restore(raw,want):
        parsed=json.loads(raw)
        if parsed['config']!=want:raise ValueError('incompatible plan')
        t=np.array(parsed['tw'],dtype=want['dtype'])
        if list(t.shape)!=want['shape'] or not np.isfinite(t).all():raise ValueError('invalid map')
        score,output=run(t)
        assert score==parsed['scores']
        return output
    assert np.array_equal(restore(raw,config),y)
    for key,value in [('codec','NV'),('version','old'),('weights',[1,1]),('mode','rms')]:
        try:restore(raw,{**config,key:value})
        except ValueError:continue
        raise AssertionError(key)
    return dict(config=config,wrong_configs_rejected=4,scores=obj,
        measured_QDQ_unweighted_MSE=np.mean((y-x@w.T)**2),source='synthetic CPU only')

def historical_rows(tex, marker):
    """Use only the historical rows printed in this paper, not external benchmarks."""
    tab = tex.split("% "+marker+"\n")[1].split(r"\end{tabular}")[0]
    body = tab.split(r"\hline")
    assert len(body) == 4
    return [[cell.strip().strip("$") for cell in row.split("&")]
            for row in body[2].strip().removesuffix(r"\\").split(r"\\")]


def rounded_ols_compatible(r, ols):
    """Does the exact squared Pearson interval meet the intercept-fit R^2 interval?"""
    def interval(field, lower):
        if not re.fullmatch(r"[+-]?[0-9]*\.[0-9]{4}", field):
            raise ValueError(f"expected a four-place decimal: {field!r}")
        center, half = F(field), F(1, 20000)
        return max(lower, center-half), min(1, center+half)

    a, b = interval(r, -1)
    lo, hi = interval(ols, 0)
    if a > b or lo > hi:
        return False
    sq_lo = 0 if a <= 0 <= b else min(a*a, b*b)
    sq_hi = max(a*a, b*b)
    return max(sq_lo, lo) <= min(sq_hi, hi)


def dlr_rows(tex):
    dlr = historical_rows(tex, "E_RESULTS")
    assert [r[:3] for r in dlr] == [
        ["MX","EN","168/168"], ["MX","PY","159/168"],
        ["NV","EN","168/168"], ["NV","PY","161/168"]]
    for row in dlr:
        assert len(row) == 8
        if not rounded_ols_compatible(row[5], row[6]):
            raise ValueError(f"{row[0]}/{row[1]}: disjoint rounded r^2 and OLS intervals")
    # Raw predictive R^2 has no refit and is not constrained by the identity.
    assert dlr[0][-1] == "-.2174" and dlr[2][-1] == ".9019"
    return dlr


def summaries():
    D=(root.parent/'track_d_baselines_and_training/SUMMARY_D.md').read_text()
    tex = TEX.read_text(encoding="ascii")
    def fields(t):return [x.strip() for x in t.strip().strip('|').split('|')]
    outD={}
    for label,name in [('EN','English holdout'),('PY','Unseen Python OOD')]:
        panel=D.split('### '+name)[1].split('| Method | Macro')[0]
        rows={fields(l)[0]:np.array(fields(l)[1:],float) for l in panel.splitlines()
              if l.startswith('| ') and not l.startswith('| Method')}
        wins={key:int(sum(rows['BW-Full']<rows[key])) for key in ('SpinQuant','FlatQuant')}
        assert wins=={'SpinQuant':6,'FlatQuant':6 if label=='EN' else 4}
        outD[label]=dict(full_wins=wins,macro={k:v.mean() for k,v in rows.items()})
    panel=D.split('### Calibration time and stability')[1].split('perf_counter')[0]
    med=np.median([float(fields(l)[8]) for l in panel.splitlines() if l.startswith('| L') and not l.startswith('| Layer')])
    assert abs(med-75.09)<.01
    dlr = dlr_rows(tex)
    counts = historical_rows(tex, "LARGE")
    assert counts == [
        ["Qwen2.5-3B","252","108","112",r"2.9377\%",r"3.9900\%"],
        ["Llama-3.2-3B","196","84","86",r"2.2827\%",r"3.4912\%"]]
    assert 168 + sum(int(row[1]) for row in counts) == 616
    return dict(D=outD, median_calibration_ratio=med, E=dlr, counts=counts,
                scope="Historical D summary; E arithmetic on printed TeX only. No raw or device replay.")


def r3_engine_checks(bw):
    """Independent direct guards, separate from the pytest and mutation runs."""
    from fractions import Fraction as F
    import io, math, torch
    from torch import nn
    from bw_precond import _numerics
    D = torch.float64

    def ident(n):
        return torch.eye(n,dtype=D,device="cpu")

    def tensor(rows):
        return torch.tensor(rows,dtype=D,device="cpu")

    def rejects(name, exc, fn, *args, **kw):
        try:
            fn(*args, **kw)
        except exc:
            yes("Engine R3 "+name, True)
        else:
            raise AssertionError(name)

    # E18/E32: rational upper endpoints for both actually delivered objects.
    for n in (1,4,16):
        for k in (0,32,50):
            a,b = ident(n)*2.**(2*k), ident(n)*(1+2.**-52)
            r = math.sqrt(n)*2.**(k-50)
            gap = min(2e-10*(1+r), 1e-5*r)
            p = bw.solve_bw_minimax_ball(a,b,r)
            m,c = (float(z[0,0]) for z in (p.M,p.adverse_covariance))
            limit = (2**k+(F(r)+F(gap))/F(math.sqrt(n)))**2
            yes("Engine R3 C1 rational endpoints",
                torch.equal(p.M,ident(n)*m) and torch.equal(p.adverse_covariance,ident(n)*c)
                and min(F(m)**2*F(float(b[0,0])),F(c)) > limit and not p.certified)
            yes("Engine R3 C1 physical units",min(p.metric_distance,p.stored_distance)>r+gap)
    for k in (32,50,70):
        for side in (0,1):
            a,b = ident(1)*2.**(2*k),ident(1)
            (a,b)[side].mul_(1+2.**-52)
            for r in (0.,1.):
                p = bw.solve_bw_minimax_ball(a,b,r)
                yes("Engine R3 C1 center",not p.certified and (r or
                    (p.stored_distance==0 and torch.equal(a,p.adverse_covariance)
                     and a.data_ptr()!=p.adverse_covariance.data_ptr())))
    close = tensor([[5.,5.],[5.,math.nextafter(5.,math.inf)]])
    p = bw.solve_bw_minimax_ball(close,close,0)
    yes("Engine R3 C1 exact copy",p.certified and p.stored_distance==0 and
        torch.equal(close,p.adverse_covariance) and p.adverse_covariance.data_ptr()!=close.data_ptr())
    for a,b,r in ((torch.diag(tensor([1.,2.]))*1e180,torch.diag(tensor([1.,3.]))*1e-180,.1),
                  (ident(2)*1e-200,ident(2)*1e-200,0.)):
        p = bw.solve_bw_minimax_ball(a,b,r)
        yes("Engine R3 C1 scale",not p.certified and math.isfinite(p.riccati_residual))
    rot = tensor([[.8,-.6],[.6,.8]])
    for n,e,scale,r in ((33,1e-9,1.,1e-10),(64,1e-9,1.,1e-10),
                        (33,.5,1e6,1e-8),(33,.5,1e14,0.)):
        a,b = ident(n),ident(n)
        b[-1,-1] = e
        a[-2:,-2:] = rot@b[-2:,-2:]@rot.T
        p = bw.solve_bw_minimax_ball(a*scale,b*scale,r)
        gap = min(2e-10*(1+r),1e-5*r) if r else 2e-10
        resolved = _numerics.audit(a*scale,b*scale,p.M,r,p.adverse_covariance,gap)[-1]
        yes("Engine R3 AG M1 resolution",not resolved and not p.certified)
    a = ident(160)
    a[0,1] = a[1,0] = .125
    yes("Engine R3 resolved control",bw.solve_bw_minimax_ball(a,ident(160),.1).certified
        and bw.solve_bw_dlr(a,ident(160),2).certified)

    # E20/E34, AG K1. Compare the certified side of the boundary to the
    # independent +/- basis. No eligible menu survives the unresolved side.
    def signs(n, pairs):
        a,b = ident(n),ident(n)
        for i,h in pairs:
            for z,s in ((a,1),(b,-1)):
                z[i:i+2,i:i+2] = tensor([[h,s*(h-1)],[s*(h-1),h]])
        return a,b

    for n in (128,129,160):
        h = 10**12+19
        a,b = signs(n,[(n-2,h)])
        p = bw.solve_bw_dlr(a,b,2)
        if n > 128:
            yes("Engine R3 C2 factor refusal",not p.certified)
        else:
            for t,s,blocks_ in ((p.Tx,1,p.x_blocks),(p.Tw,-1,p.y_blocks)):
                u,v = t[-2:]
                cost = t[:-2].square().sum(0)+((2*h-1)*(u+s*v)**2+(u-s*v)**2)/2
                ref = cost.reshape(-1,32).sum(1)
                check("Engine R3 C2 blocks",float((blocks_/ref-1).abs().max()),2e-10)
            yes("Engine R3 C2 floor",not p.certified or p.J >= (1-2e-10)*(n-2+2*math.sqrt(2*h-1))**2)
    for pairs,ranks in (([(158,8*10**12)],(2,)),
                        ([(32*j+30,2*10**12) for j in range(5)],(2,4,8,10)),
                        ([(158,8*10**12)]+[(32*j,792000) for j in range(4)],(2,)),
                        ([(158,10**10+19)],(2,))):
        a,b = signs(160,pairs)
        yes("Engine R3 AG K1 DLR",not bw.solve_bw_dlr(a,b,2).certified)
        row = bw.predict_layer(a,b,ranks=ranks,quantizer="mxfp4")
        yes("Engine R3 AG K1 abstention",not row["gl_floor_resolved"] and
            not any(op.certified for op in row["options"].values()))
        rejects("AG K1 planner",ValueError,bw.design_optimal_plan,{"r":row},4)
        yes("Engine R3 opt in",bw.design_optimal_plan({"r":row},4,allow_uncertified=True)["uncertified_selected"])

    # E21/E33: exact rational contractions of cast maps on original Grams.
    mixed = {}
    for i in (16,18,22):
        delta = F(1,2**i)+F(1,2**25)
        a,b = [torch.kron(ident(16),tensor([[1,s*float(1-delta)],[s*float(1-delta),1]]))
               for s in (1,-1)]
        row = bw.predict_layer(a,b,ranks=(32,),compute_dtype=torch.float32)
        plan = bw.design_optimal_plan({"x":row},4)
        f = float(1024*delta*(2-delta))
        check("Engine R3 C2 original floor",abs(row["gl_floor"]/f-1),2e-8)
        def exact(t,s):
            z = t.tolist()
            return sum(((2-delta)*(F(u)+s*F(v))**2+delta*(F(u)-s*F(v))**2)/2
                       for r1,r2 in zip(z[::2],z[1::2]) for u,v in zip(r1,r2))
        costs = {}
        for key in ("cs_diag","bw_dlr(32)","bw_dkron","bw_full"):
            # Reproduce even the refused Full score, but keep it out of the
            # feasible winner comparison. There are 12 maps and 48 contractions.
            if i == 22 and key == "bw_full":
                rejection = row["rejected"][key]
                yes("Engine C2 FP32 preflight rejection",
                    rejection["certification_note"].startswith("delivery preflight:")
                    and not rejection["certified"] and key not in row["options"]
                    and plan["rejected"]["x"][key] == rejection)
                p = bw.solve_bw_full(a,b,dtype=torch.float32,group_size=32)
                grouped, eligible = p.E_block, False
            else:
                op = row["options"][key]
                p, grouped, eligible = op.score, op.E_block, op.certified
            x,y = exact(p.Tx,1),exact(p.Tw,-1)
            for val,ref in ((p.x_blocks[0],x),(p.y_blocks[0],y),(p.J,x*y),(grouped,x*y)):
                check("Engine R3 C2 rational map",abs(float(val)/float(ref)-1),2e-8)
            if eligible:
                yes("Engine R3 C2 feasible",float(x*y)>=f*(1-2e-5) and
                    float((p.Tx.double()@p.Tw.double().T-ident(32)).abs().max())<=2e-5)
                costs[key] = x*y
        winner = plan["assignment"]["x"]
        yes("Engine R3 C2 exact winner",not plan["uncertified_selected"] and
            winner=="bw_dkron" and costs[winner]==min(costs.values()))
        mixed[str(i)] = winner

    # E39: filter per option, not by the Full flag. A zero budget leaves
    # identity as the only feasible transform.
    from dataclasses import replace
    row = bw.predict_layer(ident(32),ident(32),ranks=())
    row["certified"] = False
    yes("Engine R3 E39 per option",bw.design_optimal_plan({"r":row},0)["assignment"]["r"]=="identity")
    row["options"]["identity"] = replace(row["options"]["identity"],certified=False)
    rejects("E39 refusal",ValueError,bw.design_optimal_plan,{"r":row},0)
    yes("Engine R3 E39 opt in",bw.design_optimal_plan({"r":row},0,allow_uncertified=True)["uncertified_selected"])

    # E22: a failed rank test proves neither singularity nor PSD.
    for n in (2,32,128,129,130,160):
        a,b = ident(n),ident(n)
        b[-1,-1] = 2.**-52
        p = bw.solve_bw_shared(a,[b])
        yes("Engine R3 M1 tiny SPD",p.attained and p.solution is not None)
        eq("Engine R3 M1 optimum",float(p.M[-1,-1]),2.**26)
        b[-2:,-2:] = 2.
        p = bw.solve_bw_shared(a,[b])
        yes("Engine R3 M1 singular",not p.attained and p.infimum_only and p.solution is None)
        eq("Engine R3 M1 infimum",[float(p.gl_floor),float(p.penalty_ratio)],[n*n,1.])
        for u in (2.,math.nextafter(2.,0.)):
            b[-1,-1] = u
            rejects("M1 strict reference",ValueError,validate,b.numpy())
            for fn in (bw.solve_bw_full,bw.solve_bw_minimax_ball,bw.solve_bw_dlr,
                       bw.solve_bw_dkron,bw.cs_diagonal):
                rejects("M1 strict solvers",ValueError,fn,b,b)
        rejects("AG m2 indefinite",ValueError,bw.solve_bw_shared,a,[b])
        b[-1,-1] = math.nextafter(2.,math.inf)
        try:
            p = bw.solve_bw_shared(a,[b])
        except ValueError as exc:
            yes("Engine R3 M1 positive neighbor",n>128 and "unresolved" in str(exc))
        else:
            yes("Engine R3 M1 positive neighbor",p.attained)
    a = ident(2)
    h = tensor([[2,2],[2,2]])
    rejects("M1 lost ridge",ValueError,bw.solve_bw_shared,a,[h,a],[1.,2.**-60])
    yes("Engine R3 M1 retained ridge",bw.solve_bw_shared(a,[h,a],[1.,2.**-48]).attained)

    # E25/E26: serialized weight evidence has the buffer's lifetime.
    for nv in (False,True):
        d = 16 if nv else 32
        q = bw.quantize_nvfp4 if nv else bw.quantize_mxfp4
        z = tensor([[1e308]*d,[1.]*d])
        audit = bw.ScaleAudit()
        rejects("AG m1 immediate",ArithmeticError,q,z,"rms")
        out = q(z,"rms",audit=audit)
        yes("Engine R3 AG m1 mask",not out[0].any() and torch.equal(out[1:],q(z[1:],"rms"))
            and audit.finish(strict=False)["overflow"]==1)
        rejects("AG m1 deferred",ArithmeticError,audit.finish)
        for group in (False,True):
            def layer(failed):
                w = torch.ones(2,d)
                if failed:
                    w[0] = 2688. if nv else torch.finfo(torch.float32).max
                    w[1] = 1e-6 if nv else 1.
                kw = dict(quantizer="nvfp4" if nv else "mxfp4",mode="max" if nv else "rms",
                          audit_policy="deferred")
                if not group:
                    return bw.BWLinear(w,**kw)
                heads = [nn.Linear(d,2,bias=False) for _ in range(2)]
                with torch.no_grad():
                    heads[0].weight.fill_(1.)
                    heads[1].weight.copy_(w)
                return bw.BWSharedInputGroup(heads,**kw)
            for failed,strict in itertools.product((False,True),repeat=2):
                src,dst = layer(failed),layer(not failed)
                stream = io.BytesIO()
                torch.save(src.state_dict(),stream)
                stream.seek(0)
                dst.load_state_dict(torch.load(stream,weights_only=True),strict=strict)
                yes("Engine R3 M2 copy",dst.input.audit.finish(strict=False)==src.input.audit.finish(strict=False))
                dst(torch.full((1,d),2.**-10))
                if failed:
                    rejects("M2 failed weights",ArithmeticError,dst.input.audit.finish)
                else:
                    yes("Engine R3 M2 clean",dst.input.audit.finish()["groups"]==(5 if group else 3))
    for n,r in ((32,538.5),(1,537.5)):
        u = F(1,2**int(2*r))
        yes("Engine R3 m1 L",bw.gaussian_rate_distortion([1.]*n,r)==float(n*u))
        yes("Engine R3 m1 D",bw.gaussian_bilinear_converse([1.]*n,r)==float(n*u*(2-u)))
    return mixed


def engine_checks(cert):
    """Direct CPU checks on the local distribution, independent of pytest.

    B3 implementation errors are absolute differences from certified Arb
    midpoints converted to binary64, not containment in the proof balls.
    Only native_table tests full outward-ball containment in Table 1.
    """
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    engine=(root.parent/"track_c_engine").resolve()
    sys.path.insert(0,str(engine))
    import bw_precond as bw
    yes("Engine import",Path(bw.__file__).resolve().parent==engine/"bw_precond")
    yes("Engine version",bw.__version__==ENGINE_VERSION)
    yes("Engine CPU",torch.get_num_threads()==1 and torch.get_default_device().type=="cpu")
    for module in (engine/"bw_precond").glob("*.py"):
        name = "bw_precond" + ("" if module.stem=="__init__" else "."+module.stem)
        yes("Engine module origin", Path(sys.modules[name].__file__).resolve()==module)
    prob=cert["probability"]
    coeff_tol, moment_tol = 4e-14, 2e-15
    for n,key,value in [(32,"MX",bw.MX_RMS_C),(16,"NV",bw.NV_RMS_C),
                        (16,"NV2",bw.NV_RMS_C_FIRST_CELL)]:
        check("Engine B3 constants",abs(value-float(A(prob["spheres"][str(n)][key]["c"]).mid())),coeff_tol)
    moments=bw.gaussian_codec_moments()
    for fmt,k in [("mxfp4","MX"),("nvfp4","NV")]:
        for mode in (["std","rms","rms2"] if k=="NV" else ["std","rms"]):
            q=prob["B3"][k]["gaussian"][mode]
            values=[q["scalar"]["mse"],q["q2"],q["xq"],q["bilinear_per_lane"]]
            for field,v in zip(("D","B_q","C_q","lane_loss"),values):
                check("Engine B3 "+k+" "+mode,abs(moments[fmt][mode][field]-float(A(v).mid())),moment_tol)
    assert checks["Engine B3 constants"]["count"] == 3
    assert sum(v["count"] for k, v in checks.items() if k.startswith(("Engine B3 MX ", "Engine B3 NV "))) == 20
    comparison = (f"Absolute error vs certified Arb midpoint converted to binary64: "
                  f"3 coefficients < {coeff_tol:g}; 20 moment/loss entries < {moment_tol:g}. "
                  "No engine containment test. Table 1: strict full outward-ball containment in 8 cells.")
    print("B3:", comparison)
    yes("Engine B3 first cell",moments["nvfp4"]["rms2"]["rms_c"]==bw.NV_RMS_C_FIRST_CELL)
    D=torch.float64
    I=torch.eye(32,dtype=D)
    a,b=[torch.from_numpy(np.kron(v@v.T+.01*eye(2),eye(32)))
         for v in np.random.default_rng(3).normal(size=(2,2,2))]
    for balance_flag in (False,True):
        row=bw.predict_layer(a,b,ranks=(),balance_blocks=balance_flag)
        full=row["options"]["bw_full"]
        yes("Engine C1 dual and charge",full.certified and full.flops.matmul==8192*(1+balance_flag))
        for label,key in [("CS","cs_diag"),("Full_balanced" if balance_flag else "Full","bw_full")]:
            op=row["options"][key]
            ref=cert["C1"]["seed3"][label]
            eq("Engine C1 scores",[op.J,op.balanced_proxy,op.E_block],[ref["J"],ref["proxy"],ref["actual"]])
    a=torch.diag(torch.tensor([16.]*32+[1.]*32,dtype=D))
    for i in (0,1):
        eq("Engine C1 aligned",float(bw.solve_bw_full(a,a,balance_blocks=bool(i)).E_block),
           cert["C1"]["aligned"][i]["actual"])
    p=torch.ones_like(I)/32
    path=bw.solve_bw_dlr_path(4*I+2.2*p,I+98.2*p,range(33))
    for r,_,j0,_ in cert["C2"]["projector"]:
        yes("Engine C2 dual",path[r].certified)
        eq("Engine C2 projector",float(path[r].J),j0)
    # K1: 2D spectral invariant on delivered objects (not a lift residual).
    R=torch.tensor([[.8,-.6],[.6,.8]],dtype=D)
    witness=[]
    with mp.workdps(90):
        def trace(z):return z[0,0]+z[1,1]
        for e in (1e-14,1e-15,1e-17):
            b=torch.diag(torch.tensor([1.,e],dtype=D));a=R@b@R.T
            for radius in (0.,.1,1e-10):
                sol=bw.solve_bw_minimax_ball(a,b,radius)
                if radius==0:
                    yes("Engine K1 exact center",torch.equal(a,sol.adverse_covariance) and sol.stored_distance==0.)
                if radius!=1e-10:
                    yes("Engine C3 original",sol.certified)
                if sol.certified:
                    x,w,m,c=[mp.matrix(z.tolist()) for z in (a,b,sol.M,sol.adverse_covariance)]
                    for obj,z in (("induced",m*w*m),("stored",c)):
                        yes("Engine K1 SPD",z[0,0]>0 and mp.det(z)>0)
                        f=mp.sqrt(trace(x*z)+2*mp.sqrt(mp.det(x)*mp.det(z)))
                        dist=mp.sqrt(max(0,trace(x+z)-2*f))
                        tol = 1e-14 if radius==1e-10 else 1e-10
                        check(f"Engine K1 measured BW tol={tol:g}",abs(float(dist)-radius),tol,
                              case=dict(e=e,rho=radius,covariance=obj))
                    yes("Engine A4 Loewner",0<=sol.loewner_residual<1)
                witness.append(dict(e=e,rho=radius,certified=sol.certified))
    yes("Engine K1 abstention",[(p["e"],p["rho"]) for p in witness if not p["certified"]]
        == [(1e-17,1e-10)])
    for u in (2.,float(np.nextafter(2.,0.))):
        h=np.array([[2.,2.],[2.,u]])
        for fn in (validate,lambda t:bw.solve_bw_full(torch.from_numpy(t),torch.from_numpy(t))):
            try:fn(h)
            except ValueError:yes("Engine M1 rank rejection",True)
            else:raise AssertionError("rounded Cholesky accepted")
    shared=bw.solve_bw_shared(I[:2,:2],[torch.full((2,2),2.,dtype=D)])
    yes("Engine M1 infimum",not shared.attained)
    eq("Engine M1 PSD",[float(shared.gl_floor),float(shared.penalty_ratio)],[4.,1.])
    winners=[]
    for h in (1e14,1e15):
        a,b=I.clone(),I.clone()
        for z,sign in [(a,1),(b,-1)]:
            z[-2:,-2:]=torch.tensor([[h,sign*(h-1)],[sign*(h-1),h]],dtype=D)
        floor=(30+2*np.sqrt(2*h-1))**2
        row=bw.predict_layer(a,b,ranks=(1,2,31,32))
        plan=bw.design_optimal_plan({"r":row},4)
        selected=plan["selected"]["r"]
        yes("Engine K2 safe selection",selected.certified and not plan["uncertified_selected"]
            and all(op.J>=floor for op in row["options"].values()))
        eq("Engine K2 analytic floor",selected.J,floor,1e-10)
        # Delivery preflight in 3.10.0 rejects the second Kron candidate.
        # Test that refusal AND the score of the standalone map, never select it.
        if h == 1e15:
            rejection = row["rejected"]["bw_dkron"]
            yes("Engine K2 preflight rejection",
                rejection["certification_note"].startswith("delivery preflight:")
                and not rejection["certified"] and "bw_dkron" not in row["options"]
                and plan["rejected"]["r"]["bw_dkron"] == rejection)
            kron_sol = bw.solve_bw_dkron(a,b,group_size=32)
        else:
            kron_sol = row["options"]["bw_dkron"].solution
        for sol in (selected.solution,bw.solve_bw_dlr(a,b,2),kron_sol):
            def energy(t,s):
                u,v=t[-2:]
                return t[:-2].square().sum()+((2*h-1)*(u+s*v).square().sum()+(u-s*v).square().sum())/2
            eq("Engine K2 map scores",float(sol.J),float(energy(sol.Tx,1)*energy(sol.Tw,-1)),1e-11)
        winners.append(plan["assignment"]["r"])
    eq("Engine C4 channels",[bw.gaussian_rate_distortion([1.]*32,4.5),
        bw.gaussian_bilinear_converse([1.]*32,4.5)],[.0625,.1248779296875])
    z=torch.full((1,16),float(np.nextafter(800.,np.inf)),dtype=D)
    wire=bw.pack_nvfp4(z,tensor_gain=3.)
    yes("Engine M4 fixed",wire.scales.item()==125 and bool((bw.unpack_nvfp4(wire,D)==832).all()))
    z=torch.tensor([2.75,8.25,13.75,19.25,27.5,38.5,55.,66.]*2)
    q=bw.quantize_nvfp4(z)
    yes("Engine M4 dynamic",q[[1,3,5]].tolist()==[11.,22.,44.] and
        torch.equal(q,bw.unpack_nvfp4(bw.pack_nvfp4(z))))
    z=torch.tensor([[2688.]*16,[.006]+[0.]*15])
    for mode in ("max","rms","opt_e4m3"):
        y=bw.quantize_nvfp4(z,mode)
        yes("Engine AG M1",bool(y.isfinite().all()))
        yes("Engine M5",bw.pack_nvfp4(z,mode).global_scale_bits==(64 if mode=="rms" else 32))
    row=bw.predict_layer(I,I,ranks=(),quantizer="nvfp4",tensor_gain=1.)
    plan=bw.design_optimal_plan({"r":row},0)
    a,b=[plan.replay({"r":v})["r"] for v in (I,I.float())]
    z=I[0].clone();z[0]=.25+1e-9;z[1]=6
    yes("Engine M3 synthetic replay",torch.equal(a(z),b(z)) and float(a(z)[0])==.515625)
    return dict(status="PASS",version=bw.__version__,torch=str(torch.__version__),
                B3_comparison=comparison,
                R3_mixed_winners=r3_engine_checks(bw),
                K1=witness,K2_selected=winners,scope="CPU witnesses only; no accelerator, kernel or trained model",
                checks=sum(r["count"] for key,r in checks.items() if key.startswith("Engine ")))


def same(expected, actual, path):
    """Report the first differing key, index or scalar, including type changes."""
    if type(expected) is type(actual):
        if isinstance(expected, dict):
            if expected.keys() != actual.keys():
                raise ValueError(f"{path}: different keys {sorted(expected.keys() ^ actual.keys())}")
            for key, value in actual.items():
                same(expected[key], value, f"{path}.{key}")
            return
        if isinstance(expected, list) and len(expected) == len(actual):
            for i, (x, y) in enumerate(zip(expected, actual)):
                same(x, y, f"{path}[{i}]")
            return
        if repr(expected) == repr(actual):
            return
    raise ValueError(f"{path}: expected {repr(expected)[:180]}, got {repr(actual)[:180]}")


def encoded(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n").encode()


def release_sources():
    """Trust only the pinned release record, never paths from the paper certificate."""
    base = root.parent
    for name, digest in RELEASE_PINS.items():
        same(digest, sha(base/name), "locked SHA-256 "+name)
    record = json.loads((base/"evidence/engine_certificate_r12.json").read_bytes())
    same("PASS", record["status"], "R12.status")
    same(ENGINE_VERSION, record["version"], "R12.engine_version")
    same(533, sum(record["current"]["counts"].values()), "R12.checks")
    pins = record["sources"]
    same(38, len(pins), "R12.source_count")
    for name, digest in pins.items():
        same(digest, sha(base/name), "R12 SHA-256 "+name)
    package = base/"track_c_engine/bw_precond"
    expected = sorted(p for p in pins if p.startswith("track_c_engine/bw_precond/"))
    same(expected, sorted(str(p.relative_to(base)) for p in package.rglob("*.py")), "package sources")
    tex = TEX.read_text(encoding="ascii")
    for token in (r"\section{Monograph R4b and verifier R4b}", r"\texttt{bw\_precond}} v"+ENGINE_VERSION,
                  "450/450 pytest", "280/280 directed mutation", "533/533 engine checks",
                  *[v for k,v in RELEASE_PINS.items() if k.endswith((".zip", ".whl"))]):
        if tex.count(token) != 1:
            raise ValueError("missing or ambiguous TeX release identity: "+token)
    return [base/name for name in pins | RELEASE_PINS]


def manifest(core):
    files = [Path(__file__).resolve(), TEX]
    if not core:
        files += release_sources()
        files += [root/name for name in ("unified_flagship.pdf", "fig1_layout.pdf",
                  "fig1_theory_vs_reality_168layers.pdf", "fig2_predictive_envelope_hierarchy.pdf",
                  "../track_d_baselines_and_training/SUMMARY_D.md")]
        for track, kind in (("a","geometry"),("b","probability")):
            folder = root.parent/f"track_{track}_{kind}"
            files += [folder/name for name in (f"verify_{kind}.py", f"theory_{kind}.tex",
                      f"{kind}_certificate.json", f"SUMMARY_{track.upper()}.md")]
    return {os.path.relpath(p, root): sha(p) for p in files}


def check_layout():
    import zlib
    # Figure 1: the original stays intact; only the legend gets a 7bp rise.
    src=(root/"fig1_theory_vs_reality_168layers.pdf").read_bytes()
    layout=(root/"fig1_layout.pdf").read_bytes()
    assert layout.startswith(src)
    def content(data):
        return zlib.decompress(data.split(b"stream\n",1)[1])
    anchor=b"22.68 483.813066 m"
    assert content(src).count(anchor)==1
    assert content(layout[len(src):])==content(src).replace(anchor,b"1 0 0 1 0 7 cm\n"+anchor)


def numerical_results():
    for fn in (a1_a2,rank_test,monte_carlo,diagonal_dlr,kron,sharing,robust,training,budgets,descent,boundaries):
        fn()
    cert = dict(C1=reversal(),C2=nested(),C3=stress(),off_ray=wush_ball(),controls=boundaries_r2())
    cert["reference_replay"]=replay_reference()
    geometry_count=sum(r["count"] for r in checks.values())
    cert['geometry']=dict(seed=seed,groups=len(checks),checks=geometry_count,
        tests=dict(checks),metrics=metrics,scope="norm error divided by max(1,norm(reference)) except explicit relative, predicate and absolute tests; Haar simulations diagnostic")
    np.seterr(all='warn')
    cert.update(codec=codec_checks(),probability=probability())
    cert["native_table"] = native_table(cert["probability"], TEX.read_text(encoding="ascii"))
    cert["native_table_balls_checked"] = len(cert["native_table"]["cells"])
    return cert


def full_results(cert):
    check_layout()
    cert["empirical_summary"] = summaries()
    cert["release"] = dict(package="bw_precond", version=ENGINE_VERSION, pins=RELEASE_PINS,
        pytest="450/450", mutations_R3_R12="280/280", engine_checks="533/533",
        scope="Pinned R12 release record, not rerun or added to monograph counts")
    cert["engine"]=engine_checks(cert)
    cert["engine"]["tests"]={k:v for k,v in checks.items() if k.startswith("Engine ")}
    cert["counts"]=dict(groups=len(checks),checks=sum(v["count"] for v in checks.values()),
                        scope="Named numerical and predicate checks; table cells and assertions separate")
    assert cert["counts"]["checks"]==cert["geometry"]["checks"]+cert["engine"]["checks"]


def main():
    import scipy
    parser = argparse.ArgumentParser(description="R4b single-thread CPU monograph verifier (assertions required)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="compare all inputs and recomputed results (default; read-only)")
    modes.add_argument("--regenerate", action="store_true", help="explicitly replace the certificate after a full run")
    modes.add_argument("--numerical-core", action="store_true", help="three-file mathematical replay only, read-only")
    modes.add_argument("--self-test", action="store_true", help="in-memory negative tests of table semantics")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    core = args.numerical_core
    if core:
        print("NUMERICAL CORE ONLY: omitted engine, empirical summaries, external sources, PDF and figures.",
              flush=True)
    source = manifest(core)
    cert = dict(author=author, revision="R4b", verifier_revision="R4b", monograph_revision="R4b",
                sources=source, python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                mpmath=mp.__version__, flint=flint.__version__, bits=[256,512],
                scope="Finite CPU witnesses; only specified Arb operations are interval proofs. No kernel or model replay.")
    if not args.regenerate:
        frozen = CERT.read_bytes()
        expected = json.loads(frozen)
        if encoded(expected) != frozen:
            raise ValueError("certificate is not canonical R4b JSON")
        same("PASS", expected["status"], "certificate.status")
        for key in ("revision","verifier_revision","monograph_revision","bits"):
            same(expected[key], cert[key], key)
        if core:
            for name, digest in source.items():
                same(expected["sources"][name], digest, "core SHA-256 "+name)
        else:
            same(ENGINE_VERSION, expected["engine"]["version"], "frozen engine.version")
            same(ENGINE_VERSION, expected["release"]["version"], "frozen release.version")
            same(expected["sources"], source, "SHA-256")
    results = numerical_results()
    cert.update(results)
    if not core:
        full_results(cert)
    same(source, manifest(core), "source drift during run")
    cert["status"] = "PASS"
    # Normalize tuples, integer keys and numpy scalar types to their JSON form.
    buf = encoded(cert)
    if args.regenerate:
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=root, prefix=".r4b-", delete=False) as out:
            staging = Path(out.name)
            out.write(buf)
        try:
            staging.chmod(0o644)
            staging.replace(CERT)
        finally:
            staging.unlink(missing_ok=True)
        assert CERT.read_bytes()==buf and json.loads(buf)["status"]=="PASS"
        print("REGENERATED", CERT, CERT.open().readline().strip(), len(buf), sha(CERT))
    else:
        live = json.loads(buf)
        if core:
            for key in results:
                same(expected[key], live[key], "numerical-core."+key)
        else:
            same(expected, live, "certificate")
            if frozen != buf:
                raise ValueError("certificate byte mismatch")
        if CERT.read_bytes() != frozen:
            raise ValueError("frozen certificate changed during verification")
        print("READ-ONLY MATCH", sha(CERT))
    total = cert["geometry"] if core else cert["counts"]
    print("PASS", "numerical-core" if core else "full", total["checks"], "checks,",
          total["groups"], "groups,", len(source), "hashes,", cert["native_table_balls_checked"], "cells")


if __name__ == "__main__":
    main()

