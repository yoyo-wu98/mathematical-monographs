#!/usr/bin/env python3
"""Three-file check. Run with NumPy, SymPy, mpmath; no PDF or TeX tools required."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
from fractions import Fraction as Q
from itertools import product, combinations
from pathlib import Path
from hashlib import sha256
import json
import math
import re
import sys
import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 65
M = mp.mpf
SELF = Path(__file__).resolve()
BASE = SELF.parent
NAME = "t08_certificate.json"
TEX = BASE / "paper.tex"
if not TEX.is_file():
    TEX = BASE.parent / "blind" / "paper.tex"
DEFAULT_CERT = BASE / NAME
if not DEFAULT_CERT.exists() and TEX.parent != BASE:
    DEFAULT_CERT = BASE.parent / "evidence" / NAME
CONTRASTS = []


def need(ok, why):
    if not ok:
        raise ValueError(why)


def near(a, b, tol="1e-50"):
    need(abs(a-b) < M(tol)*max(1, abs(a), abs(b)), "precision: %s vs %s" % (a, b))


def reject(label, wrong, oracle):
    need(wrong != oracle, "indistinguishable formula contrast: "+label)
    CONTRASTS.append(label)


def digits(x):
    return mp.nstr(x, 51)


def hull(b, v):
    # Adjacent slopes, using no square roots.
    blocks = []
    for i, (h, a) in enumerate(zip(b, v)):
        blocks.append((i+1, Q(h), Q(a)))
        while len(blocks) > 1:
            _, f, x = blocks[-2]
            j, g, y = blocks[-1]
            if x*g > y*f:
                break
            blocks[-2:] = [(j, f+g, x+y)]
    return [(j, 2*f/x) for j, f, x in blocks]


def independent_hull(b, v):
    out, i = [], 0
    while i < len(b):
        slope, i = max((Q(sum(v[i:j]), sum(b[i:j])), j)
                       for j in range(i+1, len(b)+1))
        out.append((i, 2/slope))
    return out


def pressure():
    count = 0
    for d in range(1, 6):
        for seq in product([(1, 1), (1, 3), (2, 1), (2, 5)], repeat=d):
            b, v = zip(*seq)
            h = hull(b, v)
            need(h == independent_hull(b, v), "hull mismatch")
            count += 1
    v = [2, Q(1, 2)]
    h = hull([1, 1], v)
    need(h == [(1, 1), (2, 4)], "two stages")
    need(hull([1, 1], v[::-1]) == [(2, Q(8, 5))], "pooled profile")
    t = Q(3, 2)
    F = 2*t+1+t*t/4
    annealed = 2 + Q(5, 4)*t*t
    # Single-block oracle: take the feasible maximizer of the quadratic.
    y = min(sp.Rational(t)*sp.Rational(5,2), sp.sqrt(10))
    rem = sp.simplify(2-y*y/5+sp.Rational(t)*y)
    need(F == Q(73, 16) and F < Q(75,16) < rem < annealed and
         rem**2 == sp.Rational(45,2), "REM separation")
    near(M(3)*mp.sqrt(10)/2, M(str(rem.evalf(62))))
    reject("annealed beyond iid knot", annealed, rem)
    reject("ignore prefix constraints", rem, F)
    # Reversed profile at t=1: S=(3/4,3/4); use t^2=6/5 instead.
    S = [1-Q(6, 5)/4, 2-Q(6, 5)*Q(5, 4)]
    need(min(S) == Q(1, 2), "suffix bottleneck")
    reject("prefix entropy without suffix minimum", S[0], min(S))
    a, u, C = sp.symbols("a u C", positive=True)
    phi = C*sp.tanh(u/C)
    need(sp.simplify(sp.diff(phi, u)*sp.cosh(u/C)**2-1) == 0, "smooth tilt")
    X = lambda z: 2*min(1, z)+min(2, z)/2
    ticks = []
    for z in [1, 2]:
        cap = M(3)
        b = z*mp.cosh(X(M(z))/cap)**2
        near(b*mp.sech(X(M(z))/cap)**2, z)
        ticks.append(digits(b))
    # Hard cap c=9/4 stops at t=9/10 before either transition.
    need(Q(9, 4)/Q(5, 2) == Q(9, 10), "clip stop")
    # First contact: b=(1,1), v=(2,1/2). Gaussian symmetry halves
    # the curvature integral at zero window. One-sided and tilted checks.
    c = M(3)
    x = M("2.5")
    beta = mp.cosh(x/c)**2
    D = -2*mp.tanh(x/c)/c
    near(beta*mp.diff(lambda y: c*mp.tanh(y/c), x, 2), D)
    V = M("2.5")
    pdf = lambda y: mp.exp(-y*y/(2*V))/mp.sqrt(2*mp.pi*V)
    # P(Y1<=0 | Y1+Y2=y) by Gaussian conditioning.
    half = lambda y: mp.erfc(M(".8")*y/mp.sqrt(M(".8")))/2
    K = mp.quad(lambda y: pdf(y)*half(y)*mp.exp(D*y*y/2), [-mp.inf, 0, mp.inf])
    near(K, 1/(2*mp.sqrt(1-D*V)))
    reject("half at every sink tie", digits(1/(1+K)), digits(M(".5")))
    lam = M(".75")/beta
    near(lam, 3*mp.diff(lambda y: c*mp.tanh(y/c), x)/4)
    shift = lam*V/(1-D*V)
    eff = V/(1-D*V)
    window = mp.quad(lambda y: pdf(y)*half(y)*mp.exp(D*y*y/2+lam*y),
                     [-mp.inf, 0, mp.inf])
    near(window, K*mp.exp(lam*shift/2)*mp.erfc(M(".8")*shift/
         mp.sqrt(2*(M(".4")+M(".64")*eff))))
    t0 = M(".9")
    const = pdf(0)*(1/t0+1/(M(2)-t0))
    near(const, pdf(0)*mp.quad(lambda y: mp.exp(2*min(y, 0)-t0*y),
                               [-mp.inf, 0, mp.inf]))
    return dict(profiles=count, knots_squared=[str(q) for _, q in h],
                tree=str(F), iid=str(rem), pooled_prefix=str(min(S)),
                smooth=ticks, critical_K=digits(K), window=digits(window), pinned_clip=digits(const))


def bottlenecks(b, v, t, y):
    # Original cuts before/at first contact. Exact inputs allow exact ties.
    need(len(b) == len(v) == len(y) and t > 0, "profile")
    S, P = [], []
    budget = total = 0
    for h, variance, step in zip(b, v, y):
        budget += h-Q(variance)*t*t/2
        total += step
        S.append(budget)
        P.append(total)
    need(min(S) >= 0, "beyond first contact")
    out = []
    for j in range(len(b)):
        rate = min(S[j:])
        active = tuple(i for i in range(j, len(b)) if S[i] == rate)
        shock = min(-t*P[i] for i in active)
        out.append((rate, active, shock))
    return out


def orthant(v):
    # Condition on the middle partial sum for d=3, on the first for d=2.
    V = [sum(map(M, v[:j+1])) for j in range(len(v))]
    phi = lambda x: mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    psi = lambda x: mp.erfc(-x/mp.sqrt(2))/2
    if len(v) == 1:
        return mp.quad(phi, [-mp.inf,0])
    need(len(v) in (2,3), "orthant dimension")
    a = mp.sqrt(V[0]/(V[1]-V[0]))
    if len(v) == 2:
        return mp.quad(lambda x: phi(x)*psi(-a*x), [-mp.inf,0])
    b = mp.sqrt(V[1]/(V[2]-V[1]))
    return mp.quad(lambda x: phi(x)*psi(-a*x)*psi(-b*x), [-mp.inf,0])


def sign_oracle(v):
    # Central symmetry kills odd moments; bivariate Gaussian sign law.
    V = [sum(map(M, v[:j+1])) for j in range(len(v))]
    pairs = mp.fsum(mp.asin(mp.sqrt(a/b)) for a,b in combinations(V,2))
    return (1+2*pairs/mp.pi)/2**len(v)


def pin_check():
    v = sp.Matrix([sp.Rational(1,2), 2])
    G = sp.diag(*v)
    proj = sp.eye(2)-v*sp.ones(1,2)/sum(v)
    bridge = proj*G*proj.T
    need(bridge == G-v*v.T/sum(v) and bridge[0,0] == Q(2,5), "bridge covariance")
    density = lambda y: mp.exp(-5*y*y/4)*mp.sqrt(5/(4*mp.pi))
    # Project increments onto the bridge. Check both sides of the kink
    # with the actual tied minimum before integrating its zero set.
    def shock(y):
        return bottlenecks([1,1], [Q(1,2),2], 1, [y,-y])[0][2]
    need(shock(-1) == 0 and shock(1) == -1, "bridge minimum")
    atom = mp.quad(lambda y: density(y) if shock(y) == 0 else 0, [-mp.inf,0,mp.inf])
    near(atom, M(".5"))
    # Invert sorted plateau/tail counts at beta=5/2, t=1.
    rho = 1/mp.sqrt(5*mp.pi)
    t, beta = M(1), M("2.5")
    count = lambda u: rho*mp.exp(-t*u)
    weight = lambda u: count(u)*mp.exp(beta*min(0,u))
    K = rho*(1/t+1/(beta-t))
    q0 = rho/t
    near(K, mp.quad(weight, [-mp.inf,0,mp.inf]))
    errors = []
    for ratio in (M(".5"), M(1), M(2), M(5)):
        q = ratio*q0
        predicted = 1-q/K if q <= q0 else (t/beta)*ratio**(-(beta-t)/t)
        # Independent score threshold from the raw (unweighted) count.
        s = -mp.log(ratio)/t
        near(mp.quad(count, [s,mp.inf]), q)
        limits = [-mp.inf,0,s] if s > 0 else [-mp.inf,s]
        near(mp.quad(weight, limits)/K, predicted)
        errors.append(digits(predicted))
    return dict(variance=str(bridge[0,0]), atom=digits(atom), leaf_errors=errors)


def information():
    control = [Q(1,4),Q(9,4)]
    pair = [Q(1,2),2]
    triple = pair+[2]
    need(hull([1,1],control) == hull([1,1],pair) == [(2,Q(8,5))], "matched hull")
    risks = []
    for v, expected in [(control,(1,)), (pair,(0,1)), (triple,(0,1,2))]:
        b = [1]*len(v)
        for y in product(range(-2,3),repeat=len(v)):
            path = bottlenecks(b,v,1,y)
            rate, active, _ = path[0]
            need(rate == Q(3,4) and active == expected, "active bottlenecks")
            # Direct lower envelope at sqrt(n)=128, larger than all walk
            # gaps divided by the smallest nonzero budget gap in these profiles.
            for j,(r,_,shock) in enumerate(path):
                raw = min(128*(i-sum(v[:i])/2)-sum(y[:i])
                          for i in range(j+1,len(v)+1))
                need(128*r+shock == raw, "joint prefix minimum")
        # Sum disjoint variances between successive active cuts.
        times = [0]+[sum(v[:i+1]) for i in active]
        steps = [M((y-x).numerator)/(y-x).denominator for x,y in zip(times,times[1:])]
        p = orthant(steps)
        near(p, sign_oracle(steps))
        risks.append(p)
    unique, prob, three = risks
    near(unique, M(".5"))
    near(prob, M(".25")+mp.asin(1/mp.sqrt(5))/(2*mp.pi))
    need(unique > prob > three and abs(three-M(".25587")) < M(".000005"), "three-way risk")
    reject("single Gaussian at suffix tie", digits(unique), digits(prob))
    cones = []
    for d in (2,3):
        v = [2]*d
        need(hull([1]*d,v) == [(d,1)], "merge equal slopes")
        path = bottlenecks([1]*d,v,1,[0]*d)
        contacts = [i for i,(r,_,_) in enumerate(path) if r == 0]
        need(contacts == list(range(d)), "retained contacts")
        p = orthant([v[i] for i in contacts])
        near(p, mp.binomial(2*d,d)/4**d)
        cones.append(digits(p))
    return dict(unique=digits(unique), pair=digits(prob), triple=digits(three),
                critical_cones=cones, pin=pin_check())


def check_scale(draw, scaled, n, variance):
    # Check actual increments, not a sample variance estimate. Use the
    # prescribed rational variance independently of the generator formula.
    target = draw*math.sqrt(n)*math.sqrt(float(variance))
    need(scaled.shape == draw.shape and
         np.allclose(scaled, target, rtol=2e-15, atol=0), "generator scale")


def prefix_stats(z, n, k):
    P = np.exp(np.logaddexp.reduce(z,axis=1)-np.logaddexp.reduce(z.ravel()))
    risk = np.sort(P)[:-k].sum()
    need(abs(1-np.partition(P,-k)[-k:].sum()-risk)<1.e-10, "top-prefix mass")
    # The information tail uses the exact rate threshold, not log(floor(k)).
    tail = P[-np.log(P) > 3*n/4].sum()
    direct = np.exp(z-z.max()).sum(axis=1)
    direct /= direct.sum()
    need(np.allclose(P, direct, rtol=1e-10, atol=0) and
         abs(tail-direct[direct < math.exp(-.75*n)].sum()) < 1e-10,
         "prefix information tail")
    return float(risk), float(tail)


def window_check():
    law = information()
    # Check the max-plus reflection identity for every cut of short walks.
    for seq in product(range(-2,3),repeat=5):
        for j in range(6):
            S = [0]
            for step in seq:
                S.append(S[-1]+step)
            level = 0
            for step in seq[j:]:
                level = max(0, level+step)
            need(level == S[-1]-min(S[j:]), "reflection")
    rng = np.random.Generator(np.random.PCG64(78111))
    rows, diagnostics = [], []
    for m in (4,7,9):
        n = m*math.log(2)
        B = 2**m
        k = math.isqrt(math.isqrt(B**3))
        out = []
        for _ in range(8):
            # Common standard normals; preserve the tied stream and its list.
            x, y = rng.normal(size=(B,1)), rng.normal(size=(B,B))
            a, g = x*math.sqrt(.5*n), y*math.sqrt(2*n)
            check_scale(x, a, n, Q(1,2))
            check_scale(y, g, n, 2)
            tied, tail = prefix_stats(a+g, n, k)
            a, g = x*math.sqrt(.25*n), y*math.sqrt(2.25*n)
            check_scale(x, a, n, Q(1,4))
            check_scale(y, g, n, Q(9,4))
            control, other = prefix_stats(a+g, n, k)
            out.append((tied, control, other, tail))
        means = np.mean(out, axis=0)
        diff = [u-v for _,_,u,v in out]
        se = np.std(diff, ddof=1)/math.sqrt(len(diff))
        rows.append([m,k,format(float(means[0]), ".7f")])
        diagnostics.append([m,k]+[format(float(x), ".7f") for x in (*means[1:],se)])
    return law,rows,diagnostics


def finite():
    # Entire trees, no importance sampling or dropped tails. Arrays are
    # in lexicographic digit order, first digit = least significant.
    rng = np.random.Generator(np.random.PCG64(17083))
    rows = []
    for m in (3, 6, 9):
        B = 2**m
        n = m*math.log(2)
        data = []
        for rep in range(8):
            x = rng.standard_normal((B, 1))
            y = rng.standard_normal((B, B))
            a = x*math.sqrt(2*n)
            g = y*math.sqrt(n/2)
            check_scale(x, a, n, 2)
            check_scale(y, g, n, Q(1,2))
            z = a+g
            iid = rng.standard_normal((B, B))
            flat = iid*math.sqrt(2.5*n)
            check_scale(iid, flat, n, Q(5,2))
            row = []
            for zz in (z, flat, 3*n*np.tanh(z/(3*n)), np.clip(z, -2.25*n, 2.25*n)):
                l = 1.5*zz
                P = np.logaddexp.reduce(np.logaddexp.reduce(l, axis=1))
                need(abs(P-np.logaddexp.reduce(l.ravel())) < 2.e-10, "tree DP")
                w = np.exp(l-P)
                W = w.sum(axis=1)
                H1 = -W@np.log(W)
                H = P-(w*l).sum()
                # Rebuild the probabilities without P or the log-sum reduction.
                p = np.exp(l-l.max())
                p /= p.sum()
                q = p.sum(axis=1)
                need(abs(H+np.sum(p*np.log(p))) < 1e-10 and
                     abs(H1+np.sum(q*np.log(q))) < 1e-10, "direct entropy")
                need(-1.e-10 <= H1 <= H+1.e-9 and H <= 2*n+1.e-9, "entropy")
                s = n*73/16
                sink = math.exp(s-np.logaddexp(s, P))
                need(abs(sink-1/(1+math.exp(P-s))) < 1.e-12, "sink partition")
                row.extend([P/n, H1/n, H/n, sink])
            data.append(row)
            if rep == 0 and m == 3:
                direct = mp.log(mp.fsum(mp.exp(M(float(x))*M("1.5")) for x in z.flat))
                near(direct/n, row[0], "1e-13")
        rows.append([m]+[format(float(y), ".7f") for y in np.mean(data, axis=0)])
    return rows


def gate():
    x, b, A, c, g = sp.symbols("x b A c g", positive=True)
    H = sp.atanh(x)-g*c*sp.tanh((b+A*x)/c)
    need(sp.simplify((1-x*x)*sp.diff(H, x)-1+
                     g*A*(1-x*x)/sp.cosh((b+A*x)/c)**2) == 0, "fold")
    logK = sp.log(1-x*x)-2*sp.log(sp.cosh((b+A*x)/c))
    need(sp.simplify(sp.diff(logK, x, 2)+2*(1+x*x)/(1-x*x)**2+
                     2*(A/c)**2/sp.cosh((b+A*x)/c)**2) == 0, "concavity")
    A, c, b = M(2), M(1), M(0)
    H = lambda x: mp.atanh(x)-c*mp.tanh((b+A*x)/c)
    r = mp.findroot(lambda x: mp.diff(H, x), (M(".2"), M(".6")))
    near((1-r*r)*A*mp.sech(A*r/c)**2, 1)
    near(H(-r), -H(r))
    Hc = lambda x: mp.atanh(x)-max(-c, min(c, b+A*x))
    rc = min(c/A, mp.sqrt(1-1/A))
    near(rc, M(".5"))
    widths = []
    for f, R in [(H, r), (Hc, rc)]:
        width = f(-R)
        widths.append(digits(width))
        for level, expected in [(0, 3), (width+M(".03"), 1)]:
            vals = [f(M(i)/2000)-level for i in range(-1999, 2000)]
            need(sum(y == 0 for y in vals)+sum(y*z < 0 for y, z in zip(vals, vals[1:]))
                 == expected, "root count")
    reject("clip ignores corner", digits(mp.sqrt(1-1/A)), digits(rc))
    a = M(3)
    cap = 2*a/mp.acosh(mp.sqrt(a))
    def slope(rho):
        # Perturb the second unit key itself and differentiate the logit.
        plus = mp.matrix([1,0])
        minus = mp.matrix([rho,mp.sqrt(1-rho*rho)])
        query = lambda x: a*((1+x)*plus+(1-x)*minus)
        field = lambda x: cap*mp.tanh((2*a+mp.fdot(query(x),plus-minus)/2)/cap)
        return mp.diff(field, 0)
    baseline, changed = slope(0), slope(M(".5"))
    near(baseline, 1)
    near(changed, a*(1-M(".5"))*mp.sech(2*a/cap)**2)
    reject("uncorrected correlation", digits(baseline), digits(changed))
    delta = c/2
    e = c-delta
    deformation = lambda x: c*e/(2*delta)*mp.log(mp.cosh((x+delta)/e)/mp.cosh((x-delta)/e))
    critical = 1/mp.diff(deformation, 0)
    near(critical, delta/(c*mp.tanh(delta/e)))
    need(abs(critical-M(".65651764")) < M("5e-9"), "deformed cusp")
    clip = lambda z: max(-1,min(1,z))
    need(all(-1+clip(3+x) == 0 for x in (-1,0,1)), "collapsed strip")
    residual = lambda x: mp.atanh(x)-10*(1+clip(x-M("1.5")))
    need(residual(0) == 0 and residual(M(".5")) > 0 > residual(M(".9"))
         and residual(1-M("1e-8")) > 0, "one-sided tie")
    left, right = M(".5"), mp.sqrt(M(".9"))
    need(residual(right) < 0 < residual(left) and
         -clip(-M("1.5")-1) == 1 > -clip(-M("1.5")+1), "finite vs limiting strip")
    need(all(1+clip(2*x) == 0 for x in (-1, -.75, -.5)) and
         1+clip(-.99) > 0, "neutral clip interval")
    # Exact Cartesian arrangement versus signed self-consistency.
    grid = np.array(list(product([-1, 1], repeat=4)))
    amps = np.array([3., 2., 1., .5])
    field = np.array([0., .25, 2., -.75])
    winners = np.sign(field+np.clip(grid*amps, -1, 1))
    n = int((winners == grid).all(axis=1).sum())
    need(n == 4, "polyhedral count")
    for d in [M(".00001"), M(".99999")]:
        e = 1-d
        sm = lambda z: e/(2*d)*mp.log(mp.cosh((z+d)/e)/mp.cosh((z-d)/e))
        target = mp.tanh if d < M(".5") else lambda z: min(1, z)
        need(max(abs(sm(M(i)/20)-target(M(i)/20)) for i in range(51)) < M(".0001"),
             "cap interpolation")
    return dict(smooth_r=digits(r), clip_r=digits(rc), half_widths=widths,
                shifted_c=digits(cap), cusp=digits(critical), perturbed_slope=digits(changed), strict_vertices=n)


def route():
    # Binary depth three. Compare min-plus quadratic DP (full envelopes,
    # not just one local minimizer) with every Gaussian Schur complement.
    cases, indexed = [], []
    for weights in ([1]*8, [5, 5, 4, 3, 2, 1, 1, 1]):
        W = [Q(a, sum(weights)) for a in weights]
        V = [Q(1), Q(1, 4), Q(1, 8)]
        def dp(start, size, depth):
            # Keys are exact leaf supports, not just cardinalities.
            if size == 1:
                kids = {(): (Q(0),)*3, (start,): (Q(0),)*3}
            else:
                left = dp(start, size//2, depth+1)
                right = dp(start+size//2, size//2, depth+1)
                kids = {}
                for (I,(a,b,c)), (J,(d,e,f)) in product(left.items(),right.items()):
                    if not I or not J:
                        triple = (a+d,b+e,c+f)
                    else:
                        triple = (a*d/(a+d), (b*d+e*a)/(a+d),
                                  c+f-(b-e)**2/(a+d))
                    need(I+J not in kids, "duplicate support")
                    kids[I+J] = triple
            z = sum(W[start:start+size])
            v = V[depth-1] if depth else Q(0)
            return {S: ((a+v,b+v*z,c+v*z*z) if S else (Q(0),Q(0),c+v*z*z)) for S,(a,b,c) in kids.items()}

        tab = dp(0, 8, 0)
        K = sp.Matrix([[sum(V[l-1] for l in range(1, 4)
                            if i >> (3-l) == j >> (3-l)) for j in range(8)] for i in range(8)])
        w = sp.Matrix(W)
        var = (w.T*K*w)[0]
        y = K*w
        def err(S):
            if not S:
                return var
            u = y.extract(S, [0])
            return var-(u.T*K.extract(S, S).inv()*u)[0]
        risks, records = [], []
        need(set(tab) == {s for k in range(9) for s in combinations(range(8),k)},
             "support labels")
        for k in range(9):
            costs = []
            for S in combinations(range(8),k):
                a,b,c = tab[S]
                if S:
                    # Constrained Schur complement:
                    # risk(z)=err(S)+(z-1'Q^-1 u)^2/(1'Q^-1 1).
                    inv = K.extract(S,S).inv()
                    u = y.extract(S,[0])
                    one = sp.ones(k,1)
                    g = (one.T*inv*one)[0]
                    m = (one.T*inv*u)[0]
                    oracle = var-(u.T*inv*u)[0]
                    coeff = (1/g,m/g,oracle+m*m/g)
                    need(a > 0, "DP positive coefficient")
                    cost = c-b*b/a
                    if weights[0] == 1:
                        root = sp.Rational(2,3)
                        shifted = K.extract(S,S)+root*one*one.T
                        need((one.T*shifted.inv()*one)[0] == g/(1+root*g), "root shift")
                else:
                    coeff, cost, oracle = (0,0,var), c, var
                need((a,b,c) == coeff and cost == oracle, "DP support "+str(S))
                costs.append(cost)
                records.append((S,str(a),str(b),str(c),str(cost)))
            opt = min(costs)
            if weights[0] == 1:
                balanced = [0,4,2,6,1,5,3,7][:k]
                need(err(balanced) == opt, "balanced design")
                def conduct(l, m):
                    if not m:
                        return Q(0)
                    if l == 3:
                        return 1/V[-1]
                    r = conduct(l+1, m//2)+conduct(l+1, (m+1)//2)
                    return r/(1+(V[l-1] if l else 0)*r)
                need(var-var**2*conduct(0,k) == opt, "conductance")
            risks.append(str(opt))
        S = [0, 4]
        Km = mp.matrix([[M(str(K[i,j])) for j in S] for i in S])
        u = mp.matrix([M(str(y[i])) for i in S])
        near(M(str(var))-(u.T*mp.lu_solve(Km,u))[0], M(str(err(S))))
        reject("take first two leaves "+str(weights[0]), str(err([0, 1])), risks[2])
        cases.append(risks)
        indexed.append(sha256(json.dumps(records,separators=(",",":")).encode("ascii")).hexdigest())
    # Unrooted support on a fixed rooted tree: one ternary copy supported at 0,1,4.
    copy = np.zeros((3,3,3))
    for i in range(3):
        copy[i,i,i] = 1
    length = Q(0)
    for d in range(1, 4):
        for j in range(2**d):
            on = [i for i, leaf in enumerate([0,1,4]) if leaf >> (3-d) == j]
            off = [i for i in range(3) if i not in on]
            rank = np.linalg.matrix_rank(copy.transpose(on+off).reshape(3**len(on), -1))
            need(rank == (3 if on and off else 1), "cut")
            if rank == 3:
                length += Q(1,2**(d+1)) if d < 3 else Q(1,8)
    need(length == Q(9,8), "Steiner length")
    bounds = []
    for L in (3, 8, 16):
        N = 2**L
        # Nonreplacement, only shallow prefix and leaf noise.
        lower = Q(math.comb(N//2,2), math.comb(N,2))*Q(5,9)
        upper = Q(5,9*N)*(1-Q(2,N))
        need(lower >= Q(5,42) and upper < lower, "rate")
        bounds.append(str(lower/upper))
    # Importance-normalized increments: any missing prefix forces its
    # entire mass as a lower bound. At one depth this is attained.
    mass = np.array([.4, .3, .2, .1])
    codes = np.repeat(np.eye(4), 2, axis=0)
    cov = (codes/mass) @ codes.T
    target = np.repeat(mass/2, 2)
    for k in range(1,5):
        best = min(1-(target@cov[:,s])@np.linalg.pinv(cov[np.ix_(s,s)])@
                   (cov[list(s)]@target) for s in combinations(range(8), k))
        need(abs(best-sum(mass[k:])) < 1.e-12, "coverage MSE")
    return dict(supports=len(cases)*len(tab), indexed_sha256=indexed,
                all_k=cases, length=str(length), ratio_lower=bounds)


def quench_time(A,b,c,D):
    A,b,c,D = map(M,(A,b,c,D))
    need(D+c*mp.tanh((b-A)/c)>0, "quench direction")
    def primitive(x):
        w = mp.exp(2*(b+A*x)/c)
        if D == c:
            return (mp.log(w)-1/w)/(4*A)
        return c/(2*A)*(mp.log(w)/(D-c)
                        -2*c*mp.log((D+c)*w+D-c)/(D*D-c*c))
    T = primitive(1)-primitive(-1)
    near(T, mp.quad(lambda x: 1/(D+c*mp.tanh((b+A*x)/c)), [-1,1]))
    return T


def passage_checks():
    # Integrate the full triangular domain after dividing out exp(B/eps).
    # Here A=2,c=1,b=d=0. Split both integrals at the clip corner.
    def ratio(smooth, eps, order):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        u, w = (nodes+1)/2, weights/2
        if smooth:
            V = lambda x: -np.log(np.cosh(2*x))/2
            slope = math.tanh(2)
        else:
            V = lambda x: np.where(x < -.5, x+.25, -x*x)
            slope = 1.
        integral = 0.
        for left,right in ((-1.,-.5),(-.5,0.)):
            y = left+(right-left)*u[:,None]
            inner = 0.
            for low,high in ((-1.,np.minimum(y,-.5)),(-.5,np.maximum(y,-.5))):
                z = low+(high-low)*u
                exponent = (V(y)-V(0.)+V(-1.)-V(z))/eps
                inner += (high-low)*np.sum(w*np.exp(exponent),axis=1,keepdims=True)
            integral += (right-left)*np.dot(w,inner[:,0])/eps
        prefactor = math.sqrt(math.pi*eps/(2*2))/slope
        return integral/prefactor
    for smooth in (False,True):
        ratios = []
        for eps in (.02,.005):
            lo,hi = [ratio(smooth,eps,n) for n in (80,128)]
            need(abs(lo-hi) < 1.e-9, "passage quadrature stability")
            need(abs(hi-1) < (.03 if smooth else .001), "Arrhenius prefactor")
            ratios.append(hi)
        need(abs(ratios[1]-1) < abs(ratios[0]-1)+1.e-10, "passage refinement")
    return "A=2 c=1 b=d=0; eps=0.02,0.005; |ratio-1|<0.03 smooth, <0.001 clip"


def motion():
    x,b,A,c,d = sp.symbols("x b A c d", positive=True)
    U = -d*x-c*c/A*sp.log(sp.cosh((b+A*x)/c))
    need(sp.simplify(sp.diff(U,x)+d+c*sp.tanh((b+A*x)/c)) == 0, "force")
    w = sp.symbols("w", positive=True)
    P = c/(2*A)*(sp.log(w)/(d-c)-2*c*sp.log((d+c)*w+d-c)/(d*d-c*c))
    need(sp.simplify(sp.diff(P,w)*2*A*w/c-1/(d+c*(w-1)/(w+1))) == 0,
         "quench primitive")
    A,c,b,d = map(M, ["3","1","0",".25"])
    saddle = -mp.atanh(d)/A
    U = lambda x: -d*x-mp.log(mp.cosh(A*x))/A
    B = U(saddle)-U(-1)
    near(B, mp.quad(lambda x: -d-mp.tanh(A*x), [-1,saddle]))
    D = M("1.5")
    T = quench_time(A,b,c,D)
    equal = quench_time(2,0,1,1)
    interior = quench_time(2,3,2,"-.4")
    bounds = passage_checks()
    clipT = (1-1/A)*(1/(D-1)+1/(D+1))+mp.log((D+1)/(D-1))/A
    near(clipT, mp.quad(lambda x: 1/(D+max(-1,min(1,A*x))), [-1,-1/A,1/A,1]))
    # Smooth fold and corner asymptotics at A=2,c=1,gamma=1.
    H = lambda x: mp.atanh(x)-mp.tanh(2*x)
    f = mp.findroot(lambda x: mp.diff(H,x), -M(".4"))
    delta = M("1e-12")
    h = H(f)-delta
    l = mp.findroot(lambda x: H(x)-h, (f-M(".00001"), f))
    r = mp.findroot(lambda x: H(x)-h, (f, f+M(".00001")))
    near(mp.quad(lambda x: H(x)-h, [l,r])/delta**M("1.5"),
         4*mp.sqrt(2/abs(mp.diff(H,f,2)))/3, "1e-10")
    f = M("-.5")
    Hc = lambda x: mp.atanh(x)-max(-1,min(1,2*x))
    h = Hc(f)-delta
    l = mp.tanh(h-1)
    r = mp.findroot(lambda x: mp.atanh(x)-2*x-h, f)
    near(mp.quad(lambda x: Hc(x)-h, [l,f,r])/delta**2, M(9)/8, "1e-10")
    eps = M(".7")
    span = 1-d/A
    a = A/(2*eps)
    mfpt = span**2/(2*eps)*mp.hyper([1,1],[2,M("1.5")],a*span**2)
    near(mfpt, mp.quad(lambda x: mp.exp(a*x*x)*mp.sqrt(mp.pi)*
                       mp.erf(mp.sqrt(a)*x)/(2*mp.sqrt(a)), [0,span])/eps)
    amps = 2.**np.arange(1,7)
    fields = np.array([.25,.25,1.5,1.5,1.5,1.5])
    pre = (amps-fields)**2/(2*amps)
    keep = fields < np.tanh(amps)
    need(list(keep) == [True,True,False,False,False,False] and (np.diff(pre)>0).all(),
         "depth schedule")
    near(mp.quad(lambda t: 1/(D+A*t), [0,1]), mp.log(1+A/D)/A)
    # Verify endpoint Arrhenius constant independently on a linear gate.
    E = M(".0001")
    h = span*mp.sqrt(A/(2*E))
    scaled = mp.quad(lambda u: mp.exp(-u*(2*h-u))*mp.erf(h-u),
                     [0, 1/h, 10/h, 100/h, h])*mp.sqrt(mp.pi)/A
    near(scaled/(mp.sqrt(mp.pi*E/(2*A))/(A*span)), 1, "0.0001")
    reject("cap always deletes deep wells", False, bool(0 < np.tanh(amps[-1])))
    return dict(equal=digits(equal), interior=digits(interior), arrhenius=bounds,
                barrier=digits(B), quench=digits(T), clip=digits(clipT),
                reflected_linear=digits(mfpt), survived=int(keep.sum()))


def tests():
    CONTRASTS.clear()
    a, b, c, d = pressure(), gate(), route(), motion()
    law, windows, diagnostics = window_check()
    return dict(pressure=a, information=law, tie_risk=law["pair"], prefix_windows=windows,
                prefix_diagnostics=diagnostics,
                prefix_columns="m,k; control miss, control tail, tied tail, paired tail difference SE",
                gates=b, routing=c, dynamics=d, contrasts=list(CONTRASTS),
                finite_columns="m; tree, iid, smooth, clip: each logZ/n,H1/n,H/n,sink",
                finite=finite())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ["write", "check", "check-numeric"]:
        group.add_argument("--"+flag, action="store_true")
    parser.add_argument("--cert", type=Path, default=DEFAULT_CERT, help="certificate path")
    args = parser.parse_args()
    tex = TEX
    cert = args.cert.resolve()
    need(cert not in (tex.resolve(), SELF), "certificate path collides with input")
    need(tex.is_file(), "missing blind paper.tex")
    raw = tex.read_bytes()
    need(raw.isascii() and raw.splitlines()[0] == br"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"
         and raw.count(br"\begin{theorem}") == 4
         and raw.count(br"\begin{headline}") == 1 and br"\author{Anonymous}" in raw,
         "manuscript format")
    facts = tests()
    for key, count in (("pair", 2), ("triple", 1)):
        printed = format(float(facts["information"][key]), ".5f").encode("ascii")
        need(raw.count(printed) == count, "printed risk: "+key)
    blob = dict(schema=3, source_sha256=digest(SELF), tex_sha256=digest(tex), tests=facts)
    enc = (json.dumps(blob, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")
    if args.write:
        cert.parent.mkdir(parents=True, exist_ok=True)
        # Replace only after all internal oracles have passed.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=cert.parent, delete=False) as tmp:
            tmp.write(enc)
        try:
            Path(tmp.name).replace(cert)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    if args.check_numeric:
        def unique(pairs):
            need(len(pairs) == len(dict(pairs)), "duplicate JSON key")
            return dict(pairs)
        actual = json.loads(cert.read_bytes(), object_pairs_hook=unique)
        def compare(x,y):
            need(isinstance(x,str) and re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?",x),
                 "finite decimal required")
            # Rational comparison keeps the strict boundary exact.
            a,b = Q(x),Q(y)
            need(abs(a-b) < Q(2,10**7)*max(1,abs(a),abs(b)), "precision: "+x+" vs "+y)
        rows = actual["tests"].pop("finite")
        target = facts.pop("finite")
        win = actual["tests"].pop("prefix_windows")
        expected = facts.pop("prefix_windows")
        need(len(win)==len(expected), "window count")
        for row, ref in zip(win, expected):
            need(len(row)==3 and json.dumps(row[:2])==json.dumps(ref[:2]), "window layout")
            compare(row[2],ref[2])
        paired = actual["tests"].pop("prefix_diagnostics")
        target_pairs = facts.pop("prefix_diagnostics")
        need(isinstance(paired,list) and len(paired)==len(target_pairs), "paired count")
        for row, ref in zip(paired, target_pairs):
            need(isinstance(row,list) and len(row)==len(ref) and
                 json.dumps(row[:2])==json.dumps(ref[:2]), "paired layout")
            for x,y in zip(row[2:],ref[2:]):
                compare(x,y)
        need(json.dumps(actual,sort_keys=True) == json.dumps(blob,sort_keys=True)
             and len(rows) == len(target), "non-table mismatch")
        for row, ref in zip(rows, target):
            need(len(row) == len(ref) and json.dumps(row[0]) == json.dumps(ref[0]), "finite layout")
            for x,y in zip(row[1:],ref[1:]):
                compare(x,y)
    else:
        need(cert.read_bytes() == enc, "certificate mismatch")
    mode = "--write" if args.write else "--check-numeric" if args.check_numeric else "--check"
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SymPy", sp.__version__,
          "mpmath", mp.__version__)
    print("PASS", mode, "T1/1A/2-4;", facts["pressure"]["profiles"], "hulls;",
          facts["routing"]["supports"], "labeled supports;",
          len(CONTRASTS), "formula contrasts;", str(cert), len(cert.read_bytes()), digest(cert))
    print("first line:", cert.read_bytes().splitlines()[0].decode("ascii"))


if __name__ == "__main__":
    main()
