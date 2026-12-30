#!/usr/bin/env python3
"""Deterministic public checker. Python 3.10+, SymPy, mpmath, NumPy. No network."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from itertools import product as cart
from pathlib import Path
import sympy as sp
import numpy as np
from mpmath import mp

mp.dps = 60
HERE = Path(__file__).resolve()
# The archive can be unpacked into a directory literally named "code".
FLAT = (HERE.parent / "paper.pdf").is_file() or HERE.parent.name != "code"
BASE = HERE.parent if FLAT else HERE.parent.parent
PDF = (BASE if FLAT else BASE / "blind") / "paper.pdf"
CERT = (BASE if FLAT else BASE / "evidence") / "t09_certificate.json"


def demand(ok, label):
    if not ok:
        raise ValueError(label)


def close(x, y, label):
    demand(np.allclose(x, y, rtol=2e-9, atol=2e-10), label)


def high(x, y, label):
    demand(abs(x-y) < mp.mpf("1e-50") * max(1, abs(x), abs(y)), label)


def md(x):
    return mp.mpf(x.numerator)/x.denominator


def span(vals):
    return max(vals)/min(vals)


def cells(h, b, e):
    """Closed quantizer intervals; endpoint limits from either side."""
    if h == 0:
        yield F(0), F(0), F(0)
        return
    step = F(2)**(e-b)
    for j in range(2**b):
        q = step*j
        lo = max(0, q-step/2)
        hi = h if j == 2**b-1 else min(h, q+step/2)
        if lo < hi:
            yield q, lo, hi


def raw_error(h, s, b, e):
    """Supremum for one fixed format. Storage order is part of the input."""
    endpoints = []
    for i, a in enumerate(h):
        bins = cells(a, b, e) if i < s else [(F(0), F(0), a)]
        endpoints.append([[(1+x)/(1+q), (1-x)/(1-q)]
                          for q, l, u in bins for x in (l, u)])
    w = max(span(v) for vs in endpoints for v in vs)
    for i, u in enumerate(endpoints):
        for j, v in enumerate(endpoints):
            if i != j:
                w = max(w, max(map(max, u))/min(map(min, v)))
    if s*b <= 5:
        brute = max(span(sum(z, [])) for z in cart(*endpoints))
        demand(brute == w, "raw enumeration")
    return w


def raw_budget(B, h):
    h = tuple(map(F, h))
    demand(h and all(0 <= x < 1 for x in h), "raw ranges")
    top = max(h)
    rows = [((1+top)/(1-top), 0, 0, 0)]
    for s in range(1, min(B-1, len(h))+1):
        for b in range(1, (B-1)//s+1):
            for e in (-1, 0):
                rows.append((raw_error(h, s, b, e), s, b, e))
    return min(rows)


def raw_probes():
    h = [F(x, 16) for x in (5, 3, 2, 1)]
    best = raw_budget(5, h)
    fixed = min(raw_error(h, s, b, 0) for s in range(1, 5)
                for b in range(1, 4//s+1))
    demand(best == (F(9,7), 2, 2, -1) and fixed == F(4,3), "exponent switch")
    tie = raw_error([F(3,8), F(1,16)], 1, 2, 0)
    demand(tie == F(33,25) and raw_error([F(1,4)], 1, 1, 0) == F(5,3),
           "terminal tie")
    demand(raw_budget(2, [F(0)])[0] == 1 and
           list(cells(0, 1, 0)) == [(0, 0, 0)], "singleton support")
    for last, expect in ((F(3,4), 7), (F(9,10), 19)):
        demand(raw_budget(1, [F(1,10), last])[0] == expect, "identity range")
    demand(raw_budget(2, [0, F(3,4)])[0] == 7, "storage order")
    return dict(B5=list(map(str, best)), fixed_zero=str(fixed), terminal=str(tie))


def cover(A, B, r):
    demand(len(A) > 0 and all(a > 0 for a in A) and
           all(a >= b for a, b in zip(A, A[1:])), "cover: positive nonincreasing ranges")
    def cost(d):
        return math.prod(math.ceil(a/d) for a in A)
    tail = A[r-1] if r <= len(A) else 0
    candidates = sorted({a/j for a in A for j in range(1, 2**B+1)})
    d = next(t for t in candidates if t >= tail and cost(t) <= 2**B)
    demand(d == tail or math.prod(a//d+1 for a in A) > 2**B, "packing")
    return d, [math.ceil(a/d) for a in A]


def exact():
    I = sp.eye(2)
    Z = sp.diag(1, -1)
    J = sp.Matrix([[0, -1], [1, 0]])
    kron = sp.kronecker_product
    rho = sp.Rational(4, 5)
    data = {}
    for A in (Z, J):
        C = kron(A, A)
        H = sp.eye(4)+rho*C
        demand(C*C == sp.eye(4) and H.det() == (1-rho**2)**2, "involution")
        demand((sp.eye(4)-rho*C)*H == (1-rho**2)*sp.eye(4), "inverse")
        p, m = [(sp.eye(4)+s*C)/4 for s in (1, -1)]
        demand(H*p == (1+rho)*p and H*m == (1-rho)*m, "extreme densities")
        for a in (p, m):
            for f in (lambda i,j: 2*i+j, lambda i,j: i+2*j):
                demand(sp.Matrix(2, 2, lambda i,j: sum(a[f(i,l), f(j,l)]
                       for l in range(2))) == I/2, "marginals")
        S = sp.Matrix([[3, 2], [2, 4]])
        if A == J:
            demand(sp.trace(C*kron(S, S)) == 0, "skew")
        # 20 equally weighted score atoms: eigenvectors on two disjoint pairs.
        fisher = sp.zeros(4)
        for D, count in ((p, 9), (m, 1)):
            for v in D.columnspace():
                fisher += count * 2 * v*v.T / (20*v.dot(v))
        # Each unit atom has squared length four.
        demand(2*fisher == H, "Fisher mixture")
    D = sp.diag(2, 1, 1, sp.Rational(1,2))
    G = sp.diag(4, 2, 2, 1)
    G[0, 3] = G[3, 0] = 1
    z = sp.Symbol("z")
    demand(sp.factor((G-z*D).det()-(1-z)*(3-z)*(2-z)**2) == 0, "pencil")
    demand(G*D != D*G, "noncommuting")
    for name, u in (("A", [-1, 0, 1]), ("B", [F(x, 7) for x in (3, -8, 5)])):
        X = [[1+s*F(4,5)*x for s in (1,-1)] for x in u]
        M = sp.Matrix(X)
        demand(M.T*M == sp.Matrix([[107,43],[43,107]])/25, "matched Gram")
        ratio2 = span([x/y for x,y in X])
        det = math.prod(sum(X, []))
        overlap = sum(mp.sqrt(md(x*y)) for x,y in X)
        data[name] = [str(ratio2), str(det), mp.nstr(3-overlap, 52)]
    demand(data["A"][:2] == ["81", "81/625"] and data["B"][:2] ==
           ["737/9", "7170273/73530625"], "spectral twins")
    score = sp.zeros(4)
    for a,b,c,d in cart((-1,1),repeat=4):
        g = sp.Matrix([a,c,(-4*c+3*d)*sp.Rational(1,5),(4*a+3*b)*sp.Rational(1,5)])
        score += g*g.T/16
    demand(score == sp.eye(4)+rho*kron(J,J), "rational scores")
    demand(sp.simplify((sp.sqrt(1+rho)+sp.sqrt(1-rho))**2)==sp.Rational(16,5),"twist BW")
    demand((sp.eye(4)+rho*kron(J,J)).det()==sp.Rational(9,25)**2,"twist KL")
    data["twist"] = {"D":9, "bond2":1, "BW2":"4/5", "KL":"log(25/9)"}
    for k in (2, 3, 4):
        for d in (2, 5, 17, 65):
            x = F(d-1, d+1)
            t = list(cart((-1, 1), repeat=k))
            w = [1+x*math.prod(i) for i in t]
            demand(span(w) == d and sum(w) == 2**k, "parity")
            demand(all(sum(a[i]*p for a,p in zip(t,w)) == 0 for i in range(k)), "K-FAC")
            demand(1/(1+x*x) > F(4*d,(1+d)**2) and
                   1-F(4*d,(1+d)**2) == x*x, "angle threshold")
    for k,n in ((3,6), (4,6), (3,20)):
        d,s = 5,2
        labels = list(cart(range(n),repeat=k))
        def h(x):
            high = x in ((0,)*k,(2,)*k) or (x.count(1)==1 and sum(j>=3 for j in x)==k-1)
            return (d if high else 1)*s**x.count(0)
        L = [sum(h(x) for x in labels if x[0]==j) for j in range(n)]
        if (k,n) == (3,20):
            # Raise the selected-pair ratio to p before comparison.
            excess = F(s**k*d, d**k)*F(L[1], L[0])**k
            demand(L[:2] == [914,1597] and
                   excess == F(4073003173,2386099825) > 1, "order-three witness")
            data["order_three"] = dict(n=n, fibers=L[:2], vs_short_power=str(excess))
        demand(span([F(h(x)**(k+1),math.prod(L[i] for i in x)) for x in labels])
               <= (s**k*d)**k*d**(k+1), "tensor exact")
    # For parity the optimal angle threshold for K=d is 1-rho^2;
    # the ordinary SVD bound alone is weaker.
    n, t = 7, 4
    W = sp.ones(n)+(t-1)*sp.eye(n)
    demand(W.rank() == n and sp.trace(W)**2 / (W.T*W).trace() ==
           F(n*t*t, t*t+n-1), "trace witness")
    W = sp.ones(5)+12*sp.eye(5)
    for a in cart([1,2],repeat=5):
        Z = sp.Matrix(5,5,lambda i,j: W[i,j]*(a[i] if i==j else 3-a[j]))
        demand(Z.rank()==5 and span([u/v for u,v in zip(Z,W)])<=2, "entrywise rank")
    for j in range(1, 6):
        c = F(2,5)
        C = sp.Matrix([[1+c, 1-c], [1-c, 1+c]])
        Y = kron(*([C]*j)) if j > 1 else C
        demand(Y.trace()**2/(Y.T*Y).trace() == ((1+c)**2/(1+c*c))**j, "powers")
    for n, s, d in cart((4, 12, 40), (1, 2, 3), (1, 3, 9)):
        w = [s]+[1]*(n-1)
        X = [[F(w[i]*w[j]*(d if (i==j==0 or (max(i,j)>=3 and
                  min(i,j)==1) or i==j==2) else 1)) for i in range(n)] for j in range(n)]
        demand(span(sum(X, [])) == d*s*s, "raw T")
        demand(X[0][0]*X[2][2]/(X[0][2]*X[2][0]) == d*d, "opt D")
        L = list(map(sum, X))
        demand(L[:2] == [s*s*d+(n-1)*s, s+2+(n-3)*d], "rare rows")
        demand(span([X[i][j]**4/(L[i]*L[j]) for i,j in cart(range(n), repeat=2)])
               <= (d*s*s)**3*d**3, "Shampoo bound")
    demand(sum([1,6,6]) == sum([2,2,9]) and 6*6 == 2*2*9, "root and log sums")
    data["balanced"] = {"T":81, "D":81, "L":[160,176], "inflation_squared":"11/10"}
    A = [F(x,16) for x in (16,7,3,1)]
    data["code"] = {}
    for B in (2,4,6,8,10):
        row = [cover(A, B, r) for r in range(1,6)]
        data["code"][str(B)] = [[str(d), sizes] for d, sizes in row]
    demand(cover(A,6,4) == (F(1,8),[8,4,2,1]), "six-bit optimum")
    for m in range(1,5):
        X = sp.Matrix([[1]+list(x) for x in cart((-1,1),repeat=m)])
        demand(X.rank()==m+1 and X.T*X == (2**m)*sp.eye(m+1), "sign design")
        for v in cart((-1,1),repeat=m):
            demand(any(sum(i*j for i,j in zip(v,x))==m for x in cart((-1,1),repeat=m)),
                   "orthants")
    h = [F(x,16) for x in (12,6,3,1)]
    data["raw"] = {str(B):list(map(str, raw_budget(B,h))) for B in (3,5,7,9,11)}
    expected = [("12/5",1,2),("24/13",2,2),("20/13",2,3),("19/13",2,4),("15/11",3,3)]
    demand(list(data["raw"].values())==[[x,str(s),str(b),"0"] for x,s,b in expected],"raw oracle")
    demand([row[-1][0] for row in data["code"].values()]==
           ["7/16","1/5","1/8","7/96","1/16"],"rate oracle")
    data["rounding"] = raw_probes()
    data["cut"] = dict(rank=5,contrast=13,target=2,patterns=32)
    data["rare"] = dict(orders=[2,3,4],formula="T^(1-alpha) D^((k+1)alpha)")
    return data

def power(H, c):
    u, Q = np.linalg.eigh(H)
    demand(min(u)>0, "positive")
    return (Q*u**c)@Q.T


def kappa(H, P):
    C = power(P, -.5)
    return span(np.linalg.eigvalsh(C@H@C))


def bw(H, P):
    R = power(H,.5)
    return np.trace(H+P-2*power(R@P@R,.5))


def kl(H, P):
    M = np.linalg.solve(P, H)
    return (np.trace(M)-len(M)-np.linalg.slogdet(M)[1])/2


def paired(H, k):
    return H.reshape([2]*2*k).transpose([i for j in range(k)
                     for i in (j,j+k)]).reshape([4]*k)


def flatten(U, S):
    axes = ([i for i, b in enumerate(S) if b == 1] +
            [i for i, b in enumerate(S) if b == 0])
    return U.transpose(axes).reshape(4**sum(S), -1)


def address_probe():
    # Start before pairing: spectra alone cannot detect local transposes.
    for k in range(2, 6):
        n = 2**k
        H = np.arange(n*n).reshape(n, n)
        U = paired(H, k)
        cuts = [(S, flatten(U, S)) for S in cart((0, 1), repeat=k) if 0 < sum(S) < k]
        for i, j in np.ndindex(H.shape):
            digits = tuple(2*((i >> b) & 1) + ((j >> b) & 1) for b in reversed(range(k)))
            demand(U[digits] == H[i, j], "paired address")
            for S, C in cuts:
                row, col = 0, 0
                for digit, selected in zip(digits, S):
                    if selected:
                        row = 4*row + digit
                    else:
                        col = 4*col + digit
                demand(C[row, col] == H[i, j], "raw cut address")


def asymmetric_target():
    Z = np.diag([1., -1.])
    return np.kron(np.eye(2), np.eye(4) + .5*np.kron(Z, Z))


def cut_probe():
    A = asymmetric_target()
    for op in (A, np.linalg.inv(A)):
        U = paired(op, 3)
        for S in cart((0,1), repeat=3):
            if 0 < sum(S) < 3:
                C = flatten(U, S)
                demand(C.shape == (4**sum(S), 4**(3-sum(S))) and
                       np.linalg.matrix_rank(C) == 1 + (S[1] != S[2]),
                       "asymmetric cut")

    # At order four check orientation and within-side order, not just rank.
    tags = np.arange(4**4).reshape((4,)*4)
    for S in cart((0,1), repeat=4):
        if 0 < sum(S) < 4:
            C = flatten(tags, S)
            for x in np.ndindex(tags.shape):
                row, col = 0, 0
                for digit, selected in zip(x,S):
                    if selected:
                        row = 4*row + digit
                    else:
                        col = 4*col + digit
                demand(C[row,col] == tags[x], "cut orientation")


def ttsvd(X, cap):
    out = np.ones((1, 1))
    R = X
    for _ in range(X.ndim-1):
        u, w, vt = np.linalg.svd(R.reshape(out.shape[1]*4,-1), full_matrices=False)
        m = min(cap, len(w))
        out = np.einsum('ir,raj->iaj', out, u[:,:m].reshape(-1,4,m)).reshape(-1,m)
        R = w[:m,None]*vt[:m]
    return (out@R).reshape([2]*(2*X.ndim)).transpose(
        list(range(0,2*X.ndim,2))+list(range(1,2*X.ndim,2))).reshape(2**X.ndim,-1)


def qr_pos(A):
    # With a positive diagonal in R, Gaussian QR is Haar on O(n).
    Q, R = np.linalg.qr(A)
    return Q*np.where(np.diag(R) < 0, -1., 1.)


def haar(rng, n):
    return qr_pos(rng.standard_normal((n,n)))


def rotated_diagonal(H, O):
    return np.diag(O.T@H@O)


def gauge_peak(H, U4):
    return np.linalg.svd(paired(power(H,.5)@U4,2), compute_uv=False)[0]**2


def angle_floor(K):
    return 4*K/(1+K)**2


def angle(X, Y, K):
    cos2 = np.trace(X@Y)**2/(np.trace(X@X)*np.trace(Y@Y))
    demand(cos2 >= angle_floor(K)-1e-10, "sandwich angle")
    return cos2


def envelope(T, d, k, p):
    return T**(1-1/p)*d**((k+1)/p)


def direction(g, L):
    return g/np.outer(L,L)**.25


def interpolate(Y, Q, hard=False):
    T, raw = np.linalg.cond(Y), kappa(Y,Q)
    if hard:
        demand(raw > T, "adverse marginal")
    for p in (2,3,4):
        actual = kappa(Y, power(Q,1/p))
        bound = T**(1-1/p)*raw**(1/p)
        demand(actual <= bound*(1+1e-10), "interpolation")
        if hard:
            demand(actual > T, "adverse fractional power")


def adverse_interpolation():
    # Materialized k=2 rare-label target and a trace-preserving off-diagonal
    # perturbation between (1,1) and (2,2), invisible to both partial traces.
    n, d = 12, 81
    X = np.ones((n,n))
    X[1,3:] = X[3:,1] = X[2,2] = X[0,0] = d
    for eps in (0., .5):
        Y = np.diag(X.ravel())
        Y[0,n+1] = Y[n+1,0] = eps
        A = Y.reshape(n,n,n,n)
        Q = np.kron(np.einsum('ijkj->ik',A), np.einsum('ijil->jl',A))
        demand((np.linalg.norm(Y@Q-Q@Y) > 0) == (eps > 0), "commutator")
        interpolate(Y, Q, hard=True)
    # Exact symmetry quotient: all labels past 3 have identical fibers.
    # Multiplicity enters the partial traces but not the extremal ratios.
    n = 10**9
    W = X[:4,:4]
    L = W@np.array([1,1,1,n-3])
    Y, Q = np.diag(W.ravel()), np.diag(np.outer(L,L).ravel())
    interpolate(Y, Q, hard=True)
    for p in (1,2,3,4):
        actual = kappa(Y, power(Q,1/p))
        limit = envelope(d, d, 2, p)
        demand(d < actual <= limit and actual/limit > .999999, "rare limit")


def numeric():
    rng = np.random.default_rng(921)
    eye = np.eye
    kron = np.kron
    def rand(n):
        X = rng.normal(size=(n,n))
        return eye(n)+X@X.T/n
    Z = np.diag([1.,-1.])
    J = np.array([[0.,-1.],[1.,0.]])
    H = eye(4)+.8*kron(J,J)
    # Analytic square root of the twist.
    W = (2*eye(4)+kron(J,J))/mp.sqrt(5)
    high(mp.norm(mp.matrix(W.tolist())**2-(mp.eye(4)+mp.mpf('.8')*
         mp.matrix(kron(J,J).tolist()))), 0, "root")
    close(gauge_peak(H, eye(4)), 16/5, "BW identity peak")
    swap = eye(4)[[0, 2, 1, 3]]
    close(gauge_peak(H, swap), 9/5, "BW SWAP peak")
    parity = eye(4)+.8*kron(Z,Z)
    B = np.array([[1.,1.],[1.,-1.]])/math.sqrt(2)
    close(rotated_diagonal(parity, eye(4)), [1.8,.2,.2,1.8], "coordinate basis")
    close(rotated_diagonal(parity, kron(B,B)), np.ones(4), "Hadamard basis")
    cut_probe()
    address_probe()
    adverse_interpolation()
    close(qr_pos(np.diag([-1.,2.,-3.,4.])), np.diag([-1.,1.,-1.,1.]), "QR gauge")
    A_qr = rng.standard_normal((4,4))
    Q_qr = qr_pos(A_qr)
    R_qr = Q_qr.T@A_qr
    close(np.tril(R_qr, -1), 0, "QR gauge")
    demand(np.all(np.diag(R_qr) > 0), "QR gauge")
    for _ in range(12):
        U, V = haar(rng, 2), haar(rng, 2)
        O = kron(U,V)
        close(rotated_diagonal(H, O), np.ones(4), "all real product bases")
        P = O@np.diag(rng.uniform(.5,2,4))@O.T
        demand(kappa(H,P)>=9-1e-10 and bw(H,P)>=.8-1e-10
               and kl(H, kron(rand(2),rand(2))) >= math.log(25/9)-1e-10, "floors")
        # Orthogonal gauge / realignment lower bound on the BW floor.
        U4 = haar(rng, 4)
        close(U4.T@U4, eye(4), "orthogonal gauge")
        demand(gauge_peak(H, U4) <= 3.2+1e-10, "BW gauge")
    close(bw(H,.8*eye(4)), .8, "optimal BW")
    close(kl(H,eye(4)), math.log(25/9), "optimal KL")
    for u in ([-1,0,1],[3/7,-8/7,5/7]):
        X = 1+.8*np.outer(u,[1,-1])
        h = np.diag(X.ravel())
        r = X[:,0]/X[:,1]
        c = (min(r)*max(r))**.25
        P = np.diag(np.outer(np.sqrt(X.prod(axis=1)),[c,1/c]).ravel())
        close(kappa(h,P), np.sqrt(span(r)), "two columns")
        a,w,v = np.linalg.svd(np.sqrt(X),full_matrices=False)
        p = np.diag((w[0]*np.outer(a[:,0],v[0])).ravel()**2)
        close(bw(h,p), w[1]**2, "diagonal BW")
        close(kl(h,eye(6)), -np.log(X.prod())/2, "diagonal KL")
    G = np.diag([4.,2,2,1])
    G[0,3] = G[3,0] = 1
    D = np.diag([2.,1,1,.5])
    close(kappa(G,D),3,"whitened")
    GG = kron(G,G).reshape([2]*8).transpose(0,2,1,3,4,6,5,7).reshape(16,16)
    DD = kron(np.diag([2.,1]), np.diag([2.,1]))
    close(kappa(GG,kron(DD,DD)),9,"tensorized optimum")
    for _ in range(10):
        demand(kappa(GG,kron(rand(4),rand(4)))>=9-1e-10,"joint filters")
    for k in (2,3,4):
        n = 2**k
        X = np.array(list(cart((1.,-1.),repeat=k)))
        for d in (2,5,17,65):
            rho = (d-1)/(d+1)
            h = np.diag(1+rho*X.prod(1))
            prob = h.diagonal()/n
            f = np.ones((1,1))
            for j in range(k):
                f = kron(f, np.diag([prob[X[:,j]==s].sum() for s in (1,-1)]))
            close(kappa(h,f),d,"unit score K-FAC")
            close(kappa(h,power(f,1/(2*k))),d,"marginal Shampoo")
            for T in (h, np.linalg.inv(h)):
                U = paired(T,k)
                for S in cart((0,1),repeat=k):
                    if 0<sum(S)<k:
                        C = flatten(U, S)
                        w = np.linalg.svd(C,compute_uv=False)
                        close(w[1]/w[0],rho,"cut")
                        close(w[2:],0,"rank two")
                for r in (1,2):
                    R = ttsvd(U,r)
                    close(kappa(T,R), d if r==1 else 1,"TT-SVD")
                    if r == 2:
                        close(R, T, "parity TT entries")
    # Unlike diagonal parity, these detect a local transpose and a site reversal.
    for target, k, label in ((H, 2, "skew TT entries"),
                             (asymmetric_target(), 3, "asymmetric TT entries")):
        for T in (target, np.linalg.inv(target)):
            close(ttsvd(paired(T, k), 2), T, label)
    c = mp.mpf(2)/5
    for n in (1,2,8,32):
        v = [(c*c)**i/(1+c*c)**n for i in range(n+1)]
        high(sum(mp.binomial(n,i)*v[i] for i in range(n+1)),1,"entropy mass")
        high(sum(mp.binomial(n,i)*v[i]*(-mp.log(v[i])) for i in range(n+1)),
             n*(mp.log(1+c*c)-2*c*c*mp.log(c)/(1+c*c)), "entropy")
    X, Y = np.diag([3.,1.]), np.diag([3.,9.])
    K = kappa(X,Y)
    close(angle(X,Y,K), 9/25, "equality cosine")
    close(angle_floor(K), 9/25, "sharp angle")
    for _ in range(25):
        X,Y = rand(4), rand(4)
        C = kron(rand(2),rand(2))
        x,y = C@X@C.T,C@Y@C.T
        w = np.linalg.svd(paired(x,2),compute_uv=False)
        K = kappa(X,Y)
        angle(x,y,K)
        R = kron(rand(2),rand(2))
        close(np.linalg.matrix_rank(paired(R,2)),1,"cut rank")
        K = kappa(x,R)
        demand(w[0]**2/(w@w)>=angle_floor(K)-1e-10,"Schmidt bound")
    q = mp.power(2,mp.mpf(1)/4)
    t = 4/q**2+1
    gap = mp.sqrt(t*t-12/q**2)
    a = mp.eigsy(mp.matrix([[4/q**2,1/q],[1/q,1]]),eigvals_only=True)
    high(a[1]/a[0],(t+gap)/(t-gap),"noncommuting")
    close(kappa(G,np.diag([float(q)**2,float(q),float(q),1.])),
          float(a[1]/a[0]),"block extremes")
    for n in (5,31,101):
        for s,d in ((1,9),(2,3),(3,1)):
            X = np.ones((n,n))
            X[1,3:] = X[3:,1] = X[2,2] = X[0,0] = d
            X[0,:] *= s
            X[:,0] *= s
            L = X.sum(1)
            for p in (2,3,4,8):
                vals = X/(np.outer(L,L)**(1/p))
                T = d*s*s
                bound = (T**(p-1)*d**3)**(1/p)
                demand(span(vals.ravel())<=bound+1e-9,"sharp envelope")
                close(vals[0,0]/vals[1,1], T*(L[1]/L[0])**(2/p), "rare pair")
                close(span(np.sqrt(X).ravel()), np.sqrt(T), "ideal rotated Adam")
    for k,n in ((3,20),(3,9),(4,9)):
        d,s = 5,2
        ids = np.indices((n,)*k)
        rare = ((ids==1).sum(0)==1) & ((ids>=3).sum(0)==k-1)
        mask = rare | (ids==0).all(0) | (ids==2).all(0)
        vals = np.where(mask,d,1)*s**(ids==0).sum(0)
        Q = np.ones_like(vals,dtype=float)
        for j,ix in enumerate(ids):
            L = vals.sum(tuple(i for i in range(k) if i!=j))
            close(L[:2],[s*(s+n-1)**(k-1)+(d-1)*s**k,
                         (s+n-1)**(k-1)+(d-1)*(n-3)**(k-1)],"rare fibers")
            Q *= L[ix]
        T = d*s**k
        close(span(vals.ravel()),T,"tensor T")
        for p in (k,k+1,2*k):
            t = vals/(Q**(1/p))
            demand(span(t.ravel())<=envelope(T,d,k,p)+1e-9, "tensor envelope")
            close(t[(0,)*k]/t[(1,)*k], T*(L[1]/L[0])**(k/p),"tensor pair")
        g = np.zeros((2,)*k)
        g[(0,)*k] = g[(1,)*k] = 1
        for S in cart((0,1), repeat=k):
            if 0 < sum(S) < k:
                axes = sorted(range(k), key=lambda j: -S[j])
                Gk = g.transpose(axes).reshape(2**sum(S),-1)
                u,z,v = np.linalg.svd(Gk,full_matrices=False)
                close((u*(z>1e-12))@v,Gk,"unfolded polar")
    # Root table with constant row and column sums, same product, unequal energy.
    R = np.ones((10,10))
    for j, v in ((0,[9,1,1,6,6]),(5,[1,9,2,2,9])):
        R[j:j+5,j:j+5] = [np.roll(v,i) for i in range(5)]
    X = R**2
    L = X.sum(1)
    close(L, [160]*5+[176]*5,"energy")
    for axis in (0,1):
        close(R.sum(axis),28,"constant root sum")
        close(R.prod(axis),324,"constant product")
    close(np.linalg.svd(R,compute_uv=False)[0],28,"Bures")
    close(span((X/np.outer(L,L)**.25).ravel()),81*np.sqrt(1.1),"inflation")
    g = np.zeros((10,10))
    g[0,0] = g[5,5] = 1
    u,w,v = np.linalg.svd(g)
    polar = (u*(w>1e-12))@v
    sh = direction(g, L)
    gain = lambda z: (g*z).sum()**2/(2*(X*z*z).sum())
    close(polar,g,"partial polar")
    t = math.sqrt(11/10)
    close(sh[0,0]/sh[5,5], t, "direction ratio")
    close(gain(sh), (1+t)**2/(2*(81*t*t+1)), "Shampoo gain")
    close(gain(polar), 1/41, "polar gain")
    close(gain(g), 1/41, "identity gain")
    demand(gain(sh)<gain(polar),"line search")
    high((mp.mpf(81)*mp.sqrt(mp.mpf(176)/160))**2,mp.mpf(81)**2*11/10,"bias")
    X = np.array(list(cart((-1,1),repeat=4)))
    A = np.array([16,7,3,1])/16
    q = np.array([7/8,21/64,3/32,0])
    E = lambda z: np.concatenate([np.exp(X*z),np.exp(-X*z)],axis=1)
    # Same peak, different active supports (one negative interaction).
    for z in (np.array([1.,0.,0.,0.]), np.array([1.,-1.,1.,1.])):
        table = E(z)
        close(np.linalg.matrix_rank(table), 1+np.count_nonzero(z), "active rank")
        for alpha in (0., .2, .5, 1.):
            close(span((table/table.sum(0)**alpha).ravel()), math.exp(2), "sign power")
    close(np.linalg.matrix_rank(E(q)),4,"coded cut")
    close(span((E(A)/E(q)).ravel()),math.exp(1/4),"log code")
    high(mp.exp(mp.mpf(1)/8)/mp.exp(-mp.mpf(1)/8),mp.exp(mp.mpf(1)/4),"box")
    for _ in range(3):
        Y = rand(4)
        L = np.einsum('ijkj->ik',Y.reshape(2,2,2,2))
        R = np.einsum('ijil->jl',Y.reshape(2,2,2,2))
        Q = kron(L,R)
        interpolate(Y, Q)
    for i in (1,2,3):
        V = np.ones((5,5))+12*eye(5)
        U = V*rng.uniform(1,2,(5,5))
        demand(np.linalg.matrix_rank(U)==5,"dominance")
    return "numeric PASS (60 dps; float64; CPU)"


def mutations():
    """In-memory semantic fault injection independent of source and PDF hashes."""
    def upward(h, b, e):
        yield from cells(h, b, e)
        step = F(2)**(e-b)
        for j in range(1, 2**b):
            if h == (j-F(1,2))*step:
                yield j*step, h, h

    def zero_only(B, h):
        return min((raw_error(h, s, b, 0), s, b, 0)
                   for s in range(1, min(B-1, len(h))+1)
                   for b in range(1, (B-1)//s+1))

    def reverse_sites(X, cap):
        k = X.ndim
        axes = list(reversed(range(k))) + list(reversed(range(k, 2*k)))
        return ttsvd(X, cap).reshape([2]*(2*k)).transpose(axes).reshape(2**k, -1)

    tests = [
        (address_probe, "paired", lambda H,k: paired(H,k)[[0,2,1,3]], "paired address"),
        (numeric, "ttsvd", reverse_sites, "asymmetric TT entries"),
        (numeric, "gauge_peak", lambda H,O: gauge_peak(H,np.eye(4)), "BW SWAP peak"),
        (exact, "span", lambda z: 1, "spectral twins"),
        (exact, "cover", lambda *args: (0, [1]*4), "six-bit optimum"),
        (exact, "raw_budget", lambda *args: (1,0,0,0), "raw oracle"),
        (numeric, "ttsvd", lambda X,cap: ttsvd(X,1), "TT-SVD"),
        (numeric, "kl", lambda H,P: 0, "floors"),
        (numeric, "bw", lambda H,P: 0, "floors"),
        (numeric, "power", lambda H,c: H, "BW identity peak"),
        (adverse_interpolation, "power",
         lambda H,c: H if c > 0 else power(H,c), "interpolation"),
        (cut_probe, "flatten", lambda U,S:
         U.transpose(sorted(range(len(S)), key=S.__getitem__)).reshape(4**sum(S), -1),
         "asymmetric cut"),
        (cut_probe, "flatten", lambda U,S: U.reshape(4**sum(S), -1), "asymmetric cut"),
        (raw_probes, "raw_budget", zero_only, "exponent switch"),
        (raw_probes, "cells", upward, "terminal tie"),
        (numeric, "rotated_diagonal", lambda H,O: np.diag(H), "Hadamard basis"),
        (numeric, "angle_floor", lambda K: 5*K/(1+K)**2, "sandwich angle"),
        (numeric, "envelope", lambda T,d,k,p:
         T**(1-1/p)*d**((k if k > 2 else k+1)/p), "tensor envelope"),
        (numeric, "direction", lambda g,L: g/np.outer(L,L)**.125, "direction ratio"),
        (numeric, "direction", lambda g,L: g/np.outer(L,L)**.5, "direction ratio"),
        (numeric, "qr_pos", lambda A: np.linalg.qr(A)[0], "QR gauge"),
        (numeric, "ttsvd", lambda X,cap: (2*ttsvd(X,cap)) if (X.ndim==4 and cap==2) else ttsvd(X,cap), "parity TT entries"),
    ]
    import types
    for fn, key, bad, reason in tests:
        # Rebind helper calls too, without mutating live globals.
        env = dict(fn.__globals__)
        for name, obj in fn.__globals__.items():
            if isinstance(obj, types.FunctionType) and obj.__globals__ is fn.__globals__:
                env[name] = types.FunctionType(obj.__code__, env, name, obj.__defaults__)
        env[key] = bad
        f = env[fn.__name__]
        try:
            f()
        except ValueError as exc:
            if str(exc)!=reason:
                raise
        else:
            raise ValueError("surviving mutation "+key)
    print("semantic mutations killed",len(tests),"/",len(tests))


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    for name in ("write","check","check-numeric"):
        g.add_argument("--"+name,action="store_true")
    args = parser.parse_args()
    result = dict(schema="T09-2", checker=digest(HERE), pdf=digest(PDF), tests=exact())
    payload = (json.dumps(result,sort_keys=True,indent=2)+"\n").encode()
    if args.write or args.check_numeric:
        print(numeric())
        mutations()
    if args.write:
        CERT.parent.mkdir(exist_ok=True)
        CERT.write_bytes(payload)
    demand(CERT.read_bytes()==payload,"certificate mismatch")
    print("PASS", CERT.name, digest(CERT))


if __name__=="__main__":
    main()
