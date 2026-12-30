#!/usr/bin/env python3
"""Finite checks, not a proof. Requires only Python 3.10+, numpy, sympy, mpmath."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import itertools as it
import json
import math
import re
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as s

mp.mp.dps = 80
Q, tr = s.Rational, s.trace
D, E, I = s.diag(3, 1), s.diag(3, 2), s.eye(2)
V = [Q(5, 6), Q(4, 3), Q(5, 6)]
BASE = [D, E, D]
OPT = Q(15025, 27)
SIG = 733


class Reject(Exception):
    pass


def require(ok, label):
    if not ok:
        raise Reject(label)


def forward(B, v):
    L = [s.eye(B[0].rows)]
    for b, x in zip(B, v):
        L.append(b.T * L[-1] * b + x * tr(L[-1]) * s.eye(b.cols))
    return L


def moments(B, v):
    return forward(B, v), forward([b.T for b in B[::-1]], v[::-1])[::-1]


def poly(B, v):
    k = len(B)
    out = {}
    for bits in it.product((0, 1), repeat=k):
        z, T = s.Integer(1), s.eye(B[0].rows)
        for bit, x, b in zip(bits, v, B):
            if bit:
                z *= x * tr(T.T * T)
                T = s.eye(b.cols)
            else:
                T = T * b
        out[bits] = z * tr(T.T * T)
    return out


def loss(B, v):
    return sum(z for key, z in poly(B, v).items() if any(key))


def residuals(B, v):
    L, R = moments(B, v)
    return [(L[i]/(v[i-1]*tr(L[i-1])) - R[i]/(v[i]*tr(R[i+1])))
            for i in range(1, len(B))]


def algebra():
    # Full symbolic perturbation expansion, plus an independent sign quadrature.
    x, y, z = s.symbols("x y z", positive=True)
    p = poly(BASE, [x, y, z])
    require(s.expand(sum(p.values()) - tr(forward(BASE, [x, y, z])[-1])) == 0,
            "propagation")
    require(p[1, 1, 1] == 16*x*y*z and p[1, 0, 1] == 52*x*z, "mixed")
    B = [s.Matrix([[2, -1]]), s.Matrix([[1, 3], [2, 1]]), s.Matrix([[1], [-2]])]
    vals = []
    for u in it.product((-1, 1), repeat=8):
        H = [a + s.Matrix(a.rows, a.cols, u[i:j])
             for a, i, j in zip(B, (0, 2, 6), (2, 6, 8))]
        vals.append(((math.prod(H, start=s.eye(1)) - B[0]*B[1]*B[2])[0])**2)
    require(sum(vals)/256 == loss(B, [1]*3), "quadrature")
    L, R = moments(BASE, V)
    require(residuals(BASE, V) == [s.zeros(2)]*2, "stationary")
    t = [Q(27, 5), Q(3, 5)]
    w = 2 + sum(t)
    c = [a*(1+a)/w for a in t]
    H = 4*math.prod(V)*w**2
    require([H*h*(a/(1+a))**2 for h, a in zip(c, t)] == [729, 4], "flux")
    require(H*(1+sum(c))-SIG == OPT == loss(BASE, V), "floor")
    for i, u in enumerate((x, y, z)):
        require((u*s.diff(sum(p.values()), u)).subs(dict(zip((x, y, z), V))) == H,
                "envelope")
    # The two-factor reduction and one rank-deficient orbit with spurious paths.
    require(loss([D, D], [1, 1]) == 2*2*10 + 8, "two")
    u = s.symbols("u", positive=True)
    dead = [s.diag(1, u), s.diag(1, 0), s.diag(1, u)]
    diff = s.expand(loss(dead, V)-loss([s.diag(1, 0)]*3, V))
    require(diff.subs(u, 0) == 0 and diff.is_positive and
            loss([s.zeros(2)]*3, V) == 16*math.prod(V), "boundary")
    # A fixed-scale orthogonal orbit, noncommuting obstruction and false converses.
    A = s.Matrix([[1, 1], [0, 1]])
    B = [D*A, A.inv()*E, D]
    L, R = moments(B, V)
    O = s.Matrix([[3, -4], [4, 3]])/5
    C = [B[0]*O, O.T*B[1]*O, O.T*D]
    require(L[1]*R[1] != R[1]*L[1] and loss(C, V) == loss(B, V) > OPT, "orbit")
    require(loss([2*D, E/2, D], V) > OPT, "commuting")
    require(loss([D, E, D], V) == loss([2*D, E/2, D], [4*V[0], V[1]/4, V[2]]),
            "scaling")
    return {"floor": str(OPT), "H": str(H), "shear": str(loss(B, V)),
            "rank_defect": str(diff), "sign_cases": len(vals)}


# Directed rational enclosures. Every operation is rounded out on a fixed grid.
class Box:
    grid = 10**68

    def __init__(self, a, b=None):
        self.lo = F(math.floor(F(a)*self.grid), self.grid)
        self.hi = F(math.ceil(F(a if b is None else b)*self.grid), self.grid)

    def __add__(self, b):
        b = box(b)
        return Box(self.lo+b.lo, self.hi+b.hi)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __mul__(self, b):
        b = box(b)
        c = [i*j for i in (self.lo, self.hi) for j in (b.lo, b.hi)]
        return Box(min(c), max(c))

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = box(b)
        require(b.lo > 0, "positive divisor")
        return self * Box(1/b.hi, 1/b.lo)

    def __rtruediv__(self, b):
        return box(b)/self

    def root(self):
        g = self.grid
        require(self.lo > 0, "positive root")
        return Box(F(math.isqrt(int(self.lo*g*g)), g),
                   F(1+math.isqrt(int(self.hi*g*g)), g))


def box(x):
    return x if isinstance(x, Box) else Box(x)


def inv(M):
    x, y, z = M
    d = x*z + -(y*y)
    return z/d, -y/d, x/d


def update(Z, root):
    x, y, z = Z
    u, _, w = inv(Z)
    a = (27*u+3*w+10)*4/9
    p, q, r = 15*(9+5*x/3), 50*y/3, 20*(1+5*z/3)/3
    c = root(9*a*a*(p*r + -(q*q)))
    h = root(a*(9*p+r)+2*c)
    return (p+c/(9*a))/h, q/h, (r+c/a)/h


def value(X, Z):
    x, _, z = X
    p, q, r = Z
    u, v, w = inv(X)
    l, _, h = inv(Z)
    return (5*(81*(u+p)+4*(w+r))/3 + (27*x+3*z+10)*(27*l+3*h+10)*4/27
            + 25*(9*u*p+12*v*q+4*w*r)/9)


def sweep():
    Z = tuple(map(Box, (16, 2, 1)))
    W = update(Z, Box.root)
    T = inv(update(inv(W), Box.root))
    ratio = value(W, T)*27/15025
    require(F(12507, 10000) < ratio.lo <= ratio.hi < F(12508, 10000), "one-pass")
    require(ratio.hi-ratio.lo < F(1, 10**53), "enclosure")
    A = s.Matrix([[16, 2], [2, 1]])
    J = s.diag(1, -1)
    X = J*A.inv()*J
    require(A*X != X*A and tr(X)*tr(A) > 0, "noncommutation")
    # Rational check of the simultaneous conditional Riccati equations at I.
    require(update((s.Integer(1), s.Integer(0), s.Integer(1)), s.sqrt) == (1, 0, 1),
            "midpoint")
    return [str(ratio.lo), str(ratio.hi)]


def gamma(w, top, bottom):
    return 2*w*bottom/top**3


JOINT = ("0.92058429469", "0.92058429471")
CALIBRATED = ("10.340779", "10.394745", "11.458113")


def printed_source(src, mid):
    # Selected TeX anchors only. Ignore wrapping, spaces and commented-out text.
    src = re.sub(r"(?<!\\)%[^\n]*", "", src)
    compact = "".join(src.split())
    table = (r"\begin{array}{c|rrr}Y&" + "&".join(mid[:3]) +
             r"\\L&" + "&".join(mid[3:]) + r"\end{array}")
    require(table in compact and r"radius$10^{-8}$" in compact, "printed boxes")
    require("$"+JOINT[0]+r"<\M<"+JOINT[1]+"$" in compact, "printed SDP interval")
    vals = [cmd+r"\simeq"+v for cmd, v in zip((r"\Pa", r"\M", r"\Sy"), CALIBRATED)]
    require("\\<\\".join(vals)+"." in compact, "printed SDP values")
    require("$1/4$inmetricerrorand$1/16$inexcessloss" in compact and
            r"e_{n+1}/e_n\le1/4" in compact and
            r"E_{n+1}/E_n\le1/16" in compact, "printed rates")


def printed_boxes():
    # Recompute using a coarse grid as well as propagating the whole printed box.
    old = Box.grid
    try:
        Box.grid = 10**20
        Z = tuple(map(Box, (16, 2, 1)))
        Y = update(Z, Box.root)
        L = inv(update(inv(Y), Box.root))
        mid = ("2.868378199", "0.169061129", "1.484689690",
               "1.599027124", "0.007113006", "1.696110173")
        root = Path(__file__).resolve().parent
        for path in (root/"paper.tex", root.parent/"blind"/"paper.tex",
                     root.parent/"paper"/"paper.tex"):
            if path.is_file() and (path.parent == root or root.name == "code"):
                printed_source(path.read_text(encoding="ascii"), mid)
        eps = F(1, 10**8)
        wide = [Box(F(t)-eps, F(t)+eps) for t in mid]
        require(all(b.lo < a.lo <= a.hi < b.hi for a, b in zip(Y+L, wide)),
                "printed centers")
        ratio = value(wide[:3], wide[3:])*27/15025
        require(F(12507, 10000) < ratio.lo <= ratio.hi < F(12508, 10000), "boxes")
        return [str(ratio.lo), str(ratio.hi)]
    finally:
        Box.grid = old


def rotation(t):
    return s.Matrix([[1-t*t, -2*t], [2*t, 1-t*t]])/(1+t*t)


def cert3(H, spectra, weights, rotations, shift):
    # Maximize <W,K> on whitened block correlations. A rational Gram
    # gives a primal point. Check all six leading minors of the dual slack.
    require(len(H) == len(spectra) == len(weights) == len(rotations) == 3, "triangle")
    for i, (A, S) in enumerate(zip(H, spectra), 1):
        require(A.shape == S.shape == (2, 2) and A == A.T and A.is_positive_definite
                and S == s.diag(S[0, 0], S[1, 1]) and S[0, 0] >= S[1, 1] > 0
                and A.charpoly().all_coeffs() == S.charpoly().all_coeffs(),
                f"root/spectrum {i}")
    W = s.zeros(6)
    const, independent = 0, 0
    for (i, j), g in zip(it.combinations(range(3), 2), weights):
        A, B = H[i], H[j]
        C = g*A*B
        W[2*i:2*i+2, 2*j:2*j+2] = C
        W[2*j:2*j+2, 2*i:2*i+2] = C.T
        const += 2*g*tr(spectra[i]*spectra[j])
        independent += 2*g*s.sqrt(tr(A**2*B**2)+2*A.det()*B.det())
    R = s.Matrix.vstack(*rotations)
    require(all(U*U.T == I for U in rotations), "primal SDP")
    syncR = s.Matrix.vstack(I, I, I)
    sync = const-tr(syncR.T*W*syncR)
    upper = const-tr(R.T*W*R)
    dual = []
    for i, U in enumerate(rotations):
        A = (W*R)[2*i:2*i+2, :]*U.T
        dual.append((A+A.T)/2+shift*I)
    Y = s.diag(*dual)
    slack = Y-W
    require(all(slack[:j, :j].det() > 0 for j in range(1, 7)), "dual SDP")
    lower = const-tr(Y)
    pair = const-independent
    require(0 < pair < lower < upper < sync, "frustration")
    return pair, lower, upper, sync


def holonomy():
    for a, b, c, d, gap, bound in [
            (Q(101, 100), 1, Q(101, 100), 1, None, None),
            (s.Integer(5), 4, s.Integer(3), 2, Q(9, 80), Q(8, 125))]:
        X, Y = s.diag(b, a), s.diag(c, d)
        actual = tr(X**-2*Y**2)-tr(s.diag(a, b)**-2*Y**2)
        penalty = gamma(1, a, d)*(tr((X-Y)**2)-tr((s.diag(a, b)-Y)**2))
        if gap is None:
            near = actual/penalty
            require(near == Q(4080501, 4000000) and penalty < actual < 2*penalty,
                    "near tie")
        else:
            require(actual == gap and penalty == bound < gap, "scaled flags")
    A, B = s.diag(4, 1), s.diag(3, 2)
    U = rotation(Q(1, 2))
    H = [A, U*B*U.T, I]
    g = [gamma(4, A[0, 0], 2), gamma(2, A[0, 0], 1), gamma(4, B[0, 0], 1)]
    def arrows(Z):
        return [Z[0], Z[0].inv()*Z[1], Z[1].inv()]
    require(loss(arrows(H), [1]*3)-loss(arrows([A, B]), [1]*3) == 12, "triple gap")
    R = [rotation(-Q(1, 20)), I, I]
    def score(H, U, g, diag):
        return sum(2*w*tr(diag[i]*diag[j]-H[i]*U[i]*U[j].T*H[j])
                   for (i, j), w in zip(it.combinations(range(3), 2), g))
    trial = score(H, R, g, [A, B, I])
    require(trial == Q(36949, 40100) < score(H, [I]*3, g, [A, B, I]) == Q(24, 25),
            "rational rotation")
    # Optimize two angles numerically ONLY to propose rational primal/dual
    # points; positivity and all reported bounds are checked over Q.
    def propose(H, g):
        def obj(x, y):
            R = [mp.matrix([[mp.cos(t), -mp.sin(t)], [mp.sin(t), mp.cos(t)]])
                 for t in (x, y, 0)]
            A = [mp.matrix(h.tolist())*r for h, r in zip(H, R)]
            return sum(mp.mpf(w)*mp.fdot(A[i], A[j])
                       for (i, j), w in zip(it.combinations(range(3), 2), g))
        x, y = mp.findroot(lambda x, y: (mp.diff(lambda t: obj(t, y), x),
                                         mp.diff(lambda t: obj(x, t), y)), (-.1, .05))
        return [rotation(Q(int(mp.nint(10**16*mp.tan(t/2))), 10**16))
                for t in (x, y)]+[I]
    first = propose(H, g)
    p = cert3(H, [A, B, I], g, first, Q(1, 10**12))
    require(Q(JOINT[0]) < p[1] < p[2] < Q(JOINT[1]), "rounded SDP")
    require(p[2] < trial and p[3] == Q(24, 25), "triple SDP")
    # The target decimals alone do not identify the input. This second
    # instance was calibrated to those targets, not recovered from source data.
    A = s.diag(3, 1)
    U = rotation(Q("0.492975864046"))
    H = [A, U*A*U.T, I]
    g, h = Q("2.276521085337"), Q("0.444515155164")
    v = [27*h/4, Q(1, 2), g/(2*h)]
    require([gamma(4*v[0]*v[2], s.Integer(3), 1), gamma(2*v[0], s.Integer(3), 1),
             gamma(4*v[0]*v[1], s.Integer(3), 1)] == [g, h, h], "weights")
    second = propose(H, [g, h, h])
    q = cert3(H, [A, A, I], [g, h, h], second, Q(1, 10**12))
    pair, joint, sync = map(Q, CALIBRATED)
    targets = (pair, joint, joint, sync)
    require(all(abs(a-b) < Q(1, 2*10**6) for a, b in zip(q, targets)),
            "calibrated separation")
    def report(vals, rotations):
        require(vals[2]-vals[1] == Q(6, 10**12), "SDP bracket")
        rows = dict(zip(("pair", "dual", "primal", "sync"), map(str, vals)))
        rows["half_tangents"] = [str(U[1, 0]/(1+U[0, 0])) for U in rotations]
        return rows
    return {"near": str(near), "trial": str(trial), "rational": report(p, first),
            "calibrated": report(q, second)}


def linearization():
    # Witness: differentiate the actual Riccati update in symmetric coordinates.
    x, y, z = s.symbols("x y z", real=True)
    axes = (x, z, y)
    U = s.Matrix(update((x, y, z), s.sqrt))
    deriv = U.extract([0, 2, 1], [0]).jacobian(axes).subs({x: 1, y: 0, z: 1})
    t = [Q(27, 5), Q(3, 5)]
    M = s.Matrix(2, 2, lambda i, j: (1 if i == j else 0)/(2*(1+t[i]))+t[j]/16)
    v = s.Matrix([1+1/a for a in t])
    require(deriv == s.diag(M, Q(3, 32)) and M*v == v/2 and
            set(deriv.eigenvals()) == {Q(1, 2), Q(17, 64), Q(3, 32)}, "half sweep")
    return [str(i) for i in sorted((deriv**2).eigenvals())]

def inverse(dims, var, signal):
    # Diagonal coordinate descent on log squared prefixes. Inactive entries
    # enter traces only. Message (active eigenvalues, ambient trace).
    k, r = len(var), len(signal)
    if not r:
        return [], mp.fprod(dims)*mp.fprod(var), 0
    one = [mp.mpf(1)]*r
    z = [one]*(k)+[[mp.mpf(x)**2 for x in signal]]  # exp(z), not z
    def msg(state, j, dest):
        vec, tau = state
        clean = [a*b/c for a, b, c in zip(vec, z[j+1], z[j])]
        return ([a+var[j]*tau for a in clean], sum(clean)+dims[dest]*var[j]*tau)
    for step in range(1, 3001):
        R = [None]*k+[(one, dims[-1])]
        for j in range(k-1, 0, -1):
            R[j] = msg(R[j+1], j, j)
        L = [(one, dims[0])]
        change = 0
        for j in range(1, k):
            left, l = L[-1]
            right, u = R[j+1]
            trial = [mp.sqrt(var[j-1]*l*x*y*b/(var[j]*u*a))
                     for x, y, a, b in zip(z[j-1], z[j+1], left, right)]
            change = max(change, max(abs(a/b-1) for a, b in zip(trial, z[j])))
            z[j] = trial
            L.append(msg(L[-1], j-1, j))
        if change < mp.mpf("1e-66"):
            break
    else:
        raise Reject("inverse iteration")
    t = [[a/(var[i-1]*L[i-1][1])-1 for a in L[i][0]] for i in range(1, k)]
    w = [d+sum(u) for d, u in zip(dims[1:-1], t)]
    c = [a*(1+a)/w[0] for a in t[0]]
    H = dims[0]*dims[-1]*mp.fprod(var)*mp.fprod(w)
    for j, x in enumerate(signal):
        require(max(abs(u[j]*(1+u[j])/y-c[j]) for y, u in zip(w, t)) < mp.mpf("1e-56"),
                "inverse loads")
        val = H*c[j]*mp.fprod(u[j]/(1+u[j]) for u in t)
        require(abs(val-x*x) < mp.mpf("1e-56"), "inverse flux")
    return [mp.log(a) for u in z[1:-1] for a in u], H*(1+sum(c)), step


def independent_min(dims, var, signal):
    # Independent unconstrained optimization by the explicit gap expansion.
    k, r = len(var), len(signal)
    def fg(*point):
        z = [[0]*r]+[point[i:i+r] for i in range(0, len(point), r)]
        z += [[2*mp.log(a) for a in signal]]
        ans, grad = mp.mpf(0), [mp.mpf(0)]*len(point)
        for mask in it.product((0, 1), repeat=k):
            noise = [j+1 for j, b in enumerate(mask) if b]
            val = mp.fprod(var[j-1] for j in noise)
            moves = []
            for i, j in zip([0]+noise, noise+[k+1]):
                if i == j-1:
                    val *= dims[i]
                else:
                    gap = [mp.exp(y-x) for x, y in zip(z[i], z[j-1])]
                    val *= sum(gap)
                    moves.append((i, j-1, [x/sum(gap) for x in gap]))
            ans += val
            for i, j, a in moves:
                for u, h in enumerate(a):
                    if i:
                        grad[(i-1)*r+u] -= val*h
                    if j < k:
                        grad[(j-1)*r+u] += val*h
        return ans, grad
    x = mp.findroot(lambda *p: tuple(fg(*p)[1]), [0]*((k-1)*r), maxsteps=40)
    f, g = fg(*x)
    require(mp.norm(g) < mp.mpf("1e-55"), "independent optimum")
    return x, f


def finite_ranges():
    def total(A, n, lo=-127, hi=127, tied=False):
        m = max(n*lo, n*math.ceil(A/n) if tied else math.ceil(A))
        return m if m <= n*hi else None
    for t in (2, 3, 100):
        a = -127-t
        slack = total(a, 1)-a
        require(3*slack == 3*t, "lower clipping")
        if t == 2:
            x = s.Integer(2)**(2*a)
            risk = lambda d: (x+x*4**d/192)**3-x**3
            ratio = risk(slack)/risk(0)
            require(ratio == Q(1921024, 111169), "clipped ratio")
    for n in (2, 10, 10**6):
        a = F(1, n)
        require(3*(total(a, 1)-a) == 3-3*a < 3, "singleton limit")
    require(total(255, 2) is None and total(0, 2, 0, 2, True) == 0, "upper")
    for n in range(1, 5):
        for same in (False, True):
            avail = {sum(u) for u in it.product(range(-2, 3), repeat=n)
                     if not same or len(set(u)) == 1}
            for m in range(-10*n, 10*n+1):
                A = F(m, 4)
                good = {a for a in avail if a >= A}
                opt = total(A, n, -2, 2, same)
                require(good == (set() if opt is None else
                                  set(range(opt, 2*n+1, n if same else 1))), "totals")
    # One-bit shift rails. The two extremes have unique local factorizations.
    rails = list(it.product((1, 2), repeat=3))
    require([[z for z in rails if math.prod(z) == g] for g in (1, 8)]
            == [[(1, 1, 1)], [(2, 2, 2)]], "rails")
    return str(ratio)


def matrix_kkt():
    # Nonzero factors with a zero clean product. Slack simplex, sum 1/2.
    B = [s.Matrix([[1, 0]]), s.Matrix([0, 1]), s.Matrix([[1/s.sqrt(2)]])]
    y, x = s.symbols("y x", positive=True)
    v = [y/12, x/192, 1/(12*x)]
    obj = s.expand(loss(B, v))
    # y=1 (first slack zero); x=4^delta2 and 2/x=4^delta3.
    sol = s.solve(s.diff(obj.subs(y, 1), x), x)[0]
    sub = {y: 1, x: sol}
    terms = poly(B, [a.subs(sub) for a in v])
    marginal = [s.simplify(sum(t for b, t in terms.items() if b[i])) for i in range(3)]
    require(1 < sol < 2 and marginal[0] > marginal[1] == marginal[2], "matrix KKT")
    # All exponents zero; scalar loads have product one.
    loads = [1, 1/s.sqrt(sol), s.sqrt(sol)]
    loaded = [t*b for t, b in zip(loads, B)]
    direct = tr(forward(loaded, [Q(1, 12), Q(1, 192), Q(1, 12)])[-1])
    require(s.simplify(direct-obj.subs(sub)) == 0, "loaded KKT")
    return str(sol)


def hybrid():
    C = s.Integer(1)
    for h in (0, Q(1, 100), Q(1, 3), Q(1, 2), Q(79, 100), C):
        rate = 2*h/3+(C-h)/s.sqrt(3)
        dual = (C+(2/s.sqrt(3)-1)*h)/s.sqrt(3)
        require(s.simplify(rate-dual) == 0 and
                (h != 0 or rate == 1/s.sqrt(3)) and (h != C or rate == Q(2, 3)),
                "hybrid tight")
    return 6



def geometry():
    # Three receiver cuts, centroid star primal and two-flow dual.
    h = s.sqrt(3)
    points = [s.Matrix([0, 0]), s.Matrix([1, 0]), s.Matrix([Q(1, 2), h/2])]
    o = sum(points, s.zeros(2, 1))/3
    b, c = [(p-o)*h for p in points[1:]]
    width = Q(1, 2)*sum((points[i]-points[i-1]).norm() for i in range(3))
    require(width == Q(3, 2) and width < h < 2, "width")
    require(all(v.dot(v) == 1 for v in (b, c, b+c)), "dual")
    require(sum((p-o).norm() for p in points) == h ==
            b.dot(points[1])+c.dot(points[2]), "star")
    # A half-capacity on each undirected edge passes all bipartite cuts.
    edges = list(it.combinations(range(3), 2))
    require(all(sum(Q(1, 2) for e in edges if i in e) == 1 for i in range(3)),
            "cut-relaxation")
    # Flattenings of the actual 2x2x2 matrix multiplication support.
    tri = np.zeros((4, 4, 4))
    for i, j, k in it.product(range(2), repeat=3):
        tri[2*i+j, 2*j+k, 2*k+i] = 1
    expected = np.zeros_like(tri)
    for t in ((0, 0, 0), (0, 1, 2), (1, 2, 0), (1, 3, 2),
              (2, 0, 1), (2, 1, 3), (3, 2, 1), (3, 3, 3)):
        expected[t] = 1
    require(np.array_equal(tri, expected), "exact support")
    require(all(np.linalg.matrix_rank(np.moveaxis(tri, i, 0).reshape(4, 16)) == 4
                for i in range(3)), "flattening")
    return [str(width), str(h), "2"]


def rate():
    u, a, x = s.symbols("u a x", real=True)
    gain = Q(SIG, 1)/(SIG+OPT)
    require(s.expand(SIG*(x-a)**2+OPT*a**2 -
                     (SIG+OPT)*(a-gain*x)**2-SIG*(1-gain)*x**2) == 0, "shrink")
    # u=2^(-R); two weights 4 and 1, critical rate 1.
    low = 1+4*u**2
    high = 4*u
    require((low-high).subs(u, Q(1, 2)) == 0 and
            s.diff(low-high, u).subs(u, Q(1, 2)) == 0 and
            s.diff(low-high, u, 2) == 8, "activation")
    require(low.subs(u, 1) == 5 and high.subs(u, Q(1, 4)) == 1, "limits")
    return {"critical_rate": 1, "shrink": str(gain), "weights": [4, 1]}


def blocks():
    # Scalar 6/5. Test exponent totals without floating-point logarithms.
    p = Q(6, 5)
    def ceil_log(t):
        return next(e for e in range(-12, 13) if s.Integer(2)**e >= t)
    joint = ceil_log(p**3)
    split = ceil_log(p**2)+ceil_log(p)
    tied = 3*ceil_log(p)
    require((joint, split, tied) == (1, 2, 3), "alignment")
    b = 2
    def scalar(N):
        return (p**2+4**Q(N, 3)/(12*4**b))**3-p**6
    grouped = (p**2+Q(2, 192))**2*(p**2+Q(4, 192))-p**6
    require(scalar(1) < scalar(2) < grouped < scalar(3), "partition")
    def header(span, i):
        return math.ceil(math.log2(span*i+1))
    sizes = [header(254, i) for i in (1, 2, 3)]
    for n, span in it.product(range(1, 5), (1, 2, 4, 128, 254)):
        count = len(range(-n*5, n*(span-5)+1))
        require(header(span, n) == (count-1).bit_length(), "header")
    require(sizes == [8, 9, 10], "header")
    # Integer accumulation: cancellation can improve the valuation.
    require((3*5*7) % 2 == 1 and (3*5*7+7) % 16 == 0, "valuation")
    return {"totals": [joint, split, tied], "header": sizes,
            "split_header": sizes[0]+sizes[1]}



def flags_exact():
    # A nontrivial rational relative flag and a marginal covariance certificate.
    U = s.Matrix([[3, -4], [4, 3]])/5
    h, g = s.diag(4, 1), s.diag(3, 2)
    W = U*g*U.T
    gap = tr(h**-2*W**2)-tr(h**-2*g**2)
    sync = tr((h-W)**2)-tr((h-g)**2)
    bw = 2*(tr(h*g)-s.sqrt(tr(h*W**2*h)+2*h.det()*W.det()))
    require(gap >= gamma(1, h[0, 0], 2)*sync and sync >= bw > 0, "orientation")
    # Collapse a residual interval with a nonzero intermediate arrow.
    r = s.symbols("r", positive=True)
    Y = [s.diag(3, r, 0), s.diag(3, r, r), s.diag(3, 0, r)]
    H = [s.diag(1, r, r**-2), s.diag(1, r**2, r**-1)]
    A = [m.subs(r, 1) for m in Y]
    require([A[0]*H[0], H[0].inv()*A[1]*H[1], H[1].inv()*A[2]] == Y, "orbit-limit")
    p = poly(Y, V)
    require(all(s.Poly(t, r).LC() >= 0 and all(a >= 0 for a in s.Poly(t, r).all_coeffs())
                for t in p.values()) and s.diff(loss(Y, V), r).is_positive, "compression")
    # Verify zero log-gradient, entropy balance and endpoint-curvature bound.
    X, Z = s.symbols("X Z", positive=True)
    M = [D*s.diag(X, 1), s.diag(1/X, 1)*E*s.diag(Z, 1), s.diag(1/Z, 1)*D]
    terms = s.Add.make_args(s.expand(loss(M, V)))
    weights = [u.subs({X: 1, Z: 1}) for u in terms]
    for a in (X, Z):
        exps = [u.as_powers_dict()[a] for u in terms]
        require(sum(t*e for t, e in zip(weights, exps)) == 0 and
                min(exps) < 0 < max(exps), "dual")
    require(sum(weights) == OPT, "mass")
    # The order-of-growth distortion ratio cannot be uniform over GL.
    large = loss([r*D, E/r, D], V)
    require(s.limit(large/OPT, r, s.oo) == s.oo, "unbounded")
    # A fixed quantization grid has exact products not predicted by positive noise.
    require(round(1)**3 == 1 and loss([s.eye(1)]*3, V) > 0, "grid")
    return {"orientation": str(gap), "synchronous": str(sync),
            "dual_terms": len(weights)}


def asymptotic():
    # Nonuniform signal: solve the radial leading-order Hessian explicitly.
    x, y, u, w, e = s.symbols("x y u w e", positive=True)
    axes = [x, y, u, w]
    ev = dict.fromkeys(axes, 1)
    C, A, Z = s.diag(s.sqrt(3), 1), s.diag(x, y), s.diag(u, w)
    B = [C*A, A.inv()*Z, Z.inv()*C]
    f = s.expand(loss(B, [2*e, e, 2*e]))
    f1, f2, f3 = [f.coeff(e, j) for j in (1, 2, 3)]
    def grad(g):
        return s.Matrix([a*s.diff(g, a)/2 for a in axes])
    H = s.Matrix.vstack(*(grad(t).T for t in grad(f1))).subs(ev)
    b = grad(f2).subs(ev)
    saved = (b.T*H.inv()*b)[0]/2
    require(grad(f1).subs(ev) == s.zeros(4, 1) and H.is_positive_definite
            and [t.subs(ev) for t in (f1, f2, f3)] == [48, 96, 64], "Taylor")
    require(saved == Q(32, 3), "readjustment")
    mp.mp.dps = 80
    h = mp.mpf("1e-14")
    def eq(a, d):
        w0 = 2+a+d
        return (16*h**3*w0*a**3/(1+a)-9, 16*h**3*w0*d**3/(1+d)-1)
    # Use scaled loads to keep the Jacobian well conditioned.
    j, k = mp.findroot(lambda j, k: eq(j/h, k/h), (mp.mpf(3)/4, mp.mpf(1)/4))
    a, d = j/h, k/h
    w0 = 2+a+d
    exact = 16*h**3*w0*(w0+a*(1+a)+d*(1+d))-10
    require(abs((exact-48*h-96*h**2)/h**3-mp.mpf(160)/3) < mp.mpf("1e-10"),
            "Taylor-numeric")
    return ["48", "96", str(f3.subs(ev)-saved)]

def numeric():
    m = mp.mpf
    tol = m("1e-55")
    def trace(A):
        return sum(A[j, j] for j in range(A.rows))
    def root(A):
        e, U = mp.eigsy(A)
        return U*mp.diag([mp.sqrt(a) for a in e])*U.T
    def logm(A):
        e, U = mp.eigsy(A)
        return U*mp.diag([mp.log(a) for a in e])*U.T
    def propagate(B, v):
        L = [mp.eye(B[0].rows)]
        for b, x in zip(B, v):
            L.append(b.T*L[-1]*b+x*trace(L[-1])*mp.eye(b.cols))
        return L

    # Recover the optimal metric changes in noncommuting input coordinates.
    Z = mp.matrix([[16, 2], [2, 1]])
    J = mp.diag([1, -1])
    X = J*Z**-1*J
    d, e = mp.diag([3, 1]), mp.diag([3, 2])
    a, b = m(5)/3, m(4)/3
    v = [a/2, b, a/2]
    B = [d*root(X), root(X)**-1*e*root(Z), root(Z)**-1*d]
    def total_moment(B):
        return trace(propagate(B, v)[-1])
    def evaluate(B):
        return total_moment(B)-SIG
    def step(B, i):
        L = propagate(B, v)
        R = propagate([f.T for f in B[::-1]], v[::-1])[::-1]
        A = v[i+1]*trace(R[i+2])*B[i].T*L[i]*B[i]
        C = v[i]*trace(L[i])*B[i+1]*R[i+2]*B[i+1].T
        P = root(A)
        U = P**-1*root(P*C*P)*P**-1
        G = root(U)
        require(mp.norm(U*A*U-C) < tol and
                mp.norm(logm(G**-1*A**-1*G**-1)+logm(G**-1*C*G**-1)) < tol,
                "Karcher")
        out = B.copy()
        out[i], out[i+1] = B[i]*G, G**-1*B[i+1]
        decrease = trace(A+C)-2*trace(root(P*C*P))
        require(abs(total_moment(B)-total_moment(out)-decrease) < tol, "Bures drop")
        return out
    exact = m(15025)/27
    require(abs(evaluate([d, e, d])-exact) < tol, "minimum")
    ratios = [evaluate(step(step(B, i), 1-i))/exact for i in (0, 1)]
    bounds = [F(x) for x in sweep()]
    require(all(bounds[0] < F(mp.nstr(r, 73)) < bounds[1] for r in ratios), "orders")
    # Widths 3,4,2 and two active modes; verify both messages, all four layers.
    dims, c = [3, 3, 4, 2, 5], [m(3)/2, m(1)/5]
    var = [m(1)/2, m(2)/3, m(4)/5, m(1)/3]
    def t(w, h):
        return (mp.sqrt(1+4*w*h)-1)/2
    w = [mp.findroot(lambda y: y-n-sum(t(y, h) for h in c), (n, 20))
         for n in dims[1:-1]]
    ts = [[t(y, h) for h in c] for y in w]
    mats = []
    for i in range(4):
        M = mp.zeros(dims[i], dims[i+1])
        for j in range(2):
            z = (dims[0]*ts[0][j] if not i else
                 dims[-1]*ts[-1][j] if i == 3 else
                 w[i-1]*ts[i][j]/(1+ts[i-1][j]))
            M[j, j] = mp.sqrt(var[i]*z)
        mats.append(M)
    L = propagate(mats, var)
    R = propagate([M.T for M in mats[::-1]], var[::-1])[::-1]
    H = dims[0]*dims[-1]*mp.fprod(w)*mp.fprod(var)
    for i in range(1, 4):
        require(mp.norm(L[i]/(var[i-1]*trace(L[i-1])) -
                        R[i]/(var[i]*trace(R[i+1]))) < tol, "unequal widths")
    product = math.prod(mats, start=mp.eye(dims[0]))
    require(abs(trace(L[-1])-H*(1+sum(c))) < tol, "fourth moment")
    for j in range(2):
        z = H*c[j]*mp.fprod(u[j]/(1+u[j]) for u in ts)
        require(abs(product[j, j]**2-z) < tol, "fourth flux")
    require(inverse(dims, var, [])[1] == mp.fprod(dims)*mp.fprod(var), "empty list")
    point, total, count = inverse(dims, var, [5, 2])
    x, val = independent_min(dims, var, [5, 2])
    require(mp.norm(mp.matrix(point)-x) < tol and abs(total-val) < tol, "inverse")
    # Observe the sharp asymptotic factor along the noncommuting run.
    start = B
    for rep in range(25):
        prev = evaluate(start)-exact
        start = step(step(start, 0), 1)
    require(abs((evaluate(start)-exact)/prev-m(1)/16) < m("1e-10"), "cyclic rate")
    # Depth three, widths (4,3,3,5), repeated signal and unequal outer sizes.
    # Reuse the two actual Riccati updates, not their linearization.
    loads = list(map(m, (3, 1, 1)))
    width = 3+sum(loads)
    left = mp.diag([mp.sqrt(4*v[0]*t) for t in loads])
    middle = mp.diag([mp.sqrt(v[1]*width*t/(1+t)) for t in loads])
    right = mp.diag([mp.sqrt(5*v[2]*t) for t in loads])
    first, last = mp.zeros(4, 3), mp.zeros(3, 5)
    first[:3, :] = left
    last[:, :3] = right
    optimum = 4*5*mp.fprod(v)*width**2*(1+sum(t*(1+t)/width for t in loads))
    require(abs(total_moment([first, middle, last])-optimum) < tol, "tied optimum")
    def errors(chain):
        # The two endpoint blocks recover the first gauge and inverse last
        # gauge. Inverting a metric preserves its distance to the identity.
        G = left**-1*chain[0][:3, :]
        Hinv = chain[-1][:, :3]*right**-1
        dist = mp.sqrt(mp.norm(logm(G*G.T))**2+mp.norm(logm(Hinv.T*Hinv))**2)
        return dist, total_moment(chain)-optimum
    U = mp.matrix([[2, m("0.5"), 0], [m("0.5"), 1, 0], [0, 0, 1]])
    chain = [first, middle*U, U**-1*last]
    dist, excess = errors(chain)
    for _ in range(30):
        prev_d, prev_e = dist, excess
        chain = step(step(chain, 0), 1)
        dist, excess = errors(chain)
    require(prev_d > 0 and prev_e > 0 and abs(dist/prev_d-m(1)/4) < m("1e-10")
            and abs(excess/prev_e-m(1)/16) < m("1e-10"), "tied cyclic rates")
    tied = [mp.nstr(x, 12) for x in (dist/prev_d, excess/prev_e)]
    # Gaussian water-level minimization and hybrid-budget bounds.
    for C in (m(1), m(3)/2, m(2), m(4)):
        def rd(r):
            return 1+4*mp.power(4, -r) if r <= 1 else 4*mp.power(2, -r)
        rates = [C/p for p in (m(3)/2, mp.sqrt(3), m(2))]
        require(rd(rates[0]) < rd(rates[1]) < rd(rates[2]), "triangle RD")
        for r in rates:
            j = min(r, (r+1)/2)
            require(abs(rd(r)-4*mp.power(4, -j)-mp.power(4, j-r)) < tol, "water")
        for h in (0, C/3, C):
            r = h*2/3+(C-h)/mp.sqrt(3)
            require(C+tol >= 3*r/2 and
                    abs(C-mp.sqrt(3)*r+(2/mp.sqrt(3)-1)*h) < tol,
                    "hybrid")
    return {"tied_rates": tied, "inverse_total": mp.nstr(total, 45), "iterations": count,
            "asymptotic": asymptotic(), "ratio": mp.nstr(ratios[0], 52), "four_total": mp.nstr(trace(L[-1]), 52)}


def stress():
    def energy(B, vs):
        L = np.eye(B[0].shape[0])
        for a, v in zip(B, vs):
            L = a.T@L@a + np.eye(a.shape[1])*v*np.trace(L)
        return np.trace(L)
    rng = np.random.default_rng(1406)
    for j in range(48):
        k, n = 3+j % 4, 2+j % 3
        h = np.exp(np.sort(rng.uniform(-1, 1, (k+1, n)))[:, ::-1])
        h[0] = 1
        vs = rng.uniform(.1, 1, k)
        orth = [np.eye(n)]+[np.linalg.qr(rng.normal(size=(n, n)))[0]
                            for _ in range(k-1)]+[np.eye(n)]
        W = [U@np.diag(t)@U.T for t, U in zip(h, orth)]
        B = [np.linalg.solve(x, y) for x, y in zip(W, W[1:])]
        A = [np.diag(y/x) for x, y in zip(h, h[1:])]
        lower = 0
        for i, l in it.combinations(range(k+1), 2):
            if (i, l) == (0, k):
                continue
            weight = np.prod(vs[:i])*np.prod(vs[l:])*n**(i+k-l)
            probe = np.eye(n)
            for idx, v in enumerate(vs):
                probe = (probe if i <= idx < l else v*np.trace(probe)*np.eye(n))
            require(abs(weight-np.trace(probe)/n) < 1e-10, "isolated weight")
            sync = np.linalg.norm(W[i]-W[l])**2 - np.sum((h[i]-h[l])**2)
            lower += gamma(weight, h[i, 0], h[l, -1])*sync
        require(energy(B, vs)-energy(A, vs)+1e-8 >= lower > 0, "flags")
        # Strict geodesic inequality, with arbitrary rotated directions.
        S = [rng.uniform(-.6, .6, n) for i in range(k-1)]
        def ray(t):
            G = [np.eye(n)]+[U@np.diag(np.exp(t*u))@U.T
                             for u, U in zip(S, orth[1:-1])]+[np.eye(n)]
            return energy([np.linalg.solve(G[i], B[i]@G[i+1]) for i in range(k)], vs)
        require(2*ray(0) < ray(1)+ray(-1), "geodesic")
        coef = rng.uniform(.1, 3, 7)
        slack = rng.dirichlet([1]*3)*rng.uniform(.01, 1)
        bits = np.array(list(it.product((0, 1), repeat=3))[1:])
        overhead = coef@np.exp2(2*(bits@slack))/coef.sum()
        require(1 < overhead < 4**slack.sum(), "dyadic bound")
        # Mixed bases and varying ambient dimensions; the residual product
        # vanishes, but the individual ranks exceed n except at a middle cut.
        ds = [n+1+i % 2 for i in range(k+1)]
        mix = [np.linalg.qr(rng.normal(size=(d, d)))[0] for d in ds]
        def extend(t):
            out = []
            for i, a in enumerate(B):
                b = np.zeros((ds[i], ds[i+1]))
                b[:n, :n] = a
                if i != k//2:
                    b[n, n] = t
                out.append(mix[i]@b@mix[i+1].T)
            return out
        padded, excess = extend(0), extend(1)
        require(all(np.linalg.matrix_rank(a) == n for a in padded) and
                np.linalg.matrix_rank(excess[0]) == n+1 and
                np.linalg.matrix_rank(np.linalg.multi_dot(excess)) == n and
                np.allclose(np.linalg.multi_dot(excess), np.linalg.multi_dot(padded)) and
                energy(excess, vs) > energy(extend(.5), vs) > energy(padded, vs),
                "nonminimal")
    return {"minimal": 48, "padded": 48, "rank_excess": 48}


# Negative controls: execute changed source, not altered certificate strings.
def mutants():
    raw = Path(__file__).read_text(encoding="ascii").split("# Negative controls:")[0]
    cases = [
        ("x * tr(L[-1])", "2*x * tr(L[-1])", "algebra", "propagation"),
        ("w = 2 + sum(t)", "w = 3 + sum(t)", "algebra", "flux"),
        ("q, r = 15*", "q, r = 16*", "sweep", "one-pass"),
        ("gap = tr(h**-2", "gap = -tr(h**-2", "flags_exact", "orientation"),
        ("width = Q(1, 2)", "width = Q(1, 3)", "geometry", "width"),
        ("O.T*B[1]*O", "O*B[1]*O", "algebra", "orbit"),
        ("high = 4*u", "high = 3*u", "rate", "activation"),
        ("joint = ceil_log(p**3)", "joint = 3*ceil_log(p)", "blocks", "alignment"),
        ("H.inv()*b)[0]/2", "H.inv()*b)[0]/3", "asymptotic", "readjustment"),
        ("return math.ceil(math.log2", "return math.floor(math.log2", "blocks", "header"),
        ("span*i+1", "span*i", "blocks", "header"),
        ("2*k+i] = 1", "2*k+i] = int(i+j+k > 0)", "geometry", "exact support"),
        ("rate = 2*h/3", "rate = 2*h/4", "hybrid", "hybrid tight"),
        ("2*w*bottom", "4*w*bottom", "holonomy", "near tie"),
        ("bottom/top**3", "bottom/top**2", "holonomy", "near tie"),
        ("n**(i+k-l)", "n**(i+k-l-1)", "stress", "isolated weight"),
        ("max(n*lo,", "max(-99999,", "finite_ranges", "lower clipping"),
        ("+shift*I", "-shift*I", "holonomy", "dual SDP"),
        ("cert3(H, [A, B, I]", "cert3(H[:2]+[(1-Q(1, 10**12))*I], [A, B, I]",
         "holonomy", "root/spectrum 3"),
        # This spectrum preserves its dot product with (3,1) despite the error.
        ("cert3(H, [A, A, I]", "cert3(H, [A, A, s.diag(Q(11,10), Q(7,10))]",
         "holonomy", "root/spectrum 3"),
    ]
    killed = []
    for old, new, test, expected in cases:
        require(raw.count(old) == 1, "unique mutation site")
        scope = {"__name__": "mutant"}
        exec(compile(raw.replace(old, new), "<negative-control>", "exec"), scope)
        try:
            scope[test]()
        except scope["Reject"] as error:
            require(str(error) == expected, "unexpected rejection: "+str(error))
            killed.append(expected)
        else:
            raise Reject("survivor: "+expected)
    return killed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for kind in ("write", "check", "check-numeric"):
        g.add_argument("--"+kind, action="store_true")
    opt = p.parse_args()
    numbers = numeric()
    numbers["stress"] = stress()
    if opt.check_numeric:
        print("PASS numeric", json.dumps(numbers, sort_keys=True))
        return
    root = Path(__file__).resolve().parent
    name = "t01_certificate.json"
    flat, tree = root/name, root.parent/"evidence"/name
    candidates = [p for p in (flat, tree) if p.is_file()]
    require(len(candidates) < 2, "ambiguous certificate location")
    target = candidates[0] if candidates else (
        tree if root.name == "code" and tree.parent.is_dir() else flat)
    obj = {"schema": 2, "printed": printed_boxes(), "holonomy": holonomy(),
           "full_spectrum": linearization(), "hybrid": hybrid(),
           "clipped": finite_ranges(), "kkt": matrix_kkt(), "chain": algebra(), "sweep_bounds": sweep(),
           "flags": flags_exact(), "prices": geometry(), "gaussian": rate(), "exponents": blocks(),
           "numeric": numbers, "mutations_killed": mutants()}
    raw = (json.dumps(obj, sort_keys=True, indent=2)+"\n").encode("ascii")
    if opt.write:
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
    if target.read_bytes() != raw:
        raise SystemExit("FAIL: certificate byte mismatch")
    print("PASS", "write" if opt.write else "check", len(raw),
          hashlib.sha256(raw).hexdigest(), "kills", len(obj["mutations_killed"]))


if __name__ == "__main__":
    main()
