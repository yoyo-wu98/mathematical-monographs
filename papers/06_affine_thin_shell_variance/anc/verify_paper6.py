#!/usr/bin/env python3
"""Replay Paper 06 R5 certificates offline; add --build for PDF checks."""
import argparse
import json
import hashlib
import itertools as it
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, factorial, isqrt
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as S
from sympy.polys.rings import ring

if not __debug__:
    raise RuntimeError("Assertions are required")
mp.iv.dps = 110
I = mp.iv.mpf
R = S.Rational
ROOT = Path(__file__).resolve().parent
STEM = "paper6_thin_shell_barycentric"


def same(a, b):
    assert S.cancel(a - b) == 0, (a, b)


def interval(q):
    q = Q(q)
    return I(q.numerator) / q.denominator


def enclose(value, lower, upper):
    assert I(lower) < value < I(upper), (lower, value, upper)


def directional():
    a, b, w, u, v, j, h, t, d = S.symbols("a b w u v j h t d")
    L, P = b - a, -a * b

    def avg(poly):
        return sum(c * [1, -L, u, v, j][n] for (n,), c in S.Poly(poly, w).terms())

    H = [
        sum((-a) ** i * b**l * w ** (n - i - l) for i in range(n + 1) for l in range(n + 1 - i))
        for n in range(5)
    ]
    for n in range(2, 5):
        same(H[n], L * H[n - 1] - P * H[n - 2] + w**n)
    same(avg(H[1]), 0)
    same(avg(H[2]), u - P)
    same(avg(H[2]) ** 2 - avg(H[4]), (u - L**2) ** 2 + avg((w + a) * (b - w) * (w + L) ** 2))
    same(avg((w + a) * (b - w)) + avg(H[2]), 3 * a**2 - (b - 2 * a) ** 2)
    same(L**2 - P, 3 * b**2 / 4 + (a - b / 2) ** 2)
    same((R(12, 5) - h * R(3, 8)) * 15, R(45, 4) * (R(6, 5) - (h / 2 - 2)))
    same(a * (j - 2 * b * b / a + (b / a) ** 2 * a), a * j - b * b)
    same((d + 2) ** 2 / (d + 4) - d, 4 / (d + 4))
    same(
        R(8, 3) * (1 + 4 * t * t / (5 * (3 + t) ** 2)) - 2,
        R(2, 3) + R(32, 15) * (t / (3 + t)) ** 2,
    )
    x, y, A, B, C = S.symbols("x y A B C")
    same(
        (C * x * x - 2 * B * x * y + A * y * y) ** 2,
        C * C * x**4
        - 4 * B * C * x**3 * y
        + (2 * A * C + 4 * B * B) * x * x * y * y
        - 4 * A * B * x * y**3
        + A * A * y**4,
    )
    same(R(8, 3) * R(21, 20) - 2, R(4, 5))
    same(R(8, 3) * R(126, 125) - 2, R(86, 125))
    same((t / 3) ** 2 * R(32, 15), 32 * t**2 / 135)
    print("polar, cone and projection deficit identities; support radii: exact")


def steiner():
    # Two independent scalar types throughout, including the covariance inverse.
    def stat(lo, hi, T):
        def strip(i, k, j, y):
            slope = T(y[j + 1]) - T(y[j])
            base = T(y[j]) - j * slope
            return sum(
                comb(k + 1, n)
                * base ** (k + 1 - n)
                * slope**n
                * ((j + 1) ** (i + n + 1) - j ** (i + n + 1))
                / (i + n + 1)
                / (k + 1)
                for n in range(k + 2)
            )

        m = {
            (i, k): sum(strip(i, k, j, hi) - strip(i, k, j, lo) for j in range(4))
            for i in range(5)
            for k in range(5 - i)
        }
        assert m[0, 0] > 0
        x, y = m[1, 0] / m[0, 0], m[0, 1] / m[0, 0]

        def cen(i, k):
            return (
                sum(
                    comb(i, j) * comb(k, l) * (-x) ** (i - j) * (-y) ** (k - l) * m[j, l]
                    for j in range(i + 1)
                    for l in range(k + 1)
                )
                / m[0, 0]
            )

        a, b, c = cen(2, 0), cen(1, 1), cen(0, 2)
        assert a * c - b * b > 0
        val = (
            sum(
                p * cen(4 - k, k)
                for k, p in enumerate([c * c, -4 * b * c, 2 * a * c + 4 * b * b, -4 * a * b, a * a])
            )
            / (2 * (a * c - b * b) ** 2)
            - 2
        )
        return val

    for b, bounds in STEINER:
        lo = [-4 * b, -3 * b - 8, -2 * b - 8, -b - 8, 0]
        hi = [4 * b, 3 * b + 8, 2 * b + 16, b + 8, 0]
        dif = lambda t: [y - x for x, y in zip(t, t[1:])]
        assert dif(lo) == [b - 8, b, b, b + 8] and dif(hi) == [8 - b, 8 - b, -8 - b, -8 - b]
        y = [4 * b, 3 * b + 8, 2 * b + 12, b + 8, 0]
        assert [v - u for u, v in zip(lo, hi)] == [2 * i for i in y]
        values = []
        for k, (p, q) in enumerate([(lo, hi), ([-i for i in y], y)]):
            exact, box = stat(p, q, Q), stat(p, q, I)
            lower, upper = map(Q, bounds[k])
            assert lower < exact < upper
            enclose(box, *bounds[k])
            assert interval(exact) in box
            print("Steiner", b, ["before", "after"][k], exact, box)
            values.append(box)
        assert (values[1] > values[0]) if b == 128 else (values[1] < values[0])


def quadrilateral():
    a, b = S.symbols("a b")

    def H(i, x):
        return ((1 + x) ** (i + 1) + (-1) ** i * (1 - x) ** (i + 1)) / 2

    def cen(i, j):
        return S.expand(
            sum(
                comb(i, k)
                * comb(j, l)
                * (-2 * a / 3) ** (i - k)
                * (-2 * b / 3) ** (j - l)
                * R(2 * factorial(k) * factorial(l), factorial(k + l + 2))
                * H(k, a)
                * H(l, b)
                for k in range(i + 1)
                for l in range(j + 1)
            )
        )

    u, v, w = cen(2, 0), cen(1, 1), cen(0, 2)
    W = (1 - a * a) * (1 - b * b)
    q = 4 - W
    M = sum(
        c * cen(4 - i, i)
        for i, c in enumerate([w * w, -4 * v * w, 2 * u * w + 4 * v * v, -4 * u * v, u * u])
    )
    same(u * w - v * v, q / 108)
    val = M / (2 * (u * w - v * v) ** 2) - 2
    same(R(6, 5) - val, 6 * W * (q + 4 * a * a * b * b) / (5 * q * q))
    same(val - R(4, 5), 8 * (q * (1 - W) - 3 * W * a * a * b * b) / (5 * q * q))
    print("quadrilateral: exact centered moments and both deficits")


def words(n, k):
    for c in combinations(range(n), k):
        yield "".join("y" if i in c else "x" for i in range(n))


def moment(a, b):
    return {
        w: factorial(a) * factorial(b) * sum((-1) ** (i + 1) for i, s in enumerate(w) if s == "y")
        for w in words(a + b + 2, b + 1)
    }


def add(*d):
    z = Counter()
    for c, T in d:
        for k, v in T.items():
            z[k] += c * v
    return {k: v for k, v in z.items() if v}


def mul(A, B):
    if len(A) > len(B):
        A, B = B, A
    n = len(next(iter(A)))
    m = len(next(iter(B)))
    assert max(map(abs, A.values())) * max(map(abs, B.values())) * math.comb(n + m, n) < 2**62
    # build masks

    x = np.array([int(w.replace("x", "0").replace("y", "1"), 2) for w in A])
    y = np.array([int(w.replace("x", "0").replace("y", "1"), 2) for w in B])
    h = np.zeros(1 << (n + m), dtype=np.int64)
    z = np.outer(list(A.values()), list(B.values())).flatten()
    for I in combinations(range(n + m), n):
        J = tuple(i for i in range(n + m) if i not in I)
        a = sum(((x >> i) & 1) << j for i, j in enumerate(I))
        b = sum(((y >> i) & 1) << j for i, j in enumerate(J))
        h[(a[:, None] + b).flatten()] += z
    return {
        w: int(h[int(w.replace("x", "0").replace("y", "1"), 2)])
        for w in words(n + m, next(iter(A)).count("y") + next(iter(B)).count("y"))
    }


def match(w):
    stk = []
    edges = []
    for i, s in enumerate(w):
        if s == "x":
            stk.append(i)
        elif not stk:
            return
        else:
            edges.append((stk.pop(), i))
    return edges


def uncross(X):
    T = Counter(X)
    C = {}
    n = len(next(iter(X)))
    assert sum(match(w) is not None for w in words(16, 8)) == 1430
    for w in sorted(words(n, n // 2)):
        c = T[w]
        if not c:
            continue
        e = match(w)
        assert e, (w, c)
        C[w] = c
        for mask in range(1 << len(e)):
            a = list(w)
            for j, (l, r) in enumerate(e):
                if mask >> j & 1:
                    a[l], a[r] = "y", "x"
            T["".join(a)] -= c * (-1) ** mask.bit_count()
    assert not any(T.values()), T.most_common(3)
    return C


def planecert():
    A = moment(0, 0)
    U = moment(2, 0)
    V = moment(1, 1)
    W = moment(0, 2)
    uw = mul(U, W)
    vv = mul(V, V)
    D = add((1, uw), (-1, vv))
    T = [mul(W, W), mul(W, V), add((1, uw), (2, vv)), mul(V, U), mul(U, U)]
    fourth = add(
        *[
            (c, mul(mul(A, moment(4 - i, i)), t))
            for i, (c, t) in enumerate(zip([1, -4, 2, -4, 1], T))
        ]
    )
    G = add((28, mul(D, D)), (-5, fourth))
    assert (len(G), min(G.values()), max(G.values())) == (12324, -25088000, 25088000)
    print("G", len(G), min(G.values()), max(G.values()), flush=True)
    C = uncross(G)
    print("C", len(C), min(C.values()), max(C.values()), sum(x < 0 for x in C.values()))
    assert len(C) == 1422 and min(C.values()) == 25088000 and max(C.values()) == 3478913024
    assert C["x" * 7 + "yx" + "y" * 7] == 25088000
    # Independent check at integer zonotopes by edge integration and polarization.
    for points in [[(2, 0), (1, 3), (-2, 1)], [(1, 0), (2, 1), (1, 2), (-1, 2)]]:

        def integral(a, b):
            # flux of x^(a+1)y^b/(a+1) through positive and negative edges
            f = Q(0)
            for i, (x, y) in enumerate(points):
                X, Y = [
                    sum((1 if j < i else -1) * p[k] for j, p in enumerate(points) if i != j)
                    for k in (0, 1)
                ]
                for u in range(a + 2):
                    for v in range(b + 1):
                        if (u + v) % 2 == 0:
                            f += Q(
                                y
                                * math.comb(a + 1, u)
                                * math.comb(b, v)
                                * x**u
                                * y**v
                                * X ** (a + 1 - u)
                                * Y ** (b - v),
                                (a + 1) * (1 + u + v),
                            )
            return f

        a = integral(0, 0)
        u = integral(2, 0)
        v = integral(1, 1)
        w = integral(0, 2)
        e = 28 * (u * w - v * v) ** 2 - 5 * a * sum(
            k * integral(4 - j, j)
            for j, k in enumerate([w * w, -4 * w * v, 2 * u * w + 4 * v * v, -4 * u * v, u * u])
        )
        assert e > 0
        bracket = [[x * t - y * s for s, t in points] for x, y in points]
        f = Q(0)
        pairs = [(match(t), c) for t, c in C.items()]
        for I in it.combinations_with_replacement(range(len(points)), 16):
            count = Counter(I)
            if max(count.values()) > 8:
                continue
            r = sum(c * math.prod(bracket[I[i]][I[j]] for i, j in P) for P, c in pairs)
            f += Q(r, math.prod(factorial(x) for x in count.values()))
        assert f == e
        print("exact fan / bracket polarizations", len(points), e)
    print("12870 balanced words checked; 1430 matchings, eight zeros")
    return C


def pentagon():
    R, a, b, s, t = ring("a,b,s,t", S.ZZ)
    L = (1 + a) * (1 + b)
    r = 1 - s - t

    def contract():
        V = [
            (1 + 0 * a, 0 * a),
            (0 * a, 1 + 0 * a),
            (-a, 0 * a),
            (0 * a, -b),
            (1 - s, -b * (1 - t)),
        ]

        def raw(i, j):
            pw = lambda y, k: y**k if k else R.one
            n = i + j
            g = 0
            for (x, y), (u, v) in zip(V, V[1:] + V[:1]):
                g += (x * v - y * u) * sum(
                    comb(i, k)
                    * comb(j, l)
                    * pw(x, k)
                    * pw(u, i - k)
                    * pw(y, l)
                    * pw(v, j - l)
                    * factorial(k + l)
                    * factorial(n - k - l)
                    for k in range(i + 1)
                    for l in range(j + 1)
                )
            return (360 * g).exquo(R(factorial(n + 2)))

        M = {(i, n - i): raw(i, n - i) for n in range(5) for i in range(n + 1)}
        A = M[0, 0]
        assert A == 180 * (L + b * r)

        def cen(i, j):
            return sum(
                comb(i, k)
                * comb(j, l)
                * M[k, l]
                * A ** (k + l)
                * (-M[1, 0]) ** (i - k)
                * (-M[0, 1]) ** (j - l)
                for k in range(i + 1)
                for l in range(j + 1)
            ).exquo(A)

        x, y, z = cen(2, 0), cen(1, 1), cen(0, 2)
        D = (x * z - y * y) ** 2
        B = sum(
            cen(4 - i, i) * c
            for i, c in enumerate([z * z, -4 * y * z, 2 * x * z + 4 * y * y, -4 * x * y, x * x])
        )
        return 32 * D - 5 * B, D

    def hom(P, n):
        T = defaultdict(int)
        for (i, j, k, l), v in P.items():
            d = n - k - l
            assert d >= 0
            for h in range(d + 1):
                for f in range(d + 1 - h):
                    T[i, j, k + h, l + f] += int(v) * comb(d, h) * comb(d - h, f)
        return {k: v for k, v in T.items() if v}

    def upper(F, D):
        X = hom(F * L**3, 14)
        Y = hom(10 * D * (b * b * r * r * L + a * b * ((s + t) * L + 1 + b + b * (1 + a))), 14)
        assert min(X.values()) > 0 and min(Y.values()) > 0
        slack = {k: 5 * X.get(k, 0) - 2 * Y.get(k, 0) for k in X.keys() | Y.keys()}
        assert min(slack.values()) == 0 and sum(v == 0 for v in slack.values()) == 1
        assert slack[0, 15, 0, 0] == 0
        print("P5 upper: zero (0,15,0,0); loss >= (D-1)^2/160")
        assert (len(F), len(D), len(X), len(Y)) == (5259, 5128, 26480, 25976)
        print(
            "upper exact",
            len(F),
            len(D),
            "lifted supports",
            len(X),
            len(Y),
            "zero slack in union",
            sum(v == 0 for v in slack.values()),
            "no negative coefficients",
        )
        return X, Y

    N = 12

    def table(F, D):
        # x=1/(1+a); y=b/(1+b); t=(1-s)z
        P, Q = hom(F, 12), hom(D, 12)
        # 1210*(6/5-Sreg)= 320*sqrt(5) - 128
        assert min(Q.values()) > 0
        den = 10**24
        rt = isqrt(5 * den**2)
        R = {}
        for key in P.keys() | Q.keys():
            i, j, k, l = key
            for u in range(l, l + k + 1):
                idx = N - i, j, k, u
                A, B = R.get(idx, (0, 0))
                # s^k z^l (1-s)^(N-k) (1-z)^(N-k-l) times (z+1-z)^k
                v = comb(k, u - l)
                R[idx] = A + P.get(key, 0) * v, B + Q.get(key, 0) * v
        # Scale determinant units; bound floor of each normalized coefficient of G
        out = np.zeros((13,) * 4, dtype=object)
        for idx, (f, d) in R.items():
            h = den * 10**5
            for i in idx:
                h *= comb(12, i)
            val = ((320 * rt - 128 * den) * d - 121 * den * f) // h
            assert all(0 <= e <= 12 for e in idx) and 0 <= 320 * d < h and abs(val) < 2**50
            out[idx] = val
        print("range", out.min(), out.max(), flush=True)
        return out

    def split(T, k):
        U = T.swapaxes(k, 0)
        V = U.copy()
        W = U.copy()
        for j in range(1, len(U)):
            U = (U[:-1] + U[1:]) // 2
            V[j] = U[0]
            W[-1 - j] = U[-1]
        return V.swapaxes(0, k), W.swapaxes(0, k)

    def run(F, D):
        A = table(F, D)
        stats = [0] * 7
        core = []

        def visit(T, i, j, k, l, h):
            if T.min() > 0:
                assert interval(T.min()) > 0
                print("P5 sign", h, (i, j, k, l), "lower", T.min())
                stats[h] += 1
                return
            if h == 6:
                assert (i, j, k, l) == (39, 39, 0, 0)
                print("P5 curvature", h, (i, j, k, l))
                result = hessian(T, h)
                assert result == (True, 13**4), result
                print("Hessian PD after erosion", result, "error", 2 + 48 * h)
                core.append(T)
                return
            for a, U in enumerate(split(T, 0)):
                for b, V in enumerate(split(U, 1)):
                    for c, W in enumerate(split(V, 2)):
                        for e, H in enumerate(split(W, 3)):
                            visit(H, 2 * i + a, 2 * j + b, 2 * k + c, 2 * l + e, h + 1)

        visit(A, 0, 0, 0, 0, 0)
        assert (
            stats == [0, 15, 15, 13, 45, 47, 15]
            and len(core) == 1
            and sum(n * 16 ** (6 - d) for d, n in enumerate(stats)) + 1 == 16**6
        )
        print("lower positive leaves by depth", stats, "one convex core; unresolved 0")
        anchor(F, D)
        return core[0]

    def hessian(T, h):
        # Inflate each derivative back to degree 12 using inverse factorial weighting.
        def deriv(V, i):
            A = V.swapaxes(i, 0)
            D = A[1:] - A[:-1]
            B = A.copy()
            B[0] = 12 * D[0]
            B[12] = 12 * D[-1]
            for j in range(1, 12):
                B[j] = j * D[j - 1] + (12 - j) * D[j]
            return B.swapaxes(i, 0)

        V = [deriv(T, i) for i in range(4)]
        H = [deriv(V[i], j).ravel().tolist() for i in range(4) for j in range(i, 4)]
        err = 4 * 576 * (2 + 48 * h)
        n = 0
        assert err == 668160
        minima = [None] * 4
        for a, b, c, d, e, f, g, p, q, r in zip(*H):
            a -= err
            e -= err
            p -= err
            r -= err
            E = a * e - b * b
            F = a * f - b * c
            G = a * g - b * d
            P = a * p - c * c
            Q = a * q - c * d
            R = a * r - d * d
            U = E * P - F * F
            W = E * R - G * G
            B = E * Q - F * G
            if min(a, E, U, U * W - B * B) <= 0:
                return False, n, [a, b, c, d, e, f, g, p, q, r]
            # Leading minors recovered by undoing the two pivot scalings.
            last = U * W - B * B
            assert U % a == 0 and last % (a * a * E) == 0
            for i, val in enumerate((a, E, U // a, last // (a * a * E))):
                if minima[i] is None or val < minima[i]:
                    minima[i] = val
            n += 1
        assert minima == [
            906948396,
            817520456617508160,
            56904058909074862966070016,
            3775883351876289102301349572472832,
        ]
        print("P5 minima of eroded leading minors", minima)
        return True, n

    def anchor(F, D):
        # Q[rho], rho^2=1-rho; a=rho, b=1+rho, s=t=0.
        def mul(x, y):
            u, v = x
            p, q = y
            return u * p + v * q, u * q + v * p - v * q

        def at(P):
            u = v = 0
            for (i, j, k, l), c in P.items():
                if k + l:
                    continue
                w = (int(c), 0)
                for _ in range(i):
                    w = mul(w, (0, 1))
                for _ in range(j):
                    w = mul(w, (1, 1))
                u += w[0]
                v += w[1]
            return u, v

        for f, d in [(F, D)] + [(F.diff(x), D.diff(x)) for x in F.ring.gens]:
            assert mul((121, 0), at(f)) == mul((192, 640), at(d))
        assert 39**2 + 39 * 64 < 64**2 < 40**2 + 40 * 64
        print("regular anchor and four partials vanish exactly over Q(sqrt(5))")

    # Ear excesses, the extra inscribed triangle and the homogenized target.
    def det(p, q, u):
        return (q[0] - p[0]) * (u[1] - p[1]) - (q[1] - p[1]) * (u[0] - p[0])

    A, B, C, D0, E = (1, 0), (0, 1), (-a, 0), (0, -b), (1 - s, -b * (1 - t))
    assert det(D0, E, A) == b * r
    assert det(E, A, B) - b * r == (1 + b) * s
    assert det(C, D0, E) - b * r == b * (1 + a) * t
    assert L - det(B, C, E) == s + a * b * t + b
    assert 8 * 8 * 5 == 2 * 160
    same(1210 * (S.Rational(6, 5) - (158 - 32 * S.sqrt(5)) / 121), 320 * S.sqrt(5) - 128)
    F, J = contract()
    upper(F, J)
    run(F, J)


def edge_algebra():
    """Integrate on a segment first, without assuming equal endpoint radii."""
    s, v, r, c, z, x, a, u, b, y = S.symbols("s v r c z x a u b y")
    # v=R1/R2, r=R1*R2, c=cos(theta)
    q = r * (v * (1 - s) ** 2 + 2 * c * s * (1 - s) + s**2 / v)
    U = r * (2 * z + c) / 3
    V = r**2 * (12 * z**2 + 6 * z * c + 2 * c**2 - 5) / 15
    for j, F in enumerate((U, V), 1):
        same(S.integrate(q**j, (s, 0, 1)), F.subs(z, (v + 1 / v) / 2))
    same((v + 1 / v) / 2 - 1, (v - 1) ** 2 / (2 * v))
    assert (R(2) + R(1, 2)) / 2 == R(5, 4)
    assert 3 < R(7, 4) ** 2 and S.tan(S.pi / 5) ** 2 == 5 - 2 * S.sqrt(5) < R(3, 4) ** 2
    D, H = 1 + x * x, 5 * (3 + a * a) ** 4
    U, V = [F.subs({z: 1 + u, c: (1 - x * x) / D}) for F in (U, V)]
    w = r * x / D
    kx = 1 + 4 * x**4 / (5 * (3 + x * x) ** 2)
    k = kx.subs(x, a)
    ell = 144 * a**4 / H
    r0 = 3 * (1 + a * a) / (3 + a * a)
    same(V.subs(u, 0), kx * U.subs(u, 0) ** 2)
    same(U.subs({u: 0, x: a}), r / r0)
    same(k.diff(a) * w.subs({r: r0, x: a}), ell)
    same((1 + 2 * a * a / 3 + a**4 / 5) / (1 + a * a / 3) ** 2, k)
    same((y**3 - b**3) / 3 - b**2 * (y - b), (y + 2 * b) * (y - b) ** 2 / 3)
    for m, j in [(1, 0), (12, 1)]:
        eta = R(3 * j, m)
        gap = w * (V - 2 * k * U + k - eta * ((U - 1) ** 2 + u)) - ell * (x - a)
        same(gap.subs({x: a, u: 0}), w.subs(x, a) * (k - eta) * (r / r0 - 1) ** 2)
        assert eta in (0, R(1, 4))
        # Independently extract the cubic from the integrated expression.
        f = S.Poly(S.cancel(15 * m * H * D**3 * gap), r)
        assert f.degree() == 3
        same(8 * f.eval(R(1, 2)), sum(2**i * t for i, t in enumerate(f.all_coeffs())))
        certify_cubic(m, j, f.all_coeffs())
    print("edge integrals, slope, x=a and u=0, exceptional square, angular remainder: exact")


def controls(F):
    """Direct degree elevation on [0,7/4] x [0,3/4] x [0,1/4].

    Column j is t^j times (t+1-t)^(d-j), with physical axis
    scaling already included and a common denominator cleared.
    """
    deg = tuple(map(int, F.degrees()))
    table = np.zeros(tuple(n + 1 for n in deg), dtype=object)
    for index, v in F.items():
        table[index] = int(v)
    for i, (n, h) in enumerate(zip(deg, (7, 3, 1))):
        M = np.array(
            [
                [h**j * 4 ** (n - j) * comb(n - j, n - l) for j in range(n + 1)]
                for l in range(n + 1)
            ],
            dtype=object,
        )
        table = np.moveaxis(np.tensordot(M, table, (1, i)), 0, i)
    corners = table[-1, -1, 0], table[-1, -1, -1]
    return deg, int((table > 0).sum()), table.size, int((table < 0).sum()), min(corners) > 0


def certify_cubic(m, j, coefficients):
    ring3, x, a, u = ring("x,a,u", S.ZZ)
    D, N, z = 1 + x * x, 1 - x * x, 1 + u
    H = 5 * (3 + a * a) ** 4
    K, L = H + 4 * a**4 * (3 + a * a) ** 2, 144 * a**4
    Y = 2 * z * D + N
    A = x * H * (m * ((12 * z * z - 5) * D**2 + 6 * z * N * D + 2 * N**2) - j * 5 * Y**2)
    B = -10 * x * D * Y * (m * K - 3 * j * H)
    C = 15 * x * D**2 * (m * K - 3 * j * (1 + u) * H)
    E = -15 * m * L * (x - a) * D**3
    assert tuple(map(ring3.from_expr, coefficients)) == (A, B, C, E)
    T = A + 2 * B + 4 * C + 8 * E
    # Depress the cubic and compute its discriminant from the two invariants.
    d0 = B**2 - 3 * A * C
    d1 = 2 * B**3 - 9 * A * B * C + 27 * A**2 * E
    negdisc = 4 * A * C**3 + 4 * B**3 * E + 27 * A**2 * E**2 - B**2 * C**2 - 18 * A * B * C * E
    assert d1**2 - 4 * d0**3 == 27 * A**2 * negdisc
    t = S.symbols("t")
    g = S.symbols("A B C E")
    standard = S.Poly(-S.discriminant(sum(g[i] * t ** (3 - i) for i in range(4)), t), *g)
    reconstructed = sum(
        int(v) * math.prod(F**k for F, k in zip((A, B, C, E), exp)) for exp, v in standard.terms()
    )
    assert reconstructed == negdisc
    fac = x**2 * D**4 * H
    P = negdisc.exquo(fac)
    P0 = ring3.from_dict({k: v for k, v in P.items() if not k[2]})
    Q0 = P0.exquo((x - a) ** 2)
    W = (P - P0).exquo(u)
    assert fac * ((x - a) ** 2 * Q0 + u * W) == negdisc
    # In particular P(x,a,0) and P(a,a,u) are controlled by different terms.
    for name, F in zip(("A", "T", "Q_0", "W"), (A, T, Q0, W)):
        deg, pos, total, neg, ends = controls(F)
        assert neg == 0 and ends, (name, neg, ends)
        assert (deg, pos, total) == EDGE_DATA[name][j]
        print(
            "support eta",
            Q(3 * j, m),
            name,
            deg,
            f"{pos}/{total}",
            "negative 0; both extreme u controls at maximal x,a positive",
        )
    # Discriminant < 0 means one simple real root; A>0 and 8f(1/2)>0
    # put that root strictly below the allowed half-line (see Lemma 3.2).


def two_caps():
    """Recenter and invert exactly on T minus two homothetic triangles."""
    h = S.symbols("h")

    def raw(i, j):
        return R(2 * factorial(i) * factorial(j), factorial(i + j + 2))

    def removed(i, j):
        # Contract about (1,0); the other term exchanges i and j.
        return h ** (2 + j) * sum(
            comb(i, k) * (1 - h) ** (i - k) * h**k * raw(k, j) for k in range(i + 1)
        )

    def moment(i, j):
        return S.expand(raw(i, j) - removed(i, j) - removed(j, i))

    mass = moment(0, 0)
    same(mass, 1 - 2 * h**2)
    first = moment(1, 0)

    # Clear denominators: coordinates mass*x - first, then unnormalized moments.
    def cen(i, j):
        return S.expand(
            sum(
                comb(i, k)
                * comb(j, l)
                * (-first) ** (i + j - k - l)
                * mass ** (k + l)
                * moment(k, l)
                for k in range(i + 1)
                for l in range(j + 1)
            )
        )

    a, b = cen(2, 0), cen(1, 1)
    det2 = S.expand((a * a - b * b) ** 2)
    f = S.expand(
        mass * (2 * a * a * cen(4, 0) - 8 * a * b * cen(3, 1) + (2 * a * a + 4 * b * b) * cen(2, 2))
    )
    assert det2.subs(h, 0) > 0
    rem = S.expand((R(6, 5) + 2 - R(96, 5) * h**2) * 2 * det2 - f)
    assert all(rem.coeff(h, i) == 0 for i in range(3))
    same((1 - 2 * h**2) / (1 - h) - (1 + h), -(h**2) / (1 - h))
    print("two caps: direct raw moments and inverse covariance, loss 96/5 h^2 + O(h^3)")


def solids_and_powers():
    t, y, d, A, x = S.symbols("t y d A x")

    # Independent flag integration via three ordered uniforms.
    def raw(j):
        total = 0
        for idx in product(range(3), repeat=j):
            i, k, l = [2 * idx.count(a) for a in range(3)]
            total += S.prod([1 - y, y - t, t][a] for a in idx) * R(
                6, (l + 1) * (k + l + 2) * (i + k + l + 3)
            )
        return total

    a = 1 - y / 2 - t / 3
    b = (
        (1 - y) ** 2
        + (1 - y) * (y - 2 * t / 3)
        + ((y - t) ** 2 + 2 * t * (y - t) / 3 + t * t / 5) / 3
    )
    same(raw(1), 3 * a / 5)
    same(raw(2), 3 * b / 7)
    g = S.sqrt(5)
    phi = (1 + g) / 2
    cube = list(product([-1, 1], repeat=3))

    def cyc(p, q):
        return [
            (0, i * p, j * q)[k:] + (0, i * p, j * q)[:k]
            for i, j in product([-1, 1], repeat=2)
            for k in range(3)
        ]

    data = [
        (cyc(1, phi), 3, (5 - g) / 10, R(59, 42) - 5 * g / 14),
        (cube + cyc(phi - 1, phi), 5, (3 - g) / 6, (127153 - 37475 * g) / 70574),
        (cube, 4, R(1, 3), R(4, 5)),
        (list(set(cyc(0, 1))), 3, R(1, 2), R(17, 21)),
        ([v for v in cube if math.prod(v) == 1], 3, R(2, 3), R(32, 21)),
    ]
    prev = R(4, 7)
    for vertices, n, T, w in data:
        norms = {S.expand(sum(z * z for z in v)) for v in vertices}
        assert len(norms) == 1
        lengths = {
            S.expand(sum((u - v) ** 2 for u, v in zip(p, q))) for p, q in combinations(vertices, 2)
        }
        same(min(lengths), 4 * T * norms.pop())
        val = (25 * b / (7 * a * a) - 3).subs({y: T / S.sin(S.pi / n) ** 2, t: T})
        same(S.simplify(val), w)
        assert prev < w
        prev = w
        print("solid", len(vertices), "vertices; squared half-edge", T, "S2", w)
    # Coordinate moments in symbolic gamma blocks.
    g1, g3, g5, h0, h2, h4 = S.symbols("g1 g3 g5 h0 h2 h4")
    m2 = g3 * h0 / (g1 * h2)
    m4 = g5 * h0 / (g1 * h4)
    mixed = (g3 / g1) ** 2 * h0 / h4
    same((m4 + (d - 1) * mixed) / m2**2, (g5 * g1 / g3**2 + d - 1) * h2**2 / (h0 * h4))
    same((3 + d - 1) * (d + 2) / (d + 4) - d, 4 / (d + 4))
    cross = (d * d + 5 * d + 10) / ((d + 3) * (d + 4))
    same((6 + d - 1) * (d + 1) * (d + 2) / ((d + 3) * (d + 4)) - d, cross)
    same(cross - R(4, 5), (d - 1) * (d - 2) / (5 * (d + 3) * (d + 4)))
    same((1 + R(4, 5) + d - 1) - d, R(4, 5))
    same((g5 * g1 / g3**2) * (3 * g3) ** 2 / (g1 * 5 * g5) - 1, R(4, 5))
    logpart = -4 * t**2 * (x / t + (R(1, 2) - (1 + 2 * t)) * x * x / t**2)
    same(logpart, -4 * t * x + (2 + 8 * t) * x * x)
    prod = S.expand((1 + (A - 1) * x) * (1 + logpart + logpart**2 / 2))
    same(prod.coeff(x, 1), A - 1 - 4 * t)
    same(prod.coeff(x, 2), 2 + 8 * t + 8 * t * t - 4 * t * (A - 1))
    same((2 + 8 * t + 8 * t * t - 4 * t * (A - 1)).subs({A: R(9, 5), t: 0}), 2)
    same(R(9, 5) - 1, R(4, 5))
    same((1 + 4 * t * t / (5 * (3 + t) ** 2)).diff(t), 24 * t / (5 * (3 + t) ** 3))
    assert R(2236, 1000) ** 2 < 5 < R(2237, 1000) ** 2
    # Interval regressions supplement, not replace, the symbolic expansion.
    for n in [1, 2, 3, 9]:
        for T in [Q(1, 2), Q(1), Q(2), Q(1, 3)]:
            gamma = mp.iv.gamma
            s = interval(T)
            val = (gamma(5 * s) * gamma(s) / gamma(3 * s) ** 2 + n - 1) * gamma(
                1 + (n + 2) * s
            ) ** 2 / (gamma(1 + n * s) * gamma(1 + (n + 4) * s)) - n
            if n == 1 or T in (1, Q(1, 2)):
                ref = Q(4, 5) if n == 1 else (Q(cross.subs(d, n)) if T == 1 else Q(4, n + 4))
                assert abs(val - interval(ref)) < I("1e-95")
            else:
                assert val > interval(Q(4, n + 4))
    print(
        "power balls: gamma quotient, endpoints, d=1, expansion through 1/d: exact; 16 interval checks"
    )


def cuts():
    d, k, h = S.symbols("d k h")
    a, b = (d + 1) * (d + 2), d + 2
    m4 = d * d + 4 * d * (d + 1) ** 2 / ((d + 3) * (d + 4))
    q = 2 / (k + 2)
    v = 4 * (6 + k) / ((k + 2) * (k + 3) * (k + 4))
    second = a * q - b
    fourth = a * a * v - 2 * a * b * q + b * b
    same(second.subs(k, d), d)
    same(fourth.subs(k, d), m4)
    ref = (fourth - 2 * m4 * second / d + m4) / d
    den = d * (d + 3) * (d + 4) * (k + 2) * (k + 3) * (k + 4)
    num = 4 * (d + 1) ** 2 * (d + 2) * (d - k) * (d - k - 1) * (d * k + 6 * d + 8 * k + 36)
    same(den * ref, num)
    same(ref.subs(k, 0), (d - 1) * (d + 1) ** 2 * (d + 2) * (d + 6) / ((d + 3) * (d + 4)))
    same(ref.subs(k, d - 1), 0)
    assert ref.subs({d: 2, k: 0}) == R(48, 5) and ref.subs({d: 3, k: 0}) == R(240, 7)
    assert 3 * ref.subs({d: 3, k: 1}) == R(1040, 63)
    print("simplex mass, rewhitened influence: symbolic all d,k; vertex 48/5,240/7; edge 1040/63")

    def fourth(j):
        return j * j + Q(4 * j * (j + 1) ** 2, (j + 3) * (j + 4))

    def sliced(d, k, h):
        # Re-whiten the two independent simplex directions and the between-block axis.
        r = d - k

        def raw(a, b):
            return Q(factorial(r + a - 1) * factorial(k + b), factorial(d + a + b)) - sum(
                Q(comb(k + b, j) * (-1) ** j, r + a + j) * h ** (r + a + j)
                for j in range(k + b + 1)
            )

        H = raw(0, 0)
        M = lambda a, b: raw(a, b) / H
        mu = M(1, 0)
        u = M(2, 0)
        v = M(0, 2)
        s = u - mu**2
        cen = lambda a, b, j: sum(comb(j, i) * (-mu) ** (j - i) * M(a + i, b) for i in range(j + 1))
        B = fourth(k) * M(0, 4) / v**2 + fourth(r - 1) * M(4, 0) / u**2 + cen(0, 0, 4) / s**2
        B += 2 * (
            k * (r - 1) * M(2, 2) / (u * v)
            + k * cen(0, 2, 2) / (v * s)
            + (r - 1) * cen(2, 0, 2) / (u * s)
        )
        return 1 - H * r * comb(d, k), (fourth(d) - B) / d

    count = 0
    for n in range(1, 11):
        for j in range(n):
            t = n - j
            p, g = sliced(n, j, Q(1, 10**40))
            w = Q(1, 10**40) ** t
            a0 = Q(comb(n, j))
            c0 = a0 * Q(ref.subs({d: n, k: j}))
            assert abs(p / w - a0) < Q(1, 10**32)
            assert abs(g / w - c0) < Q(1, 10**29)
            assert (g == c0 == 0) if t == 1 else (g > 0 and c0 > 0)
            # Exact integrated binomial versus order-statistic CDF.
            assert (
                S.expand(
                    t
                    * comb(n, j)
                    * sum(comb(j, i) * (-1) ** i * h ** (t + i) / (t + i) for i in range(j + 1))
                    - sum(comb(n, i) * h**i * (1 - h) ** (n - i) for i in range(t, n + 1))
                )
                == 0
            )
            count += 1
    print("slice whitening versus influence / beta CDF", count, "tetra edge 1040/63")
    for n in range(2, 5):
        for j in range(n - 1):
            h = R(1, 43)
            I0 = S.eye(n + 1)
            pts = [I0.col(i) for i in range(j + 1, n + 1)]
            pts += [
                (1 - h) * I0.col(k) + h * I0.col(i)
                for k in range(j + 1)
                for i in range(j + 1, n + 1)
            ]
            best = max(abs(S.Matrix.hstack(*U).det()) for U in combinations(pts, n + 1))
            assert best == (1 - h) ** (j + 1)
    # For fixed distinct weights, check the Jacobian of the cap map,
    # then all extreme column determinants in small dimension.
    for n in (2, 3, 4):
        for j in range(n - 1):
            indices = range(j + 1, n + 1)
            weights = [R(2 + i, 2) for i in indices]
            cap = S.diag(*(h / w for w in weights))
            same(cap.det(), h ** (n - j) / S.prod(weights))
            basis = S.eye(n + 1)
            V = [basis.col(i) for i in indices]
            V += [
                (1 - h / w) * basis.col(i) + h / w * basis.col(k)
                for i in range(j + 1)
                for k, w in zip(indices, weights)
            ]
            best = max(abs(S.Matrix.hstack(*U).det()) for U in combinations(V, n + 1))
            assert best == (1 - h / max(weights)) ** (j + 1)
    same(
        d * ref.subs(k, 1),
        (d - 2) * (d - 1) * (d + 1) ** 2 * (d + 2) * (7 * d + 44) / (15 * (d + 3) * (d + 4)),
    )
    print(
        "maximum simplex determinants, all nontrivial faces d=2..4, h=1/43; 55 slice tests h=1e-40"
    )


def barycentric():
    d, p, b, t, z, h, q, r, s, L = S.symbols("d p b t z h q r s L")
    D = d + p
    A = q * (1 + r) / (1 + q)
    B = (1 + r) / (r * (1 + q))
    same(
        (2 - (1 + h) * (A / (1 + h * A) + B / (1 + h * B))) * (1 + h * A) * (1 + h * B),
        (A - B) * (h * (q - 1) / (q + 1) - (r - 1) / (r + 1)),
    )
    same(1 - (L - 1) / (p * L), (1 + (p - 1) * L) / (p * L))
    same(2 * L / (1 + L) + 2 / (1 + L), 2)
    same(1 + D / p - (d + 2) / p, 2 * (p - 1) / p)
    # w'(a), after removal of common power lambda^((2h+1)/p).
    same((1 + h) ** 2 * (2 * h / (1 + h) * (1 + h * L) - h * L), h * (1 + h) * (2 - (1 - h) * L))
    same((2 * h + 1) / (1 + h) - (1 - h) / (1 + h) - 3 * h / (1 + h), 0)
    y = (z + 1 / z) / 2
    same(
        h * z / (1 + h * z) + h / (z + h) - 2 * h / (1 + h),
        2 * h * (1 - h) * (y - 1) / ((1 + h) * (1 + 2 * h * y + h * h)),
    )
    same(1 - d / D, p / D)
    r2 = (
        b * (b + 1) / 2 * (D / (d * (D + 2)) - 1 / (d + 2))
        - p * b * b / (d * (d + 2))
        + p * b * b * D / (2 * d * (d + 2) ** 2)
    )
    same(
        b * (b - 1) / (2 * (d + 2)) + d * r2 / p,
        b * D * (b * p - d - 2) / (2 * (d + 2) ** 2 * (D + 2)),
    )
    a = (b - 1) / (D - 1)
    same((d - 1) * a - b, -1 - p * a)
    same(-p * a * (b - 1) + p * a * d / p, p * a * (1 + d / p - b))
    # q = (c*kappa_d)**(1/d), s = S_2(f); the common scale cancels.
    j2 = q**2 * (d + 2)
    j4 = q**4 * (d + 4) * (d + s)
    same(j4 / j2**2, (d + 4) * (d + s) / (d + 2) ** 2)
    same((d + 4) * (d + s) / (d + 2) ** 2 - 1, ((d + 4) * s - 4) / (d + 2) ** 2)
    # Compute the moment correction again by expanding the moving radius.
    m = -b / (d + 2)
    a1 = -m * z
    a2 = -m * m * (1 - z * z) / 2
    term = (
        D * a2
        + D * (D - 1) * a1 * a1 / 2
        - b * m
        - b * z * D * a1
        + b * (b + 1) * z * z * D / (2 * (D + 2))
    )
    same(S.expand(term).subs(z * z, 1 / d) - b * (b + 1) / (2 * (d + 2)), r2)
    same(-b * m - b * (b + 1) / (2 * (d + 2)), b * (b - 1) / (2 * (d + 2)))
    print("paired weights, Jacobian, radial ratio identity, tilt and cusp algebra exact")


def chord():
    # The two affine annihilations and mixed cancellation are identities of
    # formal linear functionals. Test all three signs on nested intervals.
    F, G, M, m0, m1, c0, c1 = S.symbols("F G M m0 m1 c0 c1")
    same((F + M) - (M + G) - c0 * (1 - 1) - c1 * (0 - 0), F - G)
    u = S.symbols("u")
    same(S.integrate(3 * (2 * u - 1) ** 2, (u, 0, 1)), 1)
    same(2 * (u - (1 - u)), 2 * (2 * u - 1))
    same(2 - 2 * S.sqrt(3) * F / 2, 2 - S.sqrt(3) * F)
    for t in [R(1, 3), R(1, 2), R(1)]:
        # u=x/sqrt(3), densities uniform on [-1,1] and [-t,t].
        D = N = 0
        for l, h, density, phi in [
            (-1, -t, R(1, 2), -u),
            (-t, t, (1 - 1 / t) / 2, (t * t + u * u) / (2 * t)),
            (t, 1, R(1, 2), u),
        ]:
            a = S.integrate(3 * (u * u - t * t) * density, (u, l, h))
            b = S.integrate(((u * u - t * t) / 2 + phi - t) * density, (u, l, h))
            assert a >= 0 and b >= 0
            D += a
            N += b
        same(D, 1 - t * t)
        same(N + 2 * t / 3, R(2, 3))
        same(2 - 3 * (2 * t / 3 + N), 0)
    print("coupled chord: mixed and affine cancellations; three interval tests; uniform cost zero")
    lam = S.symbols("lambda", positive=True)
    same(S.integrate(u * S.exp(lam * u), (u, -S.oo, 1 / lam)), 0)
    same(S.integrate((1 - lam * u) * S.exp(lam * u), (u, -S.oo, 1 / lam)), S.E / lam)
    # A nonuniform isotropic tent against a dominating interval.
    # Scale x = sqrt(6)*u, f(u)=1-|u|. Uniform g on [-1/2,1/2].
    test_phi = S.Rational(1, 3) + u**2 - u**3 / 3
    half = R(1, 2)
    same(test_phi.diff(u, 2), 2 * (1 - u))
    N = D = 0
    for lo, hi, delta, phi in [(0, half, -u, u * u + R(1, 4)), (half, 1, 1 - u, u)]:
        T = test_phi + phi
        num = S.integrate((T - T.subs(u, half)) * delta, (u, lo, hi))
        den = 6 * S.integrate((u * u - half**2) * delta, (u, lo, hi))
        assert min(num, den) > 0
        N += 2 * num
        D += 2 * den
    same(D, R(1, 2))
    same(N + R(1, 3), 2 * S.integrate(test_phi * (1 - u), (u, 0, 1)))
    direct = 2 * S.integrate(
        (S.sqrt(6) * u - S.sqrt(3) * (2 * u - u * u)) ** 2 * (1 - u), (u, 0, 1)
    )
    same(direct, 2 - S.sqrt(18) * (N + R(1, 3)))
    print("tilted envelope integrals; nonuniform tent chord vs direct transport: exact")


def build():
    os.chdir(ROOT)
    src = Path(STEM + ".tex").read_text(encoding="utf-8")
    check_claims(src)

    def call(*argv):
        v = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if v.returncode:
            raise RuntimeError((argv, v.returncode, v.stdout, v.stderr))
        return v.stdout, v.stderr

    out, err = call("tectonic", "-X", "compile", "--keep-logs", STEM + ".tex")
    print(out, err, sep="", end="")
    log = Path(STEM + ".log").read_text(errors="replace")
    flags = [
        line
        for line in (out + err + "\n" + log).splitlines()
        if not line.startswith("Package: infwarerr ")
        and re.search(
            r"(?i)^(?:!|.*\b(?:warning|error|overfull|underfull|undefined|missing character)\b)",
            line,
        )
    ]
    assert not flags, flags
    pdf = STEM + ".pdf"
    meta = call("pdfinfo", pdf)[0]
    visible = call("pdftotext", "-layout", pdf, "-")[0]
    pages = int(re.search(r"Pages:\s*(\d+)", meta)[1])
    assert pages > 0 and len(visible.split("\f")) >= pages
    text = compact(visible).lower()
    for token in (
        "shuang(yoyo)wu",
        "bankofchina",
        "theorem2.2.",
        "theorem3.1.",
        "lemma3.2(edgesupport).",
        "proposition3.3.",
        "theorem4.1.",
        "proposition4.2(twovertexcaps).",
        "theoremb.1.",
        "28561",
        "1800/1875",
        "1440/1500",
        "1.1688259",
    ):
        assert token in text, token
    assert re.search(r"theorem2\.2\..{0,100}\u22644/5", text)
    assert re.search(r"theorem3\.1\..{0,80}n\u22653.{0,200}\u22646/5", text)
    print("PDF", pages, "pages; warnings/errors/bad boxes 0/0/0; matched headings and bounds")
    for item in [src, visible, meta]:
        assert not re.search(r"(?i)/Users/|/tmp/|file:/{1,3}|/home/|~/|[A-Z]:\\Users\\", item)
    markers = [
        "% === " + a + "_" + b + " ==="
        for b in ("CUSTOM_MACROS", "BODY", "BIB")
        for a in ("BEGIN", "END")
    ]
    assert re.findall(r"^% === .*? ===$", src, re.M) == markers
    assert all(
        m.startswith("pVI") for m in re.findall(r"\\new(?:command|theorem)\{\\?(\w+)\}", src)
    )
    assert not re.search(r"\\(?:input|include|includegraphics|bibliography)\b", src)
    assert not re.search(
        r"Program [A-Z]|Round \d|Volume VI|Paper I\b|Lean\b|breakthrough|grand unification|S\(K\)",
        src,
    )
    for tag, look in [("label", "(?:eq)?ref"), ("bibitem", "cite")]:
        keys = re.findall(r"\\" + tag + r"\{([^{}]+)\}", src)
        refs = [
            w.strip()
            for group in re.findall(r"\\" + look + r"(?:\[[^]]*\])?\{([^{}]+)\}", src)
            for w in group.split(",")
        ]
        assert len(keys) == len(set(keys)) and keys and all(v.startswith("p6:") for v in keys)
        assert set(keys) == set(refs), (set(keys) - set(refs), set(refs) - set(keys))
        print(tag, len(keys), "unused 0; missing 0; duplicates 0; prefix p6:")
    print("omnibus markers 6/6; private macros pVI; no external TeX input")


# The fixed specification is in the verifier, not learned from the release
# manifest. Extract every math span in order from every labelled statement.
# No match in prose elsewhere (or even the proof) can stand in for one here.
CLAIMS = {
    "tent": r"""Z ; [-a,b] ; W ; L=b-a ;
      15\left(\frac{12}5-\pVIE Z^4\right)
       =(\pVIvar W)^2+\pVIE[(W+a)(b-W)(W+L)^2]. ;
      \sqrt2\le a,b\le2\sqrt2 ; S_2(K)\le6/5""",
    "symm": r"S_2(K)\le4/5",
    "steiner": r"S_2",
    "polygon": r"""n\ge3 ; P ; n ; t_n=\tan^2(\pi/n) ;
      \frac23+\frac{32}{15}\left(\frac{t_n}{3+t_n}\right)^2
      =S_2(P_n)\le S_2(P)\le 6/5 . ; P_n ;
      \frac{158-32\sqrt5}{121}\le S_2(P)
      \le\frac65-\frac{(D(P)-1)^2}{160}.""",
    "support": r"""0<x\le7/4 ; 0<a\le3/4 ; 0\le u\le1/4 ; r\ge1/2 ;
      \eta=0 ; \eta=1/4 ;
      w\{V-2kU+k-\eta[(U-1)^2+u]\}\ge\ell(x-a). ;
      (x,u,r)=(a,0,r_0)""",
    "angular": r"""n\ge5 ; \delta=S_2(P)-S_2(P_n) ;
      \frac{3\Omega}{8}\delta\ge\frac14\sum_i w_i\{(U_i-1)^2+u_i\}
      +\ell\left\{\sec^2 b\,(\pi-mb)
      +\frac13\sum_i(y_i+2b)(y_i-b)^2\right\}. ; n ; O_n(\sqrt\delta)""",
    "cuts": r"""d\ge2 ; T ; \lambda_i ; 0\le k<d ; J ; r=|J|=d-k ;
      a_j>0 ; j\in J ; A_*=\prod_{j\in J}a_j ;
      T_h=\{x\in T:\sum_{j\in J}a_j\lambda_j(x)\ge h\},
      \qquad 0<h<\min_{j\in J}a_j . ; h\downarrow0 ;
      \begin{aligned}
       1-|T_h|/|T|&=\binom dk h^r/A_*+O_{d,a}(h^{r+1}),\\
       S_2(T)-S_2(T_h)&=c_{d,k}h^r/A_*+O_{d,a}(h^{r+1}),\\
       c_{d,k}&=\binom dk
       \frac{4(d+1)^2(d+2)r(r-1)(dk+6d+8k+36)}
       {d(d+3)(d+4)(k+2)(k+3)(k+4)} .
      \end{aligned} ; r=1 ; r\ge2 ; D(T_h)-1 ; h ; 2,\ldots,d ;
      r\ge2 ; h ; T_h ; |T|(1-h/\max_{j\in J}a_j)^{k+1}""",
    "two": r"""P(h) ; T ; \lambda_1,\lambda_2\le1-h ; 0<h<1/2 ; h\downarrow0 ;
      6/5-S_2(P(h))=\frac{96}{5}h^2+O(h^3),\qquad D(P(h))-1\asymp h .""",
    "powers": r"""S_2 ;
      \begin{array}{c|c}
      \text{body}&S_2\\ \hline
      \text{ball}&4/7\\
      \text{icosahedron}&59/42-5\sqrt5/14\\
      \text{dodecahedron}&(127153-37475\sqrt5)/70574\\
      \text{cube}&4/5\\
      \text{octahedron}&17/21\\
      \text{tetrahedron}&32/21
      \end{array} ;
      0<p<\infty ; t=1/p ; A=\Gamma(5t)\Gamma(t)/\Gamma(3t)^2 ;
      B_p^d=\{x:\sum_i|x_i|^p\le1\} ; d\ge1 ; S_2=S_2(B_p^d) ; 0<p<1 ;
      \begin{aligned}
      S_2+d&=(A+d-1)\frac{\Gamma(1+(d+2)t)^2}
      {\Gamma(1+dt)\Gamma(1+(d+4)t)},\\
      S_2&=A-1-4t+\frac{2+8t+8t^2-4t(A-1)}{d}+O_p(d^{-2})
      \end{aligned} ;
      d\to\infty ; p>0 ; d>1 ; p ; (0,2] ; [2,\infty) ; d=1 ; 4/5 ;
      B_\infty^d=[-1,1]^d ; p=2,\infty,1 ;
      \frac4{d+4},\qquad\frac45,\qquad\frac{d^2+5d+10}{(d+3)(d+4)} . ; d>2""",
}

STEINER = [
    (4, [(".763", ".764"), (".744", ".745")]),
    (128, [("1.1688244", "1.1688245"), ("1.1688258", "1.1688259")]),
]
EDGE_DATA = {
    "A": [((5, 8, 2), 135, 162)] * 2,
    "T": [((7, 8, 2), 201, 216)] * 2,
    "Q_0": [((12, 22, 0), 285, 299)] * 2,
    "W": [((14, 24, 3), 1440, 1500), ((14, 24, 4), 1800, 1875)],
}


def compact(s):
    return re.sub(r"\s+", "", s)


STATEMENT = re.compile(
    r"\\begin\{(pVI(?:thm|lem|prop))\}(?:\[[^]]+\])?" r"\\label\{p6:(\w+)\}(.*?)\\end\{\1\}", re.S
)


def array_rows(section):
    tables = re.findall(r"\\begin\{array\}\{[^}]*\}(.*?)\\end\{array\}", section, re.S)
    assert len(tables) == 1
    return compact(tables[0]).split(r"\hline")[1].split(r"\\")


def check_claims(src):
    matches = list(STATEMENT.finditer(src))
    assert [m[2] for m in matches] == list(CLAIMS), "statement inventory"
    assert len(matches) == len(re.findall(r"\\begin\{pVI(?:thm|lem|prop)\}", src))
    for match in matches:
        key, body = match[2], match[3]
        actual = [compact(a or b) for a, b in re.findall(r"\$(.*?)\$|\\\[(.*?)\\\]", body, re.S)]
        expected = [compact(t) for t in CLAIMS[key].split(";")]
        assert actual == expected, f"statement mismatch: {key} {actual!r}"
    # The arithmetic below consumes the same fixed data as these table checks.
    after = lambda key: src.split(r"\label{p6:" + key + "}", 1)[1].split(r"\end{proof}", 1)[0]
    assert array_rows(after("steiner")) == [
        f"{n}&({a},{b})&({c},{d})" for n, ((a, b), (c, d)) in STEINER
    ], "Steiner bounds"
    rows = []
    for key, pair in EDGE_DATA.items():
        for j, (degrees, _, _) in enumerate(pair):
            if j and pair[0] == pair[1]:
                continue
            title = key
            values = [f"{p}/{q}" for _, p, q in pair]
            if key == "W":
                title += r"\(\eta=" + ("1/4" if j else "0") + ")"
                values[1 - j] = r"\text{--}"
            rows.append("&".join([title, compact(str(degrees)), *values]))
    assert array_rows(after("support")) == rows, "support control table"
    normal = compact(src)
    for formula in (
        r"T=8f(1/2)=A+2B+4C+8E",
        r"A&=xH\big[m\{(12z^2-5)D^2+6zND+2N^2\}-5jY^2\big],",
        r"B&=-10xDY(mK-3jH),",
        r"C&=15xD^2\{mK-3jH(1+u)\},\qquad E=-15mL(x-a)D^3 .",
        r"-\Delta&=4AC^3+4B^3E+27A^2E^2-B^2C^2-18ABCE=x^2D^4H P,",
        r"P_0&=P(x,a,0)=(x-a)^2 Q_0,\qquad P-P_0=uW .",
        r"\text{support size}&5259&5128&26480&25976",
        r"15,\ 15,\ 13,\ 45,\ 47,\ 15 .",
        r"\frac{3\Omega}{8}\{S_2(P)-S_2(P_n)\}",
        r"6/5-S_2\ge\tfrac25\{e^2+U(s+t+x+y)\}.",
        r"39/64<\rho<40/64",
        r"13^4=28561",
        r"4\cdot24^2\cdot290",
        r"(1-2h^2)/(1-h)\le D(P(h))^2\le (1-h)^{-2}.",
        r"c_{3,1}=1040/63",
        r"c_2=48/5",
        r"c_3=240/7",
        r"\ell=\frac{3a}{3+a^2}k'(a)=\frac{144a^4}{5(3+a^2)^4}>0",
        r"0<x\le\sqrt3<7/4,\quad 0<a\le\tan(\pi/5)<3/4,\quad 0\le u\le1/4,\quad 1/2\le r\le2 .",
        r"U=r(2z+c)/3,\qquad V=r^2(12z^2+6zc+2c^2-5)/15 .",
        r"2.236<\sqrt5<2.237",
    ):
        assert compact(formula) in normal, formula


MUTATIONS = {
    "polygon": ("6/5", "3/5"),
    "symm": ("4/5", "3/5"),
    "loss": ("{160}", "{16}"),
    "steiner": ("1.1688258", "1.1688257"),
    "support": ("7/4", "6/4"),
    "controls": ("1800/1875", "1799/1875"),
}


def mutant(src, case):
    # Edit only inside the targeted statement/proof, never on disk.
    key = {"loss": "polygon", "controls": "support"}.get(case, case)
    m = next(m for m in STATEMENT.finditer(src) if m[2] == key)
    start = m.start(3)
    end = src.index(r"\end{proof}", start) if case in ("steiner", "controls") else m.end(3)
    old, new = MUTATIONS[case]
    block = src[start:end]
    assert block.count(old) == 1, (case, old)
    return src[:start] + block.replace(old, new) + src[end:]


def negative_controls(src):
    for case, (old, new) in MUTATIONS.items():
        altered = mutant(src, case)
        assert altered != src
        try:
            check_claims(altered)  # deliberately bypass all file digests
        except AssertionError as exc:
            print(
                "negative control",
                case,
                old,
                "->",
                new,
                "rejected: AssertionError",
                str(exc).split(" [")[0],
            )
        else:
            raise AssertionError(f"false pass: {case}")


def release_pair():
    return {
        "release": "paper6-R5",
        "inputs": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name in (STEM + ".tex", "verify_paper6.py")
            for data in [(ROOT / name).read_bytes()]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--math-only", action="store_true", help="offline certificate replay (default)"
    )
    mode.add_argument(
        "--build", action="store_true", help="also rebuild and inspect the article PDF"
    )
    mode.add_argument(
        "--write-manifest",
        action="store_true",
        help="maintainer: create a missing manifest after replay, never overwrite",
    )
    mode.add_argument(
        "--negative-control",
        choices=MUTATIONS,
        help="deliberately fail the statement check in memory (expected nonzero)",
    )
    args = parser.parse_args()
    manifest = ROOT / "certificate_manifest.json"
    source = (ROOT / (STEM + ".tex")).read_bytes().decode("ascii")
    assert source.splitlines()[0] == r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"
    assert r"\author{Shuang (Yoyo) Wu}" in source and r"\address{Bank of China}" in source
    pair = release_pair()
    check_claims(source)
    if args.negative_control:
        check_claims(mutant(source, args.negative_control))
        raise RuntimeError("mutation escaped the assertion")
    print("source: nine labelled statements, exact displays and rational tables checked")
    if not args.write_manifest:
        assert json.loads(manifest.read_bytes()) == pair, "release manifest mismatch"
    for name, record in pair["inputs"].items():
        print(name, record["bytes"], "SHA-256", record["sha256"])
    negative_controls(source)
    print(
        "Python",
        sys.version.split()[0],
        "SymPy",
        S.__version__,
        "mpmath",
        mp.__version__,
        "iv.dps",
        mp.iv.dps,
        "NumPy",
        np.__version__,
    )
    directional()
    steiner()
    planecert()
    quadrilateral()
    edge_algebra()
    pentagon()
    cuts()
    two_caps()
    solids_and_powers()
    print("archived note: auxiliary algebra only")
    barycentric()
    chord()
    if args.build:
        build()
    assert pair == release_pair(), "inputs changed during replay"
    if args.write_manifest:
        with manifest.open("x", encoding="ascii") as stream:
            json.dump(pair, stream, indent=2, sort_keys=True)
            stream.write("\n")
    assert json.loads(manifest.read_bytes()) == pair
    print(
        "certificate replay PASS | all n>=3; both edge certificates; "
        "1/160; P5 150+1; 28561 Hessian controls; unresolved 0"
    )


if __name__ == "__main__":
    main()
