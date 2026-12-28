#!/usr/bin/env python3
"""Reconstruct all finite certificates, then build and audit the article."""
import hashlib
import itertools as it
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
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
                for k, p in enumerate(
                    [c * c, -4 * b * c, 2 * a * c + 4 * b * b, -4 * a * b, a * a]
                )
            )
            / (2 * (a * c - b * b) ** 2)
            - 2
        )
        return val

    for b, bounds in [
        (4, [(".763", ".764"), (".744", ".745")]),
        (128, [("1.1688244", "1.1688245"), ("1.1688258", "1.1688259")]),
    ]:
        lo = [-4 * b, -3 * b - 8, -2 * b - 8, -b - 8, 0]
        hi = [4 * b, 3 * b + 8, 2 * b + 16, b + 8, 0]
        dif = lambda t: [y - x for x, y in zip(t, t[1:])]
        assert dif(lo) == [b - 8, b, b, b + 8] and dif(hi) == [8 - b, 8 - b, -8 - b, -8 - b]
        y = [4 * b, 3 * b + 8, 2 * b + 12, b + 8, 0]
        assert [v - u for u, v in zip(lo, hi)] == [2 * i for i in y]
        values = []
        for k, (p, q) in enumerate([(lo, hi), ([-i for i in y], y)]):
            exact, box = stat(p, q, Q), stat(p, q, I)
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
            n += 1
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


def edges():
    x, r, z, a, K, L, H = S.symbols("x r z a K L H")
    t, u, w, c, A, B = S.symbols("t u w c A B")
    ratio = 1 + 4 * t**2 / (5 * (3 + t) ** 2)
    same((1 + 2 * t / 3 + t * t / 5) / (1 + t / 3) ** 2, ratio)
    for n, val in enumerate([R(6, 5), R(4, 5), (158 - 32 * S.sqrt(5)) / 121, R(86, 125)], 3):
        same(S.simplify(R(8, 3) * ratio.subs(t, S.tan(S.pi / n) ** 2) - 2), val)
    seg = A**2 * (1 - u) ** 2 + 2 * A * B * c * u * (1 - u) + B**2 * u**2
    U, V = r * (2 * z + c) / 3, r * r * (12 * z * z + 6 * z * c + 2 * c * c - 5) / 15
    for j, p in enumerate([U, V], 1):
        same(S.integrate(seg**j, (u, 0, 1)), p.subs({r: A * B, z: (A * A + B * B) / (2 * A * B)}))
    deg = (7, 3, 2)
    keys = list(product(*(range(i + 1) for i in deg)))

    @lru_cache(None)
    def basis(n, lo, hi):
        # Bernstein coefficients of monomials on [lo,hi]; row = control index.
        return [
            [
                sum(
                    comb(j, h) * comb(n - j, k - h) * lo ** (j - h) * hi**h
                    for h in range(min(j, k) + 1)
                )
                / Q(comb(n, k))
                for j in range(n + 1)
            ]
            for k in range(n + 1)
        ]

    def bounds(P, box, params):
        ts = [basis(n, Q(l), Q(h)) for n, (l, h) in zip(deg, box)]

        def fixed(poly):
            table = {key: Q(int(v)) for key, v in S.Poly(poly, x, r, z, domain="ZZ").terms()}
            for j in range(3):
                new = defaultdict(Q)
                for i, v in table.items():
                    for k, row in enumerate(ts[j]):
                        new[i[:j] + (k,) + i[j + 1 :]] += v * row[i[j]]
                table = new
            return table

        base = fixed(P.subs({K: 0, L: 0, H: 0}))
        slopes = [fixed(P.diff(p)) for p in (K, L, H)]
        return {
            i: base[i] + sum(min(g[i] * l, g[i] * h) for g, (l, h) in zip(slopes, params))
            for i in keys
        }

    def split(T, j):
        low, high = {}, {}
        for key in keys:
            if key[j]:
                continue

            def idx(i):
                return key[:j] + (i,) + key[j + 1 :]

            row = [T[idx(i)] for i in range(deg[j] + 1)]
            for k in range(len(row)):
                low[idx(k)], high[idx(deg[j] - k)] = row[0], row[-1]
                row = [(l + h) / 2 for l, h in zip(row, row[1:])]
        return low, high

    def par(y):
        s = y * y
        l = 144 * s * s / (5 * (3 + s) ** 4)
        return 1 + 4 * s * s / (5 * (3 + s) ** 2), l, l * y

    lo, hi = Q(48157461880752, 10**14), Q(48157461880754, 10**14)
    poly = lambda y: 7 - 35 * y * y + 21 * y**4 - y**6
    assert poly(lo) > 0 > poly(hi)
    angle = mp.iv.tan(mp.iv.pi / 7)
    assert interval(lo) < angle < interval(hi)
    k, l, h = par(angle)
    for q, y, v in zip(par(lo), (k, l, h), par(hi)):
        assert interval(q) < y < interval(v)
    print("heptagon angle", angle, "regular S2", 8 * k / 3 - 2)
    for n in (6, 7):
        if n == 6:
            D, N = 3 + x * x, 3 - x * x
            scale = 9375
            G = (
                r
                * x
                * (
                    625 * r * r * ((12 * z * z - 5) * D**2 + 6 * z * N * D + 2 * N**2)
                    - 6300 * r * (2 * z * D + N) * D
                    + 9450 * D**2
                )
                - 81 * (x - 1) * D**3
            )
            const = (R(126, 125), R(27, 3125), R(27, 3125))
            params = []
            anchor = {x: 1, r: R(6, 5), z: 1}
            width, depth = Q(3), 8
            expected = [0, 1, 9, 11, 2, 5, 9, 10, 6]
            residual = [(84, 119), (85, 119)]
            thresholds = (157000, 35000, 235000, 86500)
        else:
            D, N = 1 + x * x, 1 - x * x
            scale = 15
            G = (
                r
                * x
                * (
                    r * r * ((12 * z * z - 5) * D**2 + 6 * z * N * D + 2 * N**2)
                    - 10 * K * r * (2 * z * D + N) * D
                    + 15 * K * D**2
                )
                - 15 * (L * x - H) * D**3
            )
            const = (K, L, H)
            params = list(zip(par(lo), par(hi)))
            anchor = {x: a, r: 3 * (1 + a * a) / (3 + a * a), z: 1, **dict(zip(const, par(a)))}
            width, depth = Q(7, 4), 14
            expected = [0, 2, 6, 6, 4, 14, 6, 5, 8, 14, 6, 5, 9, 10, 5]
            residual = [(4508, 7028), (4508, 7029), (4509, 7029)]
            thresholds = (11, 8, 19, 10)
        k, l, h = const
        same(G, scale * D**3 * (r * x / D * (V - 2 * k * U + k).subs(c, N / D) - l * x + h))
        for P in (G, G.diff(x), G.diff(r)):
            same(P.subs(anchor), 0)
        box = [(Q(0), width), (Q(1, 2), Q(2)), (Q(1), Q(5, 4))]
        count = [0] * (depth + 1)
        core = []

        def visit(T, m, i, j):
            bottom = min(T.values())
            if bottom > 0:
                assert interval(bottom) > 0 and len(T) == 96
                print(
                    "P%d sign" % n,
                    m,
                    (i, j),
                    "positive margin >= 2^",
                    bottom.numerator.bit_length() - bottom.denominator.bit_length() - 1,
                )
                count[m] += 1
            elif m == depth:
                core.append((i, j))
            else:
                for e, A0 in enumerate(split(T, 0)):
                    for f, B0 in enumerate(split(A0, 1)):
                        visit(B0, m + 1, 2 * i + e, 2 * j + f)

        visit(bounds(G, box, params), 0, 0, 0)
        assert count == expected and sorted(core) == residual
        assert sum(v * 4 ** (depth - i) for i, v in enumerate(count)) + len(core) == 4**depth

        def cell(i, t):
            l, h = box[i]
            return l + (h - l) * t / (2**depth)

        hull = [
            (cell(j, min(p[j] for p in core)), cell(j, max(p[j] for p in core) + 1))
            for j in range(2)
        ] + box[2:]
        if n == 6:
            hull = [(Q(49, 50), Q(51, 50)), (Q(59, 50), Q(61, 50)), box[2]]
            target = [(Q(1),) * 2, (Q(6, 5),) * 2]
        else:
            target = [(lo, hi), tuple(3 * (1 + t * t) / (3 + t * t) for t in (lo, hi))]
        for (a0, b0), (s0, t0) in zip(hull, target):
            assert a0 < s0 <= t0 < b0
        dz = min(bounds(G.diff(z), hull, params).values())
        base = hull[:2] + [(1, 1)]
        xx, rr, xr, rx = [
            min(bounds(P, base, params).values())
            for P in (G.diff(x, 2), G.diff(r, 2), G.diff(x, r), -G.diff(x, r))
        ]
        cross = max(-xr, -rx)
        Z, X, Y, M = thresholds
        for idx in core:
            assert all(
                hull[j][0] <= cell(j, i) < cell(j, i + 1) <= hull[j][1] for j, i in enumerate(idx)
            )
            assert interval(dz) > Z and interval(xx) > X and interval(rr) > Y
            assert interval(cross) < M and X * Y > M * M
            print("P%d curvature" % n, idx, "dz,xx,rr >; |xr| <", thresholds)
        print(n, "depths", count, "strict", sum(count), "curvature", len(core), "unresolved 0")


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
            S.expand(sum((u - v) ** 2 for u, v in zip(p, q)))
            for p, q in combinations(vertices, 2)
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
        cen = lambda a, b, j: sum(
            comb(j, i) * (-mu) ** (j - i) * M(a + i, b) for i in range(j + 1)
        )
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
    print("maximum simplex determinants, all nontrivial faces d=2..4")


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
    print(
        "coupled chord: mixed and affine cancellations; three interval tests; uniform cost zero"
    )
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
    assert src.startswith(r"\documentclass[11pt,reqno]{amsart}")

    def call(*argv):
        v = subprocess.run(
            argv, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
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
    assert 16 <= pages <= 22 and len(visible) > 15000, (pages, len(visible))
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
    # Bind the rendered certificate data and the source to this replay.
    for key in (
        "1040",
        "70574",
        "127153",
        "1.1688244",
        "1.1688259",
        "48157461880752",
        "25088000",
        "157000",
        "235000",
        "86500",
        "28561",
    ):
        assert key in src and key in re.sub(r"\s", "", visible), key
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert sha in src.replace("\n", "").replace(r"\allowbreak", ""), sha
    assert sha in re.sub(r"\s", "", visible)
    print("verify_paper6.py SHA-256", sha)
    print("PDF", pages, "pages; warnings/errors/bad boxes 0/0/0; ZERO_LOCAL_REFS")
    print("omnibus markers 6/6; private macros pVI; no external TeX input")


if __name__ == "__main__":
    print(
        "Live reconstruction | Python",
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
    pentagon()
    edges()
    solids_and_powers()
    cuts()
    barycentric()
    chord()
    build()
    print("PASS | P5 150+1, P6 53+2, P7 100+3; unresolved 0 | EXIT 0")
