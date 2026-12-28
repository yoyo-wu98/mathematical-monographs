#!/usr/bin/env python3
"""Finite checks for Block Non-Normal Flows. Run: python3 -B verify_short2.py

No files or packages required. Exact checks use integers and fractions.
The last two routines use rounded arithmetic for diagnostics only; neither
numerical tolerances nor sampling establish the paper's limit statements.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import factorial as fac, fsum, log, pi, sqrt


def check(ok, label):
    if not ok:
        raise AssertionError(label)


def comb(n, j):
    return fac(n) // (fac(j) * fac(n-j))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def transpose(A):
    return list(zip(*A))


def mul(A, B):
    cols = transpose(B)
    return [[dot(row, col) for col in cols] for row in A]


def matrix(k, entry):
    return [[entry(i, j) for j in range(k)] for i in range(k)]


def eye(k):
    return matrix(k, lambda i, j: int(i == j))


def returns():
    for n in range(2, 10):
        k = n+1
        mu = Q(7, 3)
        for g in (Q(0), Q(5, 2)):
            # Advance the two actual columns of J^i V, including hidden rows.
            x = [[1, 0]] + [[0, 0] for _ in range(n-1)] + [[0, 1]]
            h = [[0, 0] for _ in range(n-2)] + [[0, g]]

            def step(rows):
                return [[-mu*u+g*v for u, v in zip(row, nxt)]
                        for row, nxt in zip(rows, rows[1:]+[[0, 0]])]

            for m in range(n+2):
                a = (-mu)**m
                b = 0 if m < n else comb(m, n)*g**n*(-mu)**(m-n)
                check([x[0], x[n]] == [[a, b], [0, a]], "visible powers")
                if m <= n-2:
                    # H^m D; only its first row feeds back to the first end.
                    check([g*z for z in h[0]] == [0, g**n if m == n-2 else 0],
                          "first hidden return")
                h, x = step(h), step(x)
            # After removing exp(-mu*t), compare every coefficient of
            # P'(t) = g S P(t), P(0)=I, including the vanishing last row.
            P = eye(k)
            for m in range(1, k+1):
                deriv = [[g*z for z in row] for row in P[1:]+[[0]*k]]
                P = matrix(k, lambda i, j: g**m/fac(m) if j-i == m else 0)
                check(deriv == [[m*z for z in row] for row in P], "flow ODE")
                check(P[0][n] == (g**n/fac(n) if m == n else 0)
                      and P[n][n] == 0, "normalized flow")
    print("EXACT: hidden returns, powers and flow, n=2..9 including zero shear PASS")


def peak():
    # Integer matrix rows; q at stage h is the (h+1)st leading minor.
    k = 12
    X = [[int(i == j) for j in range(k)] for i in range(k)]

    def test(bound, positive):
        b = (bound*20**m)**2
        G = [[(b if i == j else 0)-sum(row[i]*row[j] for row in X)
              for j in range(k)] for i in range(k)]
        previous = 1
        for h in range(k):
            q = G[h][h]
            check(q > 0 if positive or h < k-1 else q < 0,
                  ("minor", m, bound, h))
            for i in range(h+1, k):
                for j in range(i, k):
                    a, rem = divmod(q*G[i][j]-G[i][h]*G[h][j], previous)
                    check(rem == 0, "Bareiss divisibility")
                    G[i][j] = G[j][i] = a
            previous = q

    for m in range(74):
        for j in range(k):
            entry = comb(m, j)*17**(m-j)*44**j if j <= m else 0
            check(X[0][j] == entry, "binomial power")
        if m < 73:
            test(878500000000, True)
            X = [[17*row[j]+(44*row[j-1] if j else 0)
                  for j in range(k)] for row in X]
    test(878754815521, False)
    test(878754815522, True)
    check(all(Q(17*74, 20*(74-j)) < 1 for j in range(k)), "decreasing tail")
    print("EXACT: 900 integer minor signs; unique peak m=73,"
          " 878754815521 < norm < 878754815522 PASS")


def coefficient(n):
    return Q(fac(2*n-2), 4**n * fac(n) * fac(n-1))


def moment(j):
    return Q(fac(j), 2**(j+1))


def gramian():
    for n in range(1, 7):
        k = n+1
        c = coefficient(n)
        integral = (n*n*moment(2*n-2)-2*n*moment(2*n-1)+moment(2*n))/fac(n)**2
        check(integral == c, "derivative integral by exact moments")
        leading = matrix(k, lambda i, j: 0)
        # With mu=1, W_ij and (J W J*)_ij have degree at most 2n-i-j.
        # Interpolate at 2n+1 nodes, extracting the leading matrix via
        # the forward difference of order 2n divided by (2n)!.
        for r in range(2*n+1):
            A = matrix(k, lambda i, j: r*int(j == i+1)-int(i == j))
            W = matrix(k, lambda i, j: sum(
                comb(2*h-i-j, h-i)*Q(r, 2)**(2*h-i-j)/2
                for h in range(max(i, j), k)))
            AW = mul(A, W)
            check(all(AW[i][j]+AW[j][i] == -int(i == j)
                      for i in range(k) for j in range(k)), "Lyapunov identity")
            R = matrix(k, lambda i, j: r**(j-i) if j >= i else 0)
            AR = mul(A, R)
            check(mul(AR, transpose(AR)) == eye(k), "sensor congruence")
            check(W[n][n] == Q(1, 2) and dot(R[n], R[n]) == 1, "terminal sensor")
            E = mul(AW, transpose(A))
            weight = Q((-1)**r * comb(2*n, r), fac(2*n))
            for i in range(k):
                for j in range(k):
                    leading[i][j] += weight*E[i][j]
        check(leading == matrix(k, lambda i, j: c if i == j == 0 else 0),
              "leading Gramian matrix")
    print("EXACT: Lyapunov, sensor, leading matrix and moments n=1..6 PASS")


def graph():
    # For k=2 put mu=1 and clear denominators with d=2+r.
    # The scaled matrix d^2 (B_x^(-T) B_x^(-1) - x^2 I) at x=1/d
    # has determinant of degree at most six; seven nodes suffice.
    for r in range(7):
        d = 2+r
        a, b = (d-1)**2-1, -r*d*(d-1)
        check(a*(a+(r*d)**2) == b*b and a >= 0, "two-cell cut")
    # Squared two-cell gap identity, degree <=4 in each of a,b,K.
    for a in range(5):
        for b in range(5):
            for K in range(5):
                D, S = (b-a)**2, a+b
                check((D-K*(2*K+S))**2-4*K*K*(K+a)*(K+b)
                      == D*(D-2*S*K-3*K*K), "gap factorization")
    # Exact unsquared samples: K=1, a=p^2-1, b=(p+1)^2-1.
    for p in (1, 2, 5):
        a, b = p*p-1, (p+1)**2-1
        root = ((b-a)**2-a-b)//2
        check(root > 0 and root**2 == a*a-a*b+b*b and b-a == p+(p+1),
              "positive gap roots")

    v, w = [Q(4, 5), Q(3, 5)], [Q(3, 5), Q(4, 5)]
    c = dot(w, v)
    check(dot(v, v) == dot(w, w) == 1 and c == Q(24, 25), "unit pair")
    J = [[-7, Q(7, 3)], [0, -7]]
    B_inv = [[4, -Q(7, 3)], [0, 4]]
    for M, x, y in ((B_inv, v, w), (transpose(B_inv), w, v)):
        check([dot(row, x) for row in M] == [3*z for z in y], "singular pair")
    F = [[-3, 0, 0]] + [[0]+[3*a*b for b in v] for a in w]
    H = [[0, -w[0], -w[1]], [v[0], 0, 0], [v[1], 0, 0]]
    for M, x, s in ((F, v, 3), (H, w, 1)):
        gram = [[s*s, 0, 0]] + [[0]+[s*s*a*b for b in x] for a in x]
        check(mul(transpose(M), M) == gram, "scaled orthogonal projection")
    A = [row[:] for row in F]
    for i in range(2):
        for j in range(2):
            A[i+1][j+1] += J[i][j]
    for u in ([1, 0, 0], [0]+v):
        check([dot(row, u) for row in A] == [-3*z for z in u], "endpoint lines")
    # Use (u,w*y) before rescaling by sqrt(c). Compare both coefficients
    # in delta; the square of the infinitesimal rotation is -c I.
    P = [[1, 0, 0], [0]+w]
    L = [[0, -1], [c, 0]]
    check(mul(P, A) == mul([[-3, 0], [0, -3]], P), "collision")
    check(mul(P, H) == mul(L, P) and mul(L, L) == [[-c, 0], [0, -c]], "quotient")
    delta = Q(1, 10)
    check(3+delta < Q(7, 2) and c*delta**2 == Q(6, 625), "speed and norm bound")
    # Check the squared moduli of the geometric resolvent entries.
    for freq in (Q(1, 8), Q(1), Q(8)):
        d, g = Q(3, 4), Q(7, 3)
        re, im = Q(1), Q(0)
        for j in range(7):
            den = d*d+freq*freq
            re, im = (d*re+freq*im)/den, (d*im-freq*re)/den
            check(re*re+im*im < (g**j/d**(j+1))**2, "frequency domination")
            re, im = g*re, g*im
    print("EXACT: two-cell cut, gap comparison, endpoint and rotation quotient PASS")


def cut_bracket(k, r):
    # For x=p/d use integer leading minors of d^2 times
    # ((1-x)I-rS)^T ((1-x)I-rS) - x^2 I. No rounded pivot signs.
    d = 2**104

    def below(p):
        a = d*(d-2*p)
        b = a+(d*r)**2
        c = (r*d*(d-p))**2
        prev, cur = 1, a
        for _ in range(1, k):
            if cur <= 0:
                return False
            prev, cur = cur, b*cur-c*prev
        return cur > 0

    lo, hi = 0, d
    while hi-lo > 1:
        mid = (lo+hi)//2
        if below(mid):
            lo = mid
        else:
            hi = mid
    check(below(lo) and not below(hi), "exact cut bracket")
    return Q(lo, d), Q(hi, d)


def horizons():
    # At n=32 bound exp(-t/32) by adjacent alternating Taylor sums,
    # then raise positive endpoints to the 32nd power.
    def bounds(t, r):
        z = -Q(t)/32
        check(-1 <= z <= 0, "alternating series domain")
        s = sum(z**j/fac(j) for j in range(18))
        check(s > 0, "positive lower sum")
        return tuple(y**32*(r*t)**32/fac(32) for y in (s, s+z**18/fac(18)))

    eps = Q(1, 10)
    check(bounds(Q(7530007, 10**6), 2)[1] < eps <
          bounds(Q(7530008, 10**6), 2)[0], "increasing branch")
    check(bounds(32, 1)[1] < eps, "below tolerance at peak")
    for k, r in ((1, 4), (2, 0), (2, 8), (7, 0)):
        lo, hi = cut_bracket(k, r)
        check(lo < Q(1, 2+(r if k == 2 else 0)) <= hi, "explicit cuts")
    # In physical units mu=2^32, gamma=2*mu: the cut is near 3/4,
    # not near zero. Check both physical endpoints by rescaling time.
    mu = 2**32
    lo, hi = cut_bracket(33, 2)
    check(Q(74999, 100000) < mu*lo < mu*hi < Q(3, 4), "dimensional cut")
    check(Q(7530008, 10**6)/mu < Q(2, 10**9), "dimensional delay")
    print("EXACT: cut brackets; n=32, eps=0.1: r=1 no crossing,"
          " r=2 7.530007 < mu*tau < 7.530008 PASS")


def gain_diagnostics():
    # Rounded decimal power iteration on B^T B, independent of the minors.
    with localcontext() as ctx:
        ctx.prec = 45
        for k, r in ((1, 4), (2, 0), (2, 8), (3, 2), (5, 3), (7, 5)):
            lo, hi = cut_bracket(k, r)
            q = (lo+hi)/2
            x = Decimal(q.numerator)/Decimal(q.denominator)
            B = matrix(k, lambda i, j: Decimal(r**(j-i))/(1-x)**(j-i+1)
                       if j >= i else Decimal(0))
            G = mul(transpose(B), B)
            w = [Decimal(1)]*k
            for _ in range(40):
                y = [dot(row, w) for row in G]
                length = dot(y, y).sqrt()
                w = [z/length for z in y]
            v = [x*dot(row, w) for row in B]
            tol = Decimal("1e-24")
            check(abs(dot(v, v)-1) < tol and dot(v, w) > 0, "balanced gain")
            check(all(abs(x*dot(row, v)-z) < tol for row, z in zip(transpose(B), w)),
                  "left singular equation")
    print("DIAGNOSTIC: decimal power iteration vs integer cut brackets PASS")


def scale_diagnostics():
    # All comparisons below are floating-point diagnostics, not bounds.
    eps = 0.1

    def root(hi, residual):
        lo = 0.0
        if residual(hi) < 0:
            return float("inf")
        for _ in range(80):
            mid = (hi+lo)/2
            if residual(mid) < 0:
                lo = mid
            else:
                hi = mid
        return hi

    def delay(n, r):
        target = fsum(log(i) for i in range(1, n+1))+log(eps)
        return root(float(n), lambda t: n*log(r*t)-t-target)

    def cut(n, r):
        lo, hi = cut_bracket(n+1, r)
        return float((lo+hi)/2)

    for n in (2, 3, 5):
        r = 1000
        x = cut(n, r)
        ratio = delay(n, r)**n/(x*fac(n)*eps)
        check(abs(ratio-1) < 0.004, "fixed-size delay")
        # Lyapunov recurrence, followed by power iteration.
        W = matrix(n+1, lambda i, j: 0.0)
        for i in range(n, -1, -1):
            for j in range(n, -1, -1):
                W[i][j] = (int(i == j)+(r*W[i+1][j] if i < n else 0)
                           +(r*W[i][j+1] if j < n else 0))/2
        A = matrix(n+1, lambda i, j: r*int(j == i+1)-int(i == j))
        E = mul(mul(A, W), transpose(A))
        v = [1.0]+[0.0]*n
        for _ in range(12):
            y = [dot(row, v) for row in E]
            length = sqrt(dot(y, y))
            v = [z/length for z in y]
        top = dot(v, [dot(row, v) for row in E])
        check(abs(x*x*top/float(coefficient(n))-1) < 0.0001, "Gramian product")
    alpha = root(1.0, lambda a: log(2*a)+1-a)
    check(delay(100, 1) == float("inf"), "non-crossing")
    check(abs(delay(320, 2)/320-alpha) < 0.002, "long-chain crossing")
    for n in (32, 64):
        x = cut(n, 2)
        check(abs(2**n*x-0.75) < 1e-8, "rank-one prefactor")
        N = log(0.75/x)/log(2)
        check(N > 0, "logarithmic length")
        predicted = alpha*N+alpha/(1-alpha)*log(eps*sqrt(2*pi*N))
        check(abs(delay(n, 2)-predicted) < 0.004, "delay from cut")
    print("DIAGNOSTIC: two horizon regimes, delay from cut and Gramian product PASS")


if __name__ == "__main__":
    returns()
    peak()
    gramian()
    graph()
    horizons()
    gain_diagnostics()
    scale_diagnostics()
    print("PASS")
