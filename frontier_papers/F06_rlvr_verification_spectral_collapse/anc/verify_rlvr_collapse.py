#!/usr/bin/env python3
"""Independent finite checks of the three model theorems. Standard library, CPU only."""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "COPYFILE_DISABLE"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import defaultdict
from functools import lru_cache
from math import lcm
from fractions import Fraction as Q
from decimal import Decimal as Dec, localcontext
from inspect import getsource
from unittest.mock import patch
from hashlib import sha256
from itertools import product
import json
from math import (ceil, comb, exp, expm1, floor, fsum, isclose, lgamma, log, log1p,
                  sqrt, acosh, hypot, nextafter, inf)
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "evidence" / "rlvr_certificate.json"
SEED = 180409


def require(ok, tag):
    if not ok:
        raise AssertionError(tag)


def near(x, y, tag="disagreement", tol=2e-10):
    require(isclose(x, y, rel_tol=tol, abs_tol=tol), (tag, x, y))


def kl(x, y):
    return x * log(x/y) + (1-x) * log((1-x)/(1-y))


def success(m, u, v):
    if not m or not u:
        return 0.
    # subtraction-free even when the answer is tiny
    return exp(m * log1p(-v)) * (-expm1(m * log1p(-u/(1-v))))


def loss(m, u, v):
    # Disjoint events: some false acceptance, or no acceptance at all.
    if isinstance(u, Dec):
        return (1-v-u)**m + (1-(1-v)**m)
    return -expm1(m*log1p(-v))+exp(m*log1p(-u-v))


def rational(x):
    return x if isinstance(x,Q) else Q(Dec(str(x)))


def width(M, u, v):
    # First nonpositive forward difference; common denominators cancel.
    D = lcm(u.denominator, v.denominator)
    U, V = int(u*D), int(v*D)
    left, right = 1, M
    while left < right:
        i = (left+right)//2
        if (U+V)*(D-U-V)**i <= V*(D-V)**i:
            right = i
        else:
            left = i+1
    return left


def opt_m(M, u, v):
    if M == 0 or u == 0:
        return 0, 0.
    if v == 0:
        return M, success(M, u, v)
    if isinstance(u, Dec):
        # Float y itself loses the fractional part at the larger scales.
        l0, b = -(1-v).ln(), -(1-u-v).ln()
        r = (b/l0).ln()/(b-l0)
        i = min(M, max(1, floor(r)))
        m = min((i, min(M, i+1)), key=lambda j: (loss(j, u, v), j))
        return m, (1-v)**m-(1-u-v)**m
    # Non-grid experiments: avoid huge integer powers at matched budgets.
    if M > 10000:
        with localcontext() as ctx:
            ctx.prec = max(145, 3*len(str(M))+40)
            m, s = opt_m(M, Dec(str(u)), Dec(str(v)))
            return m, float(s)
    a,b = rational(u), rational(v)
    m = width(M,a,b)
    if a+b > Q(99,100):
        return m, float((1-b)**m-(1-a-b)**m)
    return m, success(m, u, v)


def tail(k, j, p):
    return sum(comb(k, i)*p**i*(1-p)**(k-i) for i in range(j, k+1))


def grid_opt(C, rho, p, e, q):
    # Interpret finite input decimals literally. Accumulate exact binomial
    # numerators; rank by a rational probability before converting to JSON.
    C = rational(C)
    P, E, Q0, price = map(rational, (p, e, q, rho))
    if C < 1+price:
        return [(0., None, None, 0, 0.)]*2
    best = [None, None]
    def consider(idx, k, j, M, u, v):
        m = width(M, u, v)
        def score(i):
            return (1-v)**i - (1-u-v)**i
        exact = score(m)
        require((m == 1 or score(m-1) < exact) and (m == M or score(m+1) <= exact),
                "rational width")
        record = (-exact, k, j, m, m*(1+price*k))
        if best[idx] is None or record < best[idx]:
            best[idx] = record
    for k in range(1, floor((C-1)/price)+1):
        M = floor(C/(1+price*k))
        can_and = best[0] is None or M*Q0*P**k >= -best[0][0]
        can_count = best[1] is None or 1-(1-Q0)**M >= -best[1][0]
        if not can_and and not can_count:
            break
        if can_and:
            consider(0, k, k, M, Q0*P**k, (1-Q0)*E**k)
        if not can_count:
            continue
        u = v = 0
        for j in range(k, 0, -1):
            u += Q0*comb(k,j)*P**j*(1-P)**(k-j)
            v += (1-Q0)*comb(k,j)*E**j*(1-E)**(k-j)
            # Even one false survivor precludes success.
            if best[1] is not None and 1-v < -best[1][0]:
                break
            consider(1, k, j, M, u, v)
    require(best[1][0] <= best[0][0], "nesting")
    return [(float(-z), k, j, m, float(charge)) for z,k,j,m,charge in best]


def fixed():
    cells, brute, maxerr = [], 0, 0.
    for C, rho in [(10, 1), (20, 2), (12, .5)]:
        for p, e, q in [(.8, .2, .1), (.8, .64, .02), (.55, .1, .3)]:
            for k in range(1, int((C-1)/rho)+1):
                M = int(C/(1+rho*k))
                for j in range(1, k+1):
                    u, v = q*tail(k, j, p), (1-q)*tail(k, j, e)
                    m, s = opt_m(M, u, v)
                    # Direct finite enumeration of all feasible widths
                    ref = max((1-v)**i-(1-u-v)**i for i in range(1, M+1))
                    maxerr = max(maxerr, abs(s-ref))
                    near(s, ref)
                    brute += 1
    for p, e, beta, rho in product((.8,), (.2, .55), (.28, .65, 1., 1.2), (.5, 2.)):
        for C in (40, 120, 360):
            q = C**(-beta)
            best = grid_opt(C, rho, p, e, q)
            cells.append(dict(C=C, beta=beta, rho=rho, p=p, e=e, AND=best[0], count=best[1]))
    tie = grid_opt(4, 1, .75, .25, .75)[1]
    require(tie[:4] == (189/256, 1, 1, 2), "lexical tie")
    return dict(tie=tie, width_checks=brute, max_abs_error=maxerr,
                columns=["success", "k", "cut", "m", "serial_charge"], curves=cells)


def depth_checks():
    rows, cross = [], []
    for p, e in [(.8, .2), (.8, .64), (.5, .1)]:
        A, B = log(p/e), log((1-e)/(1-p))
        tau = B/(A+B)
        near(kl(tau, e), kl(tau, p))
        for k in (5, 15, 40, 120):
            j = ceil(k*tau)
            b = tail(k, j, e)
            miss = tail(k, k-j+1, 1-p)
            bound = exp(-k*kl(tau, e))
            require(max(b, miss) <= bound*(1+1e-9), "Chernoff")
            cross.append([p, e, tau, k, b, miss, bound])
    p, e, rho = .75, .25, 1.
    E, P, D = -log(e), -log(p), kl(p, e)
    d = 1-P/E
    for beta in (.35, d, 1.15):
        for L in (10., 20., 40., 80.):
            C, q = exp(L), exp(-beta*L)
            R = q*(C/L)**d
            k0 = ((1-beta)*L-2*log(L))/P if beta < d else (L-log(L))/E
            # Rank only competitive depths. Exact binary rates .75, .25;
            # use 145 digits even for the adjacent-width loss comparison.
            with localcontext() as ctx:
                ctx.prec = 145
                budget = Dec(L).exp()
                prior = (-Dec(str(beta))*Dec(L)).exp()
                best = None
                for k in range(1, ceil(2*L/P)+1):
                    M = floor(budget/(1+k))
                    u = prior*Dec(".75")**k
                    if best and M*u < best[2]:
                        break  # the bound decreases with k
                    v = (1-prior)*Dec(".25")**k
                    m, sc = opt_m(M, u, v)
                    err = loss(m, u, v)
                    if best is None or err < best[0]:
                        best = (err, k, sc, m, u, v, M)
                err, k, sc, m, u, v, M = best
                # Independent discrete-increment oracle (no derivative).
                def inc(i):
                    return (u+v)*(1-u-v)**i-v*(1-v)**i
                require((m == 1 or inc(m-1) > 0) and (m == M or inc(m) <= 0),
                        "decimal width")
                require(budget*prior*Dec(".75")**(ceil(2*L/P)+1) < sc, "AND tail bound")
                s, err = float(sc), float(err)
                require(err > 0 and s > 0, "loss and success retained")
                rows.append(dict(beta=beta, L=L, center=k0, k=k, m=m, R=R, s=s, loss=err,
                                 saturated=s == 1., scaled=err/(L/R)**(E/P) if beta < d else s/R))
    # Larger scales: evaluate feasible designs, not claims of global optima.
    designs = []
    for L in (12., 16., 20., 24.):
        C, beta = exp(L), .55
        for goal, exponent in (("target", beta*L), ("max_success", sqrt(D*C*C**(-beta)/rho)),
                               ("thin", L)):
            q = C**(-1.1 if goal == "thin" else -beta)
            # Same asymptotic construction, smaller finite cutoff displacement.
            t = p-.22*exponent**(-.25)
            buffer = 0. if goal == "max_success" else 2*log(exponent)
            k = ceil((exponent+buffer)/kl(t, e))
            j, M = ceil(k*t), floor(C/(1+rho*k))
            if goal == "target":
                M = ceil((2+1/exponent)/q)
            u, v = q*tail(k, j, p), (1-q)*tail(k, j, e)
            s, err = success(M, u, v), loss(M, u, v)
            near(s+err, 1)
            require(0 < M and M*(1+rho*k) <= C and err > 0, "feasible design")
            require(M*v <= M*(1-q)*exp(-exponent-buffer)*(1+1e-9), "false load")
            designs.append(dict(L=L, q=q, goal=goal, k=k, cutoff=j, m=M, cost=M*(1+rho*k),
                                success=s, loss=err, log_loss=-log(err), scale=exponent/D,
                                saturated=s == 1., buffer=buffer, F=M*v, U=M*u, threshold=t))
    return dict(chernoff_columns="p e tau k false miss bound", chernoff=cross,
                AND_orders=rows, fraction_designs=designs)


@lru_cache(maxsize=512)
def exp_box(x, digits):
    # Exact rational enclosure: Decimal.exp is correctly rounded.
    with localcontext() as ctx:
        ctx.prec = digits
        t = Dec(x.numerator)/Dec(x.denominator)
        return Q(t.next_minus().exp().next_minus()), Q(t.next_plus().exp().next_plus())


def boundary(a, upper, exact):
    if exact is not None:
        return Q(exact)
    # A float equal to the correctly rounded log of a small integer
    # denotes that LR (or its reciprocal). Otherwise use its binary value.
    if isinstance(a,float) and 0 < a < 30:
        k = round(exp(a))
        with localcontext() as ctx:
            ctx.prec = 75
            if float(Dec(k).ln()) == a:
                return Q(k) if upper else Q(1,k)
    return (Q(a) if upper else -Q(a),)


def above(lr, edge, upper):
    if isinstance(edge,Q):
        return lr >= edge if upper else lr <= edge
    x, = edge
    if not x:
        return lr >= 1 if upper else lr <= 1
    for digits in (40,80,160,320,640):
        lo, hi = exp_box(x,digits)
        if lr > hi:
            return upper
        if lr < lo:
            return not upper
    raise ArithmeticError("unresolved likelihood comparison; supply exact LR")


def tree(prob, p, e, A, B, K, *, upper_lr=None, lower_lr=None):
    # LR is a function of the counts alone, never of summation order.
    P,E = map(rational,(p,e))
    pos, neg = P/E, (1-P)/(1-E)
    up = boundary(A,True,upper_lr)
    low = boundary(B,False,lower_lr)
    live = {0: (1., Q(1))}
    out = [[0., 0.] for _ in range(K+1)]
    for t in range(1, K+1):
        nxt = {}
        for j, (mass, lr) in live.items():
            for h, z, mult in ((j+1, prob, pos), (j, 1-prob, neg)):
                x = lr*mult
                if above(x,up,True):
                    out[t][1] += z*mass
                elif above(x,low,False) or t == K:
                    out[t][0] += z*mass
                else:
                    prev = nxt.get(h,(0., x))
                    require(x == prev[1], "LR recombination")
                    nxt[h] = (prev[0]+z*mass, x)
        live = nxt
    near(fsum(sum(x) for x in out), 1)
    return out


def stats(law):
    return fsum(t*sum(x) for t, x in enumerate(law)), fsum(x[1] for x in law)


def hard_archive(l0, l1, q, m, N):
    # Coefficients for rejected-only / no-bad paths. N is a hard call cap.
    result = []
    for allowed in (0, 1):
        g = [(1-q)*r+q*(s+allowed*t) for (r, _), (s, t) in zip(l0, l1)]
        state = {0: 1.}
        for _ in range(m):
            tmp = defaultdict(float)
            for i, z in state.items():
                for t, val in enumerate(g):
                    if val and i+t <= N:
                        tmp[i+t] += z*val
            state = tmp
        result.append(fsum(state.values()))
    return result[1]-result[0]


def wald(p, e, A, B):
    return (B+log((1-e)/(1-p)))/kl(e,p), (A+log(p/e))/kl(p,e)


def overflow_bound(m, N, K, mean, longest):
    """Log Hoeffding bound. None + underflow is not a zero probability."""
    require(m >= 1 and K >= 2 and 1 <= longest <= K, "cap domain")
    if N >= m*longest:
        return dict(overflow_upper=0., log_overflow_upper=None, underflow=False,
                    impossible=True, support_max=m*longest)
    # Exact exponent arithmetic for the supplied rational mean. Round up
    # one ulp on conversion and exponentiation (display, not interval math).
    excess = max(Q(0), N-m*Q(mean))
    value = -2*excess**2/(m*(K-1)**2)
    ell = min(0., nextafter(float(value), inf))
    upper = exp(ell)
    return dict(overflow_upper=min(1., nextafter(upper, inf)) if upper else None,
                log_overflow_upper=ell, underflow=not upper,
                impossible=False, support_max=m*longest)


def curve_oracle(p, e, delta, C, K, laws):
    # Count surviving words using rational likelihoods instead of log DP.
    # exp(A)=C^(9/5); exp(-B)=delta. Each prefix contributes one call.
    P, E, low = map(lambda x: Q(str(x)), (p, e, delta))
    live = {0: 1}
    means = [Q(0), Q(0)]
    for t in range(K):
        if not live:
            break
        nxt = defaultdict(int)
        for j, count in live.items():
            for i, r in enumerate((E, P)):
                means[i] += count*r**j*(1-r)**(t-j)
            for h in (j, j+1):
                lr = (P/E)**h*((1-P)/(1-E))**(t+1-h)
                if low < lr and lr**5 < C**9:
                    nxt[h] += count
        live = nxt
    for law, ref in zip(laws, means):
        near(stats(law)[0], float(ref), "survival sum")
    # Bracket C^(-13/20) by rationals on a 25-place decimal grid.
    den = 10**25
    x = floor(Dec(den)*Dec(C)**Dec("-.65"))
    require(x**20*C**13 <= den**20 <= (x+1)**20*C**13, "prior bracket")
    return max(means[0]+(means[1]-means[0])*Q(i,den) for i in (x, x+1))


def check_overruns(rows):
    expected = {(52,427544,177800):-2106.462140, (60,49353360,17744400):-157160.396311,
                (268,207731356,22488300):-8143.834024,
                (150,115900800,22732800):-26232.947313}
    found = set()
    for row in rows:
        K, m, N = row["K"], row["m"], row["N"]
        # A pass at nonpositive log odds and a failure otherwise keeps a
        # strictly interior path. Repeating this word realizes the maximum.
        p, e = row["p"], row["e"]
        x = 0.
        for _ in range(K):
            x += log(p/e) if x <= 0 else log((1-p)/(1-e))
            require(log(row["delta"]) < x < row["A"], "duration witness")
        require(row["support_max"] == m*K and row["impossible"] == (N >= m*K),
                "support split")
        key = K, m*K, N
        upper, ell = row["overflow_upper"], row["log_overflow_upper"]
        if N >= m*K:
            require(upper == 0 and ell is None and not row["underflow"], "impossible")
        else:
            require(ell is not None and ell <= 0 and
                    ((upper is None and row["underflow"] and exp(ell) == 0) or
                     (upper is not None and 0 < upper <= 1 and not row["underflow"])),
                    "possible overrun")
            if row["underflow"]:
                require(key in expected and abs(ell-expected[key]) < 1e-6, "log regression")
                found.add(key)
    require(found == set(expected), "four underflows")


def matched():
    # Same clean-archive guarantee 0.80. Conservative cap for sequential times.
    p, e = .75, .25
    rows = []
    def first(u, v, q, level):
        hi, s = opt_m(ceil(10/q), u, v)
        require(s >= level, "attainable matched design")
        lo = 0
        while hi-lo > 1:
            mid = (lo+hi)//2
            if success(mid, u, v) >= level:
                hi = mid
            else:
                lo = mid
        require(success(lo, u, v) < level <= success(hi, u, v), "minimal matched width")
        return hi
    for q in (.01, .001, .0001, .000001):
        T = -log(q)
        A = T+2*log(T)
        tau = p-.2*T**(-.25)
        k = ceil(A/kl(tau, e))
        j = ceil(tau*k)
        u, v = q*tail(k, j, p), (1-q)*tail(k, j, e)
        m = first(u, v, q, .8)
        K = ceil(3*A/kl(p, e))
        (c0, f), (c1, a) = [stats(tree(x, p, e, A, 2., K)) for x in (e, p)]
        b = first(q*a, (1-q)*f, q, .805)
        expected = b*((1-q)*c0+q*c1)
        cap = min(b*K, ceil(expected+(K-1)*sqrt(b*log(200)/2)))
        risk = overflow_bound(b, cap, K, expected/b, K)["overflow_upper"]
        lower = success(b, q*a, (1-q)*f)-risk
        require(lower >= .8, "matched cap")
        for rho in (.0001, .1, 1., 10.):
            rows.append(dict(q=q, rho=rho, fixed_m=m, k=k, j=j, fixed_success=success(m,u,v),
                             sprt_m=b, sprt_K=K, sprt_expected_calls=expected, sprt_cap=cap, overrun_risk=risk,
                             sprt_success_lower=lower, fixed_calls=m*k, fixed_charge=m*(1+rho*k),
                             sprt_charge_cap=b+rho*cap, ratio=m*(1+rho*k)/(b+rho*cap)))
    return rows


def power_bound(p, e, A, B, K):
    width = log(p/e)+log((1-e)/(1-p))
    timeout = exp(-2*max(0., K*kl(p,e)-A)**2/(K*width**2))
    return exp(-B)+timeout


def sequential():
    rows, hard = [], []
    for p, e, delta in [(.8, .2, .1), (.75, .45, .2), (.7, .3, .05)]:
        d0, d1 = kl(e, p), kl(p, e)
        b, z, w = -log(delta), log(p/e), log((1-e)/(1-p))
        for C in (100, 10000, 1000000):
            q, A = C**(-.65), 1.8*log(C)
            K = ceil(max(2*A/d1, 2*(w+z)**2/d1**2 * log(1/delta)))
            l0, l1 = [tree(prob, p, e, A, b, K) for prob in (e, p)]
            (c0, f), (c1, a) = stats(l0), stats(l1)
            require(f <= exp(-A)*(1+1e-10) and 1-a <= power_bound(p,e,A,b,K)+1e-12,
                    "SPRT exits")
            b0, b1 = wald(p,e,A,b)
            require(c0 <= b0 and c1 <= b1, "Wald overshoots")
            ceiling_mean = curve_oracle(p,e,delta,C,K,(l0,l1))
            k = ceil(log(q**-1)/d1)
            for rho in (.01, 1., 10.):
                avg = c0*(1-q)+q*c1
                m = floor(.85*C/(1+rho*avg))
                if not m:
                    continue
                N = floor((C-m)/rho)
                longest = max(i for i, pair in enumerate(l0) if sum(pair))
                overflow = overflow_bound(m, N, K, ceiling_mean, longest)
                rows.append(dict(p=p, e=e, delta=delta, C=C, rho=rho, q=q, A=A, K=K,
                                 false=f, power=a, calls0=c0, bound0=b0,
                                 calls1=c1, bound1=b1, mean_multiplier=1+rho*avg,
                                 nominal_depth=k, nominal_ratio=(1+rho*k)/(1+rho*avg),
                                 m=m, N=N, uncapped=success(m, q*a, (1-q)*f),
                                 **overflow))
    check_overruns(rows)
    p, e, q, A, B, K = .75, .25, .1, 2.7, 1.3, 9
    l0, l1 = [tree(x, p, e, A, B, K) for x in (e, p)]
    (c0, f), (c1, a) = stats(l0), stats(l1)
    for m in (1, 4, 10):
        for N in (m, 3*m, 5*m, K*m):
            s = hard_archive(l0, l1, q, m, N)
            full = success(m, q*a, (1-q)*f)
            mu = m*((1-q)*c0+q*c1)
            bound = overflow_bound(m, N, K, mu/m, K)["overflow_upper"]
            require(full-bound-1e-12 <= s <= full+1e-12, "hard cap")
            if N == K*m:
                near(s, full)
            hard.append([m, N, s, full, bound])
    # Rational path enumeration, independent of the stopping DP.
    for prob, law in ((Q(1, 4), l0), (Q(3, 4), l1)):
        ref = [[Q(0), Q(0)] for _ in law]
        for word in product((0, 1), repeat=K):
            mass = prob**sum(word)*(1-prob)**(K-sum(word))
            x = 0
            for t, bit in enumerate(word, 1):
                x += 2*bit-1
                if x >= 3 or x <= -2 or t == K:
                    ref[t][int(x >= 3)] += mass
                    break
        for a0, a1 in zip(law, ref):
            for x, y in zip(a0, a1):
                near(x, float(y))
    # First-accept extension: exact finite-budget renewal DP with a per-item timeout.
    stop = []
    for C in (100, 400, 1600, 6400):
        q = C**(-.5)
        A, B = log(C)+.04*C*q, 1.7
        K = ceil(4*A/kl(p, e))
        l0, l1 = [tree(x, p, e, A, B, K) for x in (e, p)]
        dp = [0.]*(C+1)
        for c in range(2, C+1):
            dp[c] = fsum(q*l1[t][1]+((1-q)*l0[t][0]+q*l1[t][0])*dp[c-1-t]
                         for t in range(1, min(K, c-1)+1))
        require(0 < dp[C] <= 1-(1-q)**C+1e-12, "renewal generation ceiling")
        stop.append([C, q, K, dp[C], -log1p(-dp[C])/(C*q)])
    reliable = []
    for C, beta in product((10000, 1000000), (.3, .5, .7)):
        q = C**(-beta)
        R = min(C*q, sqrt(C))
        A, B = .1*R+2*log(C), log(10)
        D = kl(p, e)
        K = ceil(3*A/D)
        l0, l1 = [tree(x, p, e, A, B, K) for x in (e, p)]
        (c0, f), (c1, a) = stats(l0), stats(l1)
        mu = 1+(1-q)*c0+q*c1
        m = floor(min(.1*R/q, C/(2*mu)))
        cap = exp(-(1-(exp(1)-1)/2)*C/(1+K))
        upper = m*(1-q)*f+exp(-q*a*m)+cap
        reliable.append(dict(C=C, beta=beta, R=R, K=K, m=m, mean_charge=m*mu,
                             upper=upper, log_bound_over_R=-log(upper)/R))
    return dict(curves=rows, high_reliability=reliable, capped_columns="m N success uncapped overflow_upper", capped=hard,
                renewal_columns="C q K success normalized_log_loss", renewal=stop)


def soft(base, logits):
    mx = max(logits)
    r = [b*exp(x-mx) for b, x in zip(base, logits)]
    return tuple(x/sum(r) for x in r)


def update(base, state, p, eta, lam):
    return soft(base, [(log(z/b)+eta*v)/(1+lam) for z, b, v in zip(state, base, p)])


def proxy(state, p):
    return sum(x*y for x, y in zip(state, p))


def distance(state, p):
    _, w, h = state
    V, W, H = p
    return log((V-W)*w/((H-V)*h))/(H-W)


def recover(m, m2, p):
    V, W, H = p
    # Moments of conditional pass rate: two independent calls, no type labels.
    def weight(i, j, k):
        return (m2-(j+k)*m+j*k)/((i-j)*(i-k))
    return weight(V, W, H), weight(W, V, H), weight(H, V, W)


def turn_test():
    rows = []
    for p, base, eta, lam in product(
            [(.5, 0., .8), (.7, .15, .9), (.6, .1, .65)],
            [(.4, .59, .01), (.3, .5, .2), (.4, .01, .59)],
            [.3, 1., 2.], [0., .04, .25, 1.]):
        V, W, H = p
        xcrit = distance(base, p)
        xend = eta/lam if lam else float("inf")
        state = base
        first, first_drop = None, None
        for t in range(140):
            x = eta*t if lam == 0 else eta*(-expm1(-t*log1p(lam)))/lam
            d = (eta-lam*x)/(1+lam)
            exact = soft(base, [x*v for v in p])
            for a, b in zip(exact, state):
                near(a, b, "KL trajectory")
            nxt = update(base, state, p, eta, lam)
            proxy_delta = proxy(nxt, p)-proxy(state, p)
            require(proxy_delta > -1e-13, "mean reward")
            if d > 1e-12:
                cut = log(base[1]*(-expm1(-(V-W)*d))/(base[2]*expm1((H-V)*d)))/(H-W)
                if abs(state[0]-nxt[0]) > 1e-12:
                    require((x > cut) == (state[0] > nxt[0]), "turn sign")
                if x > cut and first is None:
                    first = t
                if state[0]-nxt[0] > 1e-12 and first_drop is None:
                    first_drop = t
            state = nxt
        if xcrit >= xend:
            require(first_drop is None, "no reversal")
        else:
            if xcrit <= 0:
                J = 0
            elif lam == 0:
                J = ceil(xcrit/eta)
            else:
                J = ceil(-log1p(-lam*xcrit/eta)/log1p(lam))
            require(first == first_drop and first in (max(0, J-1), J), "peak bracket")
        rows.append([p, base, eta, lam, xcrit, first_drop])
    # Equal successive u: exp(b d)=2, w/h=2, b=g. Exact, not tolerance-based.
    u, w, h = Q(1, 4), Q(1, 2), Q(1, 4)
    tie = [u/(u+w*Q(1, 2)**i+h*2**i) for i in range(3)]
    require(tie[0] == tie[1] > tie[2], "plateau")
    return dict(grid_columns="p[V,W,H] base eta lambda xcrit first_strict_drop",
                grid=rows, finite=sum(r[-1] is not None for r in rows),
                plateau=list(map(str, tie)))


def schedules():
    base = (.4, .59, .01)
    p = (.55, 0., .8)
    rows = []
    for name in ("anchored", "large_batches", "hardened", "summable_leak",
                 "finite_gain", "oscillate"):
        state, X, Y, energy = base, 0., 0., 0.
        samples = []
        for t in range(1, 4097):
            lam = .5 if name == "anchored" else 0.
            n = (1+t)**2 if name in ("large_batches", "finite_gain") else 8
            a = 1/(1+lam)
            step = a*a/n
            eta = a/n if name == "finite_gain" else .1
            ph = {"hardened": .3, "summable_leak": .55+.2/t**2,
                  "oscillate": .55+(-1)**t*.2}.get(name, p[2])
            rates = (p[0], p[1], ph)
            X = a*(X+eta*(p[0]-p[1]))
            Y = a*(Y+eta*(ph-p[0]))
            energy += step
            state = update(base, state, rates, eta, lam)
            for z, z0 in zip(state, soft(base, (0, -X, Y))):
                near(z, z0, "discounted score")
            if t in (16, 128, 1024, 4096):
                samples.append([t, energy, X, Y, *state])
        rows.append(dict(case=name, path=samples))
    return dict(columns="t energy X Y u w h", rows=rows)


def priced_training():
    # Expected round budgets. The same OR event can be decided at first success.
    raw = (.5, .25, .75)
    base = (.4, .59, .01)
    state, A, B, Hfull, Hfast = base, 0., 0., 0., 0.
    rows = []
    for t in range(1, 4097):
        k = ceil(log(t+1))
        eff = tuple(1-(1-p)**k for p in raw)
        for p, y in zip(raw, eff):
            near(tail(k, 1, p), y)
            near(sum((1-p)**j for j in range(k)), y/p)
        Z = proxy(state, eff)
        price = 1+proxy(state, [y/p for y, p in zip(eff, raw)])
        budget = 128*(t+1)*log(t+1)**2
        full, fast = [floor(budget*Z/c) for c in (1+k, price)]
        require(2 <= full <= fast and fast*price/Z <= budget+1e-6, "quota")
        Hfull += 1/full
        Hfast += 1/fast
        A += eff[0]-eff[1]
        B += eff[2]-eff[0]
        state = update(base, state, eff, 1., 0.)
        require(min(state) > 1e-270, "avoid subnormal odds in quota grid")
        for x, y in zip(state, soft(base, (0., -A, B))):
            near(x, y, "OR clock")
        if t in (2, 8, 32, 128, 512, 2048, 4096):
            rows.append([t, k, Z, price, full, fast, Hfull, Hfast, A, B, *state])
    require(Hfull > Hfast and state[2] > .99, "ordered energy and selection")
    return dict(columns="t k Z early_price full_n early_n full_H early_H X Y u w h", rows=rows)


def speed(gap):
    return .25+.75*gap/(1+gap)


def matrix_gap(S):
    xx, xy, yy = S
    top = (xx+yy+hypot(xx-yy, 2*xy))/2
    return 2*log(top)-log(xx*yy-xy**2)


def damped(S, rows, a):
    n = len(rows)
    empirical = [fsum(z[i]*z[j] for z in rows)/n for i,j in ((0,0),(0,1),(1,1))]
    return tuple((1-a)*x+a*y for x,y in zip(S,empirical))


def feedback_step(S, state, rates, gamma):
    n = 2+floor(32*proxy(state, rates))
    lam = gamma/n
    a = 1/(1+lam)
    eta = a*speed(matrix_gap(S))/n
    return n, lam, a, eta, a*a/n


def coupled():
    """T2c: actual sampled covariance drives the next previsible controls."""
    rng = Random(SEED+2)
    base, rates = (.4,.59,.01), (.55,0.,.8)
    paths, steps, results = 16, 48, []
    for gamma in (.05, 2.):
        quotas, forces, samples = set(), [], []
        errors, changes, last = [], 0, []
        for path in range(paths):
            state, S = base, (1.,0.,1.)
            energy, x, weights = 0., 0., []
            for t in range(1, steps+1):
                n, lam, a, eta, d = feedback_step(S, state, rates, gamma)
                require(n == 2+floor(32*(.55*state[0]+.8*state[2])), "policy quota")
                require(0 < a < 1 and lam > 0, "strict damping")
                near(d, 1/(n*(1+lam)**2), "energy weight")
                near((1-a)/d, gamma*(1+gamma/n), "refresh ratio")
                xx, xy, yy = S
                det = xx*yy-xy**2
                require(xx > 0 and det > 0, "positive definite")
                gap = 2*acosh(max(1., (xx+yy)/(2*sqrt(det))))
                f = 1-.75/(1+gap)
                near(eta, f/((1+lam)*n), "lagged speed", 2e-9)
                quotas.add(n)
                forces.append(f)
                # Fresh raw N(0,S) rows by the pre-round Cholesky factor.
                rows = []
                for _ in range(n):
                    z, w = rng.gauss(0,1), rng.gauss(0,1)
                    rows.append((sqrt(xx)*z, (xy*z+sqrt(det)*w)/sqrt(xx)))
                new = damped(S, rows, a)
                for i,j,old,obs in zip((0,0,1),(0,1,1),S,new):
                    ref = old + fsum(u[i]*u[j]-old for u in rows)/(n+gamma)
                    near(obs, ref, "damped covariance")
                # Compare with explicit discounted product and both log odds.
                energy += d
                weights.append((d*f, a))
                total, prod = 0., 1.
                for term, discount in reversed(weights):
                    total += term*prod
                    prod *= discount
                prev, x = x, a*x+d*speed(matrix_gap(S))
                changes += x < prev
                near(x, total, "feedback series", 2e-9)
                state = update(base, state, rates, eta, lam)
                for j in (1,2):
                    err = abs(log(state[j]*base[0]/(state[0]*base[j]))-
                              total*(rates[j]-rates[0]))
                    errors.append(err)
                    require(err < 2e-8, "coupled odds")
                S = new
                if path == 0 and t in (1,8,24,48):
                    samples.append([t,n,lam,a,gap,f,d,eta,energy,x,*state,*S])
            last.append(x)
        require(len(quotas) > 1 and max(forces)-min(forces) > .1 and
                max(last) > min(last), "feedback variation")
        results.append(dict(case="feedback_low" if gamma < 1 else "feedback_high",
                            gamma=gamma, path_count=paths, steps=steps, quotas=sorted(quotas),
                            force_range=[min(forces),max(forces)], decreases=changes,
                            max_abs_odds_error=max(errors), example=samples))
    return dict(columns="t n lambda a gap_prev F d eta energy x u w h S11 S12 S22", rows=results)


def psi(n, t):
    return lgamma(n/2+t)+lgamma((n-1)/2-t)-lgamma(n/2)-lgamma((n-1)/2)


def lead(gap, Rlo, Rhi, n, delta, theta):
    # Constant future n; None on the left/right means -/+ infinity.
    if Rhi is not None and Rhi <= 0:
        return 0, 0
    c = log(3/delta)/theta
    down, up = -psi(n, -theta)/theta, psi(n, theta)/theta
    def hit(residual, upper_band):
        # f0/n > 0, so every finite positive target is reached.
        j, progress = 0, 0.
        while progress < residual:
            y = gap
            if j:
                y = gap+log(4)+j*up+c if upper_band else max(0., gap+j*down-c)
            progress += speed(y)/n
            j += 1
        return j
    lower = 0 if Rlo is None else max(0, hit(Rlo, True)-1)
    return lower, None if Rhi is None else hit(Rhi, False)


def log_box(q, digits=70):
    # Enclose a rational logarithm by monotonicity and one outward ulp
    # on BOTH division and correctly rounded transcendental evaluation.
    with localcontext() as ctx:
        ctx.prec = digits
        x = Dec(q.numerator)/Dec(q.denominator)
        return Q(x.next_minus().ln().next_minus()), Q(x.next_plus().ln().next_plus())


@lru_cache(maxsize=4096)
def threshold_box(v, p):
    V,W,H = map(Q,p)
    b,g = V-W,H-V
    if b == g:
        return v/2, v/2
    for digits in (60,120,240,480):
        al,ah = exp_box(g*v,digits)
        cl,ch = exp_box(-b*v,digits)
        if al > 1 and ch < 1:
            lo = log_box(b*(al-1)/(g*(1-cl)),digits)[0]
            hi = log_box(b*(ah-1)/(g*(1-ch)),digits)[1]
            return max(Q(0),lo/(b+g)), min(v,hi/(b+g))
    return Q(0),v


def threshold(d, p):
    lo,hi = threshold_box(Q(d), tuple(p))
    return float((lo+hi)/2)


def deterministic(gap, R, p, n):
    # Binary inputs interpreted exactly, including current speed.
    G,R = Q(gap),Q(R)
    d = (1+4*G)/(4*(1+G)*n)
    low,high = threshold_box(d,tuple(p))
    if R < low:
        return 0,0
    def endpoint(v, side):
        r = threshold_box(v,tuple(p))[side]
        return 1+max(0, floor((R-d-r)/v)+1)
    # An unresolved comparison must include both possible endpoints.
    return (0 if R < high else endpoint(Q(1,n),1)), endpoint(Q(1,4*n),0)


def radius_box(N, eps, factor):
    a,b = log_box(Q(factor)/rational(eps))
    with localcontext() as ctx:
        ctx.prec = 60
        lo = Dec(a.numerator)/Dec(2*N*a.denominator)
        hi = Dec(b.numerator)/Dec(2*N*b.denominator)
        return Q(lo.next_minus().sqrt().next_minus()), Q(hi.next_plus().sqrt().next_plus())


def feasible(p, center, rad):
    # Clip the triangle in moment space, with rational affine cuts.
    poly = [(r,r*r) for r in p]
    for i, m in enumerate(center):
        for sign in (-1,1):
            clipped = []
            for x,y in zip(poly,poly[1:]+poly[:1]):
                a,b = rad-sign*(x[i]-m),rad-sign*(y[i]-m)
                if a >= 0:
                    clipped.append(x)
                if (a >= 0) != (b >= 0):
                    t = a/(a-b)
                    clipped.append(tuple(u+t*(v-u) for u,v in zip(x,y)))
            poly = clipped
    # The vertex average is interior iff no barycentric coordinate
    # vanishes identically on the nonempty intersection.
    if not poly:
        return False
    x,y = (sum(row)/len(poly) for row in zip(*poly))
    return min(recover(x,y,p)) > 0


def residual(w,h,p,side):
    V,W,H = p
    r = log_box((V-W)*w/((H-V)*h))[side]/(H-W)
    return nextafter(float(r), inf if side else -inf)


def rectangle(first, both, N, eps, p, gap, n, delta, theta):
    inner, radius = radius_box(N,eps,4)
    data = dict(N=N, epsilon=eps, first=first, both=both, radius=float(radius),
                abstain=True, R=None, clipped_remaining=None, status="precision-unresolved")
    p = tuple(map(Q,p))
    center = Q(first,N),Q(both,N)
    if not feasible(p,center,radius):
        data["status"] = "infeasible"
        return data
    if not feasible(p,center,inner):
        return data
    # Retain the conservative marginal rectangle, not the tight projection.
    corners = [recover(center[0]+i*radius, center[1]+j*radius, p)
               for i,j in ((-1,-1),(-1,1),(1,1),(1,-1))]
    limits = {}
    for k, key in enumerate(("u","w","h")):
        left = max(Q(0), min(row[k] for row in corners))
        right = min(Q(1), max(row[k] for row in corners))
        limits[key] = (left,right)
        data[key] = [max(0.,nextafter(float(left),-inf)), min(1.,nextafter(float(right),inf))]
    w0,w1 = limits["w"]
    h0,h1 = limits["h"]
    lo = residual(w0,h1,p,0) if w0 > 0 else None
    hi = residual(w1,h0,p,1) if h0 > 0 else None
    data.update(abstain=False, status="feasible", R=[lo,hi],
                clipped_remaining=lead(gap,lo,hi,n,delta,theta))
    return data


def single(first,N,eps,p):
    V,W,H = map(Q,p)
    U = Q(first,N)+radius_box(N,eps,1)[1]
    if U >= V:
        return None
    if U <= W:
        return None
    return residual(H-U,U-W,(V,W,H),0)


def prefix_report(first,both,k,p,eps,gap,n,delta,theta):
    pair = rectangle(first,both,k,eps,p,gap,n,delta,theta)
    lo = None if pair["abstain"] else pair["R"][0]
    return single(first,k,eps,p),lo,pair


def blind_monitor(rng=None, state=(.4,.5,.1), p=(.5,0.,.75), gap=1.5, n=8,
                  delta=.05, theta=.25, N=30000, eps=.01, prefixes=None):
    rng = Random(SEED+1) if rng is None else rng
    m1 = m2 = 0
    for k in range(1,N+1):
        z = rng.random()
        r = p[0] if z < state[0] else p[1] if z < state[0]+state[1] else p[2]
        one, two = rng.random() < r, rng.random() < r
        m1 += one
        m2 += one and two
        if prefixes is not None and k in (250,500,1000,15000,30000):
            prefixes[k] = prefix_report(m1,m2,k,p,eps,gap,n,delta,theta)
    if prefixes is not None:
        return prefixes[N][2]
    return rectangle(m1,m2,N,eps,p,gap,n,delta,theta)


def paired_gap(gap, A, B, Z):
    tr = (exp(gap/2)*A+exp(-gap/2)*(B+Z*Z))/sqrt(A*B)
    return 2*acosh(max(1., tr/2))


def spectral():
    rng, audit_rng = Random(SEED), Random(SEED+3)
    finite = dict(proposals_per_alarm=30000, epsilon=.01, calls=0, two_sided=0,
                  two_sided_covered=0, one_sided=0, one_sided_advance=0,
                  abstentions=0, vacuous=0, residual_misses=0, lead_misses=0, positive=0)
    pareto = defaultdict(list)
    band_exits = 0
    intervals = []
    n, theta, delta, paths = 8, .25, .05, 512
    p = (.5, 0., .75)
    h = .6/(1+.5*exp(.75*6))
    base = (.4, .6-h, h)
    near(distance(base, p), 6.)
    alarms, violations, positive, before, simultaneous = [], 0, 0, 0, 0
    hit_times, turns, terminal = [], [], []
    for i in range(paths):
        gap, x, state = 0., 0., base
        alarm = turn = None
        for t in range(224):
            if alarm is None and gap >= 1.5:
                m1 = proxy(state, p)
                m2 = proxy(state, [z*z for z in p])
                rec = recover(m1, m2, p)
                for a, b in zip(rec, state):
                    near(a, b, "unlabelled inversion")
                R = distance(rec, p)
                near(R, 6-x)
                low, high = lead(gap, R, R, n, delta, theta)
                early, late = deterministic(gap, R, p, n)
                alarm = (t, gap, t/n, R, low, high)
                prefixes = {}
                sample = blind_monitor(audit_rng, state, p, gap, n, delta, theta,
                                       finite["proposals_per_alarm"], finite["epsilon"],prefixes)
                finite["calls"] += 2*sample["N"]
            eta = speed(gap)/n
            nxt = update(base, state, p, eta, 0.)
            if turn is None and nxt[0] < state[0]:
                turn = t
            x += eta
            near(nxt[0], soft(base, [x*z for z in p])[0])
            state = nxt
            # Wishart via Bartlett in the current eigenbasis, trace/det update.
            A = rng.gammavariate(n/2, 2.)
            B = rng.gammavariate((n-1)/2, 2.)
            Z = rng.gauss(0, 1)
            gap = paired_gap(gap, A, B, Z)
            if alarm is not None:
                t0,g0 = alarm[:2]
                if t == t0:
                    exited = False
                j = t+1-t0
                c = log(3/delta)/theta
                exited |= not (max(0.,g0-j*psi(n,-theta)/theta-c) <= gap <=
                               g0+log(4)+j*psi(n,theta)/theta+c)
        require(turn is not None, "eventual crossing")
        turns.append(turn)
        terminal.append(gap)
        if alarm is not None:
            t, g, H, R, low, high = alarm
            hit_times.append(t)
            positive += low > 0
            before += t < turn
            simultaneous += t == turn
            truth = max(0, turn-t)
            violations += not (low <= truth <= high)
            band_exits += exited
            for k,(single_lo,pair_lo,report) in prefixes.items():
                # Equal audit risk and identical deterministic conversion.
                for mode,calls,left in (("single",k,single_lo),("pair",2*k,pair_lo)):
                    lb = max(0,ceil(n*left)-1) if left is not None else 0
                    pareto[mode,calls].append((lb,lb>truth,left is not None and left>R,
                                              mode=="pair" and report["abstain"]))
            pareto["pair+band",2*sample["N"]].append(
                (0 if sample["abstain"] else sample["clipped_remaining"][0],
                 not sample["abstain"] and sample["clipped_remaining"][0]>truth,
                 pair_lo is not None and pair_lo>R,sample["abstain"]))
            require(early <= truth <= late, "deterministic comparator")
            intervals.append(((early,late), (low,high), (max(low,early),min(high,late)), truth))
            if sample["abstain"]:
                finite["abstentions"] += 1
            else:
                left, right = sample["R"]
                finite["residual_misses"] += not ((left is None or left <= R) and
                                                   (right is None or right >= R))
                lb, ub = sample["clipped_remaining"]
                ok = lb <= truth and (ub is None or truth <= ub)
                finite["lead_misses"] += not ok
                finite["positive"] += lb > 0
                if ub is not None:
                    finite["two_sided"] += 1
                    finite["two_sided_covered"] += ok
                elif lb > 0:
                    finite["one_sided"] += 1
                    finite["one_sided_advance"] += truth >= lb
                else:
                    finite["vacuous"] += 1
            if i < 8:
                alarms.append([*alarm, turn-t])
    require(sum(finite[k] for k in ("two_sided","one_sided","abstentions","vacuous"))
            == len(intervals), "audit denominator")
    table = []
    for (mode,calls),rows in sorted(pareto.items()):
        lbs,misses,bad,abstain = zip(*rows)
        table.append(dict(mode=mode,calls=calls,paths=len(rows),min=min(lbs),max=max(lbs),
                          mean=sum(lbs)/len(rows),positive=sum(x>0 for x in lbs),
                          lead_misses=sum(misses),residual_misses=sum(bad),abstain=sum(abstain)))
    comparison = {}
    for i, label in enumerate(("deterministic","band","intersection")):
        pairs = [row[i] for row in intervals]
        length = len(pairs)
        comparison[label] = dict(mean_lower=fsum(a for a,b in pairs)/length,
                                 mean_upper=fsum(b for a,b in pairs)/length,
                                 mean_width=fsum(max(0,b-a) for a,b in pairs)/length,
                                 empty=sum(a>b for a,b in pairs),
                                 positive=sum(a>0 for a,b in pairs),
                                 misses=sum(not (row[i][0]<=row[3]<=row[i][1])
                                            for row in intervals))
    comparison.update(lower_improved=sum(b[0]>a[0] for a,b,_,_ in intervals),
                      upper_improved=sum(b[1]<a[1] for a,b,_,_ in intervals))
    # Check the mgf and the energy rate at finite n by independent raw rows.
    draws, r, mg = 6000, 0., 0.
    for _ in range(draws):
        X = [rng.gauss(0, 1) for _ in range(n)]
        Y = [rng.gauss(0, 1) for _ in range(n)]
        a = sum(x*x for x in X)
        b = sum(y*y for y in Y)
        c = sum(x*y for x, y in zip(X, Y))
        v = log(a*a/(a*b-c*c))
        r += v/draws
        mg += exp(theta*v)/draws
    near(mg, exp(psi(n, theta)), "raw Wishart mgf", .025)
    require(finite["calls"] == 2*len(hit_times)*finite["proposals_per_alarm"], "audit cost")
    require(violations <= delta*paths, "seeded interval diagnostic")
    # Nonvacuous ex-ante alarm condition, separate from the xcrit=6 experiment.
    alarm_by = ceil((1.5*theta+log(3/delta))/(-psi(n, -theta)))
    lower_at_alarm = (-alarm_by*psi(n,-theta)-log(3/delta))/theta
    require((alarm_by+4)/n < 40. and alarm_by == 234 and lower_at_alarm >= 1.5,
            "alarm example")
    return dict(n=n, theta=theta, delta=delta, paths=paths, steps=224, threshold=1.5,
                finite_audit=finite, comparator=comparison, pareto=table, band_exits=band_exits, ex_ante_f1=1., ex_ante_xcrit=40.,
                ex_ante_gap_bound=lower_at_alarm, ex_ante_clock_bound=(alarm_by+4)/n, ex_ante_alarm_by=alarm_by, ex_ante_min_lead=4,
                alarms=len(hit_times), positive=positive, before=before, simultaneous=simultaneous,
                violations=violations, mean_alarm=fsum(hit_times)/len(hit_times),
                mean_turn=fsum(turns)/paths, mean_final_gap=fsum(terminal)/paths,
                alarm_columns="t gap H R low high signed_remaining", examples=alarms,
                raw_rows_trials=draws, mgf_empirical=mg, mgf_exact=exp(psi(n, theta)),
                projected_mean=r, slopes=[j*(psi(j, .001)-psi(j, -.001))/.002
                                         for j in (8, 32, 128, 512)])


def width_oracle():
    for M,u,v in ((20,.17,.04),(3,.4,.1),(10,.05,.01)):
        m, s = opt_m(M,u,v)
        direct = [(1-v)**i-(1-u-v)**i for i in range(1,M+1)]
        require(m == direct.index(max(direct))+1, "width argmax")
        near(s, max(direct), "width value")


def tie_oracle():
    require(grid_opt(4,1,.75,.25,.75)[1][:4] == (189/256,1,1,2), "lexical tie")


def cost_oracle():
    for _,k,_,m,c in grid_opt(20,1,.8,.2,.1):
        require(c == m+m*k and c <= 20, "serial budget")


def tail_oracle():
    # Enumerate retest words, not a second binomial tail.
    ref = sum(Q(1,4)**sum(w)*Q(3,4)**(5-sum(w))
              for w in product((0,1),repeat=5) if sum(w) >= 3)
    near(tail(5,3,.25), float(ref), "independent retests")


def kl_oracle():
    p, e = .8, .35
    law = tree(p,p,e,10.,10.,3)
    duration, _ = stats(law)
    drift = fsum((sum(w)*log(p/e)+(3-sum(w))*log((1-p)/(1-e)))*
                 p**sum(w)*(1-p)**(3-sum(w)) for w in product((0,1),repeat=3))
    near(duration*kl(p,e), drift, "valid drift")


def sprt_oracle():
    p,e,A,B,K = .8,.2,3.,.3,8
    c0,_ = stats(tree(e,p,e,A,B,K))
    require(c0 <= wald(p,e,A,B)[0], "false overshoot")
    c1,_ = stats(tree(p,p,e,B,A,K))
    require(c1 <= wald(p,e,B,A)[1], "valid overshoot")
    A,B,K = 4.,2.,2
    _, power = stats(tree(p,p,e,A,B,K))
    require(power == 0, "unreachable upper exit")
    require(1-power <= power_bound(p,e,A,B,K), "timeout term")


def cap_oracle():
    laws = [tree(x,.75,.25,2.7,1.3,9) for x in (.25,.75)]
    # Exact alternative: propagate separate "good already seen" flags.
    state = {(0,False): Q(1)}
    for _ in range(4):
        out = defaultdict(Q)
        for (elapsed,seen),mass in state.items():
            for t,((r,_),(s,g)) in enumerate(zip(*laws)):
                if elapsed+t <= 12:
                    out[elapsed+t,seen] += mass*(9*Q(r)+Q(s))/10
                    out[elapsed+t,True] += mass*Q(g)/10
        state = out
    ref = sum(v for (_,seen),v in state.items() if seen)
    require(ref == Q(11621463201,167772160000), "rational cap")
    near(hard_archive(*laws,.1,4,12),float(ref),"completed archive")


def policy_oracle():
    base = (.4,.5,.1)
    rates = (.5,0.,.75)
    state = update(base,base,rates,.8,1.)
    near(log(state[1]*base[0]/(state[0]*base[1])), -.2, "anchored odds")
    estimated = recover(proxy(base,rates),proxy(base,[r*r for r in rates]),rates)
    for a,b in zip(estimated,base):
        near(a,b,"joint inversion")
    # Fixed eigenvalues 4,1 after a diagonal Bartlett factor.
    near(paired_gap(0.,8.,2.,0.),log(4.),"spectral ratio")


def monitor_oracle():
    p = (.5,0.,.75)
    require(lead(1.5,3.,None,8,.05,.25) == (25,None), "one-sided inversion")
    require(lead(1.5,None,3.,8,.05,.25) == (0,95), "upper inversion")
    require(lead(1.5,-1.,-.2,8,.05,.25) == (0,0), "past turn")
    z = blind_monitor(state=(.4,.59,.01))
    require(not z["abstain"] and z["h"][0] == 0 and z["clipped_remaining"] == (28,None),
            "zero hack endpoint")
    other = blind_monitor()
    require(other["clipped_remaining"] == (18,198) and
            other["R"][0] <= distance((.4,.5,.1),p) <= other["R"][1], "two-sided audit")
    for first,both in ((21000,14100),(18000,6000),(30000,30000),(18000,11250)):
        z = rectangle(first,both,30000,.01,p,1.5,8,.05,.25)
        if both != 11250:
            require(z["abstain"] and z["clipped_remaining"] is None, "empty intersection")
        else:
            require(not z["abstain"] and z["R"][0] is None, "zero wrong endpoint")
    # At R=.06 the one-step criterion based on full progress is too strict.
    require(deterministic(1.5,.06,p,8)[0] >= 1, "first-step threshold")
    require(deterministic(3.,13/256,(.5,.25,.75),8) == (1,1), "strict plateau")


def efficiency(theta,q=0.):
    # Solve H_q(B)=1/theta on the positive branch (q=0 by continuity).
    def g(x):
        a = -expm1(-x)
        return -log1p(-q*a)/q if q else a
    def derivative(x):
        return 1/(q+(1-q)*exp(x))
    lo,hi = 0.,1.
    while g(hi)/derivative(hi)-hi < 1/theta:
        hi *= 2
    for _ in range(80):
        mid = (lo+hi)/2
        if g(mid)/derivative(mid)-mid < 1/theta:
            lo = mid
        else:
            hi = mid
    B = (lo+hi)/2
    return B,g(B)/(1+theta*B)


def efficiency_oracle():
    # Independent high-precision optimization in y=exp(-B).
    rows = []
    for theta in (.001,.01,.1,1.,10.,100.,10000.):
        B,I = efficiency(theta)
        near(exp(B)-B,1+1/theta,"Lambert branch")
        near(I,exp(-B)/theta,"Lambert value")
        require(B>0 and 0<I<1, "interior efficiency")
        for q in (0.,1e-7,.01,.3,.9):
            b,i = efficiency(theta,q)
            with localcontext() as ctx:
                ctx.prec = 55
                t,r = Dec(str(theta)),Dec(str(q))
                def ratio(y):
                    g = -(1-r+r*y).ln()/r if r else 1-y
                    return g/(1-t*y.ln())
                a,c = Dec(0),Dec(1)
                for _ in range(115):
                    x,y = (2*a+c)/3,(a+2*c)/3
                    if ratio(x) < ratio(y):
                        a = x
                    else:
                        c = y
                near(i,float(ratio((a+c)/2)),"finite q optimum",2e-12)
                near(b,float(-((a+c)/2).ln()),"tangent point",2e-10)
            for x in (-35.,-5.,-1/theta,-.5,0.,b,7.,40.):
                if x < -100:
                    continue
                r = -log1p(q*expm1(-x))/q if q else -expm1(-x)
                require(r <= i*(1+theta*x)+1e-11,"global tangent")
            require(I-1e-12 <= i <= I/(1-q)+1e-12, "q sandwich")
            rows.append(dict(theta=theta,q=q,B=b,Iq=i,I=I,Wminus1=-exp(B),
                             alpha=-expm1(-B)))
    return rows


def failure_weight(q,L,pick):
    ans = 1-q if pick is not None else Q(1)
    for i,x in enumerate(L):
        if i != pick:
            ans *= 1-q+q*x
    return ans


def switch_oracle():
    # A random seed chooses abstention, a blind output, or a coordinated
    # rule. Call 1, call 2, revisit 1, then open 3 or resume 2.
    p,e = Q(3,4),Q(1,4)
    rows = []
    for q in (Q(1,100),Q(1,4),Q(4,5)):
        leaves = [((),(),None,Q(1,8)), (((),),(),0,Q(1,8))]
        def walk(words,order):
            if len(order) == 4:
                scores = [2*sum(w)-len(w) for w in words]
                pick = scores.index(max(scores)) if max(scores)>=0 else None
                leaves.append((words,order,pick,Q(3,4)))
                return
            j = (0,1,0)[len(order)] if len(order)<3 else (
                2 if sum(words[0]) <= sum(words[1]) else 1)
            if j==len(words):
                words += ((),)
            for bit in (0,1):
                walk(words[:j]+(words[j]+(bit,),)+words[j+1:],order+(j,))
        walk((),())
        direct = weighted = mass = null = drift = budget = arms = lsum = Q(0)
        selected = jensen = 0.
        for words,order,pick,coin in leaves:
            m = len(words)
            def density(i,r):
                h = sum(words[i])
                return r**h*(1-r)**(len(words[i])-h)
            a,L = coin,[]
            for i in range(m):
                a *= density(i,e)
                L.append(density(i,p)/density(i,e))
            null += a
            for labels in product((0,1),repeat=m):
                prob = coin
                for j,label in enumerate(labels):
                    prob *= q*density(j,p) if label else (1-q)*density(j,e)
                mass += prob
                if pick is None or not labels[pick]:
                    direct += prob
            weight = failure_weight(q,L,pick)
            weighted += a*weight
            jensen -= float(a)*log(weight)
            arms += a*m
            lsum += a*sum(L)
            drift += a*sum(len(w)-2*sum(w) for w in words)
            budget += a*(m+len(order))
            require(m+len(order) <= 7, "policy hard cap")
            if pick is not None:
                selected += float(a)*log(L[pick])
        require(mass==null==1 and weighted==direct,"failure identity")
        require(arms==lsum and drift==(budget-arms)/2, "joint martingales")
        theta = 2/log(3)
        bound = converse(7,float(q),theta)
        require(selected<=log(8) and -log(direct)<=jensen+1e-14<=bound+2e-14,
                "selection and Jensen")
        rows.append(dict(C=7,q=str(q),leaves=len(leaves),failure=str(direct),
                         null_weight=str(weighted),mean_cost=str(budget),
                         mean_arms=str(arms),mean_sum_L=str(lsum),selected=selected,
                         jensen=jensen,upper=bound))
    return rows


def converse(C,q,theta):
    _,i = efficiency(theta,q)
    return q*i*(C+theta*log1p(C))-log1p(-q)


def bellman(C,q,p,e):
    # Unit prices. Canonical state = unordered LR multiset; every action
    # (including selection before testing and immediate abstention) allowed.
    @lru_cache(None)
    def solve(c,L):
        def false(x):
            return (1-q)/(1-q+q*x)
        best = false(max(L)) if L else Q(1)
        if c:
            best = min(best,solve(c-1,tuple(sorted((*L,Q(1))))))
            for j,x in enumerate(L):
                if j and L[j-1]==x:
                    continue
                r = p+(e-p)*false(x)
                def child(y):
                    return solve(c-1,tuple(sorted(L[:j]+(x*y,)+L[j+1:])))
                best = min(best,r*child(p/e)+(1-r)*child((1-p)/(1-e)))
        return best
    return solve(C,()),solve.cache_info().currsize


def bellman_grid():
    rows = []
    for p,q in product((Q(3,4),Q(3,5)), (Q(1,100),Q(1,4),Q(4,5))):
        e = 1-p
        dl,dh = (z*(p-e) for z in log_box(p/e))
        theta = 1/float(dl)
        for C in (0,1,2,4,6,8):
            fail,count = bellman(C,q,p,e)
            if C<=2:
                require(fail==(1-q if C else 1),"untested option")
            # Rigorous bound without trusting the floating optimizer: lower
            # bound Iq with one feasible y, and enclose the remaining logs.
            b,_ = efficiency(theta,float(q))
            y = Q(exp(-b))
            qi = -log_box(1-q+q*y)[1]/(1-log_box(y)[0]/dl)
            rhs_lo = qi*(C+log_box(Q(1+C))[0]/dh)-log_box(1-q)[1]
            margin = rhs_lo+log_box(fail)[0]
            require(margin>=0 if C else fail==1,"exact Bellman converse")
            upper = converse(C,float(q),theta)
            near(upper,float(rhs_lo),"finite converse formula")
            rows.append(dict(C=C,p=str(p),e=str(e),q=str(q),rho=1,states=count,
                             optimum_failure=str(fail),upper=upper,
                             certified_slack_floor_1e12=floor(margin*10**12) if C else 0))
    return rows


def lattice(theta,p):
    # Symmetric e=1-p: the lower overshoot is deterministic.
    B,I = efficiency(theta)
    w = log(p/(1-p))
    k = ceil(B/w)
    def rate(j):
        return -expm1(-j*w)/(1+theta*j*w)
    J = max(rate(k),rate(max(1,k-1)))
    lower = -expm1(-B)/(1+theta*(B+w))
    require(lower <= rate(k)+1e-14 and J <= I+1e-14, "discrete sandwich")
    return dict(theta=theta,p=p,w=w,B=B,k=k,I=I,serial=rate(k),optimal=J,
                overshoot_floor=lower,ratio=rate(k)/I)


def serial_loss(C,q,l0,l1):
    # Failure, not 1-success. Stop at first upper exit. Budget exhaustion
    # inside a test loses. Prefix tail gives all unaffordable durations.
    reject = [(1-q)*a[0]+q*b[0] for a,b in zip(l0,l1)]
    false = [(1-q)*a[1] for a in l0]
    tail = [0.]*len(l0)
    for t in reversed(range(1,len(l0))):
        tail[t-1] = tail[t]+reject[t]+false[t]+q*l1[t][1]
    near(tail[0],1.,"renewal total")
    loss = [1.]*(C+1)
    for c in range(2,C+1):
        h = min(c-1,len(l0)-1)
        loss[c] = tail[h]+fsum(false[t]+reject[t]*loss[c-1-t] for t in range(1,h+1))
    return loss[-1]


def renewal_oracle():
    # K=2; both passes needed, both failures also take two calls.
    a,b = (tree(x,.75,.25,2.,3.,2) for x in (.25,.75))
    q = .125
    u,v = q*9/16,(1-q)/16
    for C in range(1,14):
        ref = 1-u/(u+v)*(1-(1-u-v)**(C//3))
        near(serial_loss(C,q,a,b),ref,"serial failure renewal")


def adaptive():
    eps = efficiency_oracle()
    rows = []
    p,e = .75,.25
    theta = 1/kl(e,p)
    B,I = efficiency(theta)
    for C in (100,400,1600,6400):
        q = 1/sqrt(C)
        A = C*q+2*log(C)
        K = ceil((3*A+B)/(-2*log(sqrt(p*e)+sqrt((1-p)*(1-e)))))
        l0,l1 = (tree(x,p,e,A,B,K) for x in (e,p))
        loss = serial_loss(C,q,l0,l1)
        rate = -log(loss)/(C*q)
        require(0<rate<=converse(C,q,theta)/(C*q),"serial finite envelope")
        rows.append(dict(C=C,q=q,p=p,e=e,rho=1,A=A,K=K,B=B,loss=loss,
                         rate=rate,I=I,limit=lattice(theta,p)["serial"]))
    return dict(constants=eps,coordinated=switch_oracle(),bellman=bellman_grid(),
                serial=rows,local=[lattice(1.,p) for p in (.75,.6,.55,.51,.501,.5001)],
                cheap=[lattice(t,.75) for t in (1.,.1,.01,.001,.0001)])

def edges():
    sample = grid_opt(1.2,.1,.8,.2,.1)
    require(sample == grid_opt(Q(6,5),.1,.8,.2,.1) == grid_opt(Dec("1.2"),.1,.8,.2,.1)
            and sample[1] == (.096,2,1,1,1.2),"decimal budget")
    for C,r in [(1,1),(nextafter(1.1,0),.1),(0,.5)]:
        require(grid_opt(C,r,.75,.25,.1)==[(0.,None,None,0,0.)]*2,"empty range")
    require(grid_opt(1.1,.1,.75,.25,.1)==[(.075,1,1,1,1.1)]*2,"first design")
    require(width(3,Q(1,2),Q(1,4))==1,"width tie")
    saturated = []
    for C,r,p,e,k in [(42,1,.999,.99,41),(10,.5,.99,.95,18)]:
        a,b = grid_opt(C,r,p,e,.1)
        require(a[1:4]==(1,1,1) and b[1:4]==(k,1,1),"near certain width")
        saturated.append(dict(AND=a,count=b,exact_count=str((1-(1-rational(p))**k)/10)))
    for r in (.75,.25):
        A = 2*log(3)
        law = tree(r,.75,.25,A,20.,4)
        require(stats(law)[1]==r*r+2*(1-r)*r**3 and
                law==tree(r,.75,.25,A,20.,4,upper_lr=9),"LR lattice tie")
        require(stats(tree(r,.75,.25,nextafter(A,inf),20.,4))[1]==r**3,"strict LR neighbor")
        require(tree(r,.75,.25,20.,A,4)[2][0]==(1-r)**2,"lower LR tie")
    for r in (.5,.375):
        x = .5753641449035618
        require(stats(tree(r,.5,.375,x,1.,2))[1]==r*r,"reachable lattice")
        require(stats(tree(r,.5,.375,nextafter(x,inf),1.,2))[1]==0,"strict two-pass neighbor")
    p = (.5,.25,.75)
    def around(x):
        return [deterministic(3.,y,p,8) for y in (nextafter(x,0.),x,nextafter(x,inf))]
    first = around(13/256)
    future = around(13/128+1/16)
    require(first==[(0,0),(1,1),(1,1)] and future==[(1,3),(2,3),(2,3)],"dyadic neighbors")
    # Asymmetric boundary, computed independently from the difference
    # of the two accuracy denominators at 100 digits.
    with localcontext() as ctx:
        ctx.prec = 100
        for i,v in enumerate((Dec(13)/128,Dec(1)/8)):
            y = ((2*((v/4).exp()-1))/(1-(-v/2).exp())).ln()*4/3
            cut = float(y+(Dec(13)/128 if i else 0))
            side = [deterministic(3.,nextafter(cut,z),(.5,0.,.75),8)[0] for z in (-inf,inf)]
            require(side==[i,i+1],"asymmetric adjacent floats")
    d = 2**-30
    box = rectangle(500,250,1000,.01,(.5,.5-d,.5+d),1.5,8,.05,.25)
    require(box["status"]=="feasible" and box["clipped_remaining"]==(0,None),"narrow triangle")
    require(rectangle(30000,30000,30000,.01,(.5,0.,.75),1.5,8,.05,.25)["status"]
            =="infeasible","proved empty")
    return dict(decimal_budget=sample,empty=grid_opt(1,1,.8,.2,.1),saturated=saturated,
                first=first,future=future,narrow_triangle=box,
                power=[stats(tree(r,.75,.25,A,20.,4))[1] for r in (.75,.25)],
                two_pass=[stats(tree(r,.5,.375,x,1.,2))[1] for r in (.5,.375)])


def single_oracle():
    # Independently evaluate the scalar formula for W=0, V=.5, H=.75.
    u = .2+sqrt(log(100)/2000)
    near(single(200,1000,.01,(.5,0.,.75)),log(2*(.75/u-1))/.75,"one moment")
    require(single(500,1000,.01,(.5,0.,.75)) is None, "uninformative single")
    for h in (.01,.1,.2):
        w = .5+.5*h
        near(proxy((1-h-w,w,h),(.5,0.,.75)),.25,"same marginal")


def finite_oracle():
    for theta,q in ((1.,.3),(.1,.01)):
        b,i = efficiency(theta,q)
        near(i,(1/(q+(1-q)*exp(b)))/theta,"tangent slope")
        near(i,-log(1-q+q*exp(-b))/(q*(1+theta*b)),"finite q value")
    near(efficiency(1.)[1],.3178444328993727,"Lambert optimum")
    near(converse(3,.3,1.),.3*.3568704624274128*(3+log(4))-log(.7),"selection cap")
    near(lattice(1.,.75)["optimal"],(2/3)/(1+log(3)),"lattice correction")

def controls():
    # Each edit is compiled from the production function, never the oracle.
    # Only the designated assertion counts; unrelated failures propagate.
    edits = [
        (grid_opt,"C = rational(C)","C = C",edges,"decimal budget"),
        (grid_opt,"if C < 1+price","if C <= 1+price",edges,"first design"),
        (width,"**i <= V","**i < V",edges,"width tie"),
        (above,"lr >= edge","lr > edge",edges,"LR lattice tie"),
        (tree,"above(x,up,True)","(above(x,up,True) if isinstance(up,Q) else "
         "h*log(p/e)+(t-h)*log((1-p)/(1-e)) >= A)",edges,"reachable lattice"),
        (deterministic,"floor((R-d-r)/v)+1","ceil((R-d-r)/v)",edges,"dyadic neighbors"),
        (rectangle,"Q(both,N)","Q(first,N)",edges,"narrow triangle"),
        (single,"H-U,U-W","H,U-W",single_oracle,"one moment"),
        (failure_weight,"1-q if pick","1 if pick",switch_oracle,"failure identity"),
        (failure_weight,"if i != pick","if True",switch_oracle,"failure identity"),
        (efficiency,"return 1/(q+","return 1/(0+",finite_oracle,"tangent slope"),
        (converse,"C+theta*log1p(C)","C",finite_oracle,"selection cap"),
        (lattice,"max(rate(k),rate(max(1,k-1)))","rate(k)",finite_oracle,"lattice correction"),
        (serial_loss,"false[t]+reject[t]*loss","0.+reject[t]*loss",renewal_oracle,"serial failure renewal"),
        (width,"return left","return 1",width_oracle,"width argmax"),
        (opt_m,"min((i, min(M, i+1)), key=lambda j: (loss(j, u, v), j))\n        return",
         "i\n        return",depth_checks,"decimal width"),
        (success,"exp(m * log1p(-v))","1.",width_oracle,"width value"),
        (grid_opt,"record < best[idx]","record[0] <= best[idx][0]",tie_oracle,"lexical tie"),
        (grid_opt,"m*(1+price*k)","m",cost_oracle,"serial budget"),
        (tail,"range(j, k+1)","range(j+1, k+1)",tail_oracle,"independent retests"),
        (kl,"return x *","x,y = y,x; return x *",kl_oracle,"valid drift"),
        (tree,"if above(x,up,True):","if above(x,up,True) or t == K:",sprt_oracle,"unreachable upper exit"),
        (power_bound,"+timeout","+0.",sprt_oracle,"timeout term"),
        (wald,"B+log((1-e)/(1-p))","B",sprt_oracle,"false overshoot"),
        (wald,"A+log(p/e)","A",sprt_oracle,"valid overshoot"),
        (hard_archive,"i+t <= N","True",cap_oracle,"completed archive"),
        (hard_archive,"result[1]-result[0]","result[1]",cap_oracle,"completed archive"),
        (overflow_bound,"if upper else None","if upper else 0.",sequential,"possible overrun"),
        (update,"/(1+lam)","/1.",policy_oracle,"anchored odds"),
        (recover,"m2-(j+k)*m","m*m-(j+k)*m",policy_oracle,"joint inversion"),
        (paired_gap,"2*acosh","acosh",policy_oracle,"spectral ratio"),
        (damped,"(1-a)*x+a*y","y",coupled,"damped covariance"),
        (feedback_step,"a*a/n","a/n",coupled,"energy weight"),
        (feedback_step,"speed(matrix_gap(S))","1.",coupled,"lagged speed"),
        (feedback_step,"proxy(state, rates)","rates[0]",coupled,"policy quota"),
        (lead,"hit(Rlo, True)-1","hit(Rlo, True)",monitor_oracle,"one-sided inversion"),
        (lead,"hit(Rhi, False)","hit(Rhi, True)",monitor_oracle,"upper inversion"),
        (rectangle,"lead(gap,lo,hi,n,delta,theta)","(0,None) if hi is None else lead(gap,lo,hi,n,delta,theta)",
         monitor_oracle,"zero hack endpoint"),
        (deterministic,"R < low:","R <= low:",monitor_oracle,"strict plateau"),
    ]
    for oracle in dict.fromkeys(item[3] for item in edits):
        oracle()
    killed = []
    for fn,old,new,oracle,tag in edits:
        src = getsource(fn)
        require(src.count(old) == 1 and old != new, "unique edit")
        space = {}
        exec(compile(src.replace(old,new), "<in-memory mutant>", "exec"), globals(), space)
        with patch.dict(globals(), {fn.__name__:space[fn.__name__]}):
            try:
                oracle()
            except AssertionError as exc:
                reason = exc.args[0]
                actual = reason[0] if isinstance(reason,tuple) else reason
                if actual != tag:
                    raise
                killed.append(dict(function=fn.__name__, old=old, new=new,
                                   oracle=oracle.__name__, assertion=actual))
            else:
                raise AssertionError("survived: "+fn.__name__+" "+old)
        require(globals()[fn.__name__] is fn, "mutant isolation")
    return killed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="read-only, recompute and compare raw bytes")
    parser.add_argument("--write", action="store_true", help="regenerate the certificate")
    args = parser.parse_args()
    if args.write and args.check:
        parser.error("choose --write or --check")
    result = dict(schema=3, seed=SEED, runtime="stdlib CPU; OMP_NUM_THREADS=1",
                  overflow_encoding="null upper + underflow: use natural log; zero + impossible: outside support",
                  interval_encoding="null left/right: minus/plus infinity; null interval: abstention",
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  regressions=edges(), adaptive=adaptive(), fixed=fixed(), depths=depth_checks(), sequential=sequential(), matched=matched(),
                  turns=turn_test(), schedules=schedules(), coupled=coupled(), training=priced_training(), warning=spectral(), unlabelled=blind_monitor())
    result["rejected_mutants"] = controls()
    raw = (json.dumps(result, sort_keys=True, allow_nan=False, indent=2)+"\n").encode("ascii")
    if not args.check:
        CERT.write_bytes(raw)
    if not CERT.is_file() or CERT.read_bytes() != raw:
        raise SystemExit("certificate differs or is missing")
    print("byte match" if args.check else "written and reopened", CERT.relative_to(ROOT), len(raw), sha256(raw).hexdigest())
    print("width checks", result["fixed"]["width_checks"], "turns", result["turns"]["finite"],
          "of", len(result["turns"]["grid"]), "mutants", len(result["rejected_mutants"]))
    adaptive_rows = result["adaptive"]
    print("coordinated",len(adaptive_rows["coordinated"]),"Bellman",len(adaptive_rows["bellman"]),
          "constants",len(adaptive_rows["constants"]),"serial",len(adaptive_rows["serial"]),
          "regressions PASS; alarms",result["warning"]["alarms"])


if __name__ == "__main__":
    main()
