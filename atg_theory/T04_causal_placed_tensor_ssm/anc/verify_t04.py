#!/usr/bin/env python3
"""Finite witnesses; not a formal proof. Python >=3.10, SymPy, NumPy, mpmath."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import itertools as it
import json
import math
import stat
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 75
HERE = Path(__file__).parent.resolve() / Path(__file__).name
LAYOUTS = {
    "adjacent": ("paper.tex", "paper.pdf", "t04_certificate.json"),
    "structured": ("../blind/paper.tex", "../blind/paper.pdf",
                   "../evidence/t04_certificate.json"),
}
BOUND = {
    "tex": "a93487c6846c431e1cb9c39e5316386ed3cc5624474a834f224910c795bd21c5",
    "pdf": "868c9c2b49e370441e8b70d3d519e8d07a66a8058bd3742c3cb178037241b688"
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def subsets(xs, lo=0):
    xs = tuple(xs)
    for k in range(lo, len(xs) + 1):
        yield from it.combinations(xs, k)


def rank(A, S):
    return A[:, list(S)].rank() if S else 0


def t1():
    # Placed scalar tensors: all cuts, not just maximal cuts.
    d = 3
    X = np.zeros([d] * 4, dtype=int)
    for i in range(d):
        X[(i,) * 4] = 1
    cuts = [sp.Matrix(X.reshape(d**j, -1)) for j in (1, 2, 3)]
    require([M.rank() for M in cuts] == [3]*3 and
            [sp.kronecker_product(M, M).rank() for M in cuts] == [9]*3,
            "diagonal train prices")
    # Integral gap prices: test W itself and the exact integer 2**W.
    gaps = [1, 2, 4]
    def profile(Y):
        return [int(sp.Matrix(Y.reshape(math.prod(Y.shape[:j]), -1)).rank())
                for j in range(1, Y.ndim)]
    def width(R):
        return sum(w*math.log2(r) for w, r in zip(gaps, R, strict=True))
    def cost(R):
        return math.prod(r**w for w, r in zip(gaps, R, strict=True))
    full = [int(M.rank()) for M in cuts]
    interior = profile(np.eye(d, dtype=int).reshape(1,d,d,1))
    require(interior == [1,3,1] and cost(interior) == 3**2 and
            math.isclose(width(interior), 2*math.log2(3)), "interior log width")
    require(cost(full) == 3**7 and math.isclose(width(full), 7*math.log2(3)),
            "full log width")
    left = np.eye(2, dtype=int).reshape(2,2,1)
    right = np.eye(2, dtype=int).reshape(1,2,2)
    total = np.zeros(tuple(x+y for x,y in zip(left.shape,right.shape)), dtype=int)
    total[:2,:2,:1], total[2:,2:,1:] = left, right
    wires = list(map(profile, (left,right,total)))
    a,b,c = map(math.prod,wires)
    require(wires == [[2,1],[1,2],[3,3]] and sp.sqrt(a)+sp.sqrt(b)!=sp.sqrt(c),
            "sum law obstruction")
    # Free retiming takes a local coefficient across a cut.
    L = sp.Matrix([[1, 0], [1, 1]])
    require(sp.eye(2)[1:, :1].rank() == 0 and L[1:, :1].rank() == 1, "retiming")
    # All suffix permutations followed by one of three two-symbol block reads.
    rows = sp.eye(6)
    queries = [rows[2*j:2*j+2, :] for j in range(3)]
    data = sp.Matrix(sp.symbols("x:6"))
    branches = 0
    for p in it.permutations(range(3)):
        perm = sp.Matrix.vstack(*(queries[i] for i in p))
        for j in range(3):
            branches += 1
            require(queries[j]*perm*data == queries[p[j]]*data, "composition")
    best = []
    for b in (1, 2, 3):
        costs = []
        for f in it.product(range(b), repeat=3):
            costs.append(max(sp.Matrix.vstack(*(queries[i] for i in range(3)
                              if f[i] == a)).rank() for a in set(f)))
        best.append(min(costs))
    require(best == [6, 4, 2], "feedback partition")
    # Repeated outputs/induction addresses do not add rows to the span.
    H = rows[[0, 1, 0, 5, 2, 3, 4], :]
    require(H.rank() == 6 and np.linalg.matrix_rank(np.array(H, float)) == 6,
            "copy/induction")
    return dict(diagonal=full, interior=interior, gap_sum=sum(gaps),
                log_cost_products=[cost(full),cost(interior)], wires=wires,
                payload_by_feedback=best, branches=branches, distinct_addresses=int(H.rank()))


def t2_finite():
    # Two branches after the same cut. Future rows stack, no clairvoyance.
    X = sp.Matrix([[1, 0, 0], [0, 1, 1]])
    Y = sp.Matrix([[1, 0, 1], [0, 1, 0]])
    H = sp.Matrix.vstack(X[:, :2], Y[:, :2])
    def path(c, A):
        return min(max(rank(H, set(range(2))-set(c)),
                       rank(A, set(range(3))-set(d))) for d in
                   [(), (2,)] + ([c] if c else []))
    tab = [[int(path(c, A)) for A in (X, Y)] for c in [(), (0,), (1,)]]
    require(tab == [[2, 2], [1, 2], [2, 1]], "common history")
    # Explicit spill: forget x from cache, merge with z after dropping row.
    x, y, z = sp.symbols("x y z")
    old = sp.Matrix([y, 2*y])
    new = old[1:, :] + sp.Matrix([x+3*z])
    require(new[0] == (sp.Matrix([[1, 2, 3]])*sp.Matrix([x, y, z]))[0],
            "eviction transfer")
    # Same coherence, unequal deletion ranks, including a nonzero budget.
    G = [sp.diag(sp.Rational(3, 2)*sp.eye(3)-sp.ones(3)/2, sp.eye(1)),
         sp.diag((sp.eye(3)+sp.ones(3))/2, sp.eye(1))]
    profile = []
    for M in G:
        require(max(abs(M[i,j]) for i in range(4) for j in range(i)) == sp.Rational(1,2)
                and min(np.linalg.eigvalsh(np.array(M, float))) > -1e-12, "coherence")
        profile.append([min(rank(M, S) for S in it.combinations(range(4), 4-m))
                        for m in range(5)])
    require(profile == [[3, 2, 2, 1, 0], [4, 3, 2, 1, 0]], "coherence profiles")
    u = sp.Matrix([1, 0])
    v = sp.Matrix([sp.Rational(3,5), sp.Rational(4,5)])
    state = u*x + v*(y-(v.T*u)[0]*x)
    require(sp.expand((u.T*state)[0]-x) == 3*y/5-9*x/25, "delta overwrite")
    keys = u.row_join(v)
    labels = sp.Matrix([x,y])
    gram = keys.T*keys
    require(keys.T*keys*gram.inv()*labels == labels and
            (keys.T*state-gram*labels).expand() == sp.Matrix([-9*x/25,-3*x/5]),
            "Gram versus label target")
    require((sp.eye(2)-u*u.T).rank() == 1, "projection")
    return dict(branch_table=tab, coherence="1/2", deletion_profiles=profile)


def entropy(p):
    return -sum(x*math.log2(x) for x in p if x)


@lru_cache(None)
def price(A, counts):
    # Solve the log objective by density contractions; independently test KKT.
    I = tuple(i for i,x in enumerate(counts) if x)
    p = [sp.Rational(x, sum(counts)) for x in counts]
    b = [sp.S.Zero]*len(p)
    done = set()
    while len(done) < len(I):
        choices = list(subsets(set(I)-done, 1))
        def density(S):
            return (rank(A, done.union(S))-rank(A, done))/sum(p[i] for i in S)
        S = min(choices, key=lambda s: (density(s), -len(s)))
        scale = density(S)
        for i in S:
            b[i] = p[i]*scale
        done.update(S)
    for S in subsets(I, 1):
        r = rank(A, S)
        require(sum(b[i] for i in S) <= r, "independence inequalities")
        if r == len(S):
            require(sum(p[i]/b[i] for i in S) <= 1, "supporting hyperplane")
    h = sum(float(p[i])*math.log2(b[i]/p[i]) for i in I)
    return h, tuple(b)


def chain(A, U):
    if not U[0]:
        return 0.
    blocks = [[w[1:] for w in U if w[0] == i] for i in range(A.cols)]
    return price(A, tuple(map(len, blocks)))[0] + sum(
        len(V)*chain(A, V)/len(U) for V in blocks if V)


def t2_power():
    A = sp.ImmutableMatrix([[1,0,1],[0,1,1]])
    B = sp.ImmutableMatrix([[1,1,0],[0,0,1]])
    words = list(it.product(range(3), repeat=2))
    hist = defaultdict(int)
    for M in (A, B):
        K = sp.kronecker_product(M, M)
        for S in subsets(range(9), 1):
            U = [words[i] for i in S]
            r = rank(K, S)
            require(math.log2(r)+1e-11 >= chain(M, U), "conditional rank")
            hist[r] += 1
        for n in (2, 3):
            K = sp.kronecker_product(*([M]*n))
            types = defaultdict(list)
            for i, w in enumerate(it.product(range(3), repeat=n)):
                types[tuple(w.count(j) for j in range(3))].append(i)
            for c, S in types.items():
                h, b = price(M, c)
                mass = len(S)*math.prod(x**k for x, k in zip(b, c))
                r = rank(K, S)
                require(mass <= r <= 2**(n*h)+1e-9, "type sandwich")
    require(price(B,(1,1,1))[1] == (sp.Rational(1,2),sp.Rational(1,2),1),
            "parallel density")
    # Joint routing: two complementary partitions, one shared set.
    maps = [(0,0,1,2), (1,2,0,0)]
    images = [[tuple(M[i] for i in w) for w in it.product(range(4), repeat=2)]
              for M in maps]
    frontier = [10]*17
    for S in subsets(range(16), 1):
        peak = max(len({a[i] for i in S}) for a in images)
        frontier[len(S)] = min(frontier[len(S)], peak)
        require(peak**2 >= len(S) and 2*peak >= len(S), "joint rate")
    require(frontier[1:] == [1,2,2,2,3,4,4,4,5,6,7,7,8,8,9,9], "finite tradeoff")
    score = np.array([[math.log2(4/M.count(i)) for i in M] for M in maps])
    require(np.array_equal(np.cov(score,bias=True), [[.25,-.25],[-.25,.25]]) and
            np.array_equal(np.cov([score[0],score[0]],bias=True),np.full((2,2),.25)),
            "alignment covariance")
    # Cost of all words with a given group count and joint normal window.
    # Each head has 2^k distinct columns at a fixed group pattern with k singles.
    normal_errors = []
    for n in (100, 400, 1600):
        rad = math.isqrt(n)//2
        lo, hi = n//2-rad, n//2+rad
        count = sum(math.comb(n,k) for k in range(lo,hi+1))
        r = sum(math.comb(n,k)*2**k for k in range(lo,hi+1))
        require(r <= 2**(n+hi) and r >= math.comb(n,hi)*2**hi, "band rank")
        normal_errors.append(abs(count/2**n-math.erf(1/math.sqrt(2))))
    require(normal_errors[2] < normal_errors[1] < normal_errors[0] < .06,
            "two-sided normal window")
    # Rare cache: exact cheapest-rank order on complete levels at n=12.
    n = 12
    levels = [(math.comb(n,k)*2**n, math.comb(n,k)*2**k) for k in range(n+1)]
    require(sum(r for _,r in levels)==3**n and sum(c for c,_ in levels)==4**n,
            "power profile totals")
    ratios = [sp.Rational(r,c) for c,r in levels]
    require(all(x == sp.Rational(2)**(k-n) for k,x in enumerate(ratios)) and
            all(y == 2*x for x,y in zip(ratios,ratios[1:])), "rare level order")
    rare = []
    for n in (36, 144, 576):
        k = 3*n//5
        m = sum(math.comb(n,j)*2**n for j in range(k+1,n+1))
        r = sum(math.comb(n,j)*2**j for j in range(k+1))
        # The common mask deletes both tails, not just one marginal tail.
        joint = sum(math.comb(n,j)*2**j for j in range(n-k,k+1))
        require(2*m < 4**n and joint <= r and
                joint == sum(math.comb(n,j)*2**(n-j) for j in range(n-k,k+1)),
                "two-tail symmetry")
        gap = max(abs(math.log2(m)/n-1-entropy([.6,.4])),
                  abs(math.log2(r)/n-.6-entropy([.6,.4])))
        rare.append(max(gap, abs(math.log2(2*m)/n-1-entropy([.6,.4])),
                        abs(math.log2(joint)/n-.6-entropy([.6,.4]))))
    require(rare[2] < rare[1] < rare[0] and rare[2] < .02, "rare frontier")
    return dict(chain_cases=sum(hist.values()), ranks=sorted(hist.items()),
                joint_n2=frontier[1:], normal_error_upper="0.06",
                rare_final_gap_upper="0.02", rare_levels=levels)


def binary_rank(M):
    pivots = {}
    for row in M.tolist():
        v = sum((int(x)&1)<<j for j,x in enumerate(row))
        while v:
            i = v.bit_length()-1
            if i not in pivots:
                pivots[i] = v
                break
            v ^= pivots[i]
    return len(pivots)


def power_extensions():
    # U(3,4) is represented by the same circuit over Q and F_2.
    A = sp.ImmutableMatrix(sp.eye(3).row_join(sp.ones(3,1)))
    K = sp.kronecker_product(A,A)
    require(all(rank(A,S) == binary_rank(A[:,list(S)]) == min(len(S),3)
                for S in subsets(range(4),1)), "rank-three circuit")
    types = defaultdict(list)
    for j,w in enumerate(it.product(range(4),repeat=2)):
        types[tuple(w.count(i) for i in range(4))].append(j)
    for counts,S in types.items():
        h,p = price(A,counts)
        for r in (rank(K,S),binary_rank(K[:,S])):
            require(len(S)*math.prod(x**c for x,c in zip(p,counts)) <= r <=
                    2**(2*h)+1e-10,"rank-three type sandwich")
    # Two-letter supports miss the circuit. Form the fourth power from
    # the very same square and restrict it to the 24 permutations.
    indices = [j for j,w in enumerate(it.product(range(4),repeat=4))
               if len(set(w)) == 4]
    perm = sp.kronecker_product(K,K)[:,indices]
    ranks = {"Q": int(perm.rank()), "F2": binary_rank(perm)}
    require(len(indices) == 24 and ranks == {"Q": 23, "F2": 23},
            "powered circuit: expected rank 23 of 24 over Q and F2")
    h,p = price(A,(1,1,1,1))
    require(perm.shape == (81,24) and len(indices)*math.prod(p) <= 23 <= 2**(4*h),
            "four-letter type sandwich")
    # Field dependence must not be erased by taking real numerical rank.
    F = sp.Matrix([[1,1,0],[1,0,1],[0,1,1]])
    require(F.rank()==3 and binary_rank(F)==2, "field-sensitive rank")
    # Uniform block marginals certified by price(), not just label counts.
    T = sp.Matrix([[1,0,1],[0,1,1]])
    pairs = []
    for B,C in ((T,sp.eye(3)),(sp.ones(1,3),T)):
        u,v = B.rows,C.rows
        results = []
        for X,Y in ((B,C),(C,B)):
            M = sp.ImmutableMatrix(sp.diag(X,Y))
            p = price(M,(1,)*6)[1]
            require(p == tuple(sp.Rational(z,3) for z in [X.rows]*3+[Y.rows]*3),
                    "swapped marginals")
            M2 = sp.kronecker_product(M,M)
            groups = [range(3),range(3,6)]
            results.append([int(rank(M2,[6*i+j for i in g for j in h]))
                            for g,h in it.product(groups,repeat=2)])
        require(results == [[u*u,u*v,u*v,v*v],[v*v,u*v,u*v,u*u]], "swapped ranks")
        pairs.append(results)
    # Compute the old and both fresh residual ranks by counting basis directions.
    # For K=2 enumerate every legal old cache and each continuation cache.
    K = 2
    banks = list(range(2*K))
    fresh = list(range(2*K,2*K+K*K))
    residuals = [banks+[b*K+i for i in range(K) for _ in range(K)] for b in (0,1)]
    def costs(C):
        return [min(len({j for i,j in enumerate(rows) if i not in D})
                    for D in it.combinations(list(C)+fresh,K)) for rows in residuals]
    table = [costs(C) for C in subsets(banks) if len(C)<=K]
    local = max(map(min,zip(*table)))
    causal = min(map(max,table))
    require((local,causal)==(2,3), "powered two histories")
    return dict(circuit_type_field_cases=2*(len(types)+1),
                circuit_1111=dict(columns=len(indices), ranks=ranks), swapped=pairs,
                local_vs_causal=[local,causal])


def greedy(radii):
    intervals = sorted((min(len(radii)-1,i+h),max(0,i-h))
                       for i,h in enumerate(radii))
    chosen = []
    for right, left in intervals:
        if not chosen or chosen[-1] < left:
            chosen.append(right)
    return tuple(chosen)


def visible(n, S):
    return (0,)+tuple(j+1 for j in S if j+1<n)


def edge(S,T):
    return all(j == 0 or j-1 in S for j in T)


def rolling(masks):
    live = set(masks)
    while live:
        new = {T for T in live if any(edge(S,T) for S in live)}
        if new == live:
            return True
        live = new
    return False


def covers(T, radii):
    return all(any(abs(i-j)<=r for j in T) for i,r in enumerate(radii))


def sweep(n,m,weights):
    weight = [mp.mpf(weights[(i+1).bit_length()-1]) for i in range(n)]
    costs = [[w*mp.log(1+abs(i-j),2) for j in range(n)] for i,w in enumerate(weight)]
    # Merge equal breakpoints at working precision. Check every rounded
    # radius independently by comparing against all direct weighted costs.
    eps = mp.mpf("1e-60")
    thresholds = []
    for x in sorted(it.chain.from_iterable(costs)):
        if not thresholds or x-thresholds[-1] > eps:
            thresholds.append(x)
    masks = [S for S in subsets(range(n)) if len(S)<=m]
    results = []
    for e in thresholds:
        radii = [int(mp.floor(mp.power(2,e/w)-1+eps)) for w in weight]
        require(all((abs(i-j)<=radii[i]) == (costs[i][j]<=e+eps)
                    for i,j in it.product(range(n),repeat=2)), "weight inversion")
        post = [S for S in masks if covers(S,radii)]
        pre = [S for S in masks if covers(visible(n,S),radii)]
        require(bool(post)==(len(greedy(radii))<=m), "threshold cover")
        results.append((e,radii,post,rolling(post),rolling(pre)))
    return results


def check_cycle(n,m,radii,cycle):
    old = ()
    for i in range(1,n+2*len(cycle)+1):
        target = cycle[(i-1)%len(cycle)]
        S = tuple(j for j in target if j<i)
        require(len(S)<=m and edge(old,S) and
                (i<n or (S==target and covers(S,radii))), "cycle warm-up")
        old = S


def t3():
    tests = 0
    for n in range(1, 9):
        D = sp.Matrix(n,n,lambda i,j: 1+abs(i-j))
        require(all(D[i,j] <= D[i,k]*D[k,j] for i,j,k in it.product(range(n),repeat=3)),
                "log distance")
        all_sets = list(subsets(range(n), 1))
        for profile in it.product(range(3), repeat=n.bit_length()):
            radii = [profile[(i+1).bit_length()-1] for i in range(n)]
            S = greedy(radii)
            brute = next(B for B in all_sets if all(
                any(abs(i-j)<=r for j in B) for i,r in enumerate(radii)))
            require(len(S)==len(brute), "interval dual")
            ds = np.array([min(abs(i-j) for j in S) for i in range(n)])
            require(np.all(ds <= radii), "coverage")
            f = np.log2(1+ds)
            require(np.all(abs(f[:,None]-f[None,:]) <= np.log2(np.array(D,float))+1e-13),
                    "Lipschitz adversary")
            tests += 1
    g = mp.log(3,2)
    rows = sweep(5,2,(2,1,1/g))
    require(len(rows)==10, "threshold count")
    terminal = next(row for row in rows if row[2])
    post = next(row for row in rows if row[3])
    pre = next(row for row in rows if row[4])
    a = terminal[2]
    close = lambda x,y: abs(x-y)<mp.mpf("1e-60")
    require(close(terminal[0],1) and terminal[1]==[0,1,1,2,2] and
            a==[(0,2),(0,3)] and not rolling(a), "no resurrection")
    require(close(post[0],2/g) and post[1]==[0,1,1,3,3] and
            post[2]==[(0,1)]+a and close(pre[0],1), "rolling optimum")
    edges = [(S,T) for S,T in it.product(post[2],repeat=2) if edge(S,T)]
    require(edges==[((0,1),(0,1)),((0,1),(0,2)),((0,2),(0,1)),
                    ((0,2),(0,3)),((0,3),(0,1))], "complete graph")
    require(covers(visible(5,(0,1)),terminal[1]) and not covers((0,1),terminal[1]),
            "fresh sample visibility")
    check_cycle(5,2,post[1],[(0,1)])
    tiny = sweep(2,1,(1,1))
    require([r[3:] for r in tiny]==[(False,True),(True,True)],"two-age timing")
    compulsory = [S for S in subsets(range(3)) if len(S)<=1 and
                  2 in S and covers(S,[2]*3)]
    require(compulsory==[(2,)] and not rolling(compulsory), "compulsory age")
    isolated = [S for S in subsets(range(2)) if len(S)<=1 and all(
        any((i+1).bit_length()==(j+1).bit_length() for j in S) for i in range(2))]
    require(not isolated, "infeasible isolated levels")
    check_cycle(4,2,[1]*4,[(0,2),(1,3)])
    check_cycle(6,2,[2]*6,[(0,3),(1,4),(2,5)])
    uniform = 0
    for n in range(1,9):
        for m in range(1,n+1):
            masks = [S for S in subsets(range(n),1) if len(S)<=m]
            def allowed(h):
                return [S for S in masks if covers(S,[h]*n)]
            static = next(h for h in range(n) if allowed(h))
            dyn = next(h for h in range(n) if rolling(allowed(h)))
            require((static,dyn)==(math.ceil((n-m)/(2*m)),math.ceil(n/m)-1),
                    "persistent rolling gap")
            if (n,m)==(4,2):
                require(not any(edge(S,S) for S in allowed(dyn)), "nonstationary optimum")
            uniform += 1
    return dict(profile_tests=tests, static_masks=a, thresholds=len(rows), edges=edges,
                terminal_radii=terminal[1], rolling_radii=post[1], uniform_cases=uniform,
                errors=[mp.nstr(r[0],15) for r in (terminal,pre,post)])


def jordan_coeff(S, k):
    j = S[-k]
    return j-k, sp.Rational(math.prod(x-j for x in S[len(S)-k+1:]),
                            math.factorial(j-1))


def t4():
    t = sp.Symbol("t")
    minors = 0
    # Normalized power with b/rho=1. Include nonconsecutive columns.
    d = 5
    L = sp.Matrix(d,d,lambda i,j: sp.expand_func(sp.binomial(t,j-i))
                  if j>=i else 0)
    for S in subsets(range(1,d+1),1):
        R = L[:len(S), [j-1 for j in S]]
        poly = sp.Poly(R.det(),t)
        factors = [jordan_coeff(S,k) for k in range(1,len(S)+1)]
        require((poly.degree(), poly.LC()) ==
                (sum(e for e,c in factors), math.prod(c for e,c in factors)),
                "leading exterior coefficient")
        minors += 1
    rho, b = mp.mpf(3)/4, mp.mpf(9)/8
    T = 20000
    d = 4
    ratio = b/rho
    worst = mp.mpf(0)
    for s in range(1,d+1):
        values = []
        for S in it.combinations(range(1,d+1),s):
            M = mp.matrix([[mp.binomial(T,j-i)*ratio**(j-i) if j>=i else 0
                            for j in S] for i in range(1,d+1)])
            sv = list(mp.svd(M,compute_uv=False))
            values.append(sv)
            for k in range(1,s+1):
                e,c = jordan_coeff(S,k)
                target = mp.mpf(int(c.p))/int(c.q)*(ratio*T)**e
                worst = max(worst,abs(sv[k-1]/target-1))
        for k in range(s):
            require(all(v[k]>values[0][k] for v in values[1:]), "best raw columns")
    require(worst < mp.mpf(".001"), "singular asymptotics")
    for m in range(d):
        for r in range(d-m):
            e,c = jordan_coeff(tuple(range(1,d-m+1)),r+1)
            g,f = jordan_coeff(tuple(range(1,d+1)),r+m+1)
            require(e-g == m and c/f == sp.Rational(math.factorial(r),math.factorial(r+m)),
                    "raw/dense penalty")
    early = sp.eye(3)+sp.Matrix([[0,1,0],[0,0,1],[0,0,0]])
    require([max((early[:,S].T*early[:,S]).eigenvals()) for S in ([0,1],[0,2])]
            == [(3+sp.sqrt(5))/2,2], "not every horizon")
    I = sp.eye(3)
    K = sp.Matrix([[0,2,0],[-2,0,1],[0,-1,0]])
    Q = (I-K)*(I+K).inv()
    require((Q**9).T*(Q**9)==I, "Cayley")
    J = sp.eye(3)*sp.Rational(1,2)
    J[0,1] = J[1,2] = 1
    require((J**12).rank()==3 and (J-sp.eye(3)/2)**3==sp.zeros(3),
            "stable vs nilpotent")
    horizons = [4, 8, 16, 32]
    for n in horizons:
        M = .5*np.eye(n+1)+np.eye(n+1,k=1)
        v = np.linalg.svd(np.linalg.matrix_power(M,n),compute_uv=False)[0]
        require(1.5**n/math.sqrt(n+1)<=v<=1.5**n, "transient")
    return dict(minors=minors, precision=mp.mp.dps, horizon=T,
                max_relative_error_below="0.001", stable_rank_exact=int((J**12).rank()),
                transient_horizons=horizons)


def extra_checks():
    # Verify optimal rank interpolation on a nonparallel alphabet; separately
    # test the coordinatewise direct and converse inequalities on every mask.
    A = sp.ImmutableMatrix([[1,0,1],[0,1,1]])
    R = [min(rank(A,S) for S in it.combinations(range(3),k)) for k in range(4)]
    K = sp.kronecker_product(A,A)
    Q = [min(rank(K,S) for S in it.combinations(range(9),k)) for k in range(10)]
    require(all(Q[i*j] <= R[i]*R[j] for i in range(4) for j in range(4)),
            "product capacity")
    M = sp.ImmutableMatrix([[1,1,0],[0,0,1]])
    B = sp.kronecker_product(M,M)
    p = price(M,(1,1,1))[1]
    W = [9*x*y for x,y in it.product(p,repeat=2)]
    for t in sorted(set(W)):
        S = [i for i,x in enumerate(W) if x<=t]
        require(rank(B,S)<=t and 9*rank(B,S)==sum(W[i] for i in S),
                "complete sublevel equality")
    count = 0
    for S in subsets(range(9),1):
        count += 1
        require(sum(W[i] for i in S)<=9*rank(B,S), "threshold converse")
    # A one-state real recurrence with orthogonal transition cannot realize
    # two isolated consecutive copies; an absorbing reset can.
    a, b, c, d, u = sp.symbols("a b c d u")
    bad = sp.groebner([a*b-1,c*d-1,a*u*d,u*u-1],a,b,c,d,u)
    require(list(bad)==[1], "unitary obstruction")
    # Exact zero-error independent directions imply a sharp feedback tradeoff.
    for n in range(1,5):
        for f in range(1,n+1):
            value = min(max(labels.count(i) for i in range(f))
                        for labels in it.product(range(f),repeat=n))
            require(value==math.ceil(n/f), "balanced addresses")
    return {"base":R, "square":Q, "unitary_ideal":str(list(bad)[0]), "threshold_cases":count}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exists(path):
    # Only a genuinely absent entry counts as missing, never a broken
    # symlink, unreadable path or other stat error.
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def select_bundle():
    """Select by occupancy, never by basename, CWD or successful hashes."""
    require(not HERE.is_symlink(), "use the original checker, not a symlink")
    used = {}
    for name, names in LAYOUTS.items():
        files = tuple(HERE.parent / n for n in names)
        for path in files:
            require(not path.parent.is_symlink(), "symlinked bundle directory")
        hits = [n for n,p in zip(names, files) if exists(p)]
        if hits:
            used[name] = hits
    require(used, "missing anonymous manuscript: paper.tex")
    require(len(used) == 1, "ambiguous or split bundle: " + str(used))
    layout, = used
    names = LAYOUTS[layout]
    tex, pdf, cert = files = tuple(HERE.parent / n for n in names)
    for n,p in zip(names, files):
        if exists(p):
            require(stat.S_ISREG(p.lstat().st_mode), "not a regular file: " + n)
    require(exists(tex), "missing anonymous manuscript: " + names[0])
    for p,n in zip((tex,pdf), names[:2]):
        if p == tex or exists(p):
            require(digest(p) == BOUND[p.suffix[1:]],
                    "manuscript byte mismatch: " + n)
    return layout, cert, exists(pdf)


def run():
    # Stable witness IDs, not section numbers: T1 = cut/feedback,
    # T2 = finite reduction and common powers, T3 = rolling, T4 = Jordan.
    return {"schema": "shared-rank-v3", "source_sha256": digest(HERE),
            "release_sha256": BOUND, "T1": t1(), "T2_finite": t2_finite(),
            "T2_power": t2_power(), "extensions": power_extensions(),
            "additional": extra_checks(), "T3": t3(), "T4": t4()}


def check_totals(report):
    # Independent counts of nonempty masks, level profiles and minors.
    t = report["T2_power"]
    require(t["chain_cases"] == 2*(2**9-1) == sum(c for _,c in t["ranks"])
            and t["ranks"] == [(1,31),(2,162),(3,366),(4,463)],
            "reported chain count or rank histogram")
    require(report["T3"]["profile_tests"] == sum(3**n.bit_length() for n in range(1,9)),
            "reported profile count")
    require(report["T4"]["minors"] == 2**5-1, "reported minor count")
    ext = report["extensions"]
    require(ext["circuit_type_field_cases"] == 2*(math.comb(5,3)+1)
            and ext["circuit_1111"] == {"columns": 24, "ranks": {"Q": 23, "F2": 23}},
            "reported circuit results")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Use adjacent files or ../blind/paper.tex and "
               "../evidence/t04_certificate.json relative to the checker. "
               "Optional paper.pdf goes with TeX. Never mix layouts. "
               "--write creates a missing certificate or checks identical bytes.")
    modes = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--write", "--check", "--check-numeric"):
        modes.add_argument(flag,action="store_true")
    parser.add_argument("--standalone",action="store_true",
                        help="allow missing certificate for --check-numeric only; TeX required")
    args = parser.parse_args()
    require(not args.standalone or args.check_numeric, "standalone is numeric only")
    layout, cert, pdf = select_bundle()
    had_cert = exists(cert)
    tex_name, pdf_name, cert_name = LAYOUTS[layout]
    report = run()
    # Validate reported fields after assembly, even with no reference file.
    cut = report["T1"]
    require(cut["gap_sum"] == 7 and cut["log_cost_products"] ==
            [3**cut["gap_sum"], 3**2] and cut["branches"]==18 and
            cut["distinct_addresses"]==6, "reported placement fields")
    check_totals(report)
    raw = (json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    require(select_bundle() == (layout, cert, pdf) and exists(cert) == had_cert,
            "bundle changed during computation")
    created = args.write and not had_cert
    if created:
        cert.parent.mkdir(exist_ok=True)
        with cert.open("xb") as out:
            out.write(raw)
    present = exists(cert)
    require(present or (args.standalone and not had_cert),
            "missing certificate: " + cert_name + "; use --check-numeric "
            "--standalone for witness replay")
    if present:
        require(cert.read_bytes() == raw,
                "certificate bytes disagree with recomputation: " + cert_name)
    status = "CREATED" if created else "MATCH" if present else "WITNESSES_ONLY"
    print(status, "numeric" if args.check_numeric else "write" if args.write else "check",
          hashlib.sha256(raw).hexdigest(), "chain", report["T2_power"]["chain_cases"],
          "profiles", report["T3"]["profile_tests"], "minors", report["T4"]["minors"],
          "layout="+layout, "TeX=checked:"+tex_name,
          ("PDF=checked:" if pdf else "PDF=absent:")+pdf_name,
          ("certificate=compared:" if present else "certificate=absent (witnesses only):")
          +cert_name)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit("FAIL: " + str(error)) from None
