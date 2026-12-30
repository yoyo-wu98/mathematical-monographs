#!/usr/bin/env python3
"""T05: finite witnesses, exact dynamic programs and independent numerical checks."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product, combinations
import json
from math import comb, prod, isqrt
from pathlib import Path
import sys

HERE = Path(__file__).resolve()


def certificate_path(explicit, writing):
    if explicit is not None:
        return explicit
    local = HERE.with_name("t05_certificate.json")
    if local.is_symlink() and writing:
        raise ValueError("supply --cert PATH instead of writing through a link")
    if local.exists() or local.is_symlink() or HERE.parent.name != "code":
        return local
    other = HERE.parents[1] / "evidence" / local.name
    if not writing:
        return other
    # Never infer permission to overwrite a sibling from a directory name.
    # Explicitly structured invocation from the root, with a separate paper
    # and an existing evidence directory. No flat paper may be present.
    root = HERE.parents[1]
    papers = ("paper.tex", "paper.pdf")
    if (root == Path.cwd().resolve()
            and any((root / "blind" / p).is_file() for p in papers)
            and not any((HERE.parent / p).exists() for p in papers)
            and other.parent.is_dir() and not other.is_symlink()
            and not other.parent.is_symlink()):
        return other
    raise ValueError("ambiguous layout: supply --cert PATH for writing")


half = F(1, 2)


def need(condition, label):
    if not condition:
        raise ValueError(label)


def reject(fn, expected):
    try:
        fn()
    except ValueError as exc:
        need(str(exc) == expected, "unrelated rejection")
    else:
        raise ValueError("surviving semantic mutation: "+expected)


def tensor(a, b):
    return [[x*y for x in r for y in s] for r in a for s in b]


def direct(a, b):
    return ([r + [0]*len(b[0]) for r in a] +
            [[0]*len(a[0]) + r for r in b])


def leak(a):
    need(all(sum(row) == 1 and min(row) >= 0 for row in a), "channel")
    return sum(map(max, zip(*a)))


def algebra():
    a = [[F(9, 10), F(1, 10)], [F(1, 10), F(9, 10)]]
    b = [[F(2, 3), F(1, 3)], [F(1, 3), F(2, 3)]]
    g = [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]
    need(leak(g) < leak(a) and leak(direct(a, b)) == leak(a)+leak(b)
         and leak(tensor(a, b)) == leak(a)*leak(b), "channel laws")
    # A menu consists of sparse cost measures; multiplication before convexification.
    A = [{(0, 0): half}, {(1, 0): half, (1, 1): F(1, 3)}]
    B = [{(0, 0): F(2, 3)}, {(0, 1): F(4, 5)}]
    def combine(f, g, mul):
        if not mul:
            return {k: f.get(k, 0)+g.get(k, 0) for k in f.keys() | g.keys()}
        r = defaultdict(F)
        for (i, j), a0 in f.items():
            for (k, l), b0 in g.items():
                r[i+k, j+l] += a0*b0
        return r
    count = 0
    for x, y in product([F(i, 8) for i in range(9)], repeat=2):
        count += 1
        def env(menu):
            return max(sum(v*x**i*y**j for (i, j), v in p.items()) for p in menu)
        for mul in (True, False):
            need(env([combine(f, g, mul) for f, g in product(A, B)]) ==
                 (env(A)*env(B) if mul else env(A)+env(B)), "menu")
    return dict(channel=leak(a), garbled=leak(g), grid=count)


def rates():
    s = F(9, 10)
    # a fresh tasks, h hard flags, easy and resolved leaves factored out.
    @lru_cache(None)
    def dp(a, h, k, l):
        z = half**(a+h)
        if k and a:
            z = max(z, (s*dp(a-1, h, k-1, l)+dp(a-1, h+1, k-1, l))/2)
        if l and h:
            z = max(z, s*dp(a, h-1, k, l-1))
        return z

    @lru_cache(None)
    def pooled(a, h, b):
        z = half**(a+h)
        if a and b:
            z = max(z, (s*pooled(a-1, h, b-1)+pooled(a-1, h+1, b-1))/2)
        if h and b:
            z = max(z, s*pooled(a, h-1, b-1))
        return z

    def disc(x, y):
        return max(half, x*(s+max(half, s*y))/2)
    vals = [pooled(1, 0, b) for b in range(3)]
    need(vals == [half, F(7, 10), s], "single")
    x = F(4, 5)
    cap = max(v*x**i for i, v in enumerate(vals))
    need(disc(x, x) == F(81, 125) > cap == F(72, 125), "strict tilt")
    need(1+x/(1+x) == F(13, 9), "slope")
    static = max(vals[0]**(9-i-j)*vals[1]**i*vals[2]**j
                 for i in range(10) for j in range(10-i) if i+2*j <= 13)
    need(static == vals[1]**5*s**4 < disc(x, x)**9/x**13, "caps")
    need(pooled(2, 0, 3) == F(18, 25) > vals[1]*s, "finite pooling")
    for n in range(1, 8):
        for i in range(n+1):
            for j in range(n+1):
                for a, b in [(x, x), (half, x), (x, F(1)), (F(1), half)]:
                    need(dp(n, 0, i, j)*a**i*b**j <= disc(a, b)**n, "two resources")
            # Single paid signal task, optimal on every label by symmetry.
            need(dp(n, 0, i, 0) == vals[1]**i*half**(n-i), "rigid")
    # Count just the paths on which the full policy fits.
    lo = sum(comb(9, i) for i in range(5))*s**9/2**9
    need(static < lo <= pooled(9, 0, 13) <= disc(x, x)**9/x**13, "type")
    # Simultaneous cost transport: supply all atoms of the full n-task tree
    # using a uniform lottery over caps, then multiply its mass by n+1.
    # Evaluate the tail contribution at each cost without double counting.
    for n in range(1, 9):
        supply = [pooled(n, 0, n+i) for i in range(n+1)]
        atoms = [F(comb(n,i), 2**n)*s**n for i in range(n+1)]
        need(sum(atoms) == s**n, "successful cost mass")
        for i, z in enumerate(atoms):
            need(z <= sum(atoms[:i+1]) <= supply[i], "cost transport")
        need(sum(z*x**(n+i) for i,z in enumerate(atoms)) == disc(x,x)**n,
             "discounted full optimum")
    # Worst input vector game: costly perfect label or random guess,
    # asymmetric costs (1,0) and (0,1) for two announced types.
    # Each task has a hidden fair sign in addition to the type.
    for n in range(1, 7):
        for k in range(n+1):
            for l in range(n+1):
                worst = min(half**(n-min(a,k)-min(n-a,l)) for a in range(n+1))
                # Announced type is free to observe. Each pure type
                # gives an upper bound at one of the two axis prices.
                dual = min(max(half,min(x1,x2))**n/(x1**k*x2**l)
                           for x1,x2 in product((half,F(1)),repeat=2))
                need(worst == dual == half**(n-min(k,l)), "worst resource")
    # Independent vs shared hidden answer with one perfect query.
    def predict(joint):
        return sum(max(sum(w for (i,j), w in joint.items() if (i,j)==(a,b))
                       for b in range(2)) for a in range(2))
    shared = predict({(0,0): half, (1,1): half})
    independent = predict({e: half**2 for e in product(range(2), repeat=2)})
    need(shared == 1 > independent == half, "correlation")
    tail = F(sum(comb(8, i) for i in (7, 8)), 2**8)
    need(tail == F(9,256), "forced completion")
    # Differentiate a nested safe tree by propagating (mean, derivative)
    # through normalized exponential tilts of the unperturbed child values.
    def tilted(tree):
        if isinstance(tree, int):
            return F(tree), F(), [(F(1), tree)]
        fee, branches = tree
        children = [(w, *tilted(t)) for w, t in branches]
        center = sum(w*v for w, v, _, _ in children)
        derivative = sum(w*(d+(v-center)*v) for w, v, d, _ in children)
        paths = [(w*z, fee+u) for w, _, _, sub in children for z, u in sub]
        return fee+center, derivative, paths
    derivs = []
    for tree in [(1, [(half, 0), (half, (0, [(half, 1), (half, 3)]))]),
                 (0, [(F(2, 3), 1), (F(1, 3), 4)]), 2]:
        mean, deriv, paths = tilted(tree)
        need(mean == sum(w*u for w, u in paths) == 2 and
             deriv == sum(w*(u-mean)**2 for w, u in paths), "safe tilt")
        derivs.append(deriv)
    need(derivs[0] > 0 and derivs[1] > 0 and not derivs[2], "tilt depth")
    # Randomizing a reservation (1 or 2) vs a branch-dependent query.
    need((vals[1]+vals[2])/2 == F(4,5) < s and (1+half) == F(3,2),
         "expected budget")
    return dict(single=vals, tilt=disc(x, x), reserved=cap, pooled_2=pooled(2, 0, 3),
                static_2=vals[1]*s, static_9=static, pooled_9=pooled(9, 0, 13),
                exponent_base_9=disc(x, x)**9/x**13, rigid_5=dp(5, 0, 3, 0),
                shared_2=shared, independent_2=independent, forced_tail_8=tail,
                tilt_derivatives=derivs)


def vector_game():
    # Given all flags and fair signs, one fair guess per excess flag
    # is unavoidable. Convolve independent biased flags in integer units.
    qs = (F(1, 3), F(2, 3))
    def at_price(x, y):
        return min(q*max(x, half)+(1-q)*max(y, half) for q in qs)
    sides = [at_price(x, y) for x, y in [(half, 1), (1, half)]]
    # At equal discounts sqrt(1/2), every color is bought. Work in squares.
    mid_sq = prod((half, F(1)))
    need(mid_sq > half**2 and mid_sq > prod(sides), "nonconvex")
    pooled_sq = min(sides)**2/half
    need(pooled_sq == 4*prod(qs), "balanced lower root")
    def paid(q, r, b):
        return q*(1 if r else half)+(1-q)*(1 if b else half)
    q0 = max(qs)
    # Equalize single reservations with a double reservation, not with guessing.
    x, y = paid(q0, 0, 1), paid(q0, 1, 0)
    upper = max(paid(q0, a, b)*x**a*y**b for a, b in product(range(2), repeat=2))
    reserved_sq = upper**2/(x*y)
    need(all(paid(q, 1, 0)*paid(q, 0, 1) == reserved_sq for q in qs), "AM-GM")
    @lru_cache(None)
    def cap(n, a, b):
        # Bellman converse for arbitrary reservation lists at constant bias.
        if not n:
            return F(1)
        return max(paid(q0, i, j)*cap(n-1, a-i, b-j)
                   for i, j in product(range(2), repeat=2) if i <= a and j <= b)
    checks = 0
    examples = []
    for m in range(1, 16):
        n = 2*m
        pooled, lottery = [], []
        for k in range(n+1):
            flags, assignment = [F(1)], [F(1)]
            for q in [qs[0]]*k+[qs[1]]*(n-k):
                for v, a, b in [(flags, q, 1-q),
                                (assignment, paid(q, 1, 0), paid(q, 0, 1))]:
                    v.append(F())
                    for j in reversed(range(len(v))):
                        v[j] = b*v[j]+(a*v[j-1] if j else 0)
            need(sum(flags) == 1, "flag convolution")
            pooled.append(sum(p*half**abs(j-m) for j, p in enumerate(flags)))
            lottery.append(assignment[m]/comb(n, m))
            checks += 1
        P, R = min(pooled), min(lottery)
        need(comb(n, m)*prod(qs)**m <= P <= pooled_sq**m, "pooled bounds")
        need(R == cap(n, m, m) == reserved_sq**m, "reservation DP")
        if m <= 3:
            examples.append((n, P, R))
    need(examples[0][1:] == (F(13, 18), F(5, 9)), "two jobs")
    with localcontext() as ctx:
        ctx.prec = 50
        p, r = dec(pooled_sq).sqrt(), dec(reserved_sq).sqrt()
        gap = p.ln()-r.ln()
        need(abs(gap-dec(pooled_sq/reserved_sq).ln()/2) < D('1e-47'), "log gap")
        return dict(endpoint=sides, midpoint_squared=mid_sq, types=checks,
                    examples=examples, pooled_pair=pooled_sq, reserved_pair=reserved_sq,
                    pooled_per_job=p, reserved_per_job=r, log_premium=gap)


def dec(x):
    return D(x.numerator)/D(x.denominator)


def errors_lp(pts, delta):
    # Exact simplex for the dual in (v,lambda0,lambda1)>=0:
    # v + (delta0-alpha)*l0 + (delta1-beta)*l1 <= cost.
    # A slack basis is feasible. Keep the three nonbasic columns and RHS.
    trees = sorted((a, b, c) for (a, b), c in pts.items())
    tab = [[F(1), delta[0]-a, delta[1]-b, c] for a, b, c in trees]
    tab.append([F(-1), F(), F(), F()])
    basic, free = list(range(3, 3+len(trees))), list(range(3))
    while True:
        enter = [j for j in range(3) if tab[-1][j] < 0]
        if not enter:
            break
        j = min(enter, key=free.__getitem__)  # Bland's rule
        leave = [i for i in range(len(trees)) if tab[i][j] > 0]
        need(leave, "infeasible error targets")
        i = min(leave, key=lambda k: (tab[k][-1]/tab[k][j], basic[k]))
        pivot = tab[i][j]
        tab[i][j] = F(1)
        tab[i] = [z/pivot for z in tab[i]]
        for k, row in enumerate(tab):
            if k != i and row[j]:
                mul = row[j]
                row[j] = F()
                tab[k] = [z-mul*t for z, t in zip(row, tab[i])]
        basic[i], free[j] = free[j], basic[i]
    sol = dict(zip(basic, (row[-1] for row in tab)))
    v, l, r = [sol.get(k, F()) for k in range(3)]
    # Nonbasic slack prices reconstruct a primal lottery of actual trees.
    weights = [(tab[-1][j], *trees[k-3]) for j, k in enumerate(free)
               if k >= 3 and tab[-1][j]]
    need(sum(w for w, *_ in weights) == 1 and all(w > 0 for w, *_ in weights), "LP mass")
    a, b, c = [sum(z[0]*z[k] for z in weights) for k in (1, 2, 3)]
    need(a <= delta[0] and b <= delta[1] and c == v == tab[-1][-1], "LP primal")
    need(min(l, r) >= 0 and
         min(c0+l*(a0-delta[0])+r*(b0-delta[1]) for a0, b0, c0 in trees) == v,
         "LP dual")
    return dict(cost=c, errors=(a, b), multipliers=(l, r), primal=weights,
                constraint_count=len(trees))


def committee():
    # Full conditional confusion tensor. Symbols 0,1 at specialists are
    # verdicts, not flags. A miss is distinguished by '-'.
    rows = []
    for y, active, erased, flip in product(range(2), repeat=4):
        gate = '?' if erased else 'AB'[active]
        obs = [gate, '-', '-']
        obs[1+active] = str(y ^ flip)
        w = half * F(1 if erased else 3, 4) * F(1 if flip else 9, 10)
        rows.append((y, tuple(obs), w))
    need(all(sum(w for t, _, w in rows if t == y) == 1 for y in (0, 1)), "rows")
    costs = (1, 6, 8)
    sites = (1, 2, 3)
    def width(S):
        return max([0]+[sites[i] for i in S])
    sets = [frozenset(s) for k in range(4) for s in combinations(range(3), k)]
    for u, v in product(sets, repeat=2):
        need(width(u)+width(v) >= width(u | v)+width(u & v), "width")
    # Non-collinear 3-by-4 corners, including a coincident site.
    points = [(3, 0), (0, 4), (3, 4), (3, 0)]
    # Every distinct corner is extreme, so a shortest polygonal tour
    # gives the perimeter; segment endpoints are traversed twice.
    from itertools import permutations
    def planar(s):
        def distance(x, y):
            d = sum((a-b)**2 for a, b in zip(x, y))
            need(isqrt(d)**2 == d, "integer distances")
            return isqrt(d)
        def tour(z):
            path = ((0, 0),)+z+((0, 0),)
            return sum(distance(x, y) for x, y in zip(path, path[1:]))
        return half*min(tour(z) for z in permutations(set(points[i] for i in s)))
    W = {frozenset(z): planar(z) for k in range(5) for z in combinations(range(4), k)}
    need(W[frozenset((0, 1))] == 6 and all(
         W[u]+W[v] >= W[u | v]+W[u & v] for u, v in product(W, repeat=2)), "planar")

    # Keep both class-conditional errors; dominance compression occurs
    # only for identical error pairs. Bill the whole visited set at leaves.
    from math import lcm
    den = lcm(*(w.denominator for _, _, w in rows))
    units = [int(w*den) for _, _, w in rows]
    need(all(F(u, den) == w for u, (_, _, w) in zip(units, rows)), "atom grid")
    @lru_cache(None)
    def frontier(ids, left, seen, reads, wire):
        m0, m1 = [sum(units[j] for j in ids if rows[j][0] == y) for y in (0, 1)]
        price = (m0+m1)*(sum(costs[i] for i in seen)+wire*width(seen))
        best = {(m0, 0): price, (0, m1): price}
        for i in sorted(left) if reads else ():
            children = defaultdict(list)
            for j in ids:
                children[rows[j][1][i]].append(j)
            work = {(0, 0): 0}
            for child in children.values():
                sub = frontier(tuple(child), left-{i}, seen | {i}, reads-1, wire)
                tmp = {}
                for ((a, b), c), ((u, v), z) in product(work.items(), sub.items()):
                    key = (a+u, b+v)
                    tmp[key] = min(tmp.get(key, c+z), c+z)
                work = tmp
            for key, c in work.items():
                best[key] = min(best.get(key, c), c)
        return best

    target = (F(1, 8), F(1, 8))
    def solve(wire, depth, allowed):
        pts = {}
        for left in allowed:
            tab = frontier(tuple(range(len(rows))), left, frozenset(), depth, wire)
            for (a, b), c in tab.items():
                key, price = (F(a, den), F(b, den)), F(c, 2*den)
                pts[key] = min(pts.get(key, price), price)
        return errors_lp(pts, target)
    regimes = {}
    for wire in (True, False):
        full = solve(wire, 3, [sets[-1]])
        pair = solve(wire, 3, [u for u in sets if len(u) <= 2])
        adaptive = solve(wire, 2, [sets[-1]])
        regimes['wire' if wire else 'fees'] = dict(
            full=full, pair=pair, adaptive=adaptive, gap=pair['cost']-full['cost'])
    full = regimes['wire']['full']
    need(full['cost'] == F(337, 32), "attaining mixture")
    # Directly audit the proposed randomized cascade, including errors by class.
    for y in range(2):
        err = cost = deep = F()
        for t, obs, w in rows:
            if t != y:
                continue
            for follow, pr in [(False, F(1, 4)), (True, F(3, 4))]:
                path = [0]
                if obs[0] != '?' or follow:
                    path.append(2 if obs[0] == 'B' else 1)
                    if obs[path[-1]] == '-':
                        path.append(2)
                err += w*pr*(half if len(path) == 1 else int(obs[path[-1]] != str(y)))
                cost += w*pr*(width(path)+sum(costs[i] for i in path))
                deep += w*pr*(len(path) == 3)
        need((err, cost, deep) == (F(1, 8), full['cost'], F(3, 32)), "cascade")
    return dict(**regimes, gap=regimes['wire']['gap'], depth3=deep, planar_pairs=len(W)**2)


def mask_opt(edges, charges):
    # charges are exp(t.c), kept rational. Find a certifying edge law:
    # equal worst discounted products on its support saturate the entropy dual.
    need(len(edges) == len(charges) and min(charges) >= 1, "mask prices")
    Z = sum(charges)
    law = [F(c, Z) for c in charges]
    J = min(w/c for w, c in zip(law, charges))
    need(J*Z == 1 and sum(law) == 1, "equalization")
    def counts(n, k):
        if k == 1:
            yield (n,)
        else:
            for i in range(n+1):
                for suffix in counts(n-i, k-1):
                    yield (i,)+suffix
    for n in range(1, 13):
        for weights in counts(n, len(edges)):
            marginals = [defaultdict(F) for _ in edges[0]]
            for edge, count in zip(edges, weights):
                for table, j in zip(marginals, edge):
                    table[j] += F(count, n)
            vals = [prod(p[j] for p, j in zip(marginals, e))/c
                    for e, c in zip(edges, charges)]
            I = min(vals)
            if I and all(not w or v == I for v, w in zip(vals, weights)):
                # Evaluate exp(-n objective) independently via marginal counts.
                dual = prod(v**int(v*n) for p in marginals for v in p.values())
                dual /= prod(F(c)**w for c, w in zip(charges, weights))
                need(I**n == dual and I <= J, "priced entropy dual")
                # exp(D_infinity) uses the full product, including missed mass.
                ratios = [g/prod(p[j] for p, j in zip(marginals, e))
                          for g, e in zip(law, edges)]
                need(max(ratios) == J/I, "product approximation")
                return dict(joint=J, independent=I, primal=law,
                            rho=[F(w, n) for w in weights], products=vals)
    raise ValueError("no exact entropy witness on search grid")


def persuasion():
    # Reconstruct posteriors from state-dependent signal kernels.
    vectors = ((1, 1, -1, -1), (1, -1, 1, -1))
    def post(i, s):
        return [F(1+s*x, 4) for x in vectors[i]]
    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))
    axes = list(product(range(2), repeat=2))
    def law(weights):
        prior = [F()]*16
        cov = [[F()]*4 for _ in range(4)]
        for (i, j), w in zip(axes, weights):
            for s, t in product((-1, 1), repeat=2):
                a, b = post(i, s), post(j, t)
                u = [dot(a, vectors[k])*dot(b, vectors[l]) for k, l in axes]
                need(dot(u, u) == 1, "contact")
                for r, v in enumerate(product(a, b)):
                    prior[r] += w*v[0]*v[1]/4
                for k, l in product(range(4), repeat=2):
                    cov[k][l] += w*u[k]*u[l]/4
        need(set(prior) == {F(1, 16)}, "Bayes")
        need(all(cov[i][j] == (weights[i] if i == j else 0)
                 for i, j in product(range(4), repeat=2)), "covariance")
        # A diagonal matrix: the diagonal itself is its full spectrum.
        return [cov[i][i] for i in range(len(cov))]
    together = law([half, F(), F(), half])
    separate = law([F(1, 4)]*4)
    matched = [together[i] for i in (0, 3)]
    independent = [separate[i] for i in (0, 3)]
    need(min(matched) == half > min(independent) == F(1, 4), "mask")

    # Condition forward from the sixteen state pairs and the announced indices.
    # Evaluate the receiver's original quadratic utility at its maximizer.
    states = list(product(range(4), repeat=2))
    def features(a, b):
        return [vectors[k][a]*vectors[l][b] for k, l in axes]
    payoff = {}
    for i, j in axes:
        cells = defaultdict(list)
        for a, b in states:
            cells[vectors[i][a], vectors[j][b]].append(features(a, b)[::3])
        value = F()
        for zs in cells.values():
            x = [F(sum(col), len(zs)) for col in zip(*zs)]
            conditional = sum(2*dot(x, z)-dot(x, x) for z in zs)/len(zs)
            need(conditional == dot(x, x), "best response")
            value += F(len(zs), len(states))*conditional
        payoff[i, j] = value
    def incentives(A):
        switch, uniform = [], []
        for agent, i in axes:
            def u(a, b):
                return A[(a, b) if agent == 0 else (b, a)]
            switch.append(u(1-i, i)-u(i, i))
            uniform.append(half*sum(u(1-i, j)-u(i, j) for j in range(2)))
        need(set(switch) == {-1} and set(uniform) == {0}, "obedience")
        return switch, uniform
    switch, uniform = incentives(payoff)
    reject(lambda: incentives(dict.fromkeys(axes, F())), "obedience")

    # Add point masses: compute the entire revelation matrix and test whether
    # the exclusive-axis premise remains valid on the expanded list.
    contacts = [post(i, s) for i, s in product(range(2), (-1, 1))]
    points = [[F(a == b) for a in range(4)] for b in range(4)]
    def exclusive(C):
        for c in C:
            u = [dot(c, row) for row in vectors]
            need(sorted(map(abs, u)) == [0, 1], "non-axis contact")
    exclusive(contacts)
    reject(lambda: exclusive(contacts+points), "non-axis contact")
    reveal = [features(*s) for s in states]
    moment = [[F(sum(z[i]*z[j] for z in reveal), len(states))
               for j in range(4)] for i in range(4)]
    need(all(x == int(i == j) for i, row in enumerate(moment)
             for j, x in enumerate(row)), "revelation moment")
    reveal_I = min(moment[i][i] for i in (0, 3))
    reveal_J = F(max(abs(x)**2 for row in reveal for x in row))
    need(reveal_J == reveal_I > min(matched), "expanded contacts")
    masks = {}
    for k in range(1, len(axes)+1):
        for E in combinations(axes, k):
            sol = mask_opt(E, [1]*k)
            rectangle = prod(len(set(v)) for v in zip(*E)) == k
            need((sol['joint'] == sol['independent']) == rectangle, "rectangle")
            masks[E] = sol
    # A diagonal mask with free matches and unit-cost misses: checking
    # all nonempty product supports is exact for the zero-cap obstruction.
    alphabet = (0, 1)
    supports = [s for k in (1, 2) for s in combinations(alphabet, k)]
    diagonal = {z for z in axes if z[0] == z[1]}
    feasible = [set(product(a, b)) for a, b in product(supports, repeat=2)
                if set(product(a, b)) <= diagonal]
    cap_hits = max(int(diagonal <= s) for s in feasible)
    need(not cap_hits and masks[tuple(sorted(diagonal))]['independent'] > 0,
         "off-mask hard cap")
    L = tuple(axes[:3])
    unpriced = masks[L]
    costs = [(0, 0), (1, 0), (0, 1)]
    priced = mask_opt(L, [2**sum(u) for u in costs])
    flat = mask_opt(axes, [1, 2, 3, 6])
    twisted = mask_opt(axes, [2, 1, 1, 2])
    need(flat['joint'] == flat['independent'] and
         twisted['joint'] > twisted['independent'], "priced rectangle")
    # Non-axis contact example: isotropic optimum from a balanced pair
    # of orthonormal directions, with matching primal and tensor dual.
    u,v = (F(3,5),F(4,5)),(-F(4,5),F(3,5))
    legs = [[x*y for x,y in product(a,b)] for a,b in product((u,v),repeat=2)]
    for i,j in product(range(4),repeat=2):
        need(sum(l[i]*l[j] for l in legs)/4 == F(i==j,4), "tensor primal")
    need(all(dot(l,l)/4 == F(1,4) for l in legs), "trace-one product dual")
    return dict(matched=matched, independent=independent, L_joint=unpriced['joint'],
                L_product=unpriced['independent'], L=unpriced, priced=priced,
                rectangular=[flat, twisted], masks=len(masks), zero_cap=cap_hits,
                full_product=min(separate), full_matched=min(together),
                spectra=[sorted(together), sorted(separate)],
                expanded=[reveal_J, reveal_I], switch=switch, uniform=uniform,
                payoffs=[payoff[e] for e in axes])


def round_toward_zero(x, b):
    v = abs(x)*2**b
    return (1 if x >= 0 else -1)*(int(v)+int(v-int(v) > half))


def tv_floor(p, e, b):
    c = (D(1)/2**(b+1)).exp()
    return max(D(0), p-c*e, (1-e)-c*(1-p))


def quantized():
    # Enclose natural logs with the positive atanh expansion and geometric tail.
    def bounds(r):
        x = (r-1)/(r+1)
        n = 32
        t = 2*sum(x**(2*i+1)/(2*i+1) for i in range(n))
        return t, t+2*x**(2*n+1)/(2*n+1)/(1-x*x)
    weak, strong = F(3, 5), F(9, 13)
    p = F(15, 16)*weak+strong/16
    q = (p-half)/(strong-half)
    need(q == F(11, 20) and p == F(63, 104), "noise")
    # Certified rounding for each likelihood ratio. For the nonneutral
    # rational ratios in these examples the enclosure avoids half ties.
    @lru_cache(None)
    def label(a, b):
        if a == half:
            return 0
        lo, hi = bounds(a/(1-a))
        k = int(lo*2**b+half)
        need(k-half < lo*2**b <= hi*2**b < k+half, "rounding bin")
        return k
    def variation(law, b):
        diff = defaultdict(F)
        for w, a in law:
            z = label(a, b)
            diff[z] += w*(2*a-1)
            diff[-z] -= w*(2*a-1)
        return sum(abs(t) for t in diff.values())/2
    def analyze(law):
        need(sum(w for w, _ in law) == 1 and sum(w*a for w, a in law) == p, "rates")
        need(all(a >= half for w, a in law), "sign orientation")
        raw_tv = sum(w*(2*a-1) for w, a in law)
        goal = 2*p-1
        need(raw_tv == goal, "raw optimal length")
        first = next(b for b in range(10) if variation(law, b) > 0)
        binned = [variation(law, b) for b in (0, 1)]
        times = []
        for b, tv in enumerate(binned):
            if tv == 0:
                times.append("infinity")
                continue
            # Wait for a nonzero bin with probability u; else guess at t=0.
            active = sum(w for w, a in law if label(a, b))
            advantage = sum(w*(a-half) for w, a in law if label(a, b))/active
            u = (p-half)/advantage
            need(0 < u <= 1 and u/active == goal/tv, "coupling attainment")
            times.append(u/active)
        return dict(first=first, tv=binned, times=times, raw=goal/raw_tv)
    rows = [analyze([(F(1), p)]), analyze([(1-q, half), (q, strong)]),
            analyze([(F(15, 16), weak), (F(1, 16), strong)])]
    with localcontext() as ctx:
        ctx.prec = 50
        lower = [tv_floor(dec(p), dec(1-p), b) for b in (0, 1)]
        need(all(dec(row['tv'][b]) >= z for b, z in enumerate(lower)
                 for row in rows), "uniform variation")
    # Exact tie labels for abstract step magnitudes, without evaluating
    # exp and taking its log back at the equality boundary.
    for k in range(8):
        ell = F(1, 2**(k+1))
        need(next(b for b in range(12) if ell*2**b > half) == k+1, "tie")
        need(round_toward_zero(ell, k) == round_toward_zero(-ell, k) == 0
             and round_toward_zero(ell, k+1) == 1, "tie rounding")
    # Exact symmetric stopped random walk at +/-3; equations for error and time.
    u = F(3, 5)
    rho = (1-u)/u
    win = [(1-rho**i)/(1-rho**6) for i in range(7)]
    time = [(6*w-i)/(2*u-1) for i, w in enumerate(win)]
    for i in range(1, 6):
        for v, k in [(win, 0), (time, 1)]:
            need(v[i] == k+u*v[i+1]+(1-u)*v[i-1], "SPRT recurrence")
    need(1-win[3] == F(8, 35) and time[3] == F(57, 7), "SPRT")
    return dict(p=p, e=1-p, binary_b=rows[0]['first'], flagged_b=rows[1]['first'],
                rows=rows, uniform_tv=lower, mixed_ratio=rows[2]['times'][0],
                walk_error=1-win[3], walk_cost=time[3])


def numeric(result):
    with localcontext() as ctx:
        ctx.prec = 78
        tol = D('1e-58')
        x = D(4)/5
        def f(t):
            return (D('.45')*((-t).exp()+(-2*t).exp())).ln()+13*t/9
        t, h = -x.ln(), D('1e-22')
        need(abs((f(t+h)-f(t-h))/(2*h)) < D('1e-40'), "slope numeric")
        need(f(t) < f(t+D('.01')) and f(t) < f(t-D('.01')), "minimum")
        need(abs((9*f(t)).exp()-D(150094635296999121)/409600000000000000) < tol,
             "tilted rate")
        need((D(3)/4*(D('1.5')).ln()+D(1)/4*D('.5').ln()) > D('.13'), "tail")
        vec = result['vector']
        need(abs(vec['pooled_per_job']-2*D(2).sqrt()/3) < D('1e-48') and
             abs(vec['log_premium']-(D(8)/5).ln()/2) < D('1e-48'), "vector bases")
        for mask, charges in [(result['persuasion']['L'], (1, 1, 1)),
                              (result['persuasion']['priced'], (1, 2, 2))]:
            rho = [dec(w) for w in mask['rho']]
            m = [rho[0]+rho[1], rho[2], rho[0]+rho[2], rho[1]]
            hsum = -sum(v*v.ln() for v in m if v)
            cost = sum(w*D(c).ln() for w, c in zip(rho, charges))
            need(abs((-hsum-cost).exp()-dec(mask['independent'])) < tol, "mask price")
        loss = D(15)/16*D('.2')*D('1.5').ln()
        p1 = [D(9)/16, D(6)/16, D(9)/208, D(4)/208]
        p0 = [p1[1],p1[0],p1[3],p1[2]]
        def kl(a,b):
            return sum(v*(v/w).ln() for v,w in zip(a,b))
        def coarse(a):
            return [sum(a[:2])]+a[2:]
        for a,b in [(p1,p0),(p0,p1)]:
            need(sum(a)==1 and abs(kl(a,b)-kl(coarse(a),coarse(b))-loss) < tol
                 and 0 < loss < D(1)/8, "KL bin")
            for d in (D('.1'), D('1e-8'), D('1e-40')):
                drift = kl(coarse(a),coarse(b))
                lower = (1-2*d)*((1-d)/d).ln()/drift
                upper = (-d.ln()+D('2.25').ln())/drift
                need(0 < lower < upper, "two-error bound")
        def cutoff(L):
            return max(0, 1+int(((1/(2*L)).ln()/D(2).ln())
                                .to_integral_value(rounding="ROUND_FLOOR")))
        for i, j in combinations(range(1, 21), 2):
            p, e = D(j)/21, D(i)/21
            ell = max((p/e).ln(), ((1-e)/(1-p)).ln())
            b = next(k for k in range(10) if tv_floor(p, e, k) > 0)
            need(b == cutoff(ell), "asymmetric cutoff")
        for k in range(8):
            # floor(log2(1/(2L))) at a dyadic tie, evaluated exactly.
            L = F(1, 2**(k+1))
            inv = 1/(2*L)
            need(inv.denominator == 1 and inv.numerator.bit_length() == k+1, "dyadic")
        # Ternary laws and a randomized binary postprocessing kernel.
        laws = [(D(a)/7, D(b-a)/7, D(7-b)/7) for a, b in combinations(range(1, 7), 2)]
        tested = 0
        for one, zero in product(laws, repeat=2):
            if one == zero:
                continue
            scores = [(v/w).ln() for v, w in zip(one, zero)]
            for b in range(4):
                bins = defaultdict(D)
                for v, w, s in zip(one, zero, scores):
                    bins[(s*2**b).to_integral_value(rounding="ROUND_HALF_DOWN")] += v-w
                tv = sum(abs(x) for x in bins.values())/2
                need((tv > tol) == (max(map(abs, scores))*2**(b+1) > 1), "bin signs")
                for kernel in [(1, 0, 0), (0, 1, 0), (1, D('.5'), 0)]:
                    p, e = [sum(x*y for x, y in zip(row, kernel)) for row in (one, zero)]
                    if p > e+tol:
                        need(tv+tol >= tv_floor(p, e, b), "postprocessing TV")
                        tested += 1
        need(tested > 0, "empty refinement trials")
        for b in range(8):
            h = D(2)**(-b)
            weak = 1/(1+(-h/4).exp())
            strong = D(9)/10
            weight = (D(".75")-weak)/(strong-weak)
            need(0 < weight < 1 and weight*(2*strong-1) < D(".5")
                 and (weak/(1-weak)).ln() < h/2 < (strong/(1-strong)).ln(),
                 "nonuniform losslessness")
        # Critical fair-flag tree: tilt the number of two-query tasks.
        # Compare the stopped-proof bounds to the full binomial experiment.
        for n in (1, 2, 3, 8, 15, 32, 64):
            eps = 1/D(n).sqrt()
            q = 1/(1+(-eps).exp())
            need(q-D(".5") >= eps/5, "tilted drift")
            base = [D(comb(n, k))/2**n for k in range(n+1)]
            tilt = [D(comb(n, k))*q**k*(1-q)**(n-k) for k in range(n+1)]
            second = sum(t*t/p for p, t in zip(base, tilt))
            idx = n//2+1
            tail, shifted = sum(base[idx:]), sum(tilt[idx:])
            need(shifted >= 1-(-D(2)/25).exp() and
                 shifted**2 <= tail*second <= tail*D(".5").exp(), "critical transfer")
        print("TV probes:", tested)
    print("numeric: PASS (78-digit Decimal)")


def render(record):
    return (json.dumps(record, default=str, sort_keys=True, indent=2,
                       ensure_ascii=True, allow_nan=False)+'\n').encode('ascii')


def validate(blob, record):
    need(blob == render(record), "certificate mismatch")


def claims(record):
    # Independent regression oracles, never used to populate the certificate.
    c, a, q = (record[k] for k in ("committee", "persuasion", "quantized"))
    need(record["vector"]["reserved_pair"] == F(5, 9), "reserved pair export")
    need(type(a["zero_cap"]) is int and a["zero_cap"] == 0, "zero-cap export")
    need(all(isinstance(v, F) for v in a["expanded"]), "expanded format")
    need(c["gap"] == F(189, 160) and c["fees"]["gap"] == F(6, 5), "LP gaps")
    for name, targets in [("wire", (F(337, 32), F(181, 16), F(937, 80))),
                          ("fees", (F(65, 8), F(71, 8), F(373, 40)))]:
        for key, expected in zip(("full", "adaptive", "pair"), targets):
            sol = c[name][key]
            need(sol["cost"] == expected and sol["errors"] == (F(1, 8),)*2, "LP targets")
    need(a["L_joint"]*3 == a["L_product"]*4 == 1 and
         a["priced"]["joint"]*5 == a["priced"]["independent"]*8 == 1, "mask values")
    need(a["expanded"] == [1, 1] and a["full_product"]*4 == 1 and
         a["full_matched"] == 0, "full space")
    need([r["first"] for r in q["rows"]] == [1, 0, 0] and
         q["binary_b"] == 1 and q["flagged_b"] == 0 and
         q["mixed_ratio"] == F(44, 5) and
         [r["times"] for r in q["rows"]] == [["infinity", 1], [1, 1], [F(44, 5), 1]],
         "precision claims")
    with localcontext() as ctx:
        ctx.prec = 62
        for b, lower in enumerate(q["uniform_tv"]):
            # For the symmetric verdict both excesses are identical.
            check = max(D(0), dec(q["p"])-dec(q["e"])*(D(2)**(-b-1)).exp())
            need(abs(lower-check) < D("1e-48"), "uniform cutoff")
    need(q["uniform_tv"][0] == 0 < q["uniform_tv"][1], "uniform cutoff")


def mutations(record):
    claims(record)
    # These must fail without reading a fixture, even in --write mode.
    for group, key, value, why in [
            ("vector", "reserved_pair", F(8, 9), "reserved pair export"),
            ("persuasion", "zero_cap", 1, "zero-cap export"),
            ("persuasion", "expanded", [1, F(1)], "expanded format"),
            ("quantized", "binary_b", 0, "precision claims"),
            ("persuasion", "L_joint", half, "mask values"),
            ("persuasion", "expanded", [half, half**2], "full space")]:
        bad = deepcopy(record)
        bad[group][key] = value
        reject(lambda: claims(bad), why)
    bad = deepcopy(record)
    bad["committee"]["wire"]["full"]["errors"] = (F(1, 4), F())
    reject(lambda: claims(bad), "LP targets")
    # A changed feasible set with a cheap asymmetric point cannot pass
    # a two-error LP merely by satisfying the average constraint.
    pts = {(F(1, 4), F()): F(), (F(), F()): F(1)}
    need(errors_lp(pts, (F(1, 8),)*2)["cost"] == half, "asymmetric LP")
    need(errors_lp(pts, (F(1, 4), F()))["cost"] == 0, "relaxed LP")
    kills = 0
    for group, field in [('algebra', 'garbled'), ('rates', 'pooled_2'),
                         ('rates', 'rigid_5'), ('committee', 'gap'),
                         ('persuasion', 'matched'), ('quantized', 'mixed_ratio'),
                         ('quantized', 'binary_b')]:
        bad = deepcopy(record)
        bad[group][field] = -1
        try:
            validate(render(bad), record)
        except ValueError:
            kills += 1
    need(kills == 7, "mutation survived")
    return kills


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for flag in ("--write", "--check", "--check-numeric"):
        mode.add_argument(flag, action="store_true")
    ap.add_argument("--cert", type=Path, help="explicit certificate file")
    args = ap.parse_args()
    out = certificate_path(args.cert, args.write)
    print("certificate (%s): %s" % ("write" if args.write else "read", os.path.relpath(out)))
    need(out.resolve() != HERE, "certificate cannot replace verifier")
    result = dict(format="T05-2", source_sha256=sha256(HERE.read_bytes()).hexdigest(),
                  algebra=algebra(), rates=rates(), vector=vector_game(), committee=committee(),
                  persuasion=persuasion(), quantized=quantized())
    kills = mutations(result)
    if args.write:
        out.write_bytes(render(result))
    data = out.read_bytes()
    validate(data, result)
    if args.check_numeric:
        numeric(result)
    print("semantic controls: PASS; exact: PASS; certificate mutations: %d/7; %d bytes; sha256=%s" %
          (kills, len(data), sha256(data).hexdigest()))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ArithmeticError) as exc:
        sys.exit("FAIL: "+str(exc))
