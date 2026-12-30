#!/usr/bin/env python3
"""Recompute the finite checks. No local modules, network, or accelerator runtime."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import itertools as it
import json
from fractions import Fraction as Q
from pathlib import Path
from math import gcd, prod

HERE = Path(__file__).resolve()
BASE = HERE.parent
NAME = "t07_certificate.json"


def certificate_path(args):
    if args.cert is not None:
        return args.cert
    adjacent = BASE / NAME
    sibling = BASE.parent / "evidence" / NAME
    if adjacent.is_symlink():
        raise ValueError("symlink certificate: specify --cert")
    if adjacent.exists() or BASE.name != "code":
        return adjacent
    if not sibling.is_file():
        return adjacent
    if args.write:
        # A basename alone never authorizes a write outside the script folder.
        root = BASE.parent
        def has_paper(d):
            return any((d/("paper."+ext)).is_file() for ext in ("tex", "pdf"))
        structured = has_paper(root/"paper") or has_paper(root/"blind")
        if (Path.cwd().resolve() != root or has_paper(BASE) or not structured
                or sibling.resolve() != sibling or sibling.stat().st_nlink != 1):
            raise ValueError("ambiguous sibling write: specify --cert")
    return sibling


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def norm(x):
    return [y/sum(x) for y in x]


def vecs(n, m):
    if n == 1:
        yield (m,)
    else:
        for j in range(m+1):
            for tail in vecs(n-1, m-j):
                yield (j,) + tail


def risk(w, a, s):
    return dot(w, a)**2 + sum(v*x*x for x, v in zip(w, s))


def root(a, s):
    for cap in sorted(set(a)):
        pairs = [(x, y) for x, y in zip(a, s) if x <= cap]
        z = sum(x/y for x, y in pairs)
        if z:
            t = (1+sum(x*x/y for x, y in pairs))/z
            if sum(x*max(0, t-x)/v for x, v in zip(a, s)) == 1:
                return t
    raise ValueError("positive bias required")


def moment():
    a = [Q(1, 4), Q(1, 2), Q(2)]
    s = [Q(1, 4), Q(1, 2), Q(1)]
    t = root(a, s)
    c = [max(Q(0), t-x) for x in a]
    w = norm([x/y for x, y in zip(c, s)])
    A, R, b = dot(a, w), risk(w, a, s), dot(w, c)
    require(w == [Q(10, 13), Q(3, 13), 0] and R == Q(7, 26), "threshold")
    require(A*t == R and b+A == t and t*t-t*b == R, "posterior variance")
    # Rational projection of independent noise: Z=(I-c w'/b)Y.
    I = range(len(w))
    P = [[(i == j)-c[i]*w[j]/b for j in I] for i in I]
    for i, j in it.product(I, repeat=2):
        cov = dot([s[k]*P[i][k] for k in I], P[j]) + A*c[i]*c[j]/b
        require(cov == (i == j)*s[i] and dot(w, [p[i] for p in P]) == 0,
                "conditional covariance")
    u = [Q(1)] + [x*x/y for x, y in zip(c, s)]
    pi = norm(u)
    require(R*sum(u) == t*t and all(p*t*t == x*R for p, x in zip(pi, u)),
            "product probabilities")
    inv, uni = norm([1/x for x in s]), [Q(1, 3)]*3
    require(R < risk(inv, a, s) < risk(uni, a, s), "baseline")
    # Independent grid search, including signed affine rules.
    grid = [(Q(i, 39), Q(j, 39), Q(39-i-j, 39))
            for i in range(-10, 50) for j in range(-10, 50)]
    require(min((risk(list(map(abs, z)), a, s), z) for z in grid) == (R, tuple(w)),
            "signed grid")
    best = min((risk(z, a, s), z) for m in range(1, 5)
               for k in vecs(3, m) for z in [tuple(Q(i, m) for i in k)])
    require(best[1] == (Q(3, 4), Q(1, 4), 0), "memory budget")
    for M, d in it.product((2, 5, 13), (2, 7, 31)):
        require(sum(Q(1, M) for _ in range(M))**2 ==
                M*sum(Q(1, M)**2 for _ in range(M)), "coherent places")
        require(dot([Q(1, 2)]*d, [Q(1, 2)]*d) == d*Q(1, 4), "cell corner")
    return dict(caps=a, variances=s, t=t, weights=w, A=A, risk=R, uniform=risk(uni, a, s),
                inverse=risk(inv, a, s), pi=pi, denominator_4=best, signed_grid=len(grid))


def rnd(x, step):
    return ((x/step+Q(1, 2))//1)*step


def buffer(g, p, cap=Q(1, 2)):
    r = Q(0)
    for x in g:
        m = rnd(x+r, Q(1))
        r = min(cap, max(-cap, rnd(x+r-m, Q(1, 2**p))))
        yield m, r


def group(gens, D):
    z = (0,)*len(gens[0])
    todo, found = [z], {z}
    while todo:
        x = todo.pop()
        for y in gens:
            t = tuple((i+j) % D for i, j in zip(x, y))
            if t not in found:
                found.add(t)
                todo.append(t)
    return len(found)


def feedback():
    count = 0
    for q in range(1, 6):
        h = Q(1, 2**q)
        for p in range(q+2):
            for k in range(-2**q, 2**q+1):
                x, n = k*h, 2**(max(p, q)+1)
                seq = list(buffer([x]*n, p))
                require(sum(m for m, r in seq) == n*rnd(x, Q(1, 2**p)),
                        "dyadic telescoping")
                if p >= q:
                    period = (2**q)//gcd(k, 2**q)
                    first = next(i for i, (_, r) in enumerate(seq, 1) if not r)
                    require(first == period and seq[-1][1] == 0, "period")
                count += 1
            silent = not any(m for m, r in buffer([-h]*128, p))
            require(silent == (p < q), "sharp negative tie")
        require(not any(m for m, r in buffer([-h]*128, q, Q(1, 2)-h)), "overflow")
    thirds = list(buffer([Q(1, 3)]*12, 2))
    require(sum(m for m, _ in thirds) == 3 and thirds[-1][1] == 0, "nonbinary lattice")
    noisy = [Q(-1, 32), Q(-3, 32)]*64
    require(not any(m for m, r in buffer(noisy, 2)), "silent noise")
    require(sum(m for m, r in buffer(noisy, 5)) == sum(noisy), "exact noise")
    sizes = [group([(10,), (3,), (0,)], 13*2**q) for q in range(1, 6)]
    require(sizes == [13*2**q for q in range(1, 6)], "odd denominator")
    require(group([(1, 1), (1, 3)], 8) == 32, "coupled group")
    # Exhaust all binary machines on one input with 1..3 states.
    killed = 0
    for n in (1, 2, 3):
        for trans in it.product(range(n), repeat=n):
            for emit in it.product((0, 1), repeat=n):
                i, seen, total = 0, {}, 0
                while i not in seen:
                    seen[i] = len(seen), total
                    total += emit[i]
                    i = trans[i]
                start, old = seen[i]
                require(4*(total-old) != len(seen)-start, "cycle lower bound")
                killed += 1
    mean = sum(noisy)/len(noisy)
    floor = mean**2
    require(floor == (sum(x-m for x, (m, _) in zip(noisy, buffer(noisy, 2)))
                      /len(noisy))**2 and mean < 0, "silent squared loss")
    return dict(cases=count, silent_mean=mean, floor=floor,
                pooled_states=sizes, coupled_states=32, machines=killed)


def carry(stream, p):
    # Pre-round once per symbol; the only state is the centered modular residue.
    r, out = Q(0), []
    for x in stream:
        u = rnd(x, Q(1, 2**p))
        out.append(rnd(u+r, Q(1)))
        r += u-out[-1]
    return tuple(out), r


def lotteries():
    # Fixed instance, coin flips once. Integer shifts commute with both designs.
    def costs(q, T, designs):
        row = []
        for x in it.product([Q(j, 2**q) for j in range(2**q)], repeat=T):
            cost = Q(0)
            for p, prob, offset in designs:
                messages, _ = carry(x, p)
                extra, _ = carry([u+3-5*j for j, u in enumerate(x)], p)
                require(extra == tuple(u+3-5*j for j, u in enumerate(messages)),
                        "integer translation")
                cost += prob*((sum(messages)-sum(x))/T+offset)**2
            row.append(256*cost)
        return row
    one = costs(3, 1, [(0, Q(1, 2), Q(-1, 16)), (1, Q(1, 2), Q(-5, 16))])
    two = costs(2, 2, [(2, Q(3, 4), Q(-1, 16)), (1, Q(1, 4), Q(-5, 16))])
    require(one == [13, 29, 37, 37, 29, 13, 5, 5] and
            two == [7, 7, 7, 3, 7, 7, 3, 3, 7, 3, 7, 7, 3, 3, 7, 7],
            "public coin errors")
    for q, T, pmax, row, fixed in [(3, 1, 1, one, 49), (2, 2, 2, two, 9)]:
        radii = [(H-Q(1, 2**q))/2+(1-H)/(2*T)
                 for p in range(pmax+1) for H in [Q(1, 2**p)]]
        require(max(row) < fixed == 256*min(radii)**2, "lottery separation")
    return [max(one)/256, max(two)/256]  # Upper bounds, not minimax identities.


def bridge():
    words = fibers = designs = 0
    for q, T in it.product(range(1, 4), range(1, 4)):
        D = 2**q
        for p in range(q+1):
            H, step = Q(1, 2**p), Q(1, D)
            errors, states, groups = [], set(), [{}, {}]
            # A full period containing both endpoint paths, including -1/2-H/2.
            lo = -D//2 - (D//2**(p+1) if 0 < p < q else 0)
            for stream in it.product([Q(i, D) for i in range(lo, lo+D)], repeat=T):
                m, r = carry(stream, p)
                states.add(r)
                err = (sum(stream)-sum(m))/T
                # Coarse grid rounded by integer divmod, independently of rnd.
                cell = 2**(q-p)
                u = [Q((2*int(x*D)+cell)//(2*cell), 2**p) for x in stream]
                require(T*err == sum(stream)-sum(u)+r, "joint balance")
                errors.append((err, err-r/T))
                target = sum(stream)/T
                require(all(abs(x-target) <= 1 for x in stream), "spread")
                groups[0].setdefault(m, []).append(target)
                groups[1].setdefault((m, r), []).append(target)
                words += 1
            require(len(states) == 2**p, "joint memory")
            for reveal in (0, 1):
                a = [z[reveal] for z in errors]
                radius = (H-step)/2+(1-reveal)*(1-H)/(2*T)
                require(max(a)-min(a) == 2*radius, "global error span")
                # Extremes must coexist on one actual observation, not just globally.
                spans = {key: max(v)-min(v) for key, v in groups[reveal].items()}
                zero = (Q(0),)*T
                key = (zero, Q(0)) if reveal else zero
                require(max(spans.values()) == spans[key] == 2*radius, "joint fiber width")
                center = (-step/2 if p < q else 0) - (H/(2*T) if p and not reveal else 0)
                require({center-radius, center+radius} <= set(groups[reveal][key]),
                        "joint fiber endpoints")
                fibers += len(spans)
                designs += 1
    # Test actual indistinguishable endpoint arrays including integer noise.
    M, T, q, bias = 2, 4, 3, Q(1, 8)
    V = Q(1, M*T)
    risks = []
    for p in range(q+1):
        H, step = Q(1, 2**p), Q(1, 2**q)
        b, c = (H-step)/2, (1-H)/2
        mid_e = -step/2 if p < q else Q(0)
        mid_r = -H/2 if p else Q(0)
        for reveal in (0, 1):
            center = mid_e+(1-reveal)*mid_r/T
            radius = b+(1-reveal)*c/T
            loss = V+(bias+radius)**2
            # Conditional posterior for n+W=0 in the interior of a flat prior.
            posterior = []
            for sign in (-1, 1):
                e = mid_e+sign*b
                terminal = (1-reveal)*(mid_r+sign*c)
                mu = [e]*(T-1)+[e+terminal]
                target = sum(mu)/T+sign*bias
                require(all((x/step).denominator == 1 and abs(x-sum(mu)/T) <= 1
                            for x in mu), "joint lattice")
                mse = Q(0)
                for W, prob in ((-1, V/2), (0, 1-V), (1, V/2)):
                    data = [x+W for x in mu]
                    y = [carry(data, p) for _ in range(M)]
                    require(all(out == (W,)*T and r == terminal for out, r in y),
                            "indistinguishable endpoints")
                    decoded = sum(sum(out) for out, _ in y)/Q(M*T)
                    conditional = (decoded+center-target)**2
                    mse += prob*conditional
                    raw = sum(data)/T-target
                    offset = e+terminal/T-center
                    require(conditional == raw**2-2*raw*offset+offset**2, "residue cross")
                    posterior.append((target-W, prob/2))
                require(mse == loss, "joint endpoint risk")
            avg = sum(x*z for x, z in posterior)
            require(avg == center and sum((x-avg)**2*z for x, z in posterior) == loss,
                    "joint posterior")
            risks.append(loss)
    require(risks[-1] == V+bias**2 and
            all(x > y for x, y in zip(risks[::2], risks[2::2])) and
            risks[4] == V+(bias+Q(5, 32))**2 and risks[6] == V+(bias+Q(7, 64))**2,
            "joint state risk")
    return dict(words=words, fibers=fibers, endpoint_checks=designs,
                lottery_upper_excess=lotteries(), M=M, T=T, q=q, bias=bias, variance=V,
                messages=risks[::2], disclosed=risks[1::2])


def mst_check(n, edges):
    # Integrate component counts independently of the tree search.
    def parts(E):
        p = [{i} for i in range(n)]
        for a, b, _ in E:
            union = p[a] | p[b]
            for i in union:
                p[i] = union
        return len(set(map(frozenset, p)))
    weight = min(sum(e[2] for e in E) for E in it.combinations(edges, n-1)
                 if parts(E) == 1)
    layer = sum(parts([e for e in edges if e[2] <= t])-1
                for t in range(max(e[2] for e in edges)))
    require(layer == weight, "partition integral")
    return weight


ROUTES = (((0, 1), (1, 2)), ((1, 0), (1, 2)), ((2, 1), (1, 0)))


def route(rates, sources, encode, prefix, decode):
    # Only the root sees the block. Non-root transmissions are truncated packets.
    result, cost = {}, 0
    for s, edges in enumerate(ROUTES):
        schedule = rates[2*s:2*s+2]
        bits = max(schedule)
        packets = {s: (encode(sources[s], bits), bits)}
        for (parent, child), need in zip(edges, schedule):
            packet, have = packets[parent]
            require(0 <= need <= have, "child precision")
            payload = prefix(packet, have-need)
            packets[child] = payload, need
            cost += need*(1 if max(parent, child) == 1 else 4)
            result[s, child] = (decode(payload, need), need)
    require(set(result) == set(it.permutations(range(3), 2)), "remote pairs")
    return result, cost


def provenance(rates):
    # Fresh opaque tokens distinguish a received prefix from a re-encoding,
    # even when the bit lengths and numeric values would be identical.
    reads, roots, sent, decoded = [], [], [], []
    blocks = [object() for _ in range(3)]

    class Once:
        def __getitem__(self, i):
            require(i == len(reads) and i < 3, "source reread")
            reads.append(i)
            return blocks[i]

    def encode(block, bits):
        i = len(roots)
        require(i < 3 and block is blocks[i] and bits == max(rates[2*i:2*i+2]),
                "root encoding")
        roots.append(object())
        return roots[-1]

    def prefix(parent, shift):
        j = len(sent)
        s = j//2
        # Hops 1 and 5 (zero-based) must use the packet that just arrived.
        relay = j in (1, 5)
        have = rates[j-1] if relay else max(rates[2*s:2*s+2])
        require(parent is (sent[-1] if relay else roots[s]) and
                shift == have-rates[j], "relay lineage")
        sent.append(object())
        return sent[-1]

    def decode(packet, bits):
        j = len(decoded)
        require(packet is sent[j] and bits == rates[j], "packet delivery")
        decoded.append(packet)
        return packet

    got, cost = route(rates, Once(), encode, prefix, decode)
    order = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 1), (2, 0)]
    require(reads == [0, 1, 2] and len(roots) == 3 and len(sent) == len(decoded) == 6
            and cost == 17 and all(got[key] == (sent[j], rates[j])
                                   for j, key in enumerate(order)), "relay provenance")
    return dict(reads=reads, packets=len(sent), relays=2)


def prefix_check(r):
    # Coordinates normalized to [-1,1]; multiply squared errors by v_s.
    def encode(x, n):
        return min(2**n-1, int((x+1)*2**n/2))
    def replay(rates, row):
        return route(rates, row, encode, lambda packet, shift: packet >> shift,
                     lambda packet, n: Q(2*packet+1, 2**n)-1)
    count = 0
    for j in range(65):
        source = [Q(j, 32)-1, 1-Q(j, 32), Q((17*j) % 65, 32)-1]
        received, cost = replay(r, source)
        require(cost == 17, "routed cost")
        for (s, dest), (x, bits) in received.items():
            err = abs(x-source[s])
            require(err <= Q(1, 2**bits) and
                    (abs(source[s]) != 1 or err == Q(1, 2**bits)), "remote endpoint")
            count += 1
    for bad in ((1, 2, 2, 1, 1, 1), (2, 1, 2, 1, 0, 1)):
        try:
            replay(bad, [Q(0)]*3)
        except ValueError as exc:
            require(str(exc) == "child precision", "unexpected rejection")
        else:
            raise ValueError("illegal child accepted")
    return count


def network():
    cost = [1, 4, 1, 4, 4, 1]
    v = [Q(1)]*4+[Q(5, 8)]*2
    fitted = [Q(1), Q(1, 4)]*2+[Q(1, 4)]*2
    r = (2, 1, 2, 1, 1, 1)
    require(dot(r, cost) == 17, "budget")
    def error(z):
        return sum(x*Q(1, 4**j) for j, x in zip(z, v))
    # Polar cone check on every predecessor-closed set, plus complementary slackness.
    diff = [x-c*y for c, x, y in zip(cost, v, fitted)]
    for z in it.product((0, 1), repeat=6):
        if all(z[i] >= z[i+1] for i in (0, 4)):
            require(dot(z, diff) <= 0, "isotonic polar")
    require(dot(diff, fitted) == 0 and all(x/4**j == Q(1, 16)
                                          for x, j in zip(fitted, r)), "level")
    def feasible(i, b, path):
        if i == 6:
            yield path
            return
        for j in range(min(b//cost[i], path[-1] if i in (1, 5) else b)+1):
            yield from feasible(i+1, b-j*cost[i], path+(j,))
    pts = list(feasible(0, 17, ()))
    small = min(error(z) for z in feasible(0, 3, ()))
    relaxed, illegal = min((error(z), z) for z in it.product(range(4), repeat=6)
                           if z[0] >= z[1] and dot(cost, z) <= 3)
    require(small == Q(57, 16) and relaxed == Q(105, 32) and illegal[-2:] == (0, 1),
            "budget 3 discriminator")
    require(len(pts) == 1297, "integer count")
    require(min((error(z), z) for z in pts) == (Q(15, 16), r), "tree optimum")
    require((sum(v)/error(r))**15 > 4**17, "strict uniform gap")
    require((error(r)/sum(cost))**15*4**17 ==
            prod(y**c for c, y in zip(cost, fitted)), "geometric product")
    clique = [(i, j, 1+(3*i+j) % 4) for i, j in it.combinations(range(5), 2)]
    ring = [(i, (i+1) % 5, i+1) for i in range(5)]
    torus = [(i, j, 1) for i in range(9)
             for j in ((i+3) % 9, (i//3)*3+(i+1) % 3)]
    trees = [mst_check(n, edges) for n, edges in [(5, clique), (5, ring), (9, torus)]]
    return dict(rates=r, costs=cost, projected=fitted, budget=17, loss=error(r),
                feasible_integer_points=len(pts), mst=trees, budget3=small, relaxed3=relaxed,
                remote_decodes=prefix_check(r), provenance=provenance(r))


def curvature(slopes, beta, radical):
    h, A = len(slopes), max(slopes)
    require(min(slopes) >= 0 and sum(slopes) == h and 1 <= A <= h and
            radical*(A-1)**2 <= (h-1)*beta**2, "individual curvature")
    return A


def coupling(t, a, rho, delta, tau, beta, xs, radical=1):
    # Inputs prescribe tau/sqrt(radical), beta/sqrt(radical), independently
    # of delta. The common square root cancels in the affine correction.
    h, m = len(delta), len(a)
    require(m == len(rho) and all(z >= -t for z in delta)
            and sum(delta) == 0, "local centering")
    denom = tau+beta*t
    require(radical*dot(delta, delta) <= h*denom**2, "prescribed dispersion")
    require(all(t+d <= b+r*t for d, b, r in zip(delta, a, rho)), "overlap cap")
    slopes = [1+beta*d/denom if denom else Q(1) for d in delta]
    A = curvature(slopes, beta, radical)
    scaled = Q(1)/A
    # Differentiate the actual rescaled local maps by a unit secant (L=1).
    for sign in (-1, 1):
        def locals_at(x):
            g = scaled*x+sign*t
            c = (sign*tau+beta*g)/denom if denom else Q(0)
            return [g+d*c for d in delta]
        secants = [v-u for u, v in zip(locals_at(Q(0)), locals_at(Q(1)))]
        require(secants == [z/A for z in slopes] and min(secants) >= 0
                and max(secants) == 1 and sum(secants) == h/A, "rescaled slopes")
    for x, curvature_x in it.product(xs, {Q(1), scaled}):
        worlds = []
        for sign in (1, -1):
            g = curvature_x*x+sign*t
            scale = (sign*tau+beta*g)/denom if denom else Q(0)
            local = [g+y*scale for y in delta]
            require(local == [curvature_x*x*z+sign*(t+d) for z, d in zip(slopes, delta)]
                    and sum(local) == h*g and radical*sum((y-g)**2 for y in local)
                    <= h*(tau+beta*abs(g))**2, "local dissimilarity")
            worlds.append([(y-b-r*abs(g), y+b+r*abs(g))
                           for y, b, r in zip(local, a, rho)])
        for (l, u), (j, v) in zip(*worlds):
            require(max(l, j) <= min(u, v), "common honest report")
        require(((curvature_x*x+t)**2+(curvature_x*x-t)**2)/2 == (curvature_x*x)**2+t*t, "two-world risk")
    return A


def suffix_trim(y, f, w):
    m = len(y)-2*f
    require(m == len(w) and sum(w) == 1 and w == sorted(w) and w[0] >= 0, "weights")
    z, last, total = Q(0), 0, Q(0)
    for k, weight in enumerate(w):
        n = m-k
        alpha = n*(weight-last)
        kept = sorted(y[k:])[f:f+n]
        z += alpha*sum(kept)/n
        total += alpha
        last = weight
    require(total == 1, "trim mixture")
    return z


def trim_test(a, rho, w, delta, t, B, U, tau, beta, radical):
    # Rotate the dispersion vector through all possible honest locations.
    h, M = len(delta), len(a)
    f = M-h
    K2 = h*dot(w, w)-1
    for caps, scale, value in ((a, tau, B), (rho, beta, U)):
        gap = value-dot(w, caps)
        require(gap >= 0 and radical*gap**2 == K2*scale**2, "trim coefficient")
    require(B == (1-U)*t and U < 1, "trim radius")
    count = 0
    for I in it.combinations(range(M), h):
        for shift in range(h):
            dev = delta[shift:]+delta[:shift]
            for g in (-t, Q(0), t):
                factor = (tau+beta*abs(g))/(tau+beta*t)
                for sign, attack in it.product((-1, 1), (-100, 0, 100)):
                    y = [Q(attack)]*M
                    for i, d in zip(I, dev):
                        y[i] = g+factor*d+sign*(a[i]+rho[i]*abs(g))
                    require(abs(suffix_trim(y, f, w)-g) <= B+U*abs(g), "trim bound")
                    count += 1
    # Pointwise sharpness: negate the primal deviations, put high errors on
    # common workers, low errors on exclusive workers, and corrupt high.
    for g in (-t, Q(0), t):
        factor = (tau+beta*abs(g))/(tau+beta*t)
        y = [g-factor*d+(1 if i < len(w) else -1)*(a[i]+rho[i]*abs(g))
             for i, d in enumerate(delta)]+[Q(100)]*f
        require(suffix_trim(y, f, w)-g == B+U*abs(g), "sharp trim")
    return count


def cap_profile(h, f, rho, beta):
    # Least dispersion by filling the common entries up to their slope caps.
    if h <= f:
        return True
    caps = sorted(rho[:h-f])
    if not f and sum(caps) < h:
        return False
    left, filled = Q(h), []
    for cap in caps:
        level = left/(h-len(filled))
        if cap >= level:
            break
        filled.append(cap)
        left -= cap
    if len(filled) < h:
        filled.extend([left/(h-len(filled))]*(h-len(filled)))
    require(sum(filled) == h and all(x <= y for x, y in zip(filled, caps)), "cap sum")
    return sum((x-1)**2 for x in filled) <= h*beta**2


def critical(rho, beta):
    # Recover the boundary from exact integer equalities, not decimal fitting.
    margin = (1-rho)**2
    tests = []
    equal = set()
    for M in range(2, 28):
        for f in range(M):
            gap = (M-2*f)*margin-f*beta**2
            broken = cap_profile(M-f, f, [rho]*M, beta)
            require(broken == (gap <= 0), "strict cap boundary")
            tests.append((Q(f, M), broken))
            if not gap:
                equal.add(Q(f, M))
                require(broken, "breakdown at equality")
    require(len(equal) == 1, "missing equality")
    threshold = equal.pop()
    require(threshold == margin/(2*margin+beta**2) and
            all(broken == (frac >= threshold) for frac, broken in tests), "critical fraction")
    return threshold


def gap_checks():
    zero, one = Q(0), Q(1)
    xs = [Q(-2), Q(-1), zero, one, Q(2)]
    # Test the guard in isolation: admissible deltas can never violate it.
    # The second invalid multiplier vector would pass if radical were omitted.
    for slopes, beta, rad in [([zero, Q(2)], Q(1, 2), 1),
                              ([zero, Q(2)], one, 2), ([-one, Q(3)], Q(3), 1),
                              ([one, Q(2)], Q(3), 1)]:
        try:
            curvature(slopes, beta, rad)
        except ValueError as exc:
            require(str(exc) == "individual curvature", "wrong curvature rejection")
        else:
            raise ValueError("invalid curvature accepted")
    require(coupling(one, [one], [zero], [zero], zero, Q(5), xs) == 1 and
            coupling(one, [one]*2, [zero]*2, [zero]*3, zero, zero, xs) == 1,
            "singleton or zero denominator")
    # Infinite radius, including equality in the slope test; A=h even above it.
    for beta, t in it.product([Q(2), Q(9)], [one, Q(71)]):
        require(cap_profile(5, 1, [zero]*6, beta) and
                coupling(t, [one]*4, [zero]*4, [-t]*4+[4*t], zero, beta, xs) == 5,
                "large slope breakdown")

    # Homogeneous finite radii: m/f=n^2, L=R=1. Check both sides of onset.
    count = 0
    for n, f, rho, ratio in it.product((1, 2, 3, 5), (1, 2, 3), (zero, Q(1, 4)),
                                        (zero, Q(1, 5), Q(1, 2), Q(7, 10), Q(99, 100))):
        m, h = f*n*n, f*(1+n*n)
        beta = n*(1-rho)*ratio
        a = 1-rho-beta/n
        C = 1+beta*n
        require(a > 0 and not cap_profile(h, f, [rho]*(h+f), beta), "finite radius")
        dev = [-beta/n]*m+[beta*n]*f
        require(coupling(one, [a]*m, [rho]*m, dev, zero, beta, xs) == C,
                "onset witness")
        u, H = m*rho/h, h-m*rho
        B, D = 2/(1-u), C/2
        # Parameterize d=C*y^2/2 to keep square roots rational.
        c = 2*f/H  # tangent of e(d)^2 at D=C/2, with e(D)=1
        r = B/(B+c)
        gaps = []
        for y in (zero, Q(1, 3), Q(9, 10), one, Q(5, 4), Q(4)):
            d, G = D*y*y, C*y
            e = (m*a+f*G)/H
            require(G**2 == 2*C*d and (e < 1) == (d < D) and (e == 1) == (d == D)
                    and e**2 <= 1+c*(d-D), "onset tangent")
            gaps.append(d)
        # Exercise cancellation including increases above the initial gap.
        path = [D]+gaps
        total = sum(r**j*((B+c)*(v-D)-B*(w-D))
                    for j, (v, w) in enumerate(zip(path, path[1:])))
        require(0 < r < 1 and total == -B*r**(len(gaps)-1)*(gaps[-1]-D),
                "discounted gaps")
        count += 1

    # Finite-radius counterexamples to the beta-free curvature and minimax claims.
    witnesses = []
    for n, beta, A0 in [(2, Q(3, 2), 4), (16, Q(15), 241), (8, Q(63, 8), 64)]:
        m, h = n*n, n*n+1
        a, D = 1-beta/n, Q(1+n, 2)
        delta = [-beta/n]*m+[beta*n]
        A = coupling(one, [a]*m, [zero]*m, delta, zero, beta, xs)
        require(a > 0 and a/(1-beta/n) == 1 and dot(delta, delta) == h*beta**2
                and A == A0 == h-m*a and (A-1)**2 > h-1 and A <= h
                and (A-1)**2 == (h-1)*beta**2, "beta-free guard counterexample")
        old, safe = min(2*D/(1+n), one), min(2*D/A, one)
        require(safe < old == 1 and 2*D < A and m*a+A == h,
                "strict onset separation")
        case = dict(m=m, beta=beta, a=a, multiplier=A, onset=A/2, gap=D,
                    corrected_lower=safe, invalid_prediction=old)
        if n == 16:
            require(2*D == 17 < 5**2 and 2*A*D == 4097 < 65**2
                    and a+Q(5+65, m) == Q(43, 128) < Q(3, 8), "trim over m")
            err, queries, bound = Q(3, 8), 1089, Q(49, 64)
        elif n == 8:
            require(2*A*D == 24**2 and (m*a+24)/h == Q(5, 13), "trim over h")
            err, queries, bound = Q(5, 13), 677, Q(529, 676)
        else:
            witnesses.append(case)
            continue
        step = Q(1, 2)-err
        drop = step*(Q(1, 2)-err)-step**2/2
        require(drop == step**2/2 > 0 and 1+D//drop == queries
                and safe <= (Q(1, 2)+err)**2 == bound < old, "finite policy")
        case.update(queries=queries, policy_upper=bound, decrease=drop)
        witnesses.append(case)
    return dict(homogeneous=count, counterexamples=witnesses, guard_negatives=4)


def byzantine():
    a, tau, rho, beta = Q(1, 4), Q(1, 2), Q(1, 2), Q(1, 2)
    k = Q(1, 2)
    R = (a+k*tau)/(1-rho-k*beta)
    xs = [Q(j, 8) for j in range(-80, 81)]
    delta = [Q(-3, 4)]*4+[Q(3)]
    require(R == 2 and rho+beta == 1 and beta < 1, "breakdown shift")
    A = coupling(R, [a]*4, [rho]*4, delta, tau, beta, xs)
    require(A == 2, "curvature rescaling")
    try:
        coupling(R, [a]*4, [rho]*4, [-Q(1)]*4+[Q(4)], tau, beta, xs)
    except ValueError as exc:
        require(str(exc) == "prescribed dispersion", "wrong scale rejection")
    else:
        raise ValueError("oversized dispersion accepted")
    trims = trim_test([a]*6, [rho]*6, [Q(1, 4)]*4, delta, R,
                      a+k*tau, rho+k*beta, tau, beta, 1)
    for t in (Q(1), Q(8), Q(1024)):
        for intercept in (Q(0), tau):
            curv = coupling(t, [a]*2, [rho]*2, [-t/2]*2+[t/2]*2, intercept, beta, xs)
            require(curv == 1+(t/(1+t) if intercept else Q(1))/2, "affine ratio")
    for x in xs:
        require((a+k*tau+(rho+k*beta)*abs(x))**2 <=
                (1-rho-k*beta)*R**2 + (rho+k*beta)*x*x, "descent")
    w = [Q(1, 3), Q(2, 3)]
    d = [Q(0), Q(-1, 4), Q(1, 4)]
    both = [Q(1, 2), Q(3, 8), Q(1, 4), Q(1, 8)]
    mixed = Q(2, 3)
    cases = [
        ([Q(1, 2), Q(1, 4), Q(1, 8), Q(1, 16)], [a]*4, mixed, Q(1, 2), a, Q(1, 2), Q(0)),
        (both, both, Q(1), Q(1, 2), Q(1, 2), a, a)]
    for caps, slopes, t, B, U, ta, be in cases:
        require(caps == sorted(caps, reverse=True) and slopes == sorted(slopes, reverse=True),
                "ordered pairs")
        coupling(t, caps[:2], slopes[:2], d, ta, be, xs, radical=6)
        trims += trim_test(caps, slopes, w, d, t, B, U, ta, be, 6)
        for j in range(301):
            z = [Q(j, 300), 1-Q(j, 300)]
            gap = t*(1-dot(z, slopes))-dot(z, caps)
            rhs = (3*dot(z, z)-1)*(ta+be*t)**2
            require(6*max(0, gap)**2 <= rhs and
                    ((6*max(0, gap)**2 == rhs) == (z == w)), "strict dual grid")
    require(not cap_profile(3, 1, both, a) and cap_profile(3, 1, both, Q(2))
            and not cap_profile(4, 0, both, Q(2))
            and cap_profile(2, 0, [Q(3, 2), rho], beta), "heterogeneous cap sum")
    return dict(radius=R, floor=R*R, relative_threshold=critical(rho, beta),
                absolute_threshold=critical(Q(0), beta), mixed_radius=mixed, mixed_weights=w,
                simultaneous=dict(a=both, rho=both, B=B, U=U, radius=t, delta=d),
                individual=gap_checks(), curvature_ratio=A, trim_trials=trims, common_queries=len(xs), dual_grid=301)


def numeric(data):
    import mpmath as mp
    import numpy as np
    mp.mp.dps = 65
    D = mp.mpf
    def near(x, y):
        require(abs(x-y) < D("1e-50"), "50-digit identity")
    a = list(map(D, (".25", ".5", "2")))
    s = list(map(D, (".25", ".5", "1")))
    t = mp.findroot(lambda z: sum(x*max(z-x, 0)/v for x, v in zip(a, s))-1, D(".8"))
    c = [max(0, t-x) for x in a]
    w = norm([x/y for x, y in zip(c, s)])
    A, b = dot(w, a), dot(w, c)
    m = mp.sqrt(t*b)
    near(t*t-m*m, D(7)/26)
    near((1+m/t)/2*t-(1-m/t)/2*t, m)
    u = [D(1)] + [x*x/y for x, y in zip(c, s)]
    near(t*t*mp.exp(sum(p*mp.log(p/x) for x, p in zip(u, norm(u)) if x)), D(7)/26)
    for i, j in it.product(range(3), repeat=2):
        near(sum(s[k]*((i == k)-c[i]*w[k]/b)*((j == k)-c[j]*w[k]/b)
                 for k in range(3)) + c[i]*c[j]*(m*m-b*b)/b**2, int(i == j)*s[i])
    for p in range(1, 9):
        g, h, z, tot = -D(1)/32, D(2)**(-p), D(0), D(0)
        for _ in range(128):
            out = mp.floor(g+z+D(".5"))
            z = h*mp.floor((g+z-out)/h+D(".5"))
            tot += out
        near(tot, -4 if p >= 5 else 0)
    def budget(lam):
        return sum(k*max(D(0), mp.log(y/lam, 4))
                   for k, y in zip([1, 4, 1, 4, 4, 1], [1, D(".25")]*2+[D(".25")]*2))
    lam = mp.findroot(lambda y: budget(y)-17, (D(".04"), D(".09")))
    near(15*lam, D(15)/16)
    uniform = D(21)/4*mp.power(4, -D(17)/15)
    require(uniform > 15*lam, "uniform rate")
    for n in (2, 4, 16, 256, 4096):
        kn = (mp.pi**(D(n)/2)/mp.gamma(1+D(n)/2))**(D(2)/n)*n/(2*mp.pi*mp.e)
        require(D(0) < kn < 1, "volume factor")
    def dual(x):
        return (x/2+(1-x)/4+mp.sqrt((3*(x*x+(1-x)**2)-1)/24))*4/3
    r = mp.findroot(lambda x: mp.diff(dual, x), D(".35"))
    near(r, D(1)/3)
    near(dual(r), D(2)/3)
    # Independent scalar optimization for both slopes and the new witness.
    for slope, name in [(D(0), "absolute_threshold"), (D(".5"), "relative_threshold")]:
        value = mp.findroot(lambda k: slope+k/2-1, 1)
        near(value**2/(1+2*value**2), D(str(data["T4"][name])))
    def both_radius(z):
        value = z/2+3*(1-z)/8+mp.sqrt((3*(z*z+(1-z)**2)-1)/96)
        return value/(1-value)
    opt = mp.findroot(lambda z: mp.diff(both_radius, z), D(".35"))
    near(both_radius(opt), 1)
    near(opt, D(1)/3)
    require(both_radius(D(".5")) > 1, "nonuniform improvement")
    # Simulate the least-favourable law, not just the linear risk formula.
    rng = np.random.default_rng(42)
    N = 131072
    C, W = np.array(c, float), np.array(w, float)
    signs = rng.choice([-1., 1.], N)
    U = signs*float(m)*np.where(rng.random(N) < float((1+m/t)/2), 1., -1.)
    Y = rng.choice([-1., 1.], (N, 3))*np.sqrt(np.array(s, float))
    X = Y+(U-Y@W)[:, None]*C/float(b)
    err = X-signs[:, None]*C
    require(np.max(abs(err.T@err/N-np.diag(np.array(s, float)))) < .012, "simulated Gram")
    est = X@W
    require(np.max(abs(est-U)) < 1e-12, "posterior recovery")
    mse = np.mean((est-signs*float(t))**2)
    require(abs(mse-7/26) < .014, "simulated risk")
    H = rng.choice([-1., 1.], (N, 3))*np.sqrt(np.array(s, float))+np.array(a, float)
    scores = [np.mean((H@v)**2) for v in [W, np.array([4, 2, 1])/7, np.ones(3)/3]]
    require(scores[0] < scores[1] < scores[2], "independent simulation")
    # Multi-round chart recursion and repeated dyadic buffers.
    chart = np.zeros(128)
    for j, obs in enumerate(X[:1280].reshape(10, 128, 3), 1):
        chart -= (chart-obs@W)/j
    z = np.where(chart <= 1, chart, chart+2)
    require(np.allclose(np.where(z <= 1, z, z-2), (X[:1280]@W).reshape(10, 128).mean(0)),
            "chart recursion")
    g = rng.choice([-1., -3.], (512, 24))/32
    for p in [2, 5]:
        buf = np.zeros(g.shape[1])
        flow = buf.copy()
        for row in g:
            sent = np.floor(buf+row+.5)
            buf = np.floor((buf+row-sent)*2**p+.5)/2**p
            flow += sent
        require(np.all(flow+buf == (g.sum(0) if p == 5 else 0)), "vector EF")
    # Angular quadrature for the right triangle with side lengths 3,4,5.
    # The integrated charge is three half-perimeters plus two short spans.
    near(mp.quad(lambda u: 3*mp.cos(u), [0, mp.pi/2]), D(3))
    near(mp.quad(lambda x: mp.sqrt(25)*mp.sin(x), [0, mp.pi/2]), D(5))
    angle = np.arange(N)*(2*np.pi/N)
    proj = np.stack([0*angle, 3*np.cos(angle), 4*np.sin(angle)])
    charge = np.pi/2*(3*np.ptp(proj, axis=0)+2*abs(proj[1])).mean()
    require(abs(charge-24) < 1e-6, "mean width integral")
    # Synthetic multi-worker, multi-hop prefixes and both indistinguishable worlds.
    sources = rng.uniform(-1, 1, (3, N))
    sources[:, :2] = (-1, 1)
    def packet(x, bits):
        return np.minimum(2**bits-1, np.floor((x+1)*2**bits/2).astype(np.int64))
    got, paid = route((2, 1, 2, 1, 1, 1), sources, packet,
                      lambda b, shift: b >> shift, lambda b, n: (2*b+1)/2**n-1)
    require(paid == 17, "numeric routes")
    total = 0.
    for (s, dest), (decoded, bits) in got.items():
        v = (1, 1, 5/8)[s]
        errors = v*(decoded-sources[s])**2
        require(np.all(errors <= v/4**bits) and np.all(errors[:2] == v/4**bits),
                "numeric endpoints")
        total += errors.max()
    require(total == 15/16, "numeric multihop")
    xx = rng.normal(size=N)*10
    plus, minus = xx+2, xx-2
    l, u = plus-(.5+.5*plus)/2, minus+(.5-.5*minus)/2
    require(np.all(abs(l-u) <= .5+.5*(abs(plus)+abs(minus))+1e-12), "overlap")
    print("numeric dps=65 N=%d posterior_MSE=%.7f independent=%s uniform_tree=%.9f" %
          (N, mse, ",".join("%.7f" % x for x in scores), float(uniform)))


def stress():
    # A signed optimum with a non-diagonal Gram bound.
    K = [[1, 2], [2, 5]]
    w = [Q(25, 18), Q(-7, 18)]
    u = [Q(1, 4), Q(-1, 4)]
    A = dot(w, u)
    Kw = [dot(row, w) for row in K]
    V = dot(Kw, w)
    R = A*A+V
    require(all(x+A*y == R for x, y in zip(Kw, u)), "signed KKT")
    # Error-feedback memory vs denominator, and a streaming recursion.
    seq = [(Q(i, 16), Q(9-i, 8), Q(-i, 4)) for i in range(1, 13)]
    phi = lambda x: x if x <= 1 else (2-x if x <= 2 else x-2)
    z = Q(7)
    for j, x in enumerate(seq, 1):
        z -= (z-dot(w, x[:2]))/j
        require(phi(z if z <= 1 else z+2) == sum(dot(w, y[:2]) for y in seq[:j])/j,
                "chart")
    # Sweep positive caps, including ties and a switch to an inactive face.
    cases = 0
    for caps in it.product([Q(1, 8), Q(1, 4), Q(1), Q(2)], repeat=3):
        for s in ([Q(1)]*3, [Q(1, 8), Q(1, 2), Q(2)]):
            t = root(caps, s)
            x = norm([max(Q(0), t-y)/v for y, v in zip(caps, s)])
            b = dot(x, caps)
            for xi, a, v in zip(x, caps, s):
                gap = v*xi+b*a-risk(x, caps, s)
                require(gap >= 0 and xi*gap == 0, "active set")
            cases += 1
    # Every binary-input stream of length eight, including reversals.
    for signs in it.product((-1, 1), repeat=8):
        g = [Q(i, 8) for i in signs]
        flow = list(buffer(g, 3))
        require(sum(g) == sum(m for m, _ in flow)+flow[-1][1], "changing increments")
    # A small explicit finite-block code: 2-bit then 1-bit intervals.
    for j in range(65):
        x = Q(j, 32)-1
        k = min(3, int(2*(x+1)))
        for n, index in ((4, k), (2, k//2)):
            require(abs(x+1-Q(2*index+1, n)) <= Q(1, n), "nested cover")
    # Heterogeneous caps ordered together. Check all genuine intersections,
    # including overlaps larger than the minimum; dual certificate still works.
    a = [Q(1, 2), Q(1, 4), Q(1, 8), Q(1, 16)]
    for I, J in it.product(it.combinations(range(4), 3), repeat=2):
        L = sorted(set(I) & set(J))[:2]
        require(len(L) == 2 and all(a[i] <= a[j] for j, i in enumerate(L)), "order")
    return dict(signed_risk=R, signed_weights=w, kkt_cases=cases, streams=256)


def width():
    # Integrate plane cuts in two ways: rates over threshold cuts or
    # threshold rates over projection spans.  Each direction is an exact test.
    pts = [(0, 0), (3, 0), (0, 4)]
    rates = [(0, 2, 1), (2, 0, 1), (1, 1, 0)]
    def slices(values):
        levels = sorted(set(values))
        return zip(levels, levels[1:])
    def cut(x, row, s):
        return sum((hi-lo)*max([0]+[row[j] for j in range(3)
                                    if (x[s] <= lo) != (x[j] <= lo)])
                   for lo, hi in slices(x))
    def span(x, row, s):
        result = 0
        for lo, hi in slices(row):
            A = [x[s]]+[x[j] for j in range(3) if row[j] >= hi]
            result += (hi-lo)*(max(A)-min(A))
        return result
    for i, j in it.product(range(-5, 6), repeat=2):
        x = [i*r+j*t for r, t in pts]
        for s, row in enumerate(rates):
            require(cut(x, row, s) == span(x, row, s), "placed widths")
    charge = sum(cut([0, 1, 5], row, i) for i, row in enumerate(rates))
    require(charge == 17, "collinear equality")
    return dict(collinear=charge, triangle=3*6+2*3, direction_tests=121)


def compute():
    return {"width": width(), "stress": stress(), "version": 3,
            "source_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest(),
            "T1": moment(), "T2": feedback(), "T2b": bridge(), "T3": network(), "T4": byzantine()}


def encode(obj):
    return (json.dumps(obj, sort_keys=True, default=str, indent=2, allow_nan=False)+"\n").encode()


def validate(blob, ref):
    if blob != ref:
        raise ValueError("certificate mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("write", "check", "check-numeric"):
        group.add_argument("--"+mode, action="store_true")
    parser.add_argument("--cert", type=Path, help="explicit certificate path")
    args = parser.parse_args()
    cert = certificate_path(args)
    data = compute()
    # Recheck the serialized fields against physical tests before any write.
    ref = encode(data)
    record = json.loads(ref)
    for key, slope in (("absolute_threshold", Q(0)), ("relative_threshold", Q(1, 2))):
        boundary = Q(record["T4"][key])
        f, M = boundary.numerator, boundary.denominator
        require(0 < f < M and (M-2*f)*(1-slope)**2 == f*Q(1, 2)**2,
                "serialized slope equality")
    require(record["T3"]["feasible_integer_points"] == 1297 and
            Q(record["T3"]["budget3"]) == Q(57, 16), "serialized tree")
    require(Q(record["T2"]["floor"]) == Q(record["T2"]["silent_mean"])**2,
            "serialized silent loss")
    if args.write:
        cert.write_bytes(ref)
    validate(cert.read_bytes(), ref)
    for tag in ("T1", "T2", "T2b", "T3", "T4", "source_sha256"):
        try:
            validate(encode({**data, tag: None}), ref)
        except ValueError:
            continue
        raise RuntimeError("accepted mutation")
    if args.check_numeric:
        numeric(data)
    print("PASS exact T1-T4; rejected 6/6 in-memory edits; bytes=%d sha256=%s" %
          (len(ref), hashlib.sha256(ref).hexdigest()))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
