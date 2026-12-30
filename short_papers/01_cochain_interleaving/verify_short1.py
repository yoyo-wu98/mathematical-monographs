#!/usr/bin/env python3
"""Exact finite checks for cochain_interleaving.tex. Python 3, standard library only."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from typing import NamedTuple


# The original tests run over Q. Switch once, clearing the elimination cache:
# identical 0/1 inputs can have different ranks in the two characteristics.
BINARY = False


def scalar(x):
    if not BINARY:
        return Q(x)
    check(isinstance(x, int), "nonintegral input in binary mode")
    return x & 1


def check(value, context):
    if not value:
        raise AssertionError(context)


class Matrix(NamedTuple):
    # Keep the column count even when the target has dimension zero.
    m: int
    n: int
    rows: tuple

    def __matmul__(self, right):
        check(self.n == right.m, ("composition", self, right))
        return mat(self.m, right.n, lambda i, j: sum(
            self.rows[i][k] * right.rows[k][j] for k in range(self.n)
            if self.rows[i][k]))

    def __sub__(self, right):
        check(self[:2] == right[:2], ("subtraction", self, right))
        return mat(self.m, self.n, lambda i, j: self.rows[i][j] - right.rows[i][j])


def mat(m, n, entry):
    return Matrix(m, n, tuple(tuple(scalar(entry(i, j)) for j in range(n))
                              for i in range(m)))


def rows(*data):
    n = len(data[0])
    check(all(len(row) == n for row in data), "ragged matrix")
    return mat(len(data), n, lambda i, j: data[i][j])


@lru_cache(None)
def zero(m, n):
    return mat(m, n, lambda i, j: 0)


@lru_cache(None)
def eye(n):
    return mat(n, n, lambda i, j: int(i == j))


def stack(a, b):
    check(a.n == b.n, "vertical join")
    return Matrix(a.m + b.m, a.n, a.rows + b.rows)


def join(a, b):
    check(a.m == b.m, "horizontal join")
    return Matrix(a.m, a.n + b.n, tuple(x + y for x, y in zip(a.rows, b.rows)))


@lru_cache(2048)
def reduce_matrix(a):
    work = [list(row) for row in a.rows]
    pivots = []
    for j in range(a.n):
        h = len(pivots)
        p = next((i for i in range(h, a.m) if work[i][j]), None)
        if p is None:
            continue
        work[p], work[h] = work[h], work[p]
        scale = work[h][j]
        if BINARY:
            check(scale == 1, "binary pivot")
        else:
            work[h] = [x / scale for x in work[h]]
        for i, row in enumerate(work):
            if i != h and row[j]:
                work[i] = ([(x ^ y) for x, y in zip(row, work[h])] if BINARY else
                           [x - row[j] * y for x, y in zip(row, work[h])])
        pivots.append(j)
    return pivots, work


def rank(a):
    return len(reduce_matrix(a)[0])


def kernel(a):
    pivots, work = reduce_matrix(a)
    free = [j for j in range(a.n) if j not in pivots]
    return mat(a.n, len(free), lambda i, j: -work[pivots.index(i)][free[j]]
               if i in pivots else int(i == free[j]))


def image_rank(arrow):
    d, a, r = arrow
    p = stack(join(d, zero(d.m, a.n)), join(r, a))
    rho = rank(join(r @ kernel(d), a)) - rank(a)
    check(rho == rank(p) - rank(d) - rank(a), ("block identity", arrow))
    return rho


def costs(old, new):
    d, a, r = old
    e, b, s = new
    common = kernel(stack(d, e))
    both = join(a, b)
    lost = kernel(d).n - common.n
    residual = rank(join(both, (r - s) @ common)) - rank(both)
    added = rank(both) - rank(a)
    return lost, residual, added


def window():
    # The half-open intervals have integer endpoints; the maps are constant
    # on cells, and translation by one commutes with floor.
    def space(t, start):
        return int(start <= t < 4)

    def interval(p, q, start):
        m, n = space(q, start), space(p, start)
        return eye(1) if m and n else zero(m, n)

    def incoming(t, replacement):
        m = space(t, 0)
        n = space(t, 3) if replacement else 0
        return eye(1) if n else zero(m, n)

    def arrow(p, q, replacement):
        return zero(0, space(p, 0)), incoming(q, replacement), interval(p, q, 0)

    def h(p, q):
        return interval(p, q, 0) if q < 3 else zero(int(0 <= q < 3), int(0 <= p < 3))

    def alpha(t):
        return h(t, t + 2)

    def beta(t):
        return eye(int(0 <= t + 1 < 3))

    for p in range(-3, 6):
        check(beta(p + 1) @ alpha(p) == h(p, p + 2), ("F' double", p))
        check(alpha(p + 1) @ beta(p) == h(p + 1, p + 3), ("G double", p))
        for q in range(p, 6):
            for new in (False, True):
                lower = interval(p, q, 3) if new else zero(0, 0)
                check(interval(p, q, 0) @ incoming(p, new) == incoming(q, new) @ lower,
                      ("cochain square", p, q, new))
                check(image_rank(arrow(p, q, new)) == int(0 <= p <= q < 4 - new),
                      ("cohomology", p, q, new))
            check(h(p + 2, q + 2) @ alpha(p) == alpha(q) @ h(p, q), "alpha")
            check(h(p + 1, q + 1) @ beta(p) == beta(q) @ h(p + 1, q + 1), "beta")
    for p, q, expected in [(0, 3, (0, 0, 1)), (1, 2, (0, 0, 0))]:
        old, new = arrow(p, q, False), arrow(p, q, True)
        check(old[2] == new[2] == eye(1), "common degree-k arrow")
        check(costs(old, new) == expected, ("c,a,b", p, q))
        check(costs(new, old) == (0, 0, 0), "reverse costs")
        check(image_rank(old) - image_rank(new) == sum(expected), "window loss")
    check(rank(h(2, 3)) == 0, "translated rank G[1,2]")
    print("Window: (0,3) b=1, a=c=0; (1,2) zero cost; G[1,2] rank 0")


def regression_c1():
    # Concentrated in degree k: V = W = Q, R = 1, R' = 0.
    d, boundary = zero(0, 1), zero(1, 0)
    old, new = (d, boundary, eye(1)), (d, boundary, zero(1, 1))
    common = kernel(stack(d, d))
    both = join(boundary, boundary)
    check(common == eye(1) and rank(both) == 0, "C1: I=V and J=0")

    def projected(arrow):
        return rank(join(both, arrow[2] @ common)) - rank(both)

    rho, prime = image_rank(old), image_rank(new)
    c, a, b = costs(old, new)
    check((rho, prime, c, a, b) == (1, 0, 0, 1, 0), "C1 costs and ranks")
    check(projected(new) <= prime < projected(new) + a, "C1: reject old comparison")
    check(rho - c - b <= projected(old) <= projected(new) + a <= prime + a,
          "C1: corrected chain")
    print("C1: R=1, R'=0; rejected 1 <= 0; corrected 1 <= 1 <= 1 <= 1")


def erosion():
    for c, a, b in product(range(3), repeat=3):
        n = c + a + b
        old = zero(c, n), zero(n, b), eye(n)
        new = (mat(c, n, lambda i, j: int(i == j)),
               mat(n, b, lambda i, j: int(i == c + a + j)),
               mat(n, n, lambda i, j: int(i == j and not c <= i < c + a)))
        check(costs(old, new) == (c, a, b), ("sharpness", c, a, b))
        check(image_rank(old) == n and image_rank(new) == 0, "attainment")
    # The two restrictions below differ by a target boundary.
    x = zero(0, 2), rows([1], [0]), eye(2)
    y = x[0], x[1], rows([0, 1 if BINARY else Q(3, 2)], [0, 1])
    check(rank(x[2] - y[2]) == 1 and costs(x, y) == (0, 0, 0), "quotient")
    print("Cochains: block identity, 27 sharp triples and residual quotient")


def le(v, w):
    return v[0] <= w[0] and v[1] <= w[1]


def shift(v, h=1):
    return v[0] + h, v[1] + h


class Grid:
    """Build every structure map by edge composition, testing path independence."""

    def __init__(self, side, dimension, edge):
        self.side = side
        self.cells = list(product(range(side), repeat=2))
        self.dims = {v: dimension(v) for v in self.cells}
        self.maps = {}
        for v in self.cells:
            self.maps[v, v] = eye(self.dim(v))
            for w in self.cells:
                if v == w or not le(v, w):
                    continue
                for p in ((w[0] - 1, w[1]), (w[0], w[1] - 1)):
                    if not le(v, p):
                        continue
                    step = (edge(p, w) if self.dim(p) and self.dim(w)
                            else zero(self.dim(w), self.dim(p)))
                    value = step @ self.maps[v, p]
                    check(value == self.maps.setdefault((v, w), value),
                          ("noncommuting paths", v, w))

    def dim(self, v):
        return self.dims.get(v, 0)

    def arrow(self, v, w):
        check(le(v, w), ("incomparable", v, w))
        return self.maps.get((v, w), zero(self.dim(w), self.dim(v)))

    def table(self):
        return {pair: rank(a) for pair, a in self.maps.items()}


def four(t):
    centre = (1, 1)

    def dimension(v):
        if sum(v) in (0, 4):
            return 0
        return 2 if v == centre else 1

    def edge(v, w):
        if w == centre:
            return rows([1], [0]) if v == (0, 1) else rows([0], [1])
        if v == centre:
            return rows([1, t]) if w == (1, 2) else rows([1, 1])
        return eye(1)

    return Grid(3, dimension, edge)


def five(a, b):
    n = a.n
    i, z = eye(n), zero(n, n)
    exits = [stack(i, z), stack(z, i), stack(i, i), stack(i, a), stack(i, b)]
    return Grid(5, lambda v: n * ((sum(v) >= 4) + (sum(v) > 4)),
                lambda v, w: exits[v[0]] if sum(v) == 4 else eye(2 * n))


def hom_dimension(m, n, *, singular_at=None):
    # Assemble the complete linear system N[v,w] X_v = X_w M[v,w]
    # directly from the diagrams, not from a scalar normal form.
    keys = [(v, i, j) for v in m.cells for i in range(n.dim(v))
            for j in range(m.dim(v))]
    col = {key: k for k, key in enumerate(keys)}
    eq = []
    for (v, w), a in m.maps.items():
        if v == w or sum(w) != sum(v) + 1:
            continue
        b = n.arrow(v, w)
        for i in range(b.m):
            for j in range(a.n):
                row = [0] * len(keys)
                for k in range(b.n):
                    row[col[v, k, j]] += b.rows[i][k]
                for k in range(a.m):
                    row[col[w, i, k]] -= a.rows[k][j]
                eq.append(row)
    system = rows(*eq) if eq else zero(0, len(keys))
    dimension = len(keys) - rank(system)
    if singular_at is not None:
        # A one-dimensional Hom need not yield an isomorphism. Check a
        # generator at a cell where the double shift is invertible.
        check(dimension == 1, "expected one-dimensional Hom")
        basis = kernel(system)
        v = singular_at
        block = mat(n.dim(v), m.dim(v),
                    lambda i, j: basis.rows[col[v, i, j]][0])
        check(0 < rank(block) < m.dim(v), ("singular upper map", block))
    return dimension


def unit(m, n, is_five):
    def component(src, dst, v):
        u = shift(v)
        if not is_five or not src.dim(v) or not dst.dim(u):
            return zero(dst.dim(u), src.dim(v))
        # The source exit, evaluated on a single outgoing edge.
        return (src.arrow(v, (v[0] + 1, v[1])) if sum(v) == 4
                else eye(src.dim(v)))

    # Beyond the collar either the source or the final target is zero.
    vertices = list(product(range(-1, m.side + 2), repeat=2))
    for src, dst in ((m, n), (n, m)):
        for v in vertices:
            u = shift(v)
            f = component(src, dst, v)
            double = src.arrow(v, shift(v, 2))
            if not is_five:
                check(rank(double) == 0, ("four-arm double shift", v))
            check(component(dst, src, u) @ f == double, ("unit composite", v))
            for w in vertices:
                if le(v, w):
                    check(dst.arrow(u, shift(w)) @ f ==
                          component(src, dst, w) @ src.arrow(v, w),
                          ("naturality", v, w))


def floor_shifts():
    # A persistent line with vertex-dependent bases, plus a short square
    # summand killed by both maps. A diagonal entry is 0 on absent spaces.
    # Unequal bases expose errors in the indices of the shifted composites.
    @lru_cache(None)
    def vertex(x):
        return tuple(t // 1 for t in x)

    @lru_cache(None)
    def basis(i, v):
        return Q(1 + (v[0] + 2 * v[1] + 3 * i) % 11)

    def live(i, v):
        return min(v) >= 0 and max(v) < sides[i]

    def arrow(i, v, w):
        check(le(v, w), ("floor order", v, w))
        return basis(i, w) / basis(i, v), int(live(i, v) and live(i, w))

    def compose(b, a):
        return b[0] * a[0], b[1] * a[1]

    def lattice(i, v):
        return basis(1 - i, shift(v, m)) / basis(i, v), 0

    def real(i, x):
        # Independent real maps in the chosen bases (no lattice formula).
        return basis(1 - i, vertex(shift(x, delta))) / basis(i, vertex(x)), 0

    def extend(i, x):
        v, u = vertex(x), vertex(shift(x, delta))
        return compose(arrow(1 - i, shift(v, m), u), lattice(i, v))

    def discrete_ok(i, v):
        p = shift(v, 2 * m)
        w = shift(p, h)
        pair = compose(lattice(1 - i, shift(v, m)), lattice(i, v))
        return compose(arrow(i, p, w), pair) == arrow(i, v, w)

    def real_ok(i, x):
        y, z = shift(x, delta), shift(x, 2 * delta)
        pair = compose(extend(1 - i, y), extend(i, x))
        return pair == arrow(i, vertex(x), vertex(z))

    eighths = [Q(k, 8) for k in range(8)]
    vertices = [(-1, 0), (0, 0), (1, 1)]
    points = [(a + r, b + s) for a, b in vertices
              for r, s in product(eighths, repeat=2)]
    cases = 0
    for m, eta in product(range(3), eighths):
        delta = m + eta
        h = (2 * eta) // 1
        check(h == int(eta >= Q(1, 2)), ("half-step", eta))
        # A square of side 2m+1 dies exactly at eta=1/2. A longer
        # square must still obstruct, in either direction separately.
        k = 2 * m
        for sides in ((k, k), (k + 1, k), (k, k + 1), (k + 2, k + 2)):
            for i in (0, 1):
                tag = (delta, sides, i)
                for v in vertices:
                    w = shift(v)
                    check(compose(arrow(1 - i, shift(v, m), shift(w, m)), lattice(i, v))
                          == compose(lattice(i, w), arrow(i, v, w)),
                          ("lattice naturality", tag, v))
                    check(real(i, v) == lattice(i, v), ("restriction", tag, v))
                    check(real_ok(i, v) == discrete_ok(i, v), ("necessity", tag, v))
                valid = all(discrete_ok(i, v) for v in vertices)
                check(valid == (sides[i] <= 2 * delta), ("square lifetime", tag))
                results = []
                for x in points:
                    v = vertex(x)
                    u, z = vertex(shift(x, delta)), vertex(shift(x, 2 * delta))
                    check(le(shift(v, m), u) and le(shift(u, m), z)
                          and le(shift(v, k + h), z), ("crossings", tag, x))
                    check(extend(i, x) == real(i, x), ("reconstruction", tag, x))
                    # An anisotropic increment tests both inter- and intra-cell squares.
                    y = x[0] + Q(1, 8), x[1] + Q(3, 4)
                    check(compose(arrow(1 - i, u, vertex(shift(y, delta))), extend(i, x))
                          == compose(extend(i, y), arrow(i, v, vertex(y))),
                          ("real naturality", tag, x))
                    results.append(real_ok(i, x))
                check(all(results) == valid, ("lattice vs real", tag))
                cases += 1
    print(f"Floor: {cases} directional cases, {len(points)} points each; "
          "m=0,1,2; eta=0,1/8,...,7/8; restriction, extension, naturality, composites")


def grids():
    params = (-2, Q(-1, 3), Q(1, 2), 1, 2)
    family = {t: four(t) for t in params}
    for t, m in family.items():
        check(m.table() == family[1].table(), ("ranks", t))
        check(m.arrow((0, 1), (1, 2)) == eye(1), "left-to-top")
        for u, n in family.items():
            check(hom_dimension(m, n) == int(t == u), ("Hom", t, u))
    top = [g.arrow((1, 1), (1, 2)) for g in (family[1], family[2])]
    check(rank(top[0] - top[1]) == rank(top[0]) == rank(top[1]) == 1,
          "central-to-top: a=1 with unchanged rank")
    unit(family[1], family[2], False)
    check(four(0).table() != family[1].table(), "excluded parameter")
    print("Four arms: 25 rational Hom tests (0 unequal, 1 equal); left-to-top survives; 2-shift zero")

    # Distinct scalar pairs, then a noncommuting 2-by-2 example.
    for a, b, c, d in [(rows([0]), rows([0]), rows([1]), rows([0])),
                       (rows([0, 1], [0, 0]), rows([0, 0], [1, 0]),
                        eye(2), rows([0, Q(1, 3)], [1, 0]))]:
        m, n = five(a, b), five(c, d)
        check(m.table() == n.table(), "five-arm ranks")
        for src, dst in ((m, n), (n, m)):
            for h in (0, 1):  # both possible values of floor(2 delta), delta < 1
                v = (3, 3)
                check(src.arrow(v, shift(v, h)) == eye(2 * a.n), "upper survival")
            check(hom_dimension(src, dst) == 0, "no subunit interleaving")
        unit(m, n, True)
    # A shared scalar summand gives nonzero morphisms in both directions,
    # but all upper components have rank two rather than four.
    left = five(rows([0, 0], [0, 1]), zero(2, 2))
    right = five(rows([0, 0], [0, 2]), zero(2, 2))
    check(left.table() == right.table(), "shared summand ranks")
    for src, dst in ((left, right), (right, left)):
        v = (3, 3)
        check(src.arrow(v, (4, 4)) == eye(4), "shared summand survival")
        hom_dimension(src, dst, singular_at=v)
    unit(left, right, True)
    print("Five arms: (3,3)->(4,4) identity; n=1,2; zero and singular Hom; unit squares and composites")


def block(*parts):
    a = zero(0, 0)
    for b in parts:
        a = stack(join(a, zero(a.m, b.n)), join(zero(b.m, a.n), b))
    return a


def direct(*xs):
    return Grid(xs[0].side, lambda v: sum(x.dim(v) for x in xs),
                lambda v, w: block(*(x.arrow(v, w) for x in xs)))


def weight(x):
    return sum(rank(x.arrow(v, shift(v))) for v in x.cells)


def vee(independent):
    z = (3, 3)
    dims = {z: 2, (4, 3): 1, (3, 4): 1}
    return Grid(5, lambda v: dims.get(v, 0),
                lambda v, w: (rows([0, 1]) if independent and w == (3, 4)
                              else rows([1, 0])))


def natural(x, y, f):
    for (v, w), a in x.maps.items():
        check(y.arrow(v, w) @ f[v] == f[w] @ a, ("naturality", v, w))


def space(a):
    cols = reduce_matrix(a)[0]
    return mat(a.m, len(cols), lambda i, j: a.rows[i][cols[j]])


def contained(a, b):
    return rank(join(a, b)) == rank(b)


def fitting(s):
    # Stable kernel/image, not ker(s) and im(s) at exponent one.
    p = eye(s.n)
    for _ in range(max(1, s.n)):
        p = p @ s
    k, h = kernel(p), space(p)
    check(rank(join(k, h)) == k.n + h.n == s.n, "Fitting direct sum")
    check(p @ k == zero(s.m, k.n) and contained(s @ k, k), "nilpotent part")
    check(rank(s @ h) == h.n and contained(s @ h, h), "invertible part")
    check(rank((eye(s.n) - s) @ k) == k.n, "1-s on kernel")
    return k, h


def fit_pair(x, y, f, g):
    natural(x, y, f)
    natural(y, x, g)
    outputs = []
    for m, n, a, b in ((x, y, f, g), (y, x, g, f)):
        s = {v: b[v] @ a[v] for v in m.cells}
        parts = {v: fitting(s[v]) for v in m.cells}
        defects = {}
        for v in m.cells:
            k, h = parts[v]
            t = a[v] @ b[v]
            l, j = fitting(t)
            check(a[v] @ s[v] == t @ a[v] and contained(a[v] @ k, l),
                  ("intertwining", v))
            check(contained(a[v] @ h, j) and rank(a[v] @ h) == h.n == j.n,
                  ("common invertible part", v))
            tau = m.arrow(v, shift(v))
            d = tau @ (eye(m.dim(v)) - s[v])
            defects[v] = rank(d)
            check(rank(d) == rank(tau @ k) + rank(d @ h), ("defect split", v))
            if not defects[v]:
                check(rank(tau @ k) == 0, ("nilpotent survival", v))
        for (v, w), arrow in m.maps.items():
            if sum(w) == sum(v) + 1:
                for u, z in zip(parts[v], parts[w]):
                    check(contained(arrow @ u, z), ("Fitting subdiagram", v, w))
        outputs.append(defects)
    return outputs


def check_half(x, y, f, g):
    natural(x, y, f)
    natural(y, x, g)
    for m, a, b in ((x, f, g), (y, g, f)):
        for v in m.cells:
            tau = m.arrow(v, shift(v))
            check(tau @ b[v] @ a[v] == tau, ("half composite", v))


def mixed_maps(x, k, match, reverse):
    flip = rows([0, 0, 1], [0, 1, 0], [1, 0, 0])
    out = {}
    for v in x.cells:
        h = k.dim(v)
        core = block(*([flip] * (h // 3))) if match else zero(h, h)
        if v == (3, 3):
            small = (rows([0, 0], [1, 0]) if reverse else rows([1, 0], [0, 0]))
        elif v == (4, 3) and not reverse:
            small = eye(1)
        else:
            small = zero(x.dim(v) - 1 - h, x.dim(v) - 1 - h)
        out[v] = block(eye(1), core, small)
    return out


def mixed_unit(x, y, k, l):
    # The short parts have zero component. Check the full direct-sum pair.
    def component(m, n, core, v):
        u = shift(v)
        if not m.dim(v) or not n.dim(u):
            return zero(n.dim(u), m.dim(v))
        a = core.arrow(v, u)
        return block(eye(1), a, zero(n.dim(u) - a.m - 1, m.dim(v) - a.n - 1))

    for m, n, source, dest in ((x, y, k, l), (y, x, l, k)):
        for v in m.cells:
            a = component(m, n, source, v)
            check(component(n, m, dest, shift(v)) @ a == m.arrow(v, shift(v, 2)),
                  ("mixed unit", v))
            for w in m.cells:
                if le(v, w):
                    check(n.arrow(shift(v), shift(w)) @ a ==
                          component(m, n, source, w) @ m.arrow(v, w),
                          ("mixed unit naturality", v, w))


def intertwiners(a, b):
    # Solve TA=BT on the 3-dimensional labeled source. No determinant
    # sampling: the basis also certifies the obstruction in characteristic 0.
    units = [mat(3, 3, lambda i, j: int((i, j) == ij))
             for ij in product(range(3), repeat=2)]
    columns = [u @ a - b @ u for u in units]
    ker = kernel(mat(9, 9, lambda i, j: columns[j].rows[i // 3][i % 3]))
    return [mat(3, 3, lambda i, j: ker.rows[3 * i + j][h]) for h in range(ker.n)]


def singular_blocks(j):
    square = j @ j
    check((rank(j), rank(square), rank(j @ square)) == (2, 1, 0), "Jordan ranks")
    check(len(intertwiners(j, j)) == 3, "cyclic centralizer")
    left, right = intertwiners(j, square), intertwiners(square, j)
    check(len(left) == len(right) == 3, "singular Hom dimensions")
    # Every product in the indicated order is strictly upper triangular.
    # Therefore (gf)^3=0 and (fg)^4=0 for arbitrary linear combinations.
    for a, b in product(left, right):
        check(a @ j == square @ a and b @ square == j @ b, "Hom basis")
        check(all((b @ a).rows[i][h] == 0 for i in range(3) for h in range(i+1)),
              "product in Jordan radical")


def cochain(x, v, w, swap):
    """Add the acyclic two-axis complex of Section 6."""
    r = x.arrow(v, w)
    d = rows([0] * r.n + ([1, 0] if swap else [0, 1]))
    a = stack(zero(r.m, 1), rows([0], [1]) if swap else rows([1], [0]))
    return d, a, block(r, eye(2))


def lift(maps, target_swap):
    out = {}
    for v, a in maps.items():
        # A boundary correction at just one vertex: natural only modulo L.
        axis = a.m + int(target_swap)
        out[v] = mat(a.m + 2, a.n + 2, lambda i, j:
                     a.rows[i][j] if i < a.m and j < a.n else
                     int(v == (3, 3) and i == axis and j == 0))
    return out


def admissible(x, y, f, swap):
    strict_failures = 0
    for v in x.cells:
        d, a, _ = cochain(x, v, v, swap)
        e, b, _ = cochain(y, v, v, not swap)
        k = kernel(d)
        check(rank(e @ f[v] @ k) == 0, "cycles")
        check(contained(f[v] @ a, b), "boundaries")
        for w in x.cells:
            if le(v, w) and sum(w) == sum(v) + 1:
                _, _, r = cochain(x, v, w, swap)
                _, l, t = cochain(y, v, w, not swap)
                diff = (f[w] @ r - t @ f[v]) @ k
                check(contained(diff, l), "cover")
                strict_failures += int(rank(diff) > 0)
    return strict_failures


def local_budgets(old, s, e):
    # In these examples the defect is identity on the unmatched upper
    # coordinates, which follow the common constant coordinate.
    d, a, r = old
    for c in range(e + 1):
        for b in range(e - c + 1):
            new_d = stack(d, mat(c, d.n, lambda i, j: int(j == 1 + i)))
            new_a = join(a, mat(a.m, b, lambda i, j: int(i == 1 + c + j)))
            check(costs(old, (new_d, new_a, s)) == (c, e - c - b, b), "budgets")
            check(image_rank((new_d, new_a, r - s)) == e - c - b, "loss")


def bridge(x, y, f, g, defects):
    ff, gg = lift(f, True), lift(g, False)
    profiles = []
    for swap, m, n, a, b in [(False, x, y, ff, gg), (True, y, x, gg, ff)]:
        check(admissible(m, n, a, swap), "expected non-strict lift")
        profile = {}
        for (v, w), r in m.maps.items():
            old = cochain(m, v, w, swap)
            new = cochain(n, v, w, not swap)
            d, l, t = old
            check(image_rank(old) == rank(r), "acyclic summand")
            raw = costs(old, new)
            expected = (2 if v == (3, 1) and v != w else
                        int((v, w) == ((3, 3), (3, 4))))
            check(raw == (1, expected, 1) and rank(r - n.arrow(v, w)) == expected,
                  ("raw triple", v, w))
            profile[v, w] = raw
            if w == shift(v):
                s = b[w] @ new[2] @ a[v]
                e = defects[swap][v]
                check(costs(old, (d, l, s)) == (0, e, 0), "round trip")
                check(image_rank((d, l, t - s)) == e, "block residual")
                check(costs(old, (new[0], new[1], s)) == (1, e, 1), "common tests")
                if v == (3, 3):
                    local_budgets(old, s, e)
        profiles.append(profile)
    return profiles


def reject(tag, fn, *args):
    try:
        fn(*args)
    except AssertionError as exc:
        cause = exc.args[0]
        check((cause[0] if isinstance(cause, tuple) else cause) == tag,
              ("unrelated failure", cause, tag))
    else:
        raise AssertionError(("mutation survived", tag))


def controls(x, z, f, g):
    # Mutate a single required property; count only the intended rejection.
    origin = (0, 0)
    for i, j, why in [(x.dim(origin), 0, "cycles"), (0, x.dim(origin), "boundaries"),
                      (0, 0, "cover")]:
        bad = lift(f, True)
        m = bad[origin]
        bad[origin] = m - mat(m.m, m.n, lambda u, v: int((u, v) == (i, j)))
        reject(why, admissible, x, z, bad, False)
    reject("half composite", check_half, x, z, f, g)
    # An inclusion and retraction satisfy the first composite only.
    full = Grid(2, lambda v: 1, lambda v, w: eye(1))
    empty = Grid(2, lambda v: 0, lambda v, w: eye(0))
    into = {v: zero(1, 0) for v in full.cells}
    back = {v: zero(0, 1) for v in full.cells}
    reject("half composite", check_half, empty, full, into, back)
    reject("half composite", check_half, full, empty, back, into)
    print("Negative controls: cycle, boundary, cover, unmatched core, "
          "first-only and second-only composites rejected")


def mixed():
    j = rows([0, 1, 0], [0, 0, 1], [0, 0, 0])
    jt = rows([0, 0, 0], [1, 0, 0], [0, 1, 0])
    singular_blocks(j)
    l = Grid(5, lambda v: 1, lambda v, w: eye(1))
    p, q = vee(False), vee(True)
    check(weight(p) == weight(q) == 0 and p.table() == q.table(), "short")
    for small, expected in ((p, 1), (q, 2)):
        joint = stack(*(small.arrow((3, 3), w) for w in [(4, 3), (3, 4)]))
        check(rank(joint) == expected, "nonisomorphic short diagrams")
    k, h, u = [five(t, zero(3, 3)) for t in (j, jt, j @ j)]
    check([weight(t) for t in (l, k, h, u)] == [16, 27, 27, 27], "weights")
    x, y, z = direct(l, k, p), direct(l, h, q), direct(l, u, q)
    check(x.table() == y.table() == z.table(), "mixed rank fibre")
    v = (3, 3)
    check(x.dim(v) == 9 and rank(x.arrow(v, shift(v))) == 7, "singular one-step")
    raw = []
    for dest, match in ((y, True), (z, False)):
        f, g = [mixed_maps(x, k, match, reverse) for reverse in (False, True)]
        e = fit_pair(x, dest, f, g)
        expected = {w: 0 if match else rank(k.arrow(w, shift(w))) for w in x.cells}
        check(e == [expected, expected], "pointwise cancellation formula")
        check(sum(map(sum, (d.values() for d in e))) == (0 if match else 54), "Delta")
        raw.append(bridge(x, dest, f, g, e))
        if match:
            check_half(x, dest, f, g)
            s = g[v] @ f[v]
            check(rank(s) == 8 and rank(s @ s) == 7, "nonzero nilpotent block")
        else:
            controls(x, z, f, g)
            mixed_unit(x, z, k, u)
    check(raw[0] == raw[1], "identical raw triples")
    print(("F2" if BINARY else "Q") + ": mixed distances 1/2, 1; Delta=0,54; "
          "rank 7/9, Fitting, lifts, raw costs, local budgets and unit maps")


def common_cycles():
    # The common-cycle test can hide an entire long interval (Section 5).
    c = (zero(0, 1), zero(1, 0), eye(1))
    e = (eye(1), zero(1, 0), eye(1))
    check(costs(c, e) == (1, 0, 0) and costs(e, c) == (0, 0, 0), "cycle cost")
    check(image_rank(c) == 1 and image_rank(e) == 0, "long vs zero")
    check(costs(c, (e[0], e[1], zero(1, 1))) == (1, 0, 0), "hidden defect")


def binary_budgets():
    # For two copies of a long interval against zero the only round trip
    # vanishes. Enumerate all subspaces (as row/column spaces) for each test.
    a = eye(2)
    old = (zero(0, 2), zero(2, 0), a)
    matrices = [rows(bits[:2], bits[2:]) for bits in product(range(2), repeat=4)]
    options = {costs(old, (d, b, zero(2, 2))) for d, b in product(matrices, repeat=2)}
    # Two disjoint two-vertex intervals, each repeated twice, so Delta=4.
    pairs = {tuple(x + y for x, y in zip(i, j)) for i, j in product(options, repeat=2)}
    for p, q in product(range(6), repeat=2):
        best = min(a for c, a, b in pairs if c <= p and b <= q)
        check(best == max(0, 4 - p - q), ("global budgets", p, q))
    # Three vs two identical long summands: all maps are constant matrices.
    cols = [mat(2, 3, lambda i, j: bits[3*i+j]) for bits in product(range(2), repeat=6)]
    rev = [mat(3, 2, lambda i, j: t.rows[j][i]) for t in cols]
    observed = {(rank(eye(3) - g @ f), rank(eye(2) - f @ g))
                for f, g in product(cols, rev)}
    check((1, 0) in observed and min(i for i, j in observed) == 1, "multiplicity")
    print("F2: 36 global budget pairs; 4096 morphism pairs for multiplicities 3 vs 2")


def binary_exhaustion():
    """All F2 diagrams of dimension one at each vertex of a 3 by 2 box.

    A diagram and a natural transformation are encoded by bits on edges
    and vertices respectively. No Matrix or Fitting routine is used here.
    """
    edges = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]

    def components(d):
        # Each connected component of the nonzero edges has scalar End.
        # Zero edges within it must also be recorded in its signature.
        todo = set(range(6))
        owner = {}
        while todo:
            part = {todo.pop()}
            for _ in range(5):
                for (i, j), a in zip(edges, d):
                    if a and (i in part or j in part):
                        part.update((i, j))
            todo.difference_update(part)
            key = (frozenset(part), tuple(t for t, a in enumerate(d)
                                          if a and edges[t][0] in part))
            for i in part:
                owner[i] = key
        return owner

    def natural_masks(d, e):
        return [f for f in range(64) if all(
            (a & (f >> j)) == (b & (f >> i))
            for (i, j), a, b in zip(edges, d, e))]

    diagrams = {}
    for d in product((0, 1), repeat=7):
        diag = (d[0] * d[5], d[1] * d[6])
        if diag == (d[4] * d[2], d[5] * d[3]):
            owner = components(d)
            long = {owner[i] for i in (0, 1) if diag[i]}
            diagrams[d] = diag, owner, long

    tested = halves = failures = 0
    hom = {(d, e): natural_masks(d, e) for d in diagrams for e in diagrams}
    for d, e in product(diagrams, repeat=2):
        dx, ox, lx = diagrams[d]
        dy, oy, ly = diagrams[e]
        bound = tuple(dx[i] * (ox[i] not in ly) for i in (0, 1)) + tuple(
            dy[i] * (oy[i] not in lx) for i in (0, 1))
        observed = set()
        for f, g in product(hom[d, e], hom[e, d]):
            # Composition is pointwise AND; record both *directions*.
            a, b = 1 - (f & g & 1), 1 - ((f & g) >> 1 & 1)
            observed.add((dx[0]*a, dx[1]*b, dy[0]*a, dy[1]*b))
            tested += 1
        check(bound in observed and all(all(x >= y for x, y in zip(t, bound))
                                        for t in observed), "simultaneous minimum")
        half = (0, 0, 0, 0) in observed
        check(half == (lx == ly), "deletion vs exhaustive search")
        halves += half
        failures += not half and dx == dy
    check((len(diagrams), tested, halves, failures) == (52, 181796, 2036, 8),
          "binary regression counts")
    print(f"F2 3x2: {len(diagrams)} thin diagrams, {len(hom)} ordered comparisons, "
          f"{tested} morphism pairs, {halves} half-feasible, "
          f"{failures} equal diagonal ranks but obstructed")


def main():
    global BINARY
    regression_c1()
    window()
    erosion()
    floor_shifts()
    grids()
    for binary in (False, True):
        BINARY = binary
        for func in (eye, zero, reduce_matrix):
            func.cache_clear()
        check(rank(rows([1, 1], [1, -1])) == 2 - int(binary), "characteristic")
        common_cycles()
        mixed()
        if binary:
            binary_budgets()
            erosion()
            binary_exhaustion()
    print("PASS")


if __name__ == "__main__":
    main()
