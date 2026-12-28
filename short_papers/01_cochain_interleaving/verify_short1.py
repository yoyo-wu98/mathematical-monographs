#!/usr/bin/env python3
"""Exact finite checks for cochain_interleaving.tex. Python 3, standard library only."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from typing import NamedTuple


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
    return Matrix(m, n, tuple(tuple(Q(entry(i, j)) for j in range(n))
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
        work[h] = [x / scale for x in work[h]]
        for i, row in enumerate(work):
            if i != h and row[j]:
                work[i] = [x - row[j] * y for x, y in zip(row, work[h])]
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
    y = x[0], x[1], rows([0, Q(3, 2)], [0, 1])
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
    system = rows(*eq)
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


if __name__ == "__main__":
    regression_c1()
    window()
    erosion()
    floor_shifts()
    grids()
    print("PASS")
