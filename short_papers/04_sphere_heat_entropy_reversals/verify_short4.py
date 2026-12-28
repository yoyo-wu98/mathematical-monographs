#!/usr/bin/env python3
"""Whole-cell certificate for Three-Mode Heat Varentropy Reversals (Python 3.10+)."""
from fractions import Fraction as Q
from math import comb, lcm

DEPTH, BITS = 13, 60
M, U = 1 << DEPTH, 1 << BITS
MODES = ((2, Q(39, 20)), (14, 1), (16, 1))


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


# (a,b) denotes the closed interval [a/U,b/U]. Integer // is signed floor.
def ceil_div(a, b):
    return -((-a) // b)


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def sub(x, y):
    return x[0] - y[1], x[1] - y[0]


def mul(x, y):
    products = (x[0]*y[0], x[0]*y[1], x[1]*y[0], x[1]*y[1])
    return min(products) // U, ceil_div(max(products), U)


def mean(boxes):
    lo = hi = count = 0
    for a, b in boxes:
        lo += a
        hi += b
        count += 1
    check(count == M, "incomplete cell cover")
    return lo // M, ceil_div(hi, M)


def bernstein(modes, derivative):
    """Input amplitudes already include time decay. Return one integer row."""
    n = max(k for k, _ in modes)
    b = [Q(0)] * (n + 1)
    b[0] = Q(0 if derivative else 1)
    for k, amplitude in modes:
        weight = Q(amplitude, 2**k)
        if derivative:
            weight *= -k * (k + 1)
        for r in range(k // 2 + 1):
            b[k-2*r] += weight * (-1)**r * comb(k, r) * comb(2*k-2*r, k)
    beta = [sum(b[i] * comb(j, i) / comb(n, i) for i in range(j + 1))
            for j in range(n + 1)]
    check(sum(beta) == (0 if derivative else n + 1), "incorrect mass")
    den = lcm(*(x.denominator for x in beta))
    return [int(x * den) for x in beta], den


def leaves(row, depth):
    """Midpoint de Casteljau in spatial order; each split multiplies den by 2^n."""
    if depth == 0:
        yield row
        return
    left, right = [], []
    for shift in reversed(range(len(row))):
        left.append(row[0] << shift)
        right.append(row[-1] << shift)
        row = [a + b for a, b in zip(row, row[1:])]
    yield from leaves(left, depth - 1)
    yield from leaves(right[::-1], depth - 1)


def cells(modes, derivative=False):
    """Outward enclosures of both the range and the exact cell average."""
    row, den = bernstein(modes, derivative)
    den <<= (len(row) - 1) * DEPTH
    for leaf in leaves(row, DEPTH):
        bounds = min(leaf) * U // den, ceil_div(max(leaf) * U, den)
        num, div = sum(leaf) * U, len(leaf) * den
        yield bounds, (num // div, ceil_div(num, div))


def series(a, b):
    """Enclose 2 atanh(a/b) for 0 <= a/b <= 1/3, including the tail."""
    check(0 <= 3*a <= b and b > 0, "log reduction")
    v = a*U // b, ceil_div(a*U, b)
    w = mul(v, v)
    s = (0, 3*U)  # omitted tail is between 0 and 3 v^35
    for j in range(33, 0, -2):
        lo, hi = mul(w, s)
        s = lo + 2*U // j, hi + ceil_div(2*U, j)
    return mul(v, s)


LOG2 = series(1, 3)


def log_point(x):
    """For x/U = 2^e y, 1 <= y < 2, use v = (y-1)/(y+1)."""
    check(x > 0, "nonpositive log argument")
    k = x.bit_length() - 1
    e = k - BITS
    shift = (e * LOG2[0], e * LOG2[1])
    return add((min(shift), max(shift)), series(x - (1 << k), x + (1 << k)))


def centered(value, slope, p):
    """Bound the covariance of a secant slope (possibly weighted) with p."""
    radius = ceil_div((slope[1] - slope[0]) * (p[1] - p[0]), 4*U)
    return value[0] - radius, value[1] + radius


def density_data(p, m):
    # m encloses the cell mean of p; |log p - log(mean p)| <= width(p)/inf p.
    log_m = log_point(m[0])[0], log_point(m[1])[1]
    delta = ceil_div((p[1] - p[0]) * U, p[0])
    log_p = add(log_m, (-delta, delta))
    entropy = centered(mul(m, log_m), add(log_p, (U, U)), p)
    return p, log_m, log_p, entropy


def score(data, H, modes):
    offset = sub((2*U, 2*U), add(H, H))

    def terms():
        for (p, lm, lp, _), (d, dm) in zip(data, cells(modes, True), strict=True):
            # f(x) = log(x) (log(x) + 2 - 2H); slope lies in d f'(p).
            inv = U*U // p[1], ceil_div(U*U, p[0])
            slope = mul(d, mul(add(add(lp, lp), offset), inv))
            yield centered(mul(dm, mul(lm, add(lm, offset))), slope, p)

    return mean(terms())


def decimal(n, places):
    whole, fract = divmod(abs(n), 10**places)
    return ("-" if n < 0 else "") + f"{whole}.{fract:0{places}d}"


def show(x):
    low = x[0] * 10**8 // U
    high = ceil_div(x[1] * 10**8, U)
    return f"[{decimal(low, 8)}, {decimal(high, 8)}]"


def inside(x, box):
    a, b = box
    check(a*U < 100*x[0] <= 100*x[1] < b*U, f"{show(x)} outside {box}/100")
    return f"{show(x)} in ({decimal(a, 2)}, {decimal(b, 2)})"


def certify(label, modes, boxes=None, contributions=None):
    cover = list(cells(modes))
    check(len(cover) == M, "incomplete density cover")
    floor = min(p[0] for p, _ in cover)
    check(1000*floor > U, "positivity")
    print(f"{label}  p >= {floor}/{U} >= {decimal(floor * 10**15 // U, 15)} > 0.001")
    if boxes is None:
        check(floor == 9275893680835899, "initial floor differs from Lemma 3")
        return
    data = [density_data(p, m) for p, m in cover]
    H = mean(row[3] for row in data)
    Vp = score(data, H, modes)
    print("  H ", inside(H, boxes[0]), " V'", inside(Vp, boxes[1]))
    if contributions is not None:
        low = score(data, H, modes[:1])
        high = sub(Vp, low)  # Keep log p and H from the full density.
        print("  degree 2", inside(low, contributions[0]),
              " degrees 14+16", inside(high, contributions[1]))


def main():
    certify("h=1.000", MODES)
    # Strict boxes in hundredths: H, V', then the two parts of V'.
    cases = [
        (999, (41, 43), (-292, -232), (750, 751), (-1013, -1012)),
        (993, (38, 39), (83, 107), (224, 225), (-130, -129)),
        (950, (28, 29), (-306, -304), (-306, -305), (0, 1)),
    ]
    for k, hb, vb, low, high in cases:
        modes = [(n, a * Q(k, 1000)**(n*(n+1)//2)) for n, a in MODES]
        certify(f"h=0.{k}", modes, (hb, vb), (low, high))
    print("PASS: positivity, Lemma 3 (-, +, -) and mode contributions")

    for s, hb, vb in [(Q(1), (42, 43), (763, 764)),
                      (Q(9, 10), (32, 33), (-214, -213))]:
        certify(f"ray s={s}", [(2, Q(199, 100)*s)], (hb, vb))
    print("PASS: single eigenray (+, -)")


if __name__ == "__main__":
    main()
