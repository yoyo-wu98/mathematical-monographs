#!/usr/bin/env python3
"""Exact certificates for the three-type map. Run: python3 -B verify_short3.py"""

import re
from fractions import Fraction as F
from math import factorial
from os.path import dirname, join, isfile


def bounds():
    # Exact analytic majorants on the entire closed rectangle.
    a, b, u = F(".3"), F(".4"), F(".2")
    assert 1+u**2/2+u**4/(24*(1-u*u)) < F("1.021")
    assert (1+u*u/6+u**4/(120*(1-u*u)))/2 < F(".50335")
    assert F(".50335")*b < F(".202")
    assert 1-F(".1")*F(".202") > F(".97")
    assert F(".7")*F(".202")+F(".1")*F("1.021") < F(".244")
    h, j = F("1.021")*u*u/2, F(".202")*u*u/2
    assert h < F(".021") and F(".7")*h+F(".1")*j < F(".015")
    assert F("1.021")+F(".0202")+u*F(".244") < F("1.10")
    assert b*F(".202") < F(".081") and 1+b*F(".021") < F("1.01")
    assert F(".35")+F(".25")*F(".021")/2+F(".0021") < F(".36")
    assert max(F("1.10") + F(".081"), F(".36")+F("1.01")) < F("1.8")
    assert F(".18")/F(".97")**2 < 1
    def lower(t):
        return F(".4929")-F("1.00335")*t+F(".0375")*t**3
    def weight(t):
        return t*t*(1+t*t/24)
    # On [a,b], lower' < -.98 and (weight * lower)'' < 0.
    assert -F("1.00335")+F(".1125")*b*b < F("-.98")
    assert 0 < lower(b) < lower(a) < F(".2")
    assert (2+b*b/2)*F(".2")-4*a*F(".98")+weight(b)*F(".225")*b < 0
    floor = min(2*weight(t)*lower(t) for t in (a, b))
    assert floor == F(".030267648")
    assert F(".015")**2-floor == F("-.030042648") < F("-.030")
    assert F(4, 5)*(1+F(19, 20)) > 1  # edge derivative lower bound
    print("Analytic constants: disc(M) <= -0.030042648; edge slope > 1")


def strips():
    """Enclose both rows on closed strips, never sampling x or c."""
    X = F(1, 10)  # |x| and c
    worst, norm = -1, 0
    for i in range(3000, 4000):
        l, h = F(i, 10000), F(i+1, 10000)
        u = h/2
        # Monotone series and geometric tails evaluated at the right end.
        C = 1+u*u/2+u**4/(24*(1-u*u))
        S = u+u**3/6+u**5/(120*(1-u*u))
        s = l/2+l**3/48  # lower sinh bound at left end
        H, J = C*u*u/2, S*u*u/2  # integrate H' and J' from zero
        Zlo, Yabs = 1-X*S, (1-l)*S+X*C
        Aabs, Babs = C+X*S+u*Yabs, h*S
        Dmax = 1+h*(C-1)
        # E=(1-q)/2-S+q(1-q)(C-1)/2-x^2/2+xH; C-1 >= l^2/8.
        Elo = (1-h)/2-S+l**3*(1-h)/16-X*X/2-X*H
        Ehi = (1-l)/2-s+h*(1-l)*(C-1)/2+X*H
        assert Zlo > F(97, 100) and 0 < Elo <= Ehi
        # B <= -l*s; |A-D| <= (1-l)H+XJ. No cancellation by rounding.
        disc = ((1-l)*H+X*J)**2-4*l*s*Elo
        rows = X*max(Aabs+Babs, Ehi+Dmax)/Zlo**2
        assert disc < F("-.030042648") and rows < F(".18")/F(".97")**2 < 1
        worst, norm = max(worst, disc), max(norm, rows)

    def ceiling6(y):
        n = -((-y.numerator*10**6)//y.denominator)
        return ("-" if n < 0 else "")+"%d.%06d" % divmod(abs(n), 10**6)
    print("1000 closed strips: disc(M) <=", ceiling6(worst),
          "||DT||_inf <=", ceiling6(norm))


SCALE = 10**220


def down(x):
    return F((x.numerator*SCALE)//x.denominator, SCALE)


def up(x):
    return -down(-x)


TAIL = up(F(3, factorial(131)))


def poly(y, upper):
    """Horner with a/SCALE on the grid; negative floor gives a ceiling."""
    n, d = y.numerator, y.denominator
    a = SCALE
    for j in range(130, 0, -1):
        if upper:
            a = SCALE-((-n*a)//(j*d))
        else:
            a = SCALE+(n*a)//(j*d)
    return F(a, SCALE)


def directed(r, c, k, steps):
    """Start exactly at r, then cross denominator endpoints at every step."""
    lo = hi = r
    refresh = [(1-c)*v for v in r]
    assert sum(lo) == 1 and min(refresh) >= F(1, 20)
    intervals = []
    for t in range(steps):
        assert all(0 < l <= h for l, h in zip(lo, hi))
        assert 0 <= k*lo[1] <= k*hi[1] <= 1
        if steps == 43:
            assert k*hi[1] < F(".337")
        b, B = poly(k*lo[1], False), poly(k*hi[1], True)+TAIL
        v = [l*b**i for i, l in enumerate(lo)]
        w = [h*B**i for i, h in enumerate(hi)]
        vl, wh = sum(v), sum(w)
        assert 0 < vl <= wh
        L, U = lo[1], hi[1]
        lo = [down(a+c*y/wh) for a, y in zip(refresh, v)]
        hi = [up(a+c*y/vl) for a, y in zip(refresh, w)]
        assert all(0 < l <= h for l, h in zip(lo, hi))
        assert sum(lo) <= 1 <= sum(hi)
        left, right = lo[1]-U, hi[1]-L
        assert 0 <= right-left < F(1, 10**190)
        assert left > 0 or right < 0, (c, t)
        intervals.append((left, right))
    return intervals


def orbit(c):
    first = c == F(4, 5)
    r = [F(i, 20) for i in (8, 7, 5)] if first else [F(1, 3)]*3
    k, steps = (F(19, 20), 43) if first else (F(1, 2), 132)
    brackets = directed(r, c, k, steps)
    signs = [1 if l > 0 else -1 for l, h in brackets]
    peaks = [t for t in range(1, steps) if signs[t-1] > signs[t]]
    troughs = [t for t in range(1, steps) if signs[t-1] < signs[t]]
    assert peaks == ([1, 42] if first else [65, 131])
    assert troughs == ([20] if first else [33, 98])
    if first:
        assert brackets[0][0] > F(".00413") and brackets[1][1] < F("-.01271")
        assert brackets[41][0] > F("2.6866e-10") and brackets[42][1] < F("-6.4703e-11")
    print("c =", c, "steps", len(brackets), "peaks", peaks, "minima", troughs)
    return brackets


def table(runs):
    """Both endpoints must lie strictly in each printed rounding cell."""
    source_dir = dirname(__file__)
    if not isfile(join(source_dir, "rotating_simplex_reversals.tex")):
        source_dir = dirname(source_dir)
    with open(join(source_dir, "rotating_simplex_reversals.tex"),
              encoding="utf-8") as source:
        body = source.read().split(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
    rows = []
    for line in body.splitlines():
        if r"\sci" not in line:
            continue
        label, time, prev, curr = line.split("&")
        if label.strip():
            c = F(label.strip().strip("$"))
        t = int(time)
        rows.append((c, t))
        for i, entry in ((t-1, prev), (t, curr)):
            raw = entry.strip().rstrip("\\").strip("$")
            m = re.match(r"^(-?)\\sci\{([1-9]\.\d{5})\}\{(-?\d+)\}$", raw)
            assert m, raw
            sign, mantissa, power = m.groups()
            unit = F(10)**int(power)
            center, half = F(sign+mantissa)*unit, unit/200000
            l, h = runs[c][i]
            assert center-half < l <= h < center+half, (c, t, i)
    assert rows == [(c, t) for c in (F(4, 5), F(1, 20), F(9, 100))
                    for t in ((1, 42) if c == F(4, 5) else (33, 65, 130, 131))]
    print("Table 1: 20/20 six-significant-digit rounding cells certified")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: checks use assertions.")
    bounds()
    strips()
    runs = {}
    for retention in (F(4, 5), F(1, 20), F(9, 100)):
        runs[retention] = orbit(retention)
    table(runs)
    print("PASS: 307/307 increments exclude zero; widths < 10^-190")
