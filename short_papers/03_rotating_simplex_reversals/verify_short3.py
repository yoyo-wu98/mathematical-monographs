#!/usr/bin/env python3
"""Exact certificates for the three-type map. Run: python3 -B verify_short3.py"""

import re
import sys
from fractions import Fraction as F
from math import factorial, isqrt
from pathlib import Path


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
    assert worst <= F("-0.030112") and norm <= F("0.124229")
    assert (ceiling6(worst), ceiling6(norm)) == ("-0.030112", "0.124229")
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


def orbit(c, prediction):
    first = c == F(4, 5)
    r = [F(i, 20) for i in (8, 7, 5)] if first else [F(1, 3)]*3
    k, steps = (F(19, 20), 43) if first else (F(1, 2), 132)
    brackets = directed(r, c, k, steps)
    signs = [1 if l > 0 else -1 for l, h in brackets]
    peaks = [t for t in range(1, steps) if signs[t-1] > signs[t]]
    troughs = [t for t in range(1, steps) if signs[t-1] < signs[t]]
    assert peaks == ([1, 42] if first else [65, 131])
    assert troughs == ([20] if first else [33, 98])
    if not first:
        assert (peaks, troughs) == prediction
    if first:
        assert brackets[0][0] > F(".00413") and brackets[1][1] < F("-.01271")
        assert brackets[41][0] > F("2.6866e-10") and brackets[42][1] < F("-6.4703e-11")
    print("c =", c, "steps", len(brackets), "peaks", peaks, "minima", troughs)
    return brackets


def formatted(x):
    """Round an exact endpoint to the manuscript's six-digit scientific form."""
    assert x
    a, e = abs(x), 0
    while a < 1:
        a, e = a*10, e-1
    while a >= 10:
        a, e = a/10, e+1
    n = (a*100000+F(1, 2))//1
    if n == 1000000:
        n, e = 100000, e+1
    return ("-" if x < 0 else "") + (r"\sci{%d.%05d}{%d}" % (n//100000, n%100000, e))


def manuscript():
    text = Path(__file__).with_name("rotating_simplex_reversals.tex").read_text(encoding="ascii")
    assert text.splitlines()[0] == r"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"
    for token in (r"\author{Shuang (Yoyo) Wu}", r"\address{Bank of China}",
                  r"\mathcal D\le-0.030112", r"\|DT_c\|_\infty\le0.124229",
                  r"0.096270<\theta(c)<0.096291", r"0.04790<\beta_t-t\theta<0.04848",
                  r"0.0962811158", r"0.0962890909",
                  r"Dd_t(z_*)=\ell(K-I)K^t\ne0", r"\ge(7/8)(c/2)^t",
                  r"\operatorname{Lip}_{\rm TV}(F)=ce^k", r"8.75<K_0(c)<8.90",
                  "arXiv:0912.5179", "arXiv:1905.07839", "arXiv:1512.07276"):
        assert token in text, token
    return text


def table(runs, text):
    """Check both open rounding cells and exact formatted strings."""
    body = text.split(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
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
            assert formatted(l) == formatted(h) == raw, (c, t, i, raw)
            assert center-half < l <= h < center+half, (c, t, i)
    assert rows == [(c, t) for c in (F(4, 5), F(1, 20), F(9, 100))
                    for t in ((1, 42) if c == F(4, 5) else (33, 65, 130, 131))]
    print("Table 1: 20/20 rounding cells and formatted strings certified")


# Short, outward-rounded intervals on an integer grid for the phase proof.
# This calculation does not use the 220-place coordinate trajectories.

G = 10**30


class I:
    __slots__ = ("l", "h")

    def __init__(self, l, h):
        assert type(l) is type(h) is int and l <= h
        self.l, self.h = l, h

    def __add__(self, b):
        b = iv(b)
        return I(self.l+b.l, self.h+b.h)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.h, -self.l)

    def __sub__(self, b):
        return self + (-iv(b))

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        b = iv(b)
        v = self.l*b.l, self.l*b.h, self.h*b.l, self.h*b.h
        return I(min(v)//G, -(-max(v)//G))

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = iv(b)
        assert b.l > 0
        return self * I(G*G//b.h, -(-G*G//b.l))

    def sqrt(self):
        assert self.l > 0
        return I(isqrt(self.l*G), isqrt(self.h*G)+1)

    def inside(self, l, h):
        return F(l)*G < self.l <= self.h < F(h)*G

    def mag(self):
        return F(max(abs(self.l), abs(self.h)), G)


def iv(a, b=None):
    if isinstance(a, I):
        return a
    if b is None and type(a) is int:
        return I(a*G, a*G)
    l, h = F(a)*G, F(a if b is None else b)*G
    return I(l//1, -(-h//1))


def hull(boxes):
    return I(min(a.l for a in boxes), max(a.h for a in boxes))


def show(a, digits=11):
    s = 10**digits
    def fmt(n):
        return ("-" if n < 0 else "") + ("%d.%0*d" % (abs(n)//s, digits, abs(n)%s))
    return "["+fmt(a.l*s//G)+","+fmt(-(-a.h*s//G))+"]"


def even(u, j):
    # cosh (j=0) or sinhc (j=1); valid also across zero.
    assert u.mag() <= F(1, 4)
    v, a = u*u, iv(1)
    for n in range(18+j, j, -2):
        a = 1+v*a/(n*(n-1))
    return a + iv(0, "1e-28")


def cs(u):
    return even(u, 0), u*even(u, 1)


def atan(u):
    assert u.mag() <= F(1, 5)
    a, v = iv(1)/37, u*u
    for j in range(35, 0, -2):
        a = iv(1)/j-v*a
    return u*a + iv("-1e-27", "1e-27")


assert 2*F(1, 4)**20/factorial(20) < F("1e-28")
assert F(1, 5)**39/39 < F("1e-27")
PI = 16*atan(iv(1)/5)-4*atan(iv(1)/239)
assert PI.inside("3.141592653589793238462643", "3.141592653589793238462644")
THIRD = iv(1)/3


def parts(z):
    q, x = z
    C, S = cs(q/2)
    V = (1-q)*(C-1)+x*S
    Y = (1-q)*S+x*C
    return C, S, V, Y


def step(z, c):
    C, S, V, Y = parts(z)
    return THIRD+c*((z[0]-THIRD)-V/3)/(1+V), c*Y/(1+V)


def slope(z, new, r):
    """Cancellation-free secant propagation of -delta q/delta x."""
    q, x = z
    Q, X = new
    C, S, V, Y = parts(z)
    Cm, Sm = cs((q+Q)/4)
    g = even((Q-q)/4, 1)/2
    Zq = 1-C+g*((1-Q)*Sm+X*Cm)
    Yq = -S+g*((1-Q)*Cm+X*Sm)
    A, B = 1+V-q*Zq, -q*S
    E, D = (1+V)*Yq-Y*Zq, 1+q*(C-1)
    den = D-E*r
    assert den.l > 0
    return (A*r-B)/den


def phase(c):
    states = [(THIRD, iv(0))]
    for _ in range(16):
        states.append(step(states[-1], c))
    radius = F(1, 5*8**16)
    q, x = (v+iv(-radius, radius) for v in states[-1])
    C, S, V, Y = parts((q, x))
    H, J = q*S/2-(C-1), q*C/2-S
    D, B = 1+q*(C-1), -q*S
    h = -((1-q)*H+x*J)/2
    E = ((1-q)*(1+q*(C-1))-x*x)/2-S+x*H
    m, w = D+h, (-B*E-h*h).sqrt()
    assert m.l*10 > 9*G and B.h < 0
    assert (h.mag()+B.mag())*G < w.l and (h.mag()+w.mag())*G < -2*B.h
    theta = atan(w/m)
    # Initial direction from uniform refresh. Prove d_t < 0, delta x_t > 0
    # up to and including t=8; obtain the lifted phase at t=8.
    C0, S0 = cs(THIRD/2)
    r = THIRD*(C0-1)/S0
    for j in range(8):
        assert r.l > 0
        r = slope(states[j], states[j+1], r)
    assert r.l > 0
    a = w*r/(h*r-B)
    beta = PI/4+atan((a-1)/(a+1))
    # ||M(z)-M*||_infty <= 10||z-z*||_infty on R.
    # ||L||_infty <= 1, ||L^-1||_infty <= 2; convert to Euclidean.
    rel = F(2*2*10, 5*8**8)/F(".9")
    assert rel < F(1, 2)
    tail = 2*rel*F(8, 7)
    assert tail < F(".000002")
    return theta, beta-8*theta+iv(-tail, tail)


def counts(theta, offset, T):
    """Certify sign at every index from the phase bands, not by rounding T/P."""
    last = 0
    peaks, troughs = [], []
    for j in range(8, T+1):
        a = (j*theta+offset)/PI
        n = a.l//G
        assert n*G < a.l <= a.h < (n+1)*G, (j, show(a))
        assert n-last in (0, 1)
        if n != last:
            (troughs if n % 2 else peaks).append(j)
        last = n
    return peaks, troughs


def phase_test():
    n = 1024
    data = [phase(iv(F(1, 50)+F(j*2, 25*n), F(1, 50)+F((j+1)*2, 25*n)))
            for j in range(n)]
    th, b = map(hull, zip(*data))
    print("A: 1024 closed c cells; theta", show(th), "phase offset", show(b))
    assert th.inside(".096270", ".096291") and b.inside(".04790", ".04848")
    band = iv(".096270", ".096291")
    offset = iv(".04790", ".04848")
    predicted = counts(band, offset, 131)
    assert predicted == ([65, 131], [33, 98])
    period = 2*PI/band
    print("A: period", show(period), "max/min through 131:", predicted)
    for c, value in [(F(".05"), ".0962811158"), (F(".09"), ".0962890909")]:
        angle, drift = phase(iv(c))
        assert angle.inside(F(value)-F("5e-11"), F(value)+F("5e-11"))
        assert counts(angle, drift, 131) == predicted
        print("A:", c, "theta", show(angle, 13), "offset", show(drift))
    return predicted


def analytic_checks():
    # Nonzero derivative for every t: bound the inverse by 2/c on R.
    A0 = 1-F(".1")*F(".202")-F(".2")*F(".244")
    Z1 = 1+F(".7")*F(".021")+F(".1")*F(".202")
    adj = max(F("1.10")+F(".36"), F("1.01")+F(".081"))
    assert A0 > F(".93") and Z1 < F("1.035")
    assert adj*Z1**2/A0 < 2 and F(".124229") < F(1, 8)
    # Chain rule: ell(J-I)J^t = ell J^(t+1) - ell J^t.
    # Check on a rational rotation-scaling and its two real controls.
    for e in [F(1, 5), F(-1, 5), F(0)]:
        a, b, d = F(1, 4), F(-1, 8), F(1, 4)
        def right(row):
            u, v = row
            return u*a+v*e, u*b+v*d
        row, deriv = (1, 0), (a-1, b)
        for t in range(133):
            nxt = right(row)
            assert deriv == (nxt[0]-row[0], nxt[1]-row[1])
            assert deriv != (0, 0)
            row, deriv = nxt, right(deriv)
    print("B: adjugate bound ||J^-1||_inf < 2/c; row bound (7/8)(c/2)^t")


def identities():
    # Rational interpolation on q,x,k,a=e^(kq), with a treated as independent.
    # After clearing a^4 the separate degrees are <= (4,4,4,8).
    for i in range(1, 10):
        a = F(i, 3)
        C, S = (a+1/a)/2, (a-1/a)/2
        for l in range(1, 6):
            q = F(l, 8)
            for j in range(-2, 3):
                x = F(j, 8)
                Z, Y = q+(1-q)*C+x*S, (1-q)*S+x*C
                for n in range(5):
                    k = F(n, 3)
                    u = k*q
                    Zq, Yq = 1-C+k*Y, -S+k*(Z-q)
                    A, B = Z-q*Zq, -q*S
                    E, D = Z*Yq-Y*Zq, Z*C-Y*S
                    H, J = u*S-C+1, u*C-S
                    assert D == 1+q*(C-1)
                    assert A-D == -(1-q)*H-x*J
                    assert E == k*(1-q-x*x+q*(1-q)*(C-1))-S+x*H
                    assert A*D-B*E == Z*(1-u*x)
                    assert (A-D)**2+4*B*E == (A+D)**2-4*Z*(1-u*x)
    print("C: 1125/1125 exact Jacobian, determinant and discriminant identities")


def wide_cs(u):
    C, S = cs(u/16)
    for _ in range(4):
        C, S = C*C+S*S, 2*C*S
    return C, S


def exp_small(x):
    # 0 <= x <= 10; reduce to <= 1/4 before squaring.
    C, S = cs(iv(x)/64)
    a = C+S
    for _ in range(6):
        a = a*a
    return a


def gain_cell(k):
    # All fixed points with uniform refresh and c <= 0.0004.
    q, x = iv(F(9996, 30000), F(1, 3)), iv(0, ".0004")
    u = k*q
    C, S = wide_cs(u)
    Z, Y = q+(1-q)*C+x*S, (1-q)*S+x*C
    tr = C+x*S-u*Y+1+q*(C-1)
    assert tr.h < 0 and (u*x).h < G
    disc = tr*tr-4*Z*(1-u*x)
    # Enclose both partial-k paths and the derivative along c=exp(-k).
    dq, dx = iv("-.001", ".001"), iv("-.001", ".001")
    du = q+k*dq
    dZ = dq*(1-C)+Y*du+dx*S
    dY = -dq*S+dx*C+(Z-q)*du
    dt = S*du+dx*S+x*C*du-du*Y-u*dY+dq*(C-1)+q*S*du
    derivative = 2*tr*dt-4*(dZ*(1-u*x)-Z*(du*x+u*dx))
    return disc, derivative


def boundary():
    # Threshold and counterexamples to identifying a sufficient test with it.
    a = exp_small(F(1, 2))
    assert a.inside("1.64", "1.65")
    assert (a/2).h < G and ((a*a+iv(1)/4)/2).l > G
    assert (a*iv(".8")).l > G
    assert (exp_small(F(".95"))*iv(".8")).l > G
    assert exp_small(8).l > 2500*G and exp_small(10).l > 10000*G
    # Uniform gain 0<k<=2 and low-gain positive real controls.
    assert exp_small(F(2, 3)).h < 2*G
    assert F(1, 6)+F(4, 9)/(120*(1-F(4, 9))) < F(1, 5)
    assert 4*(F(2, 3)-F(4, 45)) > F(4, 3)
    assert wide_cs(iv(".32"))[0].h*100 < 106*G
    assert 1-2*F(".54")+F(".06")/4+F(".1")*F("1.06")*F(".5")*F(".64")**2/2 < 0
    # 2 <= k <= 8: closed gain cells; c <= exp(-left).
    ds = []
    for i in range(200, 800):
        k = iv(F(i, 100), F(i+1, 100))
        cap = F(G, exp_small(F(i, 100)).l)
        q, x = iv((1-cap)/3, F(1, 3)), iv(0, cap)
        u = k*q
        C, S = wide_cs(u)
        H, J = u*S-C+1, u*C-S
        g = (1-q)*H+x*J
        E = k*(1-q-x*x+q*(1-q)*(C-1))-S+x*H
        ds.append(g*g-4*q*S*E)
    md = hull(ds)
    print("C: 600 gain cells [2,8], disc(M)", show(md, 6))
    assert md.h < 0
    # 8 <= k <= 10: a unique transverse root at fixed c and on the TV edge.
    assert wide_cs(iv(F(10, 3)))[0].h < 15*G
    assert F(".0008")/(1-200*F(".0004")) < F(".001")
    deriv = hull([gain_cell(iv(F(i, 100), F(i+1, 100)))[1] for i in range(800, 1000)])
    dl = gain_cell(iv("8.75"))[0]
    dr = gain_cell(iv("8.90"))[0]
    print("C: 200 gain cells; d disc/dk", show(deriv, 5),
          "disc at 8.75, 8.90", show(dl, 5), show(dr, 5))
    assert deriv.l > 0 and dl.h < 0 < dr.l
    C, S = wide_cs(iv("3.3"))
    assert C.l > 13*G and 100*S.l > 99*C.h
    assert F(4, 3)-F(2, 3)*F("3.3")*F(".99") < -F(".84")
    assert (F(".84")-F(1, 13))**2*13 > 4*F("1.001")
    print("C: sharp TV edge c exp(k)=1; both spectral controls and crossing certified")


def mutations():
    """Run targeted negative controls in disposable two-file trees only."""
    import subprocess
    import tempfile

    src = Path(__file__).resolve()
    tex = src.with_name("rotating_simplex_reversals.tex")
    table_check = ("p=([65,131],[33,98]); "
                   "v.table({c:v.orbit(c,p) for c in (v.F('.8'),v.F('.05'),v.F('.09'))},v.manuscript())")
    # Each altered source must fail at the intended assertion, not at import.
    cases = [
        ("strip rational", src, 'worst <= F("-0.030112")', 'worst <= F("-0.030113")',
         "v.strips()", "assert worst <="),
        ("strip string", src, '== ("-0.030112", "0.124229")', '== ("-0.030112", "0.124228")',
         "v.strips()", "assert (ceiling6"),
        ("table digit", tex, "5.06665", "5.06666", table_check, "assert formatted(l)"),
        ("A: swapped classification", src, "if n % 2 else peaks", "if n % 2 else troughs",
         "assert v.counts(v.iv('.09628'),v.iv('.0481'),131)==([65,131],[33,98]), 'count-control'",
         "count-control"),
        ("A: phase crosses ray", src, "j*theta+offset", "j*theta+offset+iv('.001')",
         "v.counts(v.iv('.096270','.096291'),v.iv('.04790','.04848'),131)", "assert n*G"),
        ("B: wrong derivative", src, "(a-1, b)", "(a+1, b)",
         "v.analytic_checks()", "assert deriv =="),
        ("B: lost inverse bound", src, "adj*Z1**2/A0 < 2", "adj*Z1**2/A0 < 1",
         "v.analytic_checks()", "assert adj*"),
        ("C: determinant sign", src, "A*D-B*E == Z*(1-u*x)", "A*D-B*E == Z*(1+u*x)",
         "v.identities()", "assert A*D"),
        ("C: false TV claim", tex, "(F)=ce^k", "(F)=ce^{2k}",
         "v.manuscript()", "assert token in text"),
        ("C: shifted threshold", src, 'dr = gain_cell(iv("8.90"))', 'dr = gain_cell(iv("8.70"))',
         "v.boundary()", "assert deriv.l"),
    ]
    with tempfile.TemporaryDirectory(prefix="s03-mut-", dir="/tmp") as d:
        for label, path, old, new, call, why in cases:
            for f in (src, tex):
                data = f.read_text(encoding="ascii")
                if f == path:
                    assert old in data
                    data = data.replace(old, new, 1)
                (Path(d)/f.name).write_text(data, encoding="ascii")
            cmd = [sys.executable, "-B", "-c", "import verify_short3 as v; "+call]
            result = subprocess.run(cmd, cwd=d, text=True, capture_output=True)
            print(label, "cmd:", cmd, "exit:", result.returncode,
                  "stdout:", repr(result.stdout), "stderr:", repr(result.stderr))
            assert result.returncode == 1 and "AssertionError" in result.stderr and why in result.stderr, label
    print("PASS: %d/%d targeted mutations rejected" % (len(cases), len(cases)))



if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: checks use assertions.")
    if sys.argv[1:] == ["--mutations"]:
        mutations()
        raise SystemExit(0)
    if sys.argv[1:]:
        raise SystemExit("Usage: python3 -B verify_short3.py [--mutations]")
    text = manuscript()
    bounds()
    strips()
    analytic_checks()
    identities()
    boundary()
    prediction = phase_test()
    runs = {}
    for retention in (F(4, 5), F(1, 20), F(9, 100)):
        runs[retention] = orbit(retention, prediction)
    table(runs, text)
    print("PASS: 307/307 increments exclude zero; widths < 10^-190")
