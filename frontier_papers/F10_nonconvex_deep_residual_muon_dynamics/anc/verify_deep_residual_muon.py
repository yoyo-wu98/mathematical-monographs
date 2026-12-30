#!/usr/bin/env python3
"""Deterministic tests of the first-passage, interface, moment and return maps."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = ""

import argparse
import ast
import sys
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

if sys.version_info < (3, 9):
    print("Unsupported runtime: Python 3.9 or later required", file=sys.stderr)
    raise SystemExit(2)
try:
    import numpy as np
    from mpmath import iv
except ImportError as exc:
    print("Unsupported runtime: NumPy and mpmath required:", exc, file=sys.stderr)
    raise SystemExit(2) from exc


HERE = Path(__file__).resolve()
NAME = "deep_residual_muon_certificate.json"
I = np.eye(2)
N = np.array([[0., 1.], [0., 0.]])
J = N.T - N
norm = np.linalg.norm
inv = np.linalg.inv
power = np.linalg.matrix_power
depths = range(2, 129)


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def close(a, b, tol=2.e-10):
    e = np.max(np.abs(np.asarray(a) - b))
    require(e <= tol * (1 + np.max(np.abs(b))), f"discrepancy {e} vs {b}")


def pol(x):
    u, s, v = np.linalg.svd(x, full_matrices=False)
    return (u * (s > 1e-12 * s.max())) @ v


def root(x):
    s, u = np.linalg.eigh(x)
    return (u * np.sqrt(np.maximum(s, 0.))) @ u.T


def chain(xs):
    z = I
    for x in xs:
        z = x @ z
    return z


def directions(xs, target, method="polar"):
    pre = [I]
    for x in xs:
        pre.append(x @ pre[-1])
    res = target - pre[-1]
    suf, out = I, []
    for i in reversed(range(len(xs))):
        grad = suf.T @ res @ pre[i].T
        out.append(pol(grad) if method == "polar" else grad)
        suf = suf @ xs[i]
    return out[::-1]


def update(xs, m, h, method="polar"):
    return [x+h*d for x, d in zip(xs, directions(xs, m, method))]


# 1. Direct recurrence, plus rational bounds when direct loops are infeasible.
def gd_speed(x, n):
    return x**(n-1) * (1-x**n)


def damp(x, n, logtau):
    # log(tau/g): stable even at depths at which both g and tau underflow
    z = logtau - (n-1)*math.log(x) - math.log1p(-x**n)
    return 1/math.hypot(1, math.exp(z)) if z < 350 else math.exp(-z)


def hit(x, b, eta, speed, resolve=None):
    count = 0
    while x < b:
        y = x + eta*speed(x)
        if resolve is not None and abs(y-b) <= 8*math.ulp(b):
            return resolve()
        require(y > x and count < 500000, "stalled or did not cross")
        x = y
        count += 1
    return count


def interval_hit(n, k, delta):
    # Rebuild both dyadics, never a rounded intermediate iterate or log(tau).
    exponent = k*(n-2+delta)
    require(exponent == int(exponent), "non-dyadic damping fixture")
    old_precision = iv.dps
    try:
        iv.dps = 200
        two = iv.mpf(2)
        x, tau = two**(-k), two**(-5-int(exponent))
        for count in range(500001):
            if x.a >= .5:
                return count
            require(x.b < .5, "interval straddles the hitting threshold")
            g = x**(n-1)*(1-x**n)
            x += g/(32*iv.sqrt(g*g+tau*tau))
        raise AssertionError("interval replay did not cross")
    finally:
        iv.dps = old_precision


def damped_hit(n, k, delta, near):
    e, eta = 2.**(-k), 1/32
    lt = math.log(eta)+(n-2+delta)*math.log(e)

    def resolve():
        t = interval_hit(n, k, delta)
        near.append([n, k, delta, t])
        return t

    return hit(e, .5, eta, lambda x: damp(x, n, lt), resolve)


def bounds(n, k):
    # eps=2^-k, b=1/2. Lower and upper rational bounds on J.
    if n == 2:
        lo = 2*(k-1)*sum(F(1, (2*i+1)*3**(2*i+1)) for i in range(26))
        hi = lo + F(k-1, 3**51)
    else:
        lo = hi = F(2**(k*(n-2))-2**(n-2), n-2)
    return math.ceil(32*lo), math.floor(1+32*(hi+F(1, 6))+(n-1)*(k-1))


def escape(n, near):
    eta = 1/(10*n)
    x, b = .01**(1/n), .25**(1/n)
    t = hit(x, b, eta, lambda w: gd_speed(w, n))
    j = math.log(b/x) if n == 2 else (x**(2-n)-b**(2-n))/(n-2)
    require(j/eta <= t <= 1+j/.75/eta+(n-1)*math.log(b/x), "GD bound")
    row = {"direct_GD_product_01_to_25": t, "small_eps": {}}
    for k in (4, 8, 12):
        e = 2.**(-k)
        low, high = bounds(n, k)
        g = None
        if high <= 100000:
            g = hit(e, .5, 1/32, lambda w: gd_speed(w, n))
            require(low <= g <= high, "rational envelope")
        a = hit(e, .5, 1/32, lambda w: 1.)
        require(a == math.ceil(32*(.5-e)), "exact polar time")
        times = [damped_hit(n, k, d, near) for d in (0., .5, 1.)]
        require(a <= min(times) and times == sorted(times, reverse=True),
                "damping monotonicity")
        row["small_eps"][k] = dict(GD_interval=[low, high], GD_direct=g,
                                   polar=a, damped=times)
    return row


def traps():
    for n in (2, 3, 5, 12):
        xs = [.125*N]*n
        for target in ([N.T, I] if n >= 3 else [N.T]):
            for d in directions(xs, target):
                close(d, 0)
        if n <= 3:
            require(any(norm(d) > .5 for d in directions(xs,N)), 'negative control')
    close(pol(np.zeros_like(I)), 0)
    e = .125
    close(update([e*I]*2, -I, e)[0], 0)
    # With a missing channel, neither method can generate the desired mode.
    for method in ("polar", "gd"):
        xs = [np.diag([.125, 0.])]*4
        for _ in range(8):
            xs = update(xs, I, .01, method)
            close(chain(xs)[1, 1], 0)
    return True


# 2. Mode labels do not get re-sorted.
def interface(n):
    l = np.arange(n, dtype=float)
    x = np.stack([.91+.07*l/n, .97-.06*l/n], axis=1)
    m = np.array([1.2, 1.4])
    p = x.prod(axis=0)
    z = p*(m-p)
    gd = z/x
    h = .001
    close(np.diff(2*x*gd, axis=0), 0)
    close(np.diff((x+h*gd)**2-x*x, axis=0), h*h*np.diff(gd*gd, axis=0))
    layers = list(map(np.diag,x))
    for j, mat in enumerate(directions(layers,np.diag(m))):
        close(mat,I)
    for j, mat in enumerate(directions(layers,np.diag(m),"gd")):
        close(mat,np.diag(gd[j]))
    y = x.copy()
    for _ in range(5):
        y += h*np.sign(m-y.prod(axis=0))
    close(np.diff(y-x, axis=0), 0)
    close(np.diff(y*y-x*x, axis=0), 10*h*np.diff(x, axis=0))
    return float(np.max(abs(np.diff(y-x, axis=0))))


def syl(a, d):
    t, q = np.linalg.eigh(a)
    return q @ ((q.T @ d @ q)/(t[:, None]+t)) @ q.T


def drift(a, b, e, method):
    p, q = e@b, a@e
    if method == "polar":
        p, q = pol(p), pol(q)
    k, l = a@p+p.T@a, q@b+b@q.T
    u, v = syl(a, k), syl(b, l)
    w = syl(a, p.T@p-u@u)-syl(b, q@q.T-v@v)
    errors = []
    for h in (.01, .005, .0025):
        x, y = update([b, a], a@b+e, h, method)
        close(y.T@y-x@x.T-(a@a-b@b), h*(k-l)+h*h*(p.T@p-q@q.T))
        drift_h = root(y.T@y)-root(x@x.T)-(a-b)
        errors.append(float(norm(drift_h-h*(u-v)-h*h*w)))
    require(errors[0] > 5*errors[1] > 25*errors[2], "Taylor order")
    return dict(linear=float(norm(u-v)), quadratic=float(norm(w)),
                gram_first=float(norm(k-l)), remainder=errors)


def tests_balance():
    a = np.diag([2., 1.])
    b = np.array([[2., 1.], [1., 2.]])
    e = np.array([[1., 2.], [-1., .5]])
    out = {s: drift(a, b, e, s) for s in ("gd", "polar")}
    close(out["gd"]["gram_first"], 0)
    require(out["polar"]["linear"] > .01, "polar defect")
    for big, small in ((9., .001), (2., .125)):
        for z in (.1*small, big):
            rp = (big+.01)/(small+.01)
            rg = (big+.01*z/big)/(small+.01*z/small)
            require((rp < rg) == (z < big*small/(big+small+.01)), "compression")
    # Scalar adjacent roots but unequal scales: pure second-order defect.
    for h in (.03, .1):
        x, y = update([I, 2*I], 2*I+J, h)
        close(root(y.T@y)-root(x@x.T), (math.hypot(2,h)-math.hypot(1,h))*I)
    return out


# 3. No Monte Carlo. A signed-permutation noise law with isotropic covariance.
def law():
    return [np.diag(s)@p for p in (I, I[::-1]) for s in itertools.product((-1., 1.), repeat=2)]


def moment(n, h, mu, nu):
    a = (1+h*mu)**n
    v = (1+2*h*mu+h*h*nu)**n
    return a-1, math.sqrt(v-a*a)


def noise(n, method):
    h = .6/n
    z = law()
    close(np.mean([np.outer(x,x) for x in z], axis=0), .5*np.eye(4))
    ds = [3*I+4*x for x in z]
    if method == "polar":
        ds = list(map(pol, ds))
        mu, nu, cap = .15, 1., 1.
    else:
        mu, nu, cap = 3., 25., 7.
    close(np.mean(ds, axis=0), mu*I)
    close(np.mean([d.T@d for d in ds], axis=0), nu*I)
    s, rms = moment(n, h, mu, nu)
    fs = [I+h*d for d in ds]
    K = np.mean([np.kron(f, f) for f in fs], axis=0)
    u = power(np.mean(fs, axis=0), n)
    second = I.ravel() @ power(K, n) @ I.ravel()/2
    close(u, (1+s)*I)
    close(second-np.trace(u.T@u)/2, rms**2)
    limit = rms + 2*h*cap*(1+h*cap)**(n-1)*math.sqrt(n*math.log(20)/2)
    tail = None
    if n <= 4:
        vals = np.array([chain(xs) for xs in itertools.product(fs, repeat=n)])
        errs = norm(vals-u, axis=(1,2))/math.sqrt(2)
        close(np.mean(vals, axis=0), u)
        close(np.mean(errs**2), rms**2)
        tail = int(np.sum(errs > limit))
        require(tail <= .05*len(vals), "tail")
    return dict(signal=s, rms=rms, snr_over_sqrt_depth=s/rms/math.sqrt(n),
                limit95=limit, tail_count=tail)


def coherence(n):
    xs = [I+(.4/n)*(N if i%2 else N.T) for i in range(n)]
    r = np.array([[.4, 1.], [.2, .1]])
    m = chain(xs)+r
    us, gs = directions(xs,m), directions(xs,m,"gd")
    pre, suf = [I], [I]
    for x,y in zip(xs, xs[::-1]):
        pre.append(x@pre[-1])
        suf.append(suf[-1]@y)
    ex = sum(suf[n-i-1]@d@pre[i] for i,d in enumerate(us))
    total = sum(norm(g, "nuc") for g in gs)
    close(np.sum(r*ex), total)
    close(np.sum(r*(chain(update(xs,m,1e-6/n))-chain(xs)))*1e6, total/n, 3e-6)
    return float(total/n)


# 4. Search the entire half-line using proved single-crossing predicates.
def bisect(fn):
    left, right = 0., 1/4096
    require(fn(left) < 0, "lower sign")
    while fn(right) <= 0:
        right *= 2
        require(math.isfinite(right), "failed to bracket")
    for _ in range(60):
        mid = (left+right)/2
        if fn(mid) > 0:
            right = mid
        else:
            left = mid
    return (left+right)/2


def sweep(loss, deriv):
    optimum = bisect(deriv)
    ceiling = bisect(lambda h: loss(h)-loss(0) if h else -1.)
    require(0 < optimum < ceiling and loss(optimum) < loss(0), "LR order")
    close(loss(ceiling), loss(0))
    close(deriv(optimum), 0, 1e-9)
    # Audit a separate geometric grid; expand, never accept an endpoint.
    grid = [2.**i for i in range(-14, 2)]
    while grid[0] >= optimum/4:
        grid.insert(0, grid[0]/2)
    while grid[-1] <= ceiling*2:
        grid.append(grid[-1]*2)
    vals = [loss(h) for h in grid]
    idx = int(np.argmin(vals))
    boundary = idx in (0, len(grid)-1)
    require(not boundary and vals[idx]+1e-12 >= loss(optimum), "boundary/grid")
    return dict(h_opt=optimum, h_cap=ceiling, grid_index=idx,
                grid_size=len(grid), boundary=boundary)


def identity(n):
    result = {}
    for name, t, s, gd in (("polar_scalar", .4, 0., False),
                            ("GD_scalar", .4, 0., True),
                            ("polar_Jordan", .4, .4, False),
                            ("polar_nilpotent", 0., .4, False)):
        r = t*I+s*N
        q = r if gd else pol(r)
        def loss(h):
            return .5*norm(power(I+h*q,n)-I-r)**2
        def deriv(h):
            return np.sum((power(I+h*q,n)-I-r)*(n*q@power(I+h*q,n-1)))
        row = sweep(loss, deriv)
        if s == 0:
            scale = t if gd else 1.
            close(row["h_opt"]*scale, math.expm1(math.log1p(t)/n))
            close(row["h_cap"]*scale, math.expm1(math.log1p(2*t)/n))
        elif t == 0:
            close(row["h_opt"], s/n)
            close(row["h_cap"], 2*s/n)
            x = update([I]*n, I+r, 1.2*s/n)
            require(norm(update(x, I+r, 1.2*s/n)[0]-I) > 1e-8, "nil return")
        h = row["h_opt"]
        close(chain(update([I]*n, I+r, h, "gd" if gd else "polar")), power(I+h*q,n))
        result[name] = row
    # Scalar two-cycle through I, and independent complex symmetry test.
    h = math.expm1(math.log(1.6)/n)
    close(np.array(update(update([I]*n,1.4*I,h),1.4*I,h)),np.broadcast_to(I,(n,2,2)))
    r = .4*I+.4*N
    q = pol(r)
    f = complex(1+h*q[0,0], h*q[1,0])
    z = complex(q[0,0],q[1,0]).conjugate()*(f.conjugate()/abs(f))**(n-1)*(1.4-.2j-f**n)
    x = update([I]*n,I+r,h)
    for g in directions(x,I+r,"gd"):
        t = q.T@g/abs(f)**(n-1)
        close((t[1,0]-t[0,1])/2,z.imag)
        close(np.linalg.eigvalsh(.5*(t+t.T)),z.real+np.array([-.2,.2]))
    return result


def bch(a, b):
    return .5*(b@a-a@b)


def jordan(k, s):
    t = .4
    d = np.diag([k,1.])
    r = t*I+s*N
    q = pol(r@d)
    close(q, pol(inv(d)@r))
    x = [d, inv(d)]
    a, b = inv(d)@q, q@d
    c, z = a+b, q@q
    close(z, b@a)
    loss = lambda h: .5*norm(h*c+h*h*z-r)**2
    deriv = lambda h: np.sum((c+2*h*z)*(h*c+h*h*z-r))
    row = sweep(loss, deriv)
    h = row["h_opt"]
    close(chain(update(x, I+r, h)), I+h*c+h*h*z)
    close(bch(a,b)-.5*(a@a+b@b), z-.5*c@c)
    row["bracket_norm"] = float(2*norm(bch(a,b)))
    if s and k > 1:
        avg = z-bch(a,b)
        def no_bracket(h):
            return .5*norm(h*c+h*h*avg-r)**2
        control = sweep(no_bracket, lambda h: np.sum((c+2*h*avg)*(h*c+h*h*avg-r)))
        require(row["h_opt"] > control["h_opt"] and
                row["h_cap"] > control["h_cap"], "commutator comparison")
        row["control"] = control
    # The matrix logarithm near I, evaluated by a convergent series.
    errors = []
    for step in (.01, .005, .0025):
        w = chain(update(x, I+r, step))-I
        lg = sum((-1)**(i+1)*power(w,i)/i for i in range(1,16))
        errors.append(float(norm(lg-step*c-step**2*(bch(a,b)-.5*(a@a+b@b)))))
    require(errors[0] > 6*errors[1] > 36*errors[2], "ordered log")
    row["log_errors"] = errors
    for h in (.1, .4, math.hypot(t,s/2), .9):
        xx, yy = update(x, I+r, h)
        res = I+r-yy@xx
        diff = yy.T@res-res@xx.T
        skew = np.sum((J@q)*diff)
        close(skew, -h*h*np.trace(inv(d)-d)*q[1,0])
        close(skew, -h*h*(k+1)*bch(a,b)[0,1]/q[0,0])
        if k != 1 and s != 0:
            require(abs(skew) > 1e-6, "no two-cycle certificate")
    return row


def cycles(n, s, h=None):
    """Check the entire real derivative, including anti-conformal coordinates."""
    t = .4
    m = (1+t)*I+s*N
    r = math.hypot(t, s/2)
    q = complex(t, -s/2)/r

    def z(step):
        f = 1+step*q
        return q.conjugate()*(f.conjugate()/abs(f))**(n-1)*(1+r*q-f**n)

    if h is None:
        require(s > 0, "need a nonreal resonance")
        # Skip the trivial zero. The selected roots must pass both return tests.
        h = bisect(lambda step: -z(step).imag if step else -1.)
    w = -z(h).real
    close(z(h).imag, 0)
    require(h > 0 and w > s/2, "strict resonance")
    f = 1+h*q
    rho, c = abs(f), q.real
    minus = (1+h*c)**2/rho**2
    plus = (1-h*(n/r+(n-1)*c))*(1-h*(n*rho**(n-1)/w-(n-1)*(q/f).real))

    def two(a):
        return np.array(update(update(a, m, h), m, h))

    x0 = np.array([I]*n)
    close(two(x0), x0)
    if s:
        for off in (-.02, .02):
            y = update(x0, m, h+off)
            require(norm(np.array(update(y, m, h+off))-x0) > 1e-5, "isolated")
    if n == 2:
        if s:
            close([minus, plus], (1+t)**2/((1+t)**2+(s/2)**2))
        else:
            close(minus, 1.)
            close(plus, 1+2*h*h*(1+r)*(r-h)/(r*(1+h)*(2*h+h*h-r)))
    if n == 3 and s == .4:
        close([h, w, minus, plus], [.2745597424, .6027600501, .9903757949, .9742746001])

    # Five-point columns in the standard entry basis, not just the I,J planes.
    eps = 2e-5
    jac = np.empty((4*n, 4*n))
    for j in range(4*n):
        d = np.zeros_like(x0)
        d.flat[j] = eps
        col = 8*(two(x0+d)-two(x0-d))-(two(x0+2*d)-two(x0-2*d))
        jac[:, j] = col.ravel()/(12*eps)
    expected = sorted([1.]*(3*n)+[minus]*(n-1)+[plus])
    eig = np.sort_complex(np.linalg.eigvals(jac))
    err = float(np.max(np.abs(eig-expected)))
    require(err < 2e-7, f"full spectrum L={n}: {err}")
    # Check mode assignments even when the eigenvalue multiset is degenerate.
    for i in range(n):
        weights = np.ones(n) if i == 0 else np.eye(n)[i]-np.eye(n)[0]
        basis = np.array([w*v for v in (I, J) for w in weights]).reshape(2, -1).T
        block = basis.T @ jac @ basis / (2*(weights@weights))
        close(jac@basis, basis@block, 2e-7)
        val = plus if i == 0 else minus
        close(np.linalg.det(block), val, 2e-7)
        close(np.trace(block), 1+val, 2e-7)
    return dict(L=n, t=t, s=s, h=h, w0=w, anti=minus, sym=plus,
                dimension=4*n, spectrum_max_error=err)


def phase(near):
    # Check the critical and supercritical small-initialization clocks.
    rows = []
    for n in (2, 3, 4, 8, 16):
        for k in (8, 32, 128, 512):
            counts = []
            for d in (0., .125, .5, 1.):
                t = damped_hit(n, k, d, near)
                counts.append(t)
                if d:
                    steps = math.ceil(1/d if n==2 else math.log1p((n-2)/d)/math.log(n-1))
                    require(t <= steps+20, "power staircase")
            if n == 2:
                require(counts[0] >= k-1, "critical doubling")
            else:
                require(counts[0] >= math.log(k*(n-2)/(n-1),n-1), "critical acceleration")
            rows.append([n,k]+counts)
    return rows


def continuum(n):
    q = pol(I+N)
    u, v = q[:,0]
    c = .6
    exact = math.exp(c*u)*(math.cos(c*v)*I+math.sin(c*v)*J)
    err = norm(power(I+c/n*q,n)-exact, 2)
    require(err <= c*c*math.exp(c)/(2*n), "Euler")
    close(power(I+c/n*N,n), I+c*N)
    return float(err)


def mutants():
    """Change one named expression per function and probe the live binding."""
    def p1():
        close(gd_speed(.25, 4), 255/16384)
    def p2():
        close(damp(.25, 2, math.log(.25*.9375)), 1/math.sqrt(2))
    def p3():
        close(syl(np.diag([2.,1.]), N), N/3)
    def p4():
        noise(3,"polar")
    def p5():
        close(bch(N,N.T), np.diag([-.5,.5]))
    result = []
    specs = ((gd_speed, "n-1", "-", "+", p1),
             (damp, "logtau - (n-1)*math.log(x)", "-", "+", p2),
             (syl, "t[:, None]+t", "+", "*", p3),
             (moment, "1+h*mu", "+", "-", p4),
             (bch, "b@a-a@b", "-", "+", p5))
    operators = {"+": ast.Add, "-": ast.Sub, "*": ast.Mult}
    source = ast.parse(HERE.read_text(encoding="utf-8"))
    for fn, expression, op, alt, probe in specs:
        name = fn.__name__
        probe()
        definition, = (d for d in source.body if isinstance(d, ast.FunctionDef)
                       and d.name == name)
        target = ast.dump(ast.parse(expression, mode="eval").body)
        hits = [d for d in ast.walk(definition) if isinstance(d, ast.BinOp)
                and ast.dump(d) == target]
        require(len(hits) == 1 and isinstance(hits[0].op, operators[op]),
                "ambiguous mutation site: "+name)
        hits[0].op = operators[alt]()
        ns = {}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(HERE), "exec"),
             globals(), ns)
        killed = False
        try:
            globals()[name] = ns[name]
            try:
                probe()
            except AssertionError:
                killed = True
        finally:
            globals()[name] = fn
        probe()
        require(killed, "surviving mutant "+name)
        result.append([name, op, alt, killed])
    return result


def clean(x):
    if isinstance(x, dict):
        return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)):
        return list(map(clean, x))
    if isinstance(x, (float, np.floating)):
        return float(format(x, ".11g"))
    return x


def certify():
    rows, near = [], []
    for n in depths:
        rows.append(dict(L=n, escape=escape(n, near), interface_error=interface(n),
                         alignment=coherence(n), polar=noise(n,"polar"),
                         gd=noise(n,"gd"), sweeps=identity(n), exp_error=continuum(n)))
    extra = [dict(k=k, s=s, **jordan(k,s)) for k in (1.,2.,4.) for s in (0.,.4)]
    all_lr = extra+[w for row in rows for w in row["sweeps"].values()]
    all_lr += [w["control"] for w in extra if "control" in w]
    obj = dict(phase=phase(near), interval_replays=near, rows=rows,
               drift=tests_balance(), traps=traps(), ordered=extra,
               cycles=([cycles(2, 0., h) for h in (.3, .4, .6)]
                       + [cycles(2, .4, math.hypot(.4, .2))]
                       + [cycles(n, s, None if s else 1.6**(1/n)-1)
                          for n in (3, 4) for s in (0., .4)]),
               mutations=mutants(), sweeps=len(all_lr),
               boundary_hits=sum(w["boundary"] for w in all_lr),
               source=hashlib.sha256(HERE.read_bytes()).hexdigest(),
               conventions={"small_eps":"2^-k, eta=1/32, b=1/2; null=bounded, not iterated",
                            "direct":"product .01 to .25, eta=1/(10L)",
                            "damped":"small_eps: tau=eta*eps^(L-2+delta); delta=0,.5,1",
                            "phase":"[L, j, T_0, T_{1/8}, T_{1/2}, T_1]; eps=2^-j, same tau law",
                            "interval_replays":"[L, j, delta, T]; within 8 ulps of 1/2, 200 dps",
                            "cycles":"anti=lambda_- (L-1), sym=lambda_+ (1), plus 3L units",
                            "noise":"3I+4Z, h=.6/L; tail_count null unless enumerated",
                            "sweep":"positive effective step, one-step Frobenius loss"})
    return (json.dumps(clean(obj), sort_keys=True, indent=1, allow_nan=False)+"\n").encode()


def certificate_path(override):
    if override is not None:
        return override.expanduser()
    folder = HERE.parent
    local = folder / NAME
    if folder.name == "code" and not (local.exists() or (folder / "paper.tex").exists()):
        return folder.parent / "evidence" / NAME
    return local


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate and read back JSON")
    mode.add_argument("--check", action="store_true", help="test invariants and compare every byte")
    mode.add_argument("--check-numeric", action="store_true",
                      help="test invariants only; no reference file or byte comparison")
    ap.add_argument("--cert", type=Path, metavar="PATH",
                    help="override sibling or code/../evidence certificate (relative to cwd)")
    args = ap.parse_args()
    if args.check_numeric and args.cert is not None:
        ap.error("--cert applies only to --check or --write")
    try:
        data = certify()
    except (AssertionError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        ap.exit(1, f"Numerical invariant failed: {exc}\n")
    obj = json.loads(data)
    result = (f"{len(obj['rows'])} depths; {obj['sweeps']} sweeps; "
              f"{obj['boundary_hits']} boundary hits; {len(obj['mutations'])} mutants killed; "
              f"{len(obj['interval_replays'])} interval replays; {len(obj['cycles'])} full Jacobians")
    if args.check_numeric:
        print("NUMERIC", result, "(no certificate comparison)")
        return
    dest = certificate_path(args.cert)
    try:
        if args.write:
            if dest.exists() and dest.samefile(HERE):
                ap.error("refusing to overwrite the verifier")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        actual = dest.read_bytes()
    except OSError as exc:
        ap.exit(4, f"Certificate I/O error: {exc}\n")
    if actual != data:
        ap.exit(3, f"Numerical invariants passed; exact-byte mismatch: {dest}\n")
    print("WRITE" if args.write else "CHECK", result, "bytes", len(data),
          "sha256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
