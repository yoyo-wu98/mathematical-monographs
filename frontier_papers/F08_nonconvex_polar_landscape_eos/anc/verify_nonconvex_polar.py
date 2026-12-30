#!/usr/bin/env python3
"""Finite tests for factor-wise polar descent; no momentum, no accelerator."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "COPYFILE_DISABLE"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import inspect
import re
import itertools
import math
import platform
import statistics
import sympy as sp
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/nonconvex_polar_certificate.json"
mp.mp.dps = 80
SEEDS = (101, 202, 303)
METHODS = ("SGD", "AdamW", "polar", "damped")


def require(ok, what):
    if not ok:
        raise AssertionError(what)


def sq(a):
    return float(np.sum(a * a))


def phi(g, tau):
    u, s, v = np.linalg.svd(g, full_matrices=False)
    # Numerical rank (binary64); positive subthreshold modes are dropped.
    z = (s > max(g.shape)*np.finfo(float).eps*s[0]) if tau == 0 else s/np.hypot(s, tau)
    return (u * z) @ v


def sgn(x):
    return int(x > 0) - int(x < 0)


def exact_lora(c, a, eta, steps):
    b = F(0)
    out = []
    for _ in range(steps):
        res = a*b - c
        b, a = b-eta*sgn(res*a), a-eta*sgn(res*b)
        out.append((b, a))
    return out


def regular_path():
    # A non-diagonal weight with eigenvalues 1, 1.5, 2. Compute the normal
    # spectrum by differentiating the residual on all 12 coordinate axes.
    z = np.diag([1., .5, 0.])[:, :2]
    m = z@z.T
    S = np.array([[1.5, .5, 0.], [.5, 1.5, 0.], [0., 0., 1.5]])
    diff = np.array([(x@z.T+z@y.T).ravel() for x, y in np.eye(12).reshape(12, 2, 3, 2)]).T
    ev = np.linalg.eigvalsh(diff.T@np.kron(S, np.eye(3))@diff)
    pos = ev[ev > 1e-12]
    mu = pos[0]
    require(len(pos) == 8 and mu >= .25-1e-12 and mu == min(pos), "normal spectrum")
    eta, tau, Ls, radius = .04, .25, 6., .02
    q = 1-eta*mu/(2*np.sqrt(2)*tau)
    # On this ball ||Jac|| <= sqrt(2)+R, ||residual|| <= sqrt(2)R+R^2/2.
    hess = 2*((np.sqrt(2)+radius)**2+np.sqrt(2)*radius+radius**2/2)
    require(hess < Ls <= tau/eta and 0 < q < 1, "local step size")
    u = z+1e-5*np.array([[1., .3], [0, -.2], [.1, .5]])
    v = z.copy()
    loss = lambda e: float(np.sum(e*(S@e))/2)
    start = loss(u@v.T-m)
    budget = eta*np.sqrt(2*Ls*start)/(tau*(1-np.sqrt(q)))
    dist0 = np.linalg.norm(u-z)
    require(dist0+budget < radius and Ls*radius < tau, "trap budget")
    length = 0.
    ratios = []
    for _ in range(60):
        e = u@v.T-m
        gu, gv = S@e@v, e.T@S@u
        require(mu*loss(e) <= sq(gu)+sq(gv) <= 2*Ls*loss(e), "local PL")
        du, dv = eta*phi(gu, tau), eta*phi(gv, tau)
        u, v = u-du, v-dv
        length += np.sqrt(sq(du)+sq(dv))
        ratios.append(loss(u@v.T-m)/loss(e))
        require(ratios[-1] <= q and length <= budget and
                np.sqrt(sq(u-z)+sq(v-z)) < radius, "local loss and trapping")
    return dict(mu=mu, q=q, hessian_bound=hess, path_length=length, budget=budget,
                max_loss_ratio=max(ratios), initial_loss=start, final_loss=loss(u@v.T-m),
                radius=radius, steps=len(ratios), weight=S.tolist(), eta=eta, tau=tau)


def contraction_constant(w, c, a, eta, tau):
    H = a+c/a
    return eta*w*a*a/mp.sqrt(tau*tau+(w*c*H)**2)


def check_constant():
    # Clearing denominators gives an independent exact rational identity.
    k = contraction_constant(*map(mp.mpf, ("2", "1.2", "1", ".03", ".5")))
    k2 = F(3, 50)**2/(F(1, 4)+(F(12, 5)*F(11, 5))**2)
    require(k > 0 and abs(k*k*k2.denominator-k2.numerator) < mp.mpf("1e-65"),
            "contraction coefficient")


def algebra():
    # Exhaust both the reset and lattice branches on a rational grid.
    counts = dict(hit=0, trap=0, two=0, four=0)
    for i in range(1, 13):
        for j in range(1, 25):
            a, c, eta = F(i, 4), F(j, 8), F(1)
            z = exact_lora(c, a, eta, 36)
            b, h = z[-1]
            if b*h == c:
                require(z[-2] == z[-1], "exact root not absorbing")
                counts["hit"] += 1
            elif (b, h) == (0, 0):
                counts["trap"] += 1
            elif z[-4:-2] == z[-2:]:
                (p, q), (u, v) = sorted(z[-2:], key=lambda x: abs(x[0]))
                require(abs(p)+eta == abs(u) and abs(q)+eta == abs(v), "lattice")
                require(p*q < c < u*v, "bracket")
                gap = u*v-p*q
                mean = ((p*q-c)**2+(u*v-c)**2)/4
                require(gap**2/8 <= mean < gap**2/4, "cycle bounds")
                counts["two"] += 1
            else:
                require(z[-8:-4] == z[-4:] and b == 0, "reset four-cycle")
                counts["four"] += 1
    require(counts == dict(hit=29, trap=21, two=223, four=15), "reset counts")
    # Exact sign-step LoRA counterexamples and imbalanced starts.
    require(exact_lora(F(1), F(1), F(1), 3)[-1] == (1, 1), "hit")
    require(exact_lora(F(1, 2), F(1), F(1), 3)[-1] == (0, 0), "trap")
    boundary_checks()
    # Weighted damped LoRA, sufficient step bound and exact next-step gap.
    w, c, a, b, eta, tau = map(mp.mpf, ("2", "1.2", "1", "0", ".03", ".5"))
    alpha = eta*w/tau
    H = a+c/a
    rho = alpha*(H**2+(c/a)**2)+alpha**2*c**2/4
    k = contraction_constant(w, c, a, eta, tau)
    check_constant()
    require(rho < 1, "safe step")
    for _ in range(150):
        delta = a-b
        e = c-a*b
        dx = lambda u: eta*w*e*u/mp.sqrt(tau**2+(w*e*u)**2)
        b, a = b+dx(a), a+dx(b)
        require(0 < c-a*b <= (1-k)*e and 0 < (1-alpha*e)*delta <= a-b <= delta, "global contraction")
    require(c-a*b < mp.mpf("1e-18"), "late gap")
    # Solve rho=1 for alpha; the step remains strictly below a finite hit.
    B = H**2+c**2
    alpha_star = 2/(B+mp.sqrt(B*B+c*c))
    require(mp.almosteq(alpha_star*B+(alpha_star*c)**2/4, 1), "rho boundary")
    aa, bb = mp.mpf(1), mp.mpf(0)
    for _ in range(100):
        gap = c-aa*bb
        inc = lambda u: alpha_star*gap*u/mp.sqrt(1+(w*gap*u/tau)**2)
        aa, bb = aa+inc(bb), bb+inc(aa)
        require(0 < c-aa*bb < gap and aa > bb, "rho=1 strictness")
    # Nonregular minimizer: loss ratios approach one.
    x = .3
    for _ in range(4000):
        y = x - .25*x**3/np.hypot(1, x**3)
        ratio = (y/x)**4
        x = y
    require(ratio > .999 and abs(4000*x*x-2) < .03, "quartic rate")
    # Dense first step identity; a noncommuting second step need not preserve it.
    v = np.array([[1., 0.], [1., 1.], [0., 1.]])
    m = np.diag([1., 2., 0.])
    d = np.diag([1., 3., 4.])
    C = d @ m @ v
    root = lambda z: (lambda u, s, t: (t.T*s) @ t)(*np.linalg.svd(z, False))
    u = .1*phi(C, 0)
    D = root(u)-root(v)
    require(np.linalg.norm(D-(.1*np.linalg.pinv(C)@C-root(v))) < 1e-13, "first defect")
    G = d @ (u @ v.T - m)
    change = np.linalg.norm(root(u-.1*phi(G@v, 0))-root(v-.1*phi(G.T@u, 0))-D)
    require(change > 1e-7, "false matrix conservation")
    for C0 in (C, C@np.diag([1., 0.]), np.zeros_like(C)):
        for t0 in (0., .2):
            target = np.linalg.pinv(C0)@C0 if not t0 else (
                root(C0)@np.linalg.inv(root(np.vstack((C0, t0*np.eye(2))))))
            require(np.linalg.norm(root(.1*phi(C0, t0))-.1*target) < 1e-12, "first support")
    local = regular_path()
    x0 = mp.mpf("1e-9")
    signed = (x0**2-100)*x0
    u = sp.Symbol("u")
    q0 = sp.Rational(1, 10**9)
    exact = sp.diff((u*q0-100)**2/2, u).subs(u, q0)
    v0 = (100-x0**2)*x0
    require(mp.almosteq(signed, mp.mpf(int(exact.p))/int(exact.q)) and v0 == -signed,
            "one-factor derivative")
    speed = v0/mp.sqrt(mp.mpf(".01")+v0**2)
    require(speed < mp.mpf("2e-6"), "slow damped start")
    return dict(rho_one_gap=mp.nstr(c-aa*bb, 40), tiny_start_gradient_signed=mp.nstr(signed, 40),
                tiny_start_gradient_magnitude=mp.nstr(v0, 40), tiny_start_direction=mp.nstr(speed, 40),
                grid=counts, damped_gap=mp.nstr(c-a*b, 40), rho=float(rho), kappa=float(k),
                quartic_ratio=ratio, quartic_t_x2=4000*x*x, matrix_defect_change=change,
                regular_path=local)


def risk_terms(eta, d, strength, q, null):
    return (2*eta**2*q*strength+eta**4*d*q*q, eta**4*d*q*q*null**2)


def moments(d, k, nu):
    return d*nu**2, d*(d+k+1)*nu**4


def energy_bounds(d, k, nu, tau):
    x, x2 = moments(d, k, nu)
    return x*x/(x2+tau**2*x), min(1, d*nu**2/tau**2)


def pairing(tau, delta, s):
    return 1-(2*tau**2+8*delta**2)/s**2


def exact_moments():
    # d=2, U=V=diag(1,0). Enumerate all pairs of signed permutations,
    # q=1 by construction; compute realized errors without the risk formula.
    frames = [np.eye(2, dtype=int)[list(p)]*sg for p in itertools.permutations(range(2))
              for sg in itertools.product((-1, 1), repeat=2)]
    z = np.diag([1, 0])
    eta = F(2, 7)
    full = null = F(0)
    for a, b in itertools.product(frames, repeat=2):
        e = (z-eta*a)@(z-eta*b).T-z
        full += sum(v*v for v in e.flat)
        null += e[1, 1]**2
    exact = full/64, null/64
    require(risk_terms(eta, 2, 1, 1, F(1, 2)) == exact, "exact product moments")
    # 3x2 iid three-point cubature: Z=sqrt(3) times an integer matrix.
    # The atom law matches all standard normal moments through degree four.
    m1 = m2 = F(0)
    for atom in itertools.product((-1, 0, 1), repeat=6):
        p = F(4**atom.count(0), 6**6)
        x = np.array(atom).reshape(3, 2)
        W = 3*x.T@x
        m1 += p*int(np.trace(W))/2
        m2 += p*int(np.trace(W@W))/2
    require((m1, m2) == moments(3, 2, 1), "Wishart cubature")
    require(energy_bounds(3, 2, F(1), F(4)) == (F(3, 22), F(3, 16)), "energy bounds")
    return dict(total=str(exact[0]), null=str(exact[1]), pairs=64,
                cubature_atoms=729, wishart=[int(m1), int(m2)])


def spectral_checks():
    g = np.diag([2., 0.])
    require(not phi(np.zeros_like(g), 0).any(), "compact support")
    require(np.array_equal(phi(g, 0), np.diag([1., 0.])), "compact support")
    require(np.allclose(phi(g, 1), g/np.sqrt(5)), "smooth response")
    # Rotate the left vector away from its clean direction; the delta term
    # is necessary even with tau=0.
    n = np.array([[0., 0.], [.1, 0.]])
    require(phi(g+n, 0)[0, 0] >= pairing(0, np.linalg.norm(n, 2), 2), "rotated signal")


def checkpoint(it, u, v, m, r):
    prod = u@v.T
    s = np.linalg.svd(prod, compute_uv=False)
    return [it, sq(prod-m)/2, int(np.sum(s > 1e-10)), int(np.sum(s > .01)),
            float(s[r]), sq(s[r:])]


def factor():
    d, r, eta, nu = 32, 4, .01, .002
    tau = 2*np.sqrt(d)*nu
    rng = np.random.default_rng(731)
    sig = np.array([1., .8, .5, .25])
    m = np.diag(np.r_[sig, np.zeros(d-r)])
    z = np.sqrt(m)
    null = (d-r)/d
    spectral_checks()
    oracle = exact_moments()
    qlo, qhi = energy_bounds(d, d, nu, tau)
    total_null = lambda q: risk_terms(eta, d, sum(sig), q, null)
    reps = 96
    rows = {}
    for label, t in [("polar", 0.), ("edge", tau), ("wide", 4*tau), ("SGD", None)]:
        vals = []
        for _ in range(reps):
            g, h = nu*rng.standard_normal((2, d, d))
            p, q = (g, h) if t is None else (phi(g, t), phi(h, t))
            err = (z-eta*p) @ (z-eta*q).T - m
            vals.append([(sq(p)+sq(q))/(2*d), sq(err), sq(err[r:, r:])])
            if t == 0:
                require(abs(sq(p)-d) < 1e-10 and sq(err) >= eta**4*(d-2*r), "polar floor")
                require(np.linalg.norm(phi(g*1e-10, 0)-p) < 1e-10, "scale")
        qbar, risk, nr = np.mean(vals, axis=0)
        qref = 1 if t == 0 else d*nu**2 if t is None else qbar
        require(abs(risk/total_null(qref)[0]-1) < .09 and abs(nr/total_null(qref)[1]-1) < .09,
                "Monte Carlo moment check")
        if label == "edge":
            se = np.std(np.array(vals)[:, 0], ddof=1)/np.sqrt(reps)
            require(qlo-6*se < qbar < qhi+6*se, "edge mass diagnostic")
        rows[label] = dict(q=qbar, risk=risk, predicted=total_null(qref)[0], null_risk=nr,
                           null_predicted=total_null(qref)[1])
    # Projected null term at an asymmetric solution; same target, different scale.
    g, h = nu*rng.standard_normal((2, d, d))
    p, q = phi(g, 0.), phi(h, 0.)
    rr = (m-eta*p) @ (np.eye(d)-eta*q).T - m
    unbalanced = sq(rr[r:, r:])
    require(unbalanced >= (eta**2*max(0, np.sqrt(d-2*r)-eta*np.sqrt(d-r))**2), "asymmetric")
    # An outer product of two independent vectors of random signs
    # has isotropic second moments but an almost surely rank-one polar factor.
    atoms = np.random.default_rng(735).choice([-1., 1.], (2, d))
    atom = nu*np.outer(*atoms)
    atom_energy = sq(phi(atom, 0))
    require(abs(atom_energy-1) < 1e-10, "covariance alone is insufficient")
    # Dilation inequality: frozen singular vectors, not a trajectory assertion.
    clean = np.diag(np.r_[sig*3, np.zeros(d-r)])
    err = .003*rng.standard_normal((d, d))
    vals = np.diag(phi(clean+err, tau))[:r]
    bound = pairing(tau, np.linalg.norm(err, 2), 3*sig)
    require(np.all(vals >= bound), "signal pairing")
    # Persistent additive factor noise; paired paths from a small random start.
    U, V = .01*rng.standard_normal((2, d, d))
    rounds = 220
    paths = {}
    noise = nu*np.random.default_rng(734).standard_normal((rounds, 2, d, d))
    noise.flags.writeable = False
    for label, t, rate in [("polar", 0., eta), ("edge", tau, eta),
                            ("wide", 4*tau, eta), ("SGD", None, .35)]:
        u, v = U.copy(), V.copy()
        stats = [checkpoint(0, u, v, m, r)]
        require(stats[0][2] == d, "initial rank")
        used = hashlib.sha256()
        for it, (a, b) in enumerate(noise, 1):
            used.update(a.tobytes())
            used.update(b.tobytes())
            e = u@v.T-m
            gu, gv = e@v+a, e.T@u+b
            require(np.allclose(gu-e@v, noise[it-1, 0], rtol=0, atol=1e-13) and
                    np.allclose(gv-e.T@u, noise[it-1, 1], rtol=0, atol=1e-13), "realized noise")
            p, q = (gu, gv) if t is None else (phi(gu, t), phi(gv, t))
            u, v = u-rate*p, v-rate*q
            if it in (1, 50, 100) or it > rounds-20:
                stats.append(checkpoint(it, u, v, m, r))
        require(used.digest() == hashlib.sha256(noise.tobytes()).digest(), "unpaired noise")
        require(stats[-1][2] > r, "false exact recovery")
        paths[label] = dict(rate=rate, checkpoints=stats[:4]+stats[-1:],
                            tail20_mean_loss=np.mean([v[1] for v in stats[-20:]]))
    return dict(exact_moments=oracle, d=d, rank=r, nu=nu, eta=eta, tau=tau, replications=reps, seed=731,
                edge_q_bounds=[qlo, qhi], one_step=rows, unbalanced_null=unbalanced, rank_one_energy=atom_energy,
                min_signal_pairing=min(vals), train_noise_seed=734,
                columns=["step", "loss", "rank@1e-10", "rank@.01", "s5", "tail_sq"],
                trajectories=paths)


def sign_step(y, eta):
    return y-eta*sgn(y)


def edge(tau, eta):
    return 2*tau/eta


def penalty(lam, tau, eta):
    return eta**2/8*max(0, lam-edge(tau, eta))**2/lam


def joint(x, r, eps, s, exp, sqrt):
    lam = s*exp(x)
    force = -s*(1+x)/4+4*x**3+lam*r**2/2
    return x-2*eps*force/sqrt(1+force**2), 2*lam*r/sqrt(1+(lam*r)**2)-r


def coupled():
    # Differentiate the same production map symbolically at the exact boundary.
    x, r, e = sp.symbols("x r e", real=True)
    root = sp.sqrt(2)
    mat = sp.Matrix(joint(x, r, e, root, sp.exp, sp.sqrt)).jacobian([x, r])
    mat = sp.simplify(mat.subs({x: 0, r: 1/root}))
    require(sp.simplify(mat.det()-root*e) == 0, "coupled determinant")
    require(mat.trace() == 1 and sp.simplify(mat.det().subs(e, 1/root)) == 1,
            "exact Jury equality")
    s = mp.sqrt(2)
    a = 1/s
    checks = []
    for eps in (mp.mpf(0), mp.mpf(".1"), mp.mpf(".7"), a, mp.mpf(".71"),
                mp.mpf(".8"), mp.mpf(1)):
        f = lambda x, r: joint(x, r, eps, s, mp.exp, mp.sqrt)
        J = mp.matrix([[mp.diff(lambda x: f(x, a)[i], 0),
                        mp.diff(lambda r: f(0, r)[i], a)] for i in range(2)])
        require(abs(mp.det(J)-eps*s) < mp.mpf("1e-70"), "coupled determinant")
        require(abs(J[0, 0]+J[1, 1]-1) < mp.mpf("1e-70"), "trace")
        radius = max(abs(u) for u in mp.eig(J, left=False, right=False))
        stable = 0 < eps < a
        if eps in (0, a):
            require(abs(radius-1) < mp.mpf("1e-70"), "neutral boundary")
        else:
            require((radius < 1) == stable, "coupled threshold")
        checks.append(dict(eps=float(eps), folded_radius=float(radius),
                           return_radius=float(radius**2), det=float(mp.det(J)),
                           attracting=stable, exact_boundary=eps == a))
    return checks


def moving():
    data = []
    for i in range(8):
        eps = .2/2**i
        x = z = 0.
        y = np.sqrt(.01-1/14**2)
        lag = mismatch = 0.
        for _ in range(round(5/eps)):
            lam, lz = 14+4*x, 14+4*z
            j = 2*y*y
            jr = 2*(.01-1/lz**2)
            xn = x-eps*.2*j/np.hypot(1, j)
            zn = z-eps*.2*jr/np.hypot(1, jr)
            y = y-.2*lam*y/np.hypot(1, lam*y)
            require(xn < x and xn > -.25 and zn > -.25, "flattening direction")
            x, z = xn, zn
            lag = max(lag, abs(abs(y)-np.sqrt(.01-1/(14+4*x)**2)))
            mismatch = max(mismatch, abs(x-z))
        data.append(dict(eps=eps, x=x, reduced_x=z, lag=lag, error=mismatch))
    for old, new in zip(data, data[1:]):
        for k in ("error", "lag"):
            require(.45 < new[k]/old[k] < .55, "finite slow-time refinement")
    return data


def transverse(y, lam, tau, eta):
    return y-eta*lam*y/mp.sqrt((lam*y)**2+tau*tau)


def frozen_checks():
    r, step = F(3, 100), F(1, 5)
    t = sign_step(r, step)
    require(t == F(-17, 100) and sign_step(t, step) == r, "pure phase")
    tau, eta = mp.mpf(1), mp.mpf(".2")
    f = lambda y: transverse(y, edge(tau, eta), tau, eta)
    require(mp.almosteq(mp.diff(f, 0), -1), "critical multiplier")
    derivative = mp.diff(lambda z: penalty(z, tau, eta), 14)
    require(mp.almosteq(derivative, (eta**2/4-(tau/14)**2)/2), "penalty derivative")
    # Integer Pythagorean triples, below and above the flip.
    for y, tau, eta in ((4, 3, 5), (12, 5, 13)):
        require(transverse(y, 1, tau, eta) == 0, "nonzero preimage")
    return r, t


def valley():
    h, eta = mp.mpf("1"), mp.mpf("0.2")
    r, t = frozen_checks()
    tests = {}
    for lam in map(mp.mpf, (8, 10, 12, 20)):
        f = lambda y: transverse(y, lam, h, eta)
        a = mp.sqrt(max(0, (eta/2)**2-(h/lam)**2))
        y = mp.mpf(".037")
        for _ in range(1600):
            y = f(y)
        require(y != 0, "false finite hit")
        if lam == 10:
            require(abs(1600*y*y-.005) < .0001, "critical tail")
        else:
            require(abs(abs(y)-a) < mp.mpf("1e-30"), "frozen amplitude")
        if a:
            require(abs(f(a)+a) < mp.mpf("1e-70"), "flip")
            require(abs(mp.diff(lambda z: penalty(z, h, eta), lam)-a*a/2)
                    < mp.mpf("1e-70"), "drift")
        tests[str(int(lam))] = dict(formula_A=mp.nstr(a, 55), magnitude=mp.nstr(abs(y), 55),
            error_to_formula=mp.nstr(abs(abs(y)-a), 55), zero_multiplier=float(mp.diff(f, 0)))
    require([1-F(1, 5)*x for x in (8, 10, 12)] == [F(-3, 5), -1, F(-7, 5)], "GD")
    forces = [F(-1, 200)+y*y/2 for y in (r, t)]
    require(sum(sgn(z) for z in forces) == 0 and sum(forces) > 0, "averaging sign")
    return dict(pure_forces=list(map(str, forces)), eta=float(eta), tau=1, frozen=tests,
                pure_pair=[str(r), str(t)], moving=moving(), coupled=coupled())


def curl12(a, b, x, y, tau):
    return a*b*(a-b)*x*y/(tau*tau+(a*x)**2+(b*y)**2)**sp.Rational(3, 2)


def alignment(a, b, eta, tau):
    return 1-8*tau**2/(eta**2*a*b)


def shared_mode(omitted, occupied):
    return 1-2*omitted/occupied


def free_mode(lam, eta, tau):
    return 1-eta*lam/tau


def matrix_symbolic():
    a, b, eta, t = sp.symbols("a b eta tau", positive=True)
    x, y, g, h, z = sp.symbols("x y g h z", real=True)
    den = sp.sqrt(t*t+(a*x)**2+(b*y)**2)
    df = sp.Matrix([a*x/den, b*y/den]).jacobian([x, y])
    require(sp.simplify(df[0, 1]-df[1, 0]-curl12(a, b, x, y, t)) == 0, "rank-one curl")
    s, u = eta*a/2, eta*b/2
    # Differentiate the Gram matrix before applying the divided differences.
    G = sp.diag(g, h) + z*sp.Matrix([[0, a*x], [b*y, 0]])
    c = sp.diff((G*G.T)[0, 1], z)
    dd = sp.cancel((1/s-1/u)/(s*s-u*u))
    J = sp.Matrix([x-eta*(a*x/s+dd*c*h), y-eta*(b*y/u+dd*c*g)]).jacobian([x, y])
    def reduce_cycle(expr):
        return sp.factor(sp.expand(expr).subs({g**2: s*s-t*t, h**2: u*u-t*t}))
    tangent = sp.Matrix([g/a, -h/b])
    require((J+sp.eye(2)).multiply(tangent).applyfunc(sp.factor) == sp.zeros(2, 1), "frame kernel")
    # g and h are signed, never assumed positive.
    require(reduce_cycle((z*sp.eye(2)-J).det()-(z+1)*(z-alignment(a, b, eta, t))) == 0,
            "alignment polynomial")
    radial = sp.diff(a*x/sp.sqrt(t*t+(a*x)**2), x)
    r2 = eta**2/4-(t/a)**2
    require(sp.simplify((1-eta*radial).subs(x**2, r2)-alignment(a, a, eta, t)) == 0,
            "radial identity")
    gain = 1/t-(u*u-t*t)/(t*u*(t+u))
    require(sp.cancel(1-eta*a*gain-shared_mode(a, b)) == 0 and
            sp.cancel(1-eta*df[0, 0].subs({x: 0, y: 0})-free_mode(a, eta, t)) == 0,
            "empty row gain")
    p = eta**2*a/8+t*t/(2*a)-eta*t/2
    require(sp.simplify(p.diff(a)-r2/2) == 0 and sp.simplify(a*r2-eta*(s-t)+2*p) == 0
            and p.subs(a, 2*t/eta) == 0, "spectral envelope")
    # Rotating eigenframe: derivative of v_i contributes nothing to the trace.
    R = sp.Matrix([[sp.cos(x), -sp.sin(x)], [sp.sin(x), sp.cos(x)]])
    H = R*sp.diag(3+x, 2-2*x)*R.T
    D = H.diff(x).subs(x, 0)
    forces = [(D*sp.diag(sp.Rational(8, 9), w)).trace()/2 for w in (0, sp.Rational(3, 4))]
    require(forces == [sp.Rational(4, 9), -sp.Rational(11, 36)], "exact reversal")
    Hess = sp.hessian(((3+x)*y*y)/2, (x, y))
    require(sp.simplify(Hess.det()+y*y) == 0, "nonconvex section")
    return dict(curl=str(curl12(a, b, x, y, t)), pair_polynomial=str((z+1)*(z-alignment(a, b, eta, t))),
                envelope=str(p), reversal=list(map(str, forces)), signed_frame_kernel=True)


def gram_step(Y, lam, eta, tau):
    # High precision left Gram eigensolve, independent of all derivative formulas.
    G = mp.diag(lam)*Y
    d, V = mp.eigsy(G*G.T+tau*tau*mp.eye(Y.rows))
    return Y-eta*V*mp.diag([1/mp.sqrt(x) for x in d])*V.T*G


def full_difference(step, Y):
    m, n = Y.rows, Y.cols
    delta = mp.mpf("1e-22")
    J, K = mp.matrix(m*n), mp.matrix(m*n)
    for col in range(m*n):
        E = mp.matrix(m, n)
        E[divmod(col, n)] = delta
        hi, lo = step(Y+E), step(Y-E)
        for out, diff in ((J, hi-lo), (K, step(hi)-step(lo))):
            for i in range(m*n):
                out[i, col] = diff[divmod(i, n)]/(2*delta)
    return J, K


def spectrum_case(curvatures, n, active, signs, rate="2", damping="1"):
    lam = list(map(mp.mpf, curvatures))
    m, r = len(lam), len(active)
    eta, tau = mp.mpf(rate), mp.mpf(damping)
    Y = mp.matrix(m, n)
    for col, (i, sign) in enumerate(zip(active, signs)):
        Y[i, col] = sign*mp.sqrt((eta/2)**2-(tau/lam[i])**2)
    v = mp.matrix(list(range(1, n+1)))
    Q = mp.eye(n)-2*(v*v.T)/mp.fdot(v, v)
    step = lambda M: gram_step(M, lam, eta, tau)
    require(mp.norm(step(Y*Q)+Y*Q) < mp.mpf("1e-65"), "matrix pair")
    J, K = full_difference(step, Y*Q)
    predicted = []
    modes = dict(frame=[], amplitude=[], alignment=[], occupied=[], free=[])
    basis = []
    errors = []
    def check(family, mu, *entries):
        W = mp.matrix(m, n)
        for i, j, coeff in entries:
            W[i, j] = coeff
        W = W*Q
        vec = mp.matrix([W[divmod(i, n)] for i in range(m*n)])
        vec /= mp.norm(vec)
        basis.append(vec)
        predicted.append(mu)
        modes[family].append(float(mu))
        err = max(mp.norm(J*vec-mu*vec), mp.norm(K*vec-mu**2*vec))
        require(err < mp.mpf("1e-12"), family+" eigenvector")
        errors.append(err)

    for p, i in enumerate(active):
        check("amplitude", alignment(lam[i], lam[i], eta, tau), (i, p, 1))
        for q in range(p+1, r):
            j = active[q]
            check("frame", -1, (i, q, Y[i, p]), (j, p, -Y[j, q]))
            check("alignment", alignment(lam[i], lam[j], eta, tau),
                  (i, q, lam[j]*Y[j, q]), (j, p, lam[i]*Y[i, p]))
        for q in range(r, n):
            check("frame", -1, (i, q, 1))
    for i in sorted(set(range(m)).difference(active)):
        for p, j in enumerate(active):
            check("occupied", shared_mode(lam[i], lam[j]), (i, p, 1))
        for p in range(r, n):
            check("free", free_mode(lam[i], eta, tau), (i, p, 1))

    weights = mp.diag([mp.sqrt(a) for a in lam for _ in range(n)])
    U = mp.matrix([[w[i] for w in basis] for i in range(m*n)])
    require(len(basis) == m*n and abs(mp.det(weights*U)) > mp.mpf("1e-30"), "complete basis")
    # Second comparison: compute the numerical eigenvalues with multiplicities.
    spectral_errors = []
    for mat, power in ((J, 1), (K, 2)):
        B = weights*mat*(weights**-1)
        errors.append(mp.norm(B-B.T))
        observed = mp.eigsy((B+B.T)/2, eigvals_only=True)
        spectral_errors.append(max(abs(x-y) for x, y in zip(observed, sorted(z**power for z in predicted))))
    errors.extend(spectral_errors)
    errors.append(mp.norm(K-J*J))
    require(max(errors) < mp.mpf("1e-12"), "full Floquet spectrum")
    return dict(shape=[m, n], lambdas=list(map(float, lam)), eta=float(eta), tau=float(tau),
                rows_one_based=[i+1 for i in active], signs=list(signs), signed=modes,
                dimension=len(predicted), signed_spectral_error=float(spectral_errors[0]),
                return_spectral_error=float(spectral_errors[1]), max_abs_error=float(max(errors)),
                max_eigenvector_residual=float(max(errors[:m*n])))


def mixed_probe():
    return spectrum_case(["3", "1.7", ".4"], 4, (0, 1), (1, -1))


def spectral_force(lam, slopes, width, eta, tau):
    return sum(s*(eta**2/4-(tau/a)**2)/2 for a, s in zip(lam[:width], slopes)
               if eta*a > 2*tau)


def drift_check():
    out = []
    for n, expected in ((1, F(4, 9)), (2, F(-11, 36))):
        slopes = np.array([1., -2.])
        force = lambda z: spectral_force([3+z, 2-2*z], slopes, n, 2, 1)
        require(abs(force(0)-float(expected)) < 1e-15, "width-dependent drift")
        results = []
        for count in (8, 16, 32, 64):
            eps = .1/count
            x = z = lag = error = 0.
            Y = np.diag(np.sqrt([8/9, 3/4]))[:, :n]
            for _ in range(count):
                a = np.array([3+x, 2-2*x])
                raw = np.dot(slopes, np.sum(Y*Y, axis=1))/2
                require(raw*float(expected) > 0 and abs(x) < .25, "opposite movement")
                Y = Y-2*phi(a[:, None]*Y, 1)
                x -= 2*eps*raw/np.hypot(1, raw)
                z -= 2*eps*force(z)/np.hypot(1, force(z))
                target = np.diag(np.sqrt(1-1/np.array([3+x, 2-2*x])**2))[:, :n]
                lag = max(lag, np.linalg.norm(np.abs(Y)-target))
                error = max(error, abs(x-z))
            require(x*float(expected) < 0, "opposite movement")
            results.append(dict(x=x, reduced_x=z, eps=eps, lag=lag, error=error))
        for old, new in zip(results, results[1:]):
            require(all(0 < new[k] < .8*old[k] for k in ("lag", "error")), "matrix refinement")
        out.append(dict(width=n, force=force(0), refinements=results))
    return out


def folded_energy(Y, lam, eta, tau):
    values = np.linalg.svd(lam[:, None]*Y, compute_uv=False)
    return np.sum(lam[:, None]*Y**2)-eta*np.sum(np.hypot(tau, values)-tau)


def capture_check():
    # Dense starts, not initialized in a commuting subspace.
    rng = np.random.default_rng(1927)
    lam = np.array([4., 2.5, 1.4, .6])
    out = []
    for n in (1, 2, 5):
        Y = rng.normal(size=(4, n))
        aim = np.maximum(0., 1-1/lam**2)
        aim[n:] = 0
        energies = [folded_energy(Y, lam, 2, 1)]
        # Check the Bregman identity on a nonstationary folded step.
        F0 = phi(lam[:, None]*Y, 1)
        nxt = 2*F0-Y
        trace_root = lambda w: np.sqrt(np.linalg.eigvalsh(
            np.eye(n)+w.T@((lam**2)[:, None]*w))).sum()
        gap = 2*(trace_root(nxt)-trace_root(Y)-np.sum((lam[:, None]*F0)*(nxt-Y)))
        residual = abs(energies[0]-folded_energy(nxt, lam, 2, 1)-gap)
        require(gap > 0 and residual < 1e-12, "folded descent")
        for _ in range(600):
            Y -= 2*phi(lam[:, None]*Y, 1)
            energies.append(folded_energy(Y, lam, 2, 1))
        err = np.linalg.norm(Y@Y.T-np.diag(aim))
        floor = -2*sum(penalty(a, 1, 2) for a in lam[:n])
        require(max(np.diff(energies)) < 1e-12 and abs(energies[-1]-floor) < 1e-12,
                "folded descent")
        require(err < 1e-12, "width-capped capture")
        out.append(dict(width=n, bregman_residual=residual, final_row_norms=np.linalg.norm(Y, axis=1).tolist(),
                        gram_error=err, final_energy=energies[-1], max_increase=max(np.diff(energies))))
    # An invariant lower axis, and a pure unaligned full-row two-cycle.
    B = np.array([[0.], [.26], [0.], [0.]])
    for _ in range(200):
        B -= 2*phi(lam[:, None]*B, 1)
    require(B[0, 0] == 0 and abs(B[1, 0]**2-(1-1/lam[1]**2)) < 1e-12, "exceptional axis")
    H = np.diag([3., 2.])
    C = H+np.array([[0., .3], [.3, 0.]])
    Y = np.linalg.solve(H, C)
    T = lambda Z: Z-2*phi(H@Z, 0)
    require(np.linalg.norm(T(T(Y))-Y) < 1e-13 and np.linalg.norm(T(Y)+Y) > .1
            and abs((Y@Y.T)[0, 1]) > .1, "pure noncentered pair")
    return out


def matrix_tests():
    jac = [mixed_probe(), spectrum_case(["3", "1.7", ".4"], 4, (0, 1), (1, 1)),
           spectrum_case(["4", "3", "2", "1"], 5, (0, 1, 2), (-1, 1, -1), "1.6", "1.2"),
           spectrum_case(["3", "2"], 3, (0, 1), (1, -1), damping="0"),
           spectrum_case(["3", "2", ".6"], 4, (1,), (1,)),
           spectrum_case(["3", "2", "1"], 3, (0, 1), (1, 1)),
           spectrum_case(["100", "75", "20"], 1, (0,), (1,)),
           spectrum_case(["100", "75", "20"], 1, (1,), (-1,)),
           spectrum_case(["4", "3", "2"], 2, (0, 1), (-1, -1)),
           spectrum_case([".9", ".4"], 3, (), ())]
    require(jac[0]["signed"] == jac[1]["signed"] and all(jac[0]["signed"].values()), "five families")
    require(jac[3]["signed"]["alignment"] == [1.] and -5 in jac[4]["signed"]["free"]
            and -1 in jac[5]["signed"]["free"], "neutral and missing row")
    require(jac[6]["signed"]["occupied"] == [-.5, .6] and min(jac[7]["signed"]["occupied"]) < -1,
            "deep supercritical quenching")
    a, b, x, y, t = map(mp.mpf, (3, 2, 1, -2, 1))
    f = lambda x, y: gram_step(mp.matrix([x, y]), [a, b], 1, t)
    obs = mp.diff(lambda z: f(z, y)[1], x)-mp.diff(lambda z: f(x, z)[0], y)
    require(abs(obs-mp.mpf(str(curl12(3, 2, 1, -2, 1).evalf(70)))) < mp.mpf("1e-60"), "curl derivative")
    return dict(symbolic=matrix_symbolic(), curl_numeric=float(obs), jacobians=jac,
                central_step="1e-22", max_abs_error=max(d["max_abs_error"] for d in jac),
                capture=capture_check(), drift=drift_check())


def update(params, grads, kind, eta, tau, state, it):
    for i, (p, g) in enumerate(zip(params, grads)):
        if kind == "AdamW":
            m, v = state[i]
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            q = (m/(1-.9**it))/(np.sqrt(v/(1-.999**it))+1e-8)+.01*p
        elif kind == "SGD":
            q = g
        else:
            q = phi(g, 0. if kind == "polar" else tau)
        p -= eta*q


# Fixed R2 grid; every original cell is retained. About 6 points/decade.
GRID = (.001, .0015, .002, .003, .005, .0075, .01, .015, .02, .03,
        .05, .06, .075, .1, .15, .2, .3)
REPORT = (404, 505, 606)


def plan(seed, neural, steps, gathered=False):
    rng = np.random.default_rng(seed)
    N = rng.standard_normal
    held_out = None
    if neural:
        X = N((288, 6))
        relu = lambda u: np.maximum(0., u)
        Y = relu(X @ (N((6, 8))/np.sqrt(6))) @ (N((8, 2))/np.sqrt(8))
        start = [N((6, 12))*.35, N((12, 2))*.15]
        batches = rng.integers(96, size=(steps, 24))
        data = [X, Y]

        def grad(u, v, idx):
            x = X[idx]
            h = relu(x @ u)
            e = (h@v-Y[idx])/len(idx)
            return x.T@((e@v.T)*(h > 0)), h.T@e

        def score(u, v):
            return [sq(relu(X[:96]@u)@v-Y[:96])/192]

        def held_out(u, v):
            return sq(relu(X[96:]@u)@v-Y[96:])/384

        def objective(u, v, idx):
            return sq(relu(X[idx]@u)@v-Y[idx])/(2*len(idx))
    else:
        w = np.geomspace(1., .01, 12)[:, None]
        m = (np.linalg.qr(N((12, 3)))[0]*[1.2, .7, .35]) @ np.linalg.qr(N((10, 3)))[0].T
        start = [np.zeros((12, 3)), .25*N((10, 3))]
        batches = np.array([rng.choice(10, 5, replace=False) for _ in range(steps)])
        data = [w, m]
        require(all(len(set(b)) == 5 for b in batches), "replacement in column sample")

        def grad(u, v, idx):
            e = 2*w*(u@v.T-m)
            mask = np.zeros(10)
            mask[idx] = 1
            e *= mask
            left = e[:, idx]@v[idx] if gathered else e@v
            return left, e.T@u

        def score(u, v):
            def root(z):
                _, s, t = np.linalg.svd(z, full_matrices=False)
                return (t.T*s)@t
            e = u@v.T-m
            return [sq(np.sqrt(w)*e)/2, sq(e)/2, np.linalg.norm(root(u)-root(v))]

        def objective(u, v, idx):
            return sq(np.sqrt(w)*(u@v.T-m)[:, idx])

    for a in [*data, *start, batches]:
        a.flags.writeable = False
    digest = hashlib.sha256(b''.join(a.tobytes() for a in [*data, *start, batches]))
    return start, batches, grad, score, objective, held_out, digest.hexdigest()


def derivative_check(job):
    start, batches, grad, _, objective, _, _ = job
    u, v = [a.copy() for a in start]
    u += .01
    idx = batches[0]
    du, dv = np.cos(u), np.sin(v)
    gu, gv = grad(u, v, idx)
    pred = np.sum(du*gu)+np.sum(dv*gv)
    h = 1e-7
    obs = (objective(u+h*du, v+h*dv, idx)-objective(u-h*du, v-h*dv, idx))/(2*h)
    require(np.isclose(obs, pred, rtol=1e-6, atol=1e-8), "minibatch derivative")


def reference_first(start, gradients, kind, eta, tau):
    # Bias correction cancels both zero-start Adam moments at t=1.
    ref = []
    for x, g in zip(start, gradients):
        if kind == "AdamW":
            ref.append(x*(1-.01*eta) - eta*g/(np.abs(g)+1e-8))
        elif kind == "SGD":
            ref.append(x-eta*g)
        else:
            u, s, vt = np.linalg.svd(g, full_matrices=False)
            w = (s > s[0]*np.finfo(float).eps*max(g.shape)) if kind == "polar" else s/np.sqrt(s*s+tau*tau)
            ref.append(x-eta*sum(float(t)*np.outer(a, b) for a, b, t in zip(u.T, vt, w)))
    return ref


def reference_second(first_point, g1, g2, kind, eta, tau):
    # Condition on the realized first point: a tiny change in a rank-deficient
    # input can change a numerical polar factor. Do not reuse production state.
    if kind != "AdamW":
        return reference_first(first_point, g2, kind, eta, tau)
    out = []
    for x, a, b in zip(first_point, g1, g2):
        mean = (.9*a+b)/1.9
        rms = np.sqrt((.999*a*a+b*b)/1.999)
        out.append(x*(1-.01*eta)-eta*mean/(rms+1e-8))
    return out


def train(job, expected_digest, kind, eta, tau):
    start, batches, grad, score, _, held_out, digest = job
    require(digest == expected_digest, "unpaired minibatch plan")
    p = [z.copy() for z in start]
    state = [(np.zeros_like(z), np.zeros_like(z)) for z in p]
    g1 = grad(*start, batches[0])
    first = reference_first(start, g1, kind, eta, tau)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for i, batch in enumerate(batches, 1):
            try:
                grads = grad(*p, batch)
                if i == 2:
                    second = reference_second(p, g1, grads, kind, eta, tau)
                update(p, grads, kind, eta, tau, state, i)
            except FloatingPointError:
                if i == 1:
                    raise
                return dict(diverged_at=i, reason="nonfinite update")
            if not all(np.isfinite(x).all() for x in p):
                require(i > 1, "nonfinite first step")
                return dict(diverged_at=i, reason="nonfinite parameters")
            if i == 1:
                require(all(np.allclose(x, y, rtol=1e-11, atol=1e-12)
                            for x, y in zip(p, first)), "reference optimizer step")
            if i == 2:
                require(all(np.allclose(x, y, rtol=1e-11, atol=1e-12)
                            for x, y in zip(p, second)), "reference second step")
        try:
            result = score(*p)
        except FloatingPointError:
            return dict(diverged_at=len(batches), reason="nonfinite score")
    if not np.isfinite(result).all():
        return dict(diverged_at=len(batches), reason="nonfinite score")
    if held_out is None:
        return result
    # A failed test is nested in column 1 only. A failed train is a top-level dict.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            test = float(held_out(*p))
            if not math.isfinite(test):
                raise FloatingPointError("nonfinite held-out loss")
    except Exception as exc:
        return [result[0], dict(test_failure=type(exc).__name__)]
    return [result[0], test]


def metric_median(rows, col):
    vals = [math.inf if isinstance(r, dict) or isinstance(r[col], dict) else r[col] for r in rows]
    value = statistics.median(vals)
    return value if math.isfinite(value) else None


def choose(raw):
    # Dropping just the divergent seed could reward instability.
    med = [None if any(isinstance(c, dict) for c in cells)
           else [metric_median(cells, i) for i in range(len(cells[0]))] for cells in zip(*raw)]
    j = int(np.argmin([np.inf if row is None else row[0] for row in med]))
    return j, med


def checked_choice(raw):
    j, med = choose(raw)
    costs = []
    for i in range(len(raw[0])):
        losses = [row[i][0] for row in raw if isinstance(row[i], list)]
        costs.append(statistics.median(losses) if len(losses) == len(raw) else math.inf)
    require(j == min(range(len(costs)), key=costs.__getitem__), "training-only argmin")
    require(0 < j < len(costs)-1 and costs[j] < min(costs[j-1], costs[j+1]),
            "expand rate grid: no strict interior bracket")
    require(med[j][0] == costs[j], "median mismatch")
    return j, med


def selection_check():
    # Distinct train/test winners. Permuting test losses cannot affect j.
    raw = [[[5., 1.], [1., 9.], [3., 2.]], [[4., 1.], [2., 8.], [3., 2.]],
           [[6., 1.], [1., 7.], [3., 2.]]]
    checked_choice(raw)
    checked_choice([[[x, -y] for x, y in row] for row in raw])


def paired_plans(neural, seed, steps):
    canonical = plan(seed, neural, steps)
    derivative_check(canonical)
    jobs = {}
    for kind in METHODS:
        job = plan(seed, neural, steps)
        require(job[-1] == canonical[-1], "unpaired minibatch plan")
        jobs[kind] = job
    return jobs, canonical[-1]


def bench(neural):
    steps, tau = (300, .03) if neural else (500, .04)
    rates = {k: [round(x*10, 7) if k == 'SGD' else x for x in GRID] for k in METHODS}
    selection_check()
    require(set(SEEDS).isdisjoint(REPORT), "seed overlap")
    raw = {k: [] for k in METHODS}
    digests, orders = {}, {}
    for seed in SEEDS:
        jobs, sig = paired_plans(neural, seed, steps)
        digests[str(seed)] = sig
        orders[str(seed)] = hashlib.sha256(jobs[METHODS[0]][1].tobytes()).hexdigest()
        for k in METHODS:
            raw[k].append([train(jobs[k], sig, k, rate, tau) for rate in rates[k]])
    pick = {}
    for k in METHODS:
        j, med = checked_choice(raw[k])
        pick[k] = dict(index=j, rate=rates[k][j], median=med[j], grid_medians=med,
                       seed_results=[row[j] for row in raw[k]], report_rows=[])
    for seed in REPORT:
        jobs, sig = paired_plans(neural, seed, steps)
        digests[str(seed)] = sig
        orders[str(seed)] = hashlib.sha256(jobs[METHODS[0]][1].tobytes()).hexdigest()
        for k in METHODS:
            pick[k]["report_rows"].append(train(jobs[k], sig, k, pick[k]["rate"], tau))
    for k, result in pick.items():
        rows = result["report_rows"]
        # Keep every reporting seed in the denominator. A failed run ranks last.
        result["report_failures"] = sum(isinstance(r, dict) for r in rows)
        result["report_median"] = []
        for col in range(2 if neural else 3):
            result["report_median"].append(metric_median(rows, col))
    boundary_hits = sum(pick[k]['index'] in (0, len(rates[k])-1) for k in METHODS)
    sensitivity = []
    if not neural:
        for rate in sorted({.01, .03, pick["polar"]["rate"]}):
            j = rates["polar"].index(rate)
            alt = [train(plan(s, False, steps, True), digests[str(s)], "polar", rate, tau)
                   for s in SEEDS]
            sensitivity.append(dict(rate=rate, gathered=alt,
                                    gathered_median=np.median(alt, axis=0).tolist(),
                                    masked_median=pick["polar"]["grid_medians"][j]))
    diagnostics = []
    if neural:
        for kind in METHODS:
            for panel, seeds, cells in (("tune", SEEDS, raw[kind]),
                                         ("report", REPORT, [[x] for x in pick[kind]["report_rows"]])):
                for seed, row in zip(seeds, cells):
                    for j, cell in enumerate(row):
                        if isinstance(cell, list) and isinstance(cell[1], dict):
                            rate = rates[kind][j] if panel == "tune" else pick[kind]["rate"]
                            diagnostics.append(dict(panel=panel, seed=seed, method=kind, rate=rate, **cell[1]))
    return dict(test_only_failures=diagnostics, tau=tau, seeds=SEEDS, report_seeds=REPORT, steps=steps, rates=rates,
                columns=["train", "test"] if neural else ["weighted", "unweighted", "defect"],
                raw_seed_rate_metric=raw, selected=pick, plan_sha256=digests, batch_sha256=orders,
                reduction_order_probe=sensitivity, boundary_hits=boundary_hits,
                divergent_cells=sum(isinstance(c, dict) for k in METHODS for row in raw[k] for c in row))


def factor_probe():
    factor()


def held_out_check():
    def raises(*_):
        raise RuntimeError("injected test exception")

    def overflows(*_):
        return np.square(np.float64(1e200))

    rows = [[], [], []]
    for seed in SEEDS:
        job = plan(seed, True, 300)
        for row, scorer in zip(rows, (job[-2], raises, overflows)):
            alt = (*job[:-2], scorer, job[-1])
            row.append([train(alt, job[-1], "AdamW", rate, .03) for rate in (.075, .1, .15)])
    ref = [[c[0] for c in row] for row in rows[0]]
    j, _ = checked_choice(rows[0])
    for raw, reason in zip(rows[1:], ("RuntimeError", "FloatingPointError")):
        require(all(isinstance(c, list) and c[1] == dict(test_failure=reason) for row in raw for c in row)
                and [[c[0] for c in row] for row in raw] == ref, "held-out isolation")
        winner, med = checked_choice(raw)
        require(winner == j == 1 and med[j][1] is None, "failed test ranking")
    return dict(method="AdamW", rates=[.075, .1, .15], seeds=SEEDS, train=ref, selected=.1,
                injected=dict(RuntimeError=9, FloatingPointError=9))


def boundary_checks():
    require(exact_lora(F(1), F(1), F(1), 3) == [(1, 1)]*3, "absorbing root")
    require(exact_lora(F(1, 2), F(1), F(1), 3)[-1] == (0, 0), "trap")
    orbit = exact_lora(F(1, 8), F(1, 2), F(1), 8)
    require(orbit[:4] == orbit[4:] and len(set(orbit)) == 4, "signed reset")


def optimizer_check():
    for neural in (True, False):
        jobs, sig = paired_plans(neural, SEEDS[0], 3)
        for k in METHODS:
            train(jobs[k], sig, k, .01, .03 if neural else .04)


def inject(fn, before, after, test, expected):
    # Mutate one live implementation. Syntax errors, dead edits, unrelated
    # assertions and survival all fail the suite. Restore even on interrupts.
    src = inspect.getsource(fn)
    require(src.count(before) == 1 and before != after, "mutation site: "+fn.__name__)
    ns = {}
    exec(compile(src.replace(before, after), "<mutation:"+fn.__name__+">", "exec"),
         globals(), ns)
    mutant = ns[fn.__name__]
    require(mutant.__code__ != fn.__code__, "unchanged implementation")
    globals()[fn.__name__] = mutant
    try:
        test()
    except AssertionError as exc:
        if exc.args != (expected,):
            raise
        return dict(function=fn.__name__, test=test.__name__, killed_by=expected)
    finally:
        globals()[fn.__name__] = fn
    raise AssertionError("surviving mutant: "+fn.__name__+" / "+before)


def mutations():
    cases = [
        ("step_one_only", update, "p -= eta*q", "p -= eta*q if it == 1 else 0",
         optimizer_check, "reference second step"),
        ("adam_memory", update, "v *= .999", "v *= .99", optimizer_check, "reference second step"),
        ("halve_noise", factor, "e@v+a,", "e@v+(.5*a if label == 'polar' else a),",
         factor_probe, "realized noise"),
        ("test_veto", train, "return [result[0], dict(test_failure=type(exc).__name__)]",
         "return dict(diverged_at=len(batches))", held_out_check, "held-out isolation"),
        ("curl_sign", curl12, "(a-b)", "(b-a)", matrix_symbolic, "rank-one curl"),
        ("arithmetic_alignment", alignment, "a*b", "((a+b)/2)**2", matrix_symbolic, "alignment polynomial"),
        ("ignore_quenching", shared_mode, "2*omitted/occupied", "omitted/occupied",
         mixed_probe, "occupied eigenvector"),
        ("free_gain", free_mode, "eta*lam/tau", "2*eta*lam/tau", mixed_probe, "free eigenvector"),
        ("wrong_gram", gram_step, "tau*tau", "2*tau*tau", mixed_probe, "matrix pair"),
        ("top_only", spectral_force, "lam[:width]", "lam[:1]", drift_check, "width-dependent drift"),
        ("reverse_fold", folded_energy, "-eta*np.sum", "+eta*np.sum", capture_check, "folded descent"),
        ("complete_zero_svd", phi, "s > max(g.shape)*np.finfo(float).eps*s[0]", "np.ones_like(s)", spectral_checks, "compact support"),
        ("hard_cutoff_as_damping", phi, "s/np.hypot(s, tau)", "(s >= tau)",
         spectral_checks, "smooth response"),
        ("missing_factor_width", energy_bounds, "d*nu**2/tau**2", "nu**2/tau**2",
         exact_moments, "energy bounds"),
        ("eta2_balanced_null", risk_terms, "eta**4*d*q*q*null", "eta**2*d*q*q*null",
         exact_moments, "exact product moments"),
        ("drop_quartic", risk_terms, "+eta**4*d*q*q,", ",", exact_moments, "exact product moments"),
        ("inflate_total", risk_terms, "2*eta**2", "2.1*eta**2", exact_moments, "exact product moments"),
        ("omit_perturbation", pairing, "+8*delta**2", "", spectral_checks, "rotated signal"),
        ("always_two_cycle", exact_lora, "res = a*b - c", "res = (a*b - c) or 1",
         boundary_checks, "absorbing root"),
        ("force_half_phase", sign_step, "y-eta*sgn(y)", "-sgn(y)*eta/2",
         frozen_checks, "pure phase"),
        ("drop_factor_two", edge, "2*tau", "tau", frozen_checks, "critical multiplier"),
        ("reverse_drift", penalty, "return eta", "return -eta", frozen_checks, "penalty derivative"),
        ("reverse_reduced_step", moving, "zn = z-eps", "zn = z+eps", moving_probe,
         "finite slow-time refinement"),
        ("biased_reduced_force", moving, "jr = 2*(", "jr = 1e-5*np.sqrt(eps)+2*(",
         moving_probe, "finite slow-time refinement"),
        ("ignore_off_diagonal", joint, "lam*r**2/2", "lam/4", coupled, "coupled determinant"),
        ("double_kappa", contraction_constant, "eta*w*a*a", "2*eta*w*a*a",
         check_constant, "contraction coefficient"),
        ("halve_kappa", contraction_constant, "eta*w*a*a", ".5*eta*w*a*a",
         check_constant, "contraction coefficient"),
        ("shrink_mu", regular_path, "mu = pos[0]", "mu = pos[0]/10",
         regular_probe, "normal spectrum"),
        ("unpaired_seed", paired_plans, "job = plan(seed,", "job = plan(seed+METHODS.index(kind),",
         optimizer_check, "unpaired minibatch plan"),
        ("double_lora_grad", plan, "e = 2*w", "e = 4*w", optimizer_check, "minibatch derivative"),
        ("disable_adamw", update, 'if kind == "AdamW":', 'if False:', optimizer_check,
         "reference optimizer step"),
        ("delete_updates", update, "p -= eta*q", "pass", optimizer_check, "reference optimizer step"),
        ("worst_rate", choose, "np.argmin", "np.argmax", selection_check, "training-only argmin"),
        ("test_leakage", choose, "else row[0]", "else row[1]", selection_check, "training-only argmin"),
    ]
    tests = list(dict.fromkeys(row[4] for row in cases))
    for test in tests:
        test()
    results = {tag: inject(*args) for tag, *args in cases}
    require(len(results) == len(cases), "duplicate mutant")
    for test in tests:
        test()
    return results


def regular_probe():
    regular_path()


def moving_probe():
    moving()


def norm(obj):
    if isinstance(obj, dict):
        return {k: norm(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [norm(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return float("%.11g" % obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


MP_SUFFIXES = ("/formula_A", "/magnitude", "/error_to_formula", "/damped_gap", "/rho_one_gap",
               "/tiny_start_gradient_signed", "/tiny_start_gradient_magnitude", "/tiny_start_direction")
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def compare(a, b, path=""):
    if path.endswith(MP_SUFFIXES):
        require(all(isinstance(x, str) and DECIMAL.fullmatch(x) for x in (a, b)), "MP syntax "+path)
        x, y = mp.mpf(a), mp.mpf(b)
        require(mp.isfinite(x) and mp.isfinite(y) and
                mp.almosteq(x, y, rel_eps=mp.mpf("1e-7"), abs_eps=0), "high precision mismatch "+path)
    elif isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), "key mismatch "+path)
        for k in a:
            if path or k not in ("numpy", "mpmath", "sympy", "python", "blas"):
                compare(a[k], b[k], path+"/"+k)
    elif isinstance(a, list) and isinstance(b, list):
        require(len(a) == len(b), "length mismatch "+path)
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path+"/"+str(i))
    elif isinstance(a, float) and isinstance(b, float) and not ("/rates/" in path or path.endswith(("/rate", "/selected"))):
        require(math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-18),
                "numeric mismatch "+path)
    else:
        require(type(a) is type(b) and a == b, "exact field mismatch "+path)


def replay_checks():
    for key in MP_SUFFIXES:
        for bad in (False, True, 0., "NaN", "inf", " 0", "0_0", "0/1", "0\n"):
            for a, b in ((bad, "0.0"), ("0.0", bad), (bad, bad)):
                try:
                    compare(a, b, key)
                except AssertionError as exc:
                    require(str(exc) == "MP syntax "+key, "MP rejection")
                else:
                    raise AssertionError("accepted malformed MP")
    for a, b in (({"magnitude": "0"}, {"magnitude": "1e-357"}),
                 ({"plan_sha256": {"101": "0"*64}}, {"plan_sha256": {"101": "1"*64}})):
        try:
            compare(a, b)
        except AssertionError:
            continue
        raise AssertionError("replay corruption accepted")
    return dict(invalid_mp_rejections=len(MP_SUFFIXES)*27, exact_plan_hash=True, underflow_rejected=True)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--check-tolerance", action="store_true")
    args = ap.parse_args()
    start = perf_counter()
    killed = mutations()
    report = dict(schema=3, matrix=matrix_tests(), isolation=held_out_check(), replay=replay_checks(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  numpy=np.__version__, mpmath=mp.__version__, precision_dps=mp.mp.dps,
                  python=platform.python_version(), sympy=sp.__version__,
                  blas=getattr(np.__config__, "CONFIG", {}).get("Build Dependencies", {}).get("blas", {}).get("name", "unknown"),
                  factors=factor(), lora_exact=algebra(), valley=valley(),
                  mutants_rejected=list(killed), mutation_evidence=killed, lora=bench(False))
    t = perf_counter()
    report["relu"] = bench(True)
    neural = perf_counter()-t
    data = (json.dumps(norm(report), indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")
    if args.check:
        require(OUT.read_bytes() == data, "certificate byte mismatch")
        action = "byte-identical"
    elif args.check_tolerance:
        compare(json.loads(OUT.read_bytes()), json.loads(data))
        action = "within tolerance"
    else:
        OUT.write_bytes(data)
        require(OUT.read_bytes() == data, "write-back")
        action = "generated"
    print(action, OUT.relative_to(ROOT), len(data), hashlib.sha256(data).hexdigest())
    print("first line:", OUT.read_text("ascii").splitlines()[0])
    print("matrix (signed + return):", len(report["matrix"]["jacobians"]), "cases, max error",
          report["matrix"]["max_abs_error"], "drift forces", [r["force"] for r in report["matrix"]["drift"]])
    print("test-only failures:", report["relu"]["test_only_failures"], "injected:", report["isolation"]["injected"])
    print(len(killed), "mutants rejected; boundary hits:",
          sum(report[k]["boundary_hits"] for k in ("lora", "relu")), "/ 8")
    print("CPU only; suite %.4fs, ReLU %.4fs" % (perf_counter()-start, neural))


if __name__ == "__main__":
    main()
