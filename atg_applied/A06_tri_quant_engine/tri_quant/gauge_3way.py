"""Coupled Bures coordinates for chains. Matrices act on row vectors."""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np


def _chain(factors):
    fs = tuple(np.asarray(f, dtype=np.float64) for f in factors)
    if len(fs) != 3 or any(f.ndim != 2 or not f.size or
                           not np.isfinite(f).all() for f in fs):
        raise ValueError("three finite nonempty matrices required")
    if any(a.shape[1] != b.shape[0] for a, b in zip(fs, fs[1:])):
        raise ValueError("incompatible factors")
    return fs


def _check(v):
    if len(v) != 3 or not all(math.isfinite(t) and t > 0 for t in v):
        raise ValueError("three strictly positive variances required")


def terms(factors, v):
    """Seven nonnegative segment terms; use only in float64 range."""
    a, b, c = _chain(factors)
    _check(v)
    m, n = a.shape
    p, q = c.shape
    x, y, z = v[0]*m, v[1], v[2]*q
    sq = lambda f: float(np.sum(f*f))
    return {(0,): x*sq(b@c), (1,): y*sq(a)*sq(c), (2,): z*sq(a@b),
            (0, 1): x*y*n*sq(c), (0, 2): x*z*sq(b),
            (1, 2): y*z*p*sq(a), (0, 1, 2): x*y*z*n*p}


def risk(factors, v):
    return math.fsum(terms(factors, v).values())


def hadamard(n):
    if n < 1 or n & (n-1):
        raise ValueError("power of two required")
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h/math.sqrt(n)


def rotate(factors):
    a, b, c = _chain(factors)
    g, h = hadamard(b.shape[0]), hadamard(b.shape[1])
    return a@g, g.T@b@h, h.T@c


def _gram(b, normalized, v):
    """Represent b.T @ normalized @ b / v as m * 2**e."""
    j = math.frexp(float(abs(b).max()))[1]
    w, k = math.frexp(v)
    t = np.ldexp(b, -j)
    a = (t.T@t/b.shape[0] if normalized is None else
         t.T@normalized@t)/w
    s = math.frexp(float(abs(a).max()))[1]
    return np.ldexp((a+a.T)*0.5, -s), 2*j-k+s


def _moment(g):
    a, e = g
    k = max(e, 0)
    r = np.ldexp(a, e-k) + np.eye(len(a))*math.ldexp(1., -k)
    return r/np.trace(r)


def _power(a, p, guard):
    d, u = np.linalg.eigh((a+a.T)*0.5)
    if d[0] <= max(0., guard*d[-1]):
        raise np.linalg.LinAlgError("singular or numerically unresolved mode")
    return (u*d**p)@u.T


def _quarter(root, difference):
    """Scale a fourth root without forming an out-of-range power of two."""
    e, r = divmod(difference, 4)
    with np.errstate(over="raise", invalid="raise"):
        return np.ldexp(root * 2.**(r/4), e)


def _step(p, q, guard, diagnostics=None):
    """Positive square root of the solution X P X = Q."""
    a, i = p
    b, j = q
    guard = max(guard, 8*len(a)*np.finfo(float).eps)
    _power(b, 0.5, guard)  # check both inputs before multiplying
    h = _power(a, 0.5, guard)
    hi = np.linalg.inv(h)
    x = hi@_power(h@b@h, 0.5, guard)@hi
    root = _power(x, 0.5, guard)
    metric = root@root.T
    rec = metric@a@metric
    residual = float(np.linalg.norm(rec-b)/(np.linalg.norm(rec)+np.linalg.norm(b)))
    if not math.isfinite(residual) or residual > 1e-8:
        raise np.linalg.LinAlgError("unresolved congruence")
    if diagnostics is not None:
        diagnostics.append(residual)
    g = _quarter(root, j-i)
    if not np.any(g):
        raise FloatingPointError("unrepresentable gauge")
    return g


def _cuts(fs, v):
    a, b, c = fs
    left = _gram(a, None, v[0])
    right = _gram(c.T, None, v[2])
    return ((left, _gram(b.T, _moment(right), v[1])),
            (_gram(b, _moment(left), v[1]), right))


def _res(p, q):
    i = max(p[1], q[1])
    a, b = (np.ldexp(m, e-i) for m, e in (p, q))
    den = np.linalg.norm(a)+np.linalg.norm(b)
    return float(np.linalg.norm(a-b)/den) if den else 1.


@dataclass(frozen=True)
class Solution:
    factors: tuple
    gauges: tuple
    residual: float
    sweeps: int
    converged: bool
    backward: float


def balance(factors, v=(1., 1., 1.), *, order="lr", sweeps=100,
            tol=1e-10, guard=1e-13):
    """Use sweeps=1 for one numerically guarded pass. Guard rejects rank loss."""
    fs = list(_chain(factors))
    _check(v)
    if order not in ("lr", "rl") or sweeps < 1 or not (0 <= guard < 1 and tol >= 0):
        raise ValueError("invalid sweep policy")
    backward = []
    gs = [np.eye(f.shape[1]) for f in fs[:2]]
    for it in range(1, sweeps+1):
        for k in ((0, 1) if order == "lr" else (1, 0)):
            g = _step(*_cuts(fs, v)[k], guard, backward)
            fs[k] = fs[k]@g
            fs[k+1] = np.linalg.solve(g, fs[k+1])
            gs[k] = gs[k]@g
            if not all(np.isfinite(t).all() for t in (*fs, *gs)):
                raise FloatingPointError("nonfinite chain update")
        err = max(_res(*cut) for cut in _cuts(fs, v))
        if err <= tol:
            break
    return Solution(tuple(fs), tuple(gs), err, it, err <= tol, max(backward))


def balance_qkv(q, k, v, **options):
    """Linear Q K^T V only. Result's middle factor has shape K.T."""
    return balance((q, np.asarray(k).T, v), **options)


def diagonal_chain(a, b, c, v, method, diagnostics=None):
    """Exact diagonal cut updates with precomputed segment energies."""
    a, b, c = _chain((a, b, c))
    _check(v)
    u, w, t = v[0]*len(a), v[1], v[2]*c.shape[1]
    aa, cc, bb = (a*a).sum(0), (c*c).sum(1), b*b
    ab, bc = np.square(a@b).sum(0), np.square(b@c).sum(1)
    if min(aa.min(), cc.min(), bb.sum(0).min(), bb.sum(1).min()) <= 0:
        raise np.linalg.LinAlgError("zero diagonal mode")
    x, z = np.ones_like(aa), np.ones_like(cc)
    for it in range(1 if method in ("lr", "rl") else 48):
        old = x.copy(), z.copy()
        for k in ("rl" if method in ("rl", "reverse") else "lr"):
            if k == "l":
                x = np.sqrt(u*(bc+t*(bb@z))/(w*(cc@(1/z)+t*len(z))*aa))
            else:
                z = np.sqrt(w*(aa@x+u*len(x))*cc/(t*(ab+u*(bb.T@(1/x)))))
        change = float(max(abs(np.log(x/old[0])).max(), abs(np.log(z/old[1])).max()))
        if change < 1e-8:
            break
    if diagnostics is not None:
        diagnostics.update(iterations=it+1, residual=change, cap=bool(it==47 and change>=1e-8),
                           variances=list(v), floors=sum(t==1e-20 for t in v))
    return np.sqrt(x), np.sqrt(z)


def attention_cuts(q, k, v, o, variances, method, diagnostics=None):
    """Projected cuts 1 and 3 of a linear Q K.T V O proxy, no token action."""
    # Q stacks sharing heads vertically; O stacks their output maps horizontally.
    backward = []
    f = [q, k.T, v, o]
    d = k.shape[1]
    if d % 2:
        raise ValueError("split-half RoPE requires an even width")
    g, h = np.eye(d), np.eye(d)
    for it in range(1 if method in ("lr", "rl") else 48):
        change = 0.
        for cut in ((2, 0) if method in ("rl", "reverse") else (0, 2)):
            left = right = None
            for i in range(cut):
                left = _moment(_gram(f[i], left, variances[i]))
            for i in range(3, cut+1, -1):
                right = _moment(_gram(f[i].T, right, variances[i]))
            p = _gram(f[cut], left, variances[cut])
            r = _gram(f[cut+1].T, right, variances[cut+1])
            if cut == 0:
                planes = lambda m: np.diag(m).reshape(2, -1).sum(0)
                a, b = planes(p[0]), planes(r[0])
                if min(a.min(), b.min()) <= 0:
                    raise np.linalg.LinAlgError("silent RoPE plane")
                # Positive plane sums can have an unrepresentable ratio.
                with np.errstate(over="ignore", under="ignore"):
                    ratio = b/a
                if np.all(np.isfinite(ratio) & (ratio > 0)):
                    gains = _quarter(ratio**.25, r[1]-p[1])
                else:
                    gains = _quarter(b**.25 / a**.25, r[1]-p[1])
                if not np.all(np.isfinite(gains) & (gains > 0)):
                    raise FloatingPointError("unrepresentable plane gauge")
                step = np.diag(np.tile(gains, 2))
                g = g@step
            else:
                step = _step(p, r, 1e-13, backward)
                h = h@step
            change = max(change, float(np.max(abs(step-np.eye(d)))))
            f[cut] = f[cut]@step
            f[cut+1] = np.linalg.solve(step, f[cut+1])
        if change < 1e-8:
            break
    if diagnostics is not None:
        diagnostics.update(iterations=it+1, residual=change, cap=bool(it==47 and change>=1e-8),
                           variances=list(variances), floors=sum(t==1e-20 for t in variances),
                           backward=max(backward))
    return g, h

def canonical_chain(factors):
    """Choose I,I,Y only on the equal-width orthogonal-product orbit."""
    a,b,c = _chain(factors)
    eye = np.eye(len(a))
    y = a@b@c
    if not (a.shape==b.shape==c.shape==eye.shape and
            np.allclose(y.T@y, eye, rtol=0, atol=1e-10)):
        raise ValueError("requires square orthogonal product")
    return eye, eye.copy(), y


def value_basis(h, policy):
    """Right-frame choice or explicit regularization. Recompute inverse after this."""
    u,s,vt = np.linalg.svd(h,full_matrices=False)
    if not np.all(np.isfinite(s)) or s[-1] <= s[0]*1e-13:
        raise np.linalg.LinAlgError("unresolved value frame")
    if policy in ("safe","identity"):
        return np.eye(len(h))
    if policy=="diagonal":
        return np.diag(np.linalg.norm(h,axis=1))
    if policy=="orient":
        return u*s
    if policy=="polar":
        return u@vt
    if policy=="cap":
        return (u*np.clip(s,.5,2.))@vt
    if policy=="shrink":
        return (u*np.sqrt(s))@vt
    if policy=="ridge":
        return (u*np.sqrt((s*s+.25)/1.25))@vt
    if policy=="bounded":
        return (u*np.clip(s**.25,.5,2.))@vt
    raise ValueError("unknown value policy")
