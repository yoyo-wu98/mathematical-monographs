"""Streaming bounded-window contractions; no joint score covariance."""
from collections import deque
import numpy as np


def inflation(raw, marginal, best=None):
    """Exact ratios given condition numbers. Never infer D from Schmidt data."""
    if not all(np.isfinite(x) and x >= 1 for x in (raw, marginal)):
        raise ValueError("invalid condition")
    if best is not None and not 1 <= best <= min(raw, marginal)+1e-10:
        raise ValueError("invalid product optimum")
    return marginal/raw, None if best is None else marginal/best


def factor_ratio(terms):
    """Exact sigma2/sigma1 for a supplied sum of product factors."""
    def small(xs):
        return np.linalg.qr(np.stack([np.ravel(x) for x in xs], 1), mode="r")
    a, b = zip(*terms)
    s = np.linalg.svd(small(a) @ small(b).T, compute_uv=False)
    return float(s[1]/s[0]) if len(s) > 1 and s[0] else 0.


def _project(a, sign, trace=True):
    y = (a + sign*a.swapaxes(-2, -1))*.5
    if trace and sign == 1:
        n = y.shape[-1]
        y -= np.trace(y, axis1=-2, axis2=-1)[..., None, None]*np.eye(n)/n
    return y


def _contract(g, probes):
    return sum((x @ probes) @ x.T for x in g)


def _component(g, l, r, sign, rng, trace=True):
    def project(a, sign):
        return _project(a,sign,trace)
    m, n = l.shape[0], r.shape[0]
    test = project(rng.standard_normal((3, n, n)), sign)
    y = project(_contract(g, test) - (test*r).sum((1, 2))[:, None, None]*l, sign)
    u, s, _ = np.linalg.svd(y.reshape(len(test), -1).T, full_matrices=False)
    q = u[:, s > 1e-12].T.reshape(-1, m, m)
    if not len(q):
        return np.zeros_like(l), np.zeros_like(r)
    z = _contract(g.transpose(0, 2, 1), q) - (q*l).sum((1, 2))[:, None, None]*r
    a, s, b = np.linalg.svd(project(z, sign).reshape(len(q), -1), full_matrices=False)
    return (project((a[:, 0] @ q.reshape(len(q), -1)).reshape(m, m), sign),
            project(b[0].reshape(n, n)*s[0], sign))


def _ratio(g):
    """Block subspace iteration, six batched contractions, no realignment."""
    _,m,n = g.shape
    gt = g.transpose(0,2,1)
    def basis(y):
        q = np.linalg.qr(y.reshape(len(y),-1).T,mode="reduced")[0]
        return q.T.reshape(-1,*y.shape[1:])
    a = np.random.default_rng(314159).standard_normal((min(8,m*m,n*n),n,n))
    q = basis(_contract(g,a))
    for _ in range(2):
        q = basis(_contract(g,basis(_contract(gt,q))))
    s = np.linalg.svd(_contract(gt,q).reshape(len(q),-1),compute_uv=False)
    return float(s[1]/s[0]) if len(s)>1 and s[0] else 0.


def fit(scores, damping=.1, *, kind="both", cap=.9, estimate=False):
    """Anchor only, symmetric residual, both sectors, or deflated power fit."""
    from .normal import unit, unresolved
    g = np.asarray(scores, dtype=float)
    if (g.ndim != 3 or min(g.shape)==0 or not 0<damping<=1 or not 0<cap<1
            or kind not in ("anchor","sym","both","power")):
        raise ValueError("bad fit")
    _,m,n = g.shape
    original = g
    g = unit(g,m*n)
    gt = g.transpose(0,2,1)
    l, r = (g @ gt).sum(0)/n, (gt @ g).sum(0)/m
    info = dict(shrink=1.,skew=False)
    if estimate:
        info["ratio"] = _ratio(g)
    if not g.any():
        return info, ((np.eye(m),np.eye(n)),(0*l,0*r))[:1 if kind=="anchor" else 2]
    if kind=="power":
        # Alternating leading product from identity; match the second pass
        # to the same three probes per sector, without trace restriction.
        r = np.eye(n)/np.sqrt(n)
        for _ in range(3):
            l = _contract(g,r)
            l /= np.linalg.norm(l)
            r = _contract(gt,l)
            r /= np.linalg.norm(r)
        l = _contract(g,r)
        scale = m/l.trace()
        l,r = l*scale,r/scale
    a, b = l+damping*np.eye(m), r+damping*np.eye(n)
    # Use the actual spectra, with the same eigendriver as the whitener.
    x,u = np.linalg.eigh(a)
    y,v = np.linalg.eigh(b)
    if unresolved(x,damping,original) or unresolved(y,damping,original.transpose(0,2,1)):
        raise ArithmeticError("unresolved fitted anchor")
    if kind=="anchor":
        return info, ((a,b),)
    rng = np.random.default_rng(41)
    cs = [_component(g,l,r,sign,rng,kind!="power")
          for sign in ((1,) if kind=="sym" else (1,-1))]
    c,d = max(cs,key=lambda p:np.linalg.norm(p[1]))
    p,t = u/np.sqrt(x),v/np.sqrt(y)
    radius = np.linalg.norm(p.T@c@p,2)*np.linalg.norm(t.T@d@t,2)
    shrink = cap/max(cap,radius)
    info.update(shrink=float(shrink),skew=(len(cs)==2 and c is cs[1][0]))
    return info, ((a,b),(c,d*shrink))


def diagnose(scores, damping=.1, alpha=1.):
    """Estimate realignment ratio and evaluate the *product* K/T, not TT2."""
    from .spectrum import score_inflation
    info, terms = fit(scores,damping,estimate=True)
    full = score_inflation(scores,damping,alpha,allow_long=True)
    info.update(inflation=full["ratios"][0],raw=full["raw"],alpha=alpha)
    return info,terms


class Window:
    def __init__(self, size=8):
        if size < 1:
            raise ValueError("empty window")
        self.scores = deque(maxlen=size)

    def update(self, g):
        self.scores.append(np.array(g, dtype=float, copy=True))

    def fit(self, **kwargs):
        return diagnose(self.scores, **kwargs)
