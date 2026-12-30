"""Optional condition audit for a short score window plus isotropic ridge."""
from bisect import bisect_left
from math import fsum
import numpy as np
from .normal import unit, unresolved, align_repeats, scalar_products


def _inertia(a):
    """Exact symmetric elimination on the lower triangle (destructive)."""
    neg = i = 0
    k = len(a)
    while i < k:
        pivot = a[i][i]
        if pivot:
            neg += int(pivot < 0)
            for j in range(i+1,k):
                multiplier = a[j][i]/pivot
                for l in range(i+1,j+1):
                    a[j][l] -= multiplier*a[l][i]
            i += 1
            continue
        # Zero diagonal: pivot on [[0,b],[b,c]], determinant -b^2.
        # Swap both axes, using only the still-current lower triangle.
        r = next((j for j in range(i+1,k) if a[j][i]),None)
        if r is None:
            raise ArithmeticError("unresolved Schur pivot")
        order = list(range(i,k))
        order[1],order[r-i] = r,i+1
        a = [[a[max(u,v)][min(u,v)] for v in order] for u in order]
        b,c = a[1][:2]
        for j in range(2,len(a)):
            v = a[j][0]/b
            u = (a[j][1]-c*v)/b
            for l in range(2,j+1):
                a[j][l] -= u*a[l][0]+v*a[l][1]
        neg += 1
        i,k = 2,len(a)
    return neg


def _guarded_count(d, y, z):
    """Enclose the Schur inertia for the supplied binary floats, not the original data."""
    from fractions import Fraction
    n,k = y.shape
    if k > 16:
        raise ArithmeticError("unresolved Schur signs: recovery width exceeded")
    # Accumulate each entry rounded DOWN in integer units of 2^-96.
    # The error in spectral norm is at most k*n units (max row sum).
    scale = 1 << 96
    h = [[scale*int(i==j) for j in range(k)] for i in range(k)]
    shift = Fraction(float(z))
    for di,row in zip(d,y):
        if not row.any():
            continue
        delta = Fraction(float(di))-shift
        pairs = [float(x).as_integer_ratio() for x in row]
        for i,(a,b) in enumerate(pairs):
            num = scale*a*delta.denominator
            den = b*delta.numerator
            for j in range(i+1):
                c,e = pairs[j]
                h[i][j] += (num*c)//(den*e)
                h[j][i] = h[i][j]

    def inertia(offset):
        a = [[Fraction(x + (offset if i==j else 0)) for j,x in enumerate(row)]
             for i,row in enumerate(h)]
        return _inertia(a)

    low = inertia(k*n)
    if low != inertia(-k*n):
        raise ArithmeticError("unresolved Schur signs")
    return low


def _schur_count(d, y, z):
    # Test absolute error scale BEFORE cancellation, including the identity.
    # A tiny eigenvalue relative to this scale cannot be assigned a sign.
    n,k = y.shape
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        scaled = y/(d-z)[:,None]
        size = 1. + np.linalg.norm(abs(y).T @ abs(scaled), np.inf)
        schur = np.eye(k) + y.T @ scaled
    if not np.isfinite(schur).all() or not np.isfinite(size):
        raise ArithmeticError("nonfinite Schur pivot")
    eps = np.finfo(float).eps
    eig = np.linalg.eigvalsh(schur)
    if np.min(abs(eig)) > (n+8*k+4)*eps*size:
        return int(np.count_nonzero(eig < 0))
    if n > 128:
        # Remove the n-term dot accumulation error before the integer retry.
        for i in range(k):
            for j in range(i+1):
                schur[i,j] = int(i==j) + fsum(y[:,i]*scaled[:,j])
        eig = np.linalg.eigvalsh(schur)
        if np.min(abs(eig)) > (8*k+6)*eps*size:
            return int(np.count_nonzero(eig < 0))
    return _guarded_count(d, y, z)


def _edges(d, y, iterations=96):
    # Congruence inertia of diag(d) + y y^T - shift I via two Schur complements.
    k = y.shape[1]
    bound = d.max() + np.linalg.eigvalsh(y.T@y)[-1]
    samples = []
    def edge(index):
        lo, hi = d.min(), bound
        if not 0 < lo <= hi < np.inf:
            raise ArithmeticError("invalid spectral range")
        for _ in range(iterations):
            if hi-lo <= 1e-12*lo:
                return float(lo),float(hi)
            # Geometric splits remove dependence on the exponent range.
            z = np.sqrt(lo)*np.sqrt(hi) if lo < .01*hi else lo+(hi-lo)*.5
            if np.any(d == z):
                z = np.nextafter(z,hi)
                if np.any(d == z):
                    z = z + (hi-lo)*1e-8
            delta = d-z
            if not lo < z < hi or np.any(delta == 0):
                raise ArithmeticError("unresolved secular pole")
            pivots = np.count_nonzero(delta<0)
            neg = _schur_count(d,y,z)
            below = pivots - neg
            if not 0 <= neg <= min(k,pivots):
                raise ArithmeticError("impossible inertia count")
            pos = bisect_left(samples,(z,))
            if ((pos and samples[pos-1][1] > below) or
                    (pos < len(samples) and samples[pos][1] < below) or
                    (pos < len(samples) and samples[pos][0]==z and samples[pos][1]!=below)):
                raise ArithmeticError("nonmonotone inertia count")
            samples.insert(pos,(z,below))
            if below <= index:
                lo = z
            else:
                hi = z
        raise ArithmeticError("unresolved spectral bracket")
    return edge(0), edge(len(d)-1)


def score_inflation(scores, ridge=.1, alpha=.25, best=None, *, limit=None,
                    allow_long=False):
    """K/T by Schur inertia, or threshold decision with optional early screen.
    A resolved screen reports bounds and a decision, not a point estimate.
    Long histories are for small optimizer layers only; use score singular values.
    """
    from .diagnostics import inflation
    g = np.asarray(scores,dtype=float)
    if (g.ndim!=3 or not min(g.shape) or not 0 < ridge < np.inf
            or not np.isfinite(g).all() or not 0 <= alpha <= 1):
        raise ValueError("invalid score window")
    if limit is not None and not 0 < limit < np.inf:
        raise ValueError("invalid threshold")
    w,m,n = g.shape
    if w >= m*n and not allow_long:
        raise ValueError("use a short window")
    if not g.any():
        return dict(raw=1., marginal=1., ratios=inflation(1.,1.,best),
                    bounds=(1.,1.), above=None if limit is None else 1.>limit, screen=False)
    original = g
    g = unit(g,m*n)
    gt = g.transpose(0,2,1)
    a,u = np.linalg.eigh((g@gt).sum(0)/n + ridge*np.eye(m))
    b,v = np.linalg.eigh((gt@g).sum(0)/m + ridge*np.eye(n))
    if unresolved(a,ridge,original) or unresolved(b,ridge,original.transpose(0,2,1)):
        # Inertia cannot repair the wrong basis. A common score admits
        # one simultaneous rotation; otherwise stop before screening.
        if (not np.any(np.count_nonzero(original,axis=1)>1) and
                not np.any(np.count_nonzero(original,axis=2)>1)):
            raise ArithmeticError("unresolved marginal ridge")
        return score_inflation([align_repeats(original)],ridge,alpha,best,
                               limit=limit,allow_long=True)
    with np.errstate(invalid="raise",divide="raise",under="raise",over="raise"):
        q = (a[:,None]*b[None,:])**(-alpha)
    y = ((u.T@g@v)*np.sqrt(q)).reshape(w,-1).T
    d = ridge*q.ravel()
    z = g.reshape(w,-1)
    if w >= m*n:
        # Squaring before resolving a small singular value can erase the ridge.
        sig = np.linalg.svd(z,compute_uv=False)
        raw = float((ridge+sig[0]**2)/(ridge+sig[-1]**2))
    else:
        raw = float((ridge+np.linalg.eigvalsh(z@z.T)[-1])/ridge)
    if alpha==0 or (np.ptp(a)<=1e-10*a[-1] and np.ptp(b)<=1e-10*b[-1]
                    and scalar_products(original)):
        # A scalar product metric leaves the condition unchanged, exactly.
        screen = limit is not None and (1. > limit+1e-7 or 1. < limit-1e-7)
        answer = dict(raw=raw,bounds=(1.,1.),screen=bool(screen),
                      above=None if limit is None else bool(1.>limit))
        if not screen:
            answer.update(marginal=raw,ratios=inflation(raw,raw,best))
        return answer
    s = np.linalg.eigvalsh(y.T@y)[-1]
    lo = float((s+d.min())/(raw*np.partition(d,w)[w])) if w<m*n else 0.
    hi = float((s+d.max())/(raw*d.min()))
    if not (0 <= lo <= hi*(1+1e-10) and 0 < hi < np.inf and 1 <= raw < np.inf):
        raise ArithmeticError("invalid outer bounds")
    if limit is not None and (lo > limit+1e-7 or hi < limit-1e-7):
        return dict(raw=raw, bounds=(lo,hi), above=lo>limit, screen=True)
    (a0,a1),(b0,b1) = _edges(d,y)
    lower,upper = b0/a1/raw,b1/a0/raw
    if not (0 < lower <= upper < np.inf and lower <= hi*(1+1e-9)
            and upper >= lo*(1-1e-9)):
        raise ArithmeticError("inconsistent inflation bounds")
    # Allow for rounding of the endpoint divisions and of the raw scale.
    slack = 32*np.finfo(float).eps
    lower,upper = float(lower*(1-slack)),float(upper*(1+slack))
    if limit is not None and lower <= limit < upper:
        raise ArithmeticError("unresolved threshold")
    marginal = max(1.,(b0*.5+b1*.5)/(a0*.5+a1*.5))
    return dict(raw=raw, marginal=marginal, ratios=inflation(raw,marginal,best),
                bounds=(lo,hi), above=None if limit is None else lower>limit,
                screen=False)
