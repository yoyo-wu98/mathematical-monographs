"""Orthogonal chart certificates, independent of rounded singular vectors.

Work on the smaller integer Gram matrix. Its ordered eigenvalues determine
both projector families (pad with zeros). Only ambiguous norm comparisons
need this code. All error radii below are rational, not floating tolerances.
"""
from fractions import Fraction as F
from functools import cached_property
import math
import numpy as np


def _integer(x):
    """x = unit * integer matrix, including subnormals and uint64."""
    ratios = [v.as_integer_ratio() for v in x.astype(object).flat]
    den = max(d for _, d in ratios)
    entries = [n*(den//d) for n, d in ratios]
    gcd = math.gcd(*entries) or 1
    return np.array([n//gcd for n in entries], object).reshape(x.shape), F(gcd, den)


def _characteristic(a):
    """Descending coefficients, Faddeev-LeVerrier over Python integers."""
    eye = np.eye(len(a), dtype=object)
    b = eye
    coeff = [1]
    for i in range(1, len(a)+1):
        b = a @ b
        coeff.append(-b.trace()//i)
        b = b + coeff[-1]*eye
    return coeff


def _above(coeff, x):
    # Taylor shift p(x+t), cleared of denominators. For real-rooted p,
    # Descartes' variation count is exact, with multiplicities.
    d, n = x.denominator, x.numerator
    c = [v*d**j for j, v in enumerate(coeff)]
    for stop in range(len(c)-1, 0, -1):
        for j in range(1, stop+1):
            c[j] += n*c[j-1]
    signs = [v > 0 for v in c if v]
    multiplicity = next(i for i, v in enumerate(reversed(c)) if v)
    return sum(a != b for a,b in zip(signs, signs[1:])), multiplicity


class UnresolvedDisplacement(OverflowError):
    """No certified inverse for this proposal; no endpoint was queried."""


def _roots(coeff, bits, *, rational_only=False):
    """Descending (centre, radius) pairs. Rational roots are integers."""
    total = -coeff[1]
    count, _ = _above(coeff, F(0))
    if count == 1:
        return [(F(total), F(0))] + [(F(0), F(0))]*(len(coeff)-2)
    boxes = []
    for i in range(count):
        lo, hi = F(0), F(total)
        for _ in range(bits):
            mid = (lo+hi)/2
            above, _ = _above(coeff, mid)
            if above > i:
                lo = mid
            else:
                hi = mid
        if hi-lo < 1:
            candidate = F(math.floor(hi))
            above, multiplicity = _above(coeff, candidate)
            if above <= i < above + multiplicity:
                lo = hi = candidate
        if rational_only and lo != hi:
            # One noninteger root already rules out this exact projector
            # construction. No need to isolate all remaining roots.
            raise UnresolvedDisplacement("unresolved spectral displacement component")
        boxes.append(((hi+lo)/2, (hi-lo)/2))
    return boxes + [(F(0), F(0))]*(len(coeff)-1-count)


class _UnresolvedBlock(ArithmeticError):
    pass


def _projections(gram, boxes, weights, g):
    """Yield P_i g as integer numerator, denominator and operator error.

    Interpolate the indicator of each eigenspace at the root centres.
    The polynomial is evaluated on the *exact* Gram matrix. Its spectral
    error is the largest scalar error over the isolating intervals.
    """
    centres = {}
    for i, (x, radius) in enumerate(boxes):
        if x in centres:
            j, _ = centres[x]
            if not np.array_equal(weights[i], weights[j]):
                raise _UnresolvedBlock("unresolved spectral multiplicity")
        else:
            centres[x] = i, radius
    for x, (i, _) in centres.items():
        others = [y for y in centres if y != x]
        den = math.prod(x-y for y in others)
        err = F(0)
        for t, (_, r) in centres.items():
            # At t the polynomial equals 0 or 1. Bound the sum of all
            # nonconstant terms of the expansion about this centre.
            if r:
                outer = math.prod(abs(t-y)+r for y in others)
                err = max(err, outer/abs(den) - int(t == x))
        p = g
        for y in others:
            p = y.denominator*(gram @ p) - y.numerator*p
            den *= y.denominator
        yield i, p, den, err


def _energy(a, weights, boxes, g):
    z, scale = _integer(g)
    if np.array_equal(a, z) or np.array_equal(a, -z):
        # G0 (or a multiple): only matched singular directions contribute.
        return tuple(scale**2*sum(box[k]/weights[i,i] for i,box in enumerate(boxes[:min(a.shape)]))
                     for k in (0, 1))
    r, c = a.shape
    left = list(_projections(a @ a.T, boxes[:r], weights, z))
    right = list(_projections(a.T @ a, boxes[:c], weights.T, z.T))
    total = (z*z).sum()
    energy = error = F(0)
    for i, p, dp, ep in left:
        for j, q, dq, eq in right:
            # <P_i G, G Q_j> = ||P_i G Q_j||_F^2 for true projectors.
            w = weights[i,j]
            energy += F((p*q.T).sum())/(dp*dq*w)
            error += total*(ep + eq + ep*eq)/w
    return scale**2*energy, scale**2*error


def _basis_error(gram, q, scale, d, weights):
    """Bound distance to an orthogonal eigenbasis, modulo equal-weight blocks.

    All norms are bounded above by entrywise absolute sums. Polar rounding
    costs at most ||Q'Q-I||_F. Weyl then localizes each ordered eigenvalue.
    Dividing the residual by the remaining gap bounds off-block leakage;
    projecting to blocks and taking block polar factors costs at most twice
    that leakage plus the original polar rounding.
    """
    cuts = [d[i-1]-d[i] for i in range(1,len(q))
            if not np.array_equal(weights[i-1], weights[i])]
    eye = np.eye(len(q), dtype=object)
    # Clear common denominators once, not once per matrix entry.
    n, m = scale.as_integer_ratio()
    eta = F(abs((q.T @ q)*(n*n)-eye*(m*m)).sum(), m*m)
    if not cuts:
        return eta
    den = math.lcm(*(x.denominator for x in d))
    diag = np.array([int(x*den) for x in d], object)
    residual = F(abs((gram @ q)*den - q*diag).sum(), den)*scale
    gap = min(cuts) - residual - (gram.trace()+d[0])*eta
    if gap <= 0:
        return None
    return eta + 2*residual/gap


def _basis_certificate(chart, a, scale, w):
    """Enclose the two frozen bases once, including a failed enclosure."""
    u, su = _integer(chart.u)
    v, sv = _integer(chart.v)
    d = [(F(float(x))*F(chart.scale)/scale)**2 for x in chart.s_unit]
    d.extend([F(0)]*abs(len(u)-len(v)))
    eu = _basis_error(a @ a.T, u, su, d[:len(u)], w)
    ev = _basis_error(a.T @ a, v, sv, d[:len(v)], w.T)
    if eu is None or ev is None:
        return None
    delta = eu+ev+eu*ev
    return u.T, v, su*sv, delta*(2+delta)/w.min()


class Certificate:
    """One chart's exact inputs. Never cache a gradient or a decision."""
    def __init__(self, chart):
        self.a, self.scale = _integer(chart.ref)
        self.w = np.frompyfunc(F, 1, 1)(chart.weights)
        self.chart = chart

    @cached_property
    def basis(self):
        if min(self.a.shape) > 2:
            return _basis_certificate(self.chart, self.a, self.scale, self.w)
        return None

    @cached_property
    def coeff(self):
        a = self.a
        return _characteristic(a @ a.T if len(a) <= len(a.T) else a.T @ a)

    def inverse(self, g):
        """Exact two-sided action for an endangered rational spectral step."""
        a, w = self.a, self.w
        r, c = a.shape
        boxes = _roots(self.coeff, max(96, (-self.coeff[1]).bit_length()+2),
                       rational_only=True)
        boxes += [(F(0), F(0))]*abs(r-c)
        z, scale = _integer(g)
        out = np.zeros(g.shape, object)
        try:
            for i, p, dp, _ in _projections(a @ a.T, boxes[:r], w, z):
                for j, q, dq, _ in _projections(a.T @ a, boxes[:c], w.T, p.T):
                    out += q.T * (scale/(dp*dq*w[i,j]))
        except _UnresolvedBlock as exc:
            raise UnresolvedDisplacement("unresolved spectral displacement component") from exc
        return out


def _enclose(cert, terms, bound):
    """Each sample needs a fresh projection and its own error bound."""
    ut, v, scale, radius = cert.basis
    error = value = F(0)
    for factor, g in terms:
        z, sz = _integer(g)
        q = ut @ z @ v
        value += factor*(scale*sz)**2 * ((q*q)/cert.w).sum()
        error += abs(factor)*sz**2 * (z*z).sum()*radius
    if value + error <= bound:
        return True
    if value - error > bound:
        return False
    return None


def compare(chart, terms, bound):
    """Decide sum(c * dual(g)^2) <= bound, or explicitly fail to resolve."""
    cert = chart._certificate
    a, w = cert.a, cert.w
    r, c = a.shape
    # Avoid polynomial isolation for routine, well-separated comparisons.
    if cert.basis is not None:
        decision = _enclose(cert, terms, bound)
        if decision is not None:
            return decision
    coeff = cert.coeff
    for bits in (96, 192, 384, 768, 1536, 3072, 6144):
        boxes = _roots(coeff, bits) + [(F(0), F(0))]*abs(r-c)
        low = high = F(0)
        try:
            for factor, g in terms:
                value, error = _energy(a, w, boxes, g)
                low += factor*value - abs(factor)*error
                high += factor*value + abs(factor)*error
        except _UnresolvedBlock:
            continue
        if high <= bound:
            return True
        if low > bound:
            return False
    raise OverflowError("cannot separate spectral comparison at this precision")
