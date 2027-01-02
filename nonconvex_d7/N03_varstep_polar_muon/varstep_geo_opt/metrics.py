"""Finite real matrix geometry. Keep the SVD scale separate from its spectrum."""
from typing import NamedTuple
from fractions import Fraction
from functools import cached_property
import math
import numpy as np
from .schedules import _exact_scalar, real
from ._spectral import Certificate, compare, _integer


def flag(x):
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError("expected a Boolean switch")
    return bool(x)


def matrix(x, *, finite=True, keep_integer=False):
    a = _real_array(x, finite=finite, keep_integer=keep_integer)
    if a.ndim != 2:
        raise ValueError("expected a nonempty real matrix")
    return a


def _check_dtypes(x):
    """Inspect the original containers before NumPy can expose time ticks."""
    if isinstance(x, (np.ndarray, np.generic)):
        if x.dtype.kind not in "iufO":
            raise ValueError("expected real numeric matrix entries")
        if x.dtype.kind != "O":
            return  # A homogeneous numeric array needs no element scan.
        children = x.flat
    elif isinstance(x, (list, tuple)):
        children = x
    elif isinstance(x, (bool, complex)):
        raise ValueError("expected real numeric matrix entries")
    else:
        return
    for child in children:
        _check_dtypes(child)


def _real_array(x, *, finite=True, keep_integer=False):
    _check_dtypes(x)
    try:
        a = np.asarray(x)
    except TypeError as exc:
        raise ValueError("incompatible matrix entries") from exc
    if not a.size or a.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty real matrix")
    if not isinstance(x, np.ndarray):
        # Mixed Python containers may have promoted a large integer to float.
        for v in np.asarray(x, dtype=object).flat:
            if isinstance(v, np.ndarray) and not v.ndim:
                v = v.item()
            if isinstance(v, (int, np.integer)) and a.dtype.kind == "f" and int(v) != float(v):
                raise ValueError("lossy integer promotion in mixed matrix")
    if keep_integer and a.dtype.kind in "iu":
        return a
    if a.dtype.kind == "f" and a.itemsize > 8:
        with np.errstate(over="ignore", under="ignore"):
            if np.any(np.isfinite(a) & (a.astype(float) != a)):
                raise ValueError("matrix entries lose precision in binary64")
    a = np.asarray(a, dtype=float)
    if finite and not np.isfinite(a).all():
        raise ValueError("expected a finite matrix")
    return a


def norm(x):
    # A display value only. Even a correctly rounded norm cannot
    # decide whether sqrt(2) times the smallest subnormal exceeds that unit.
    v = math.hypot(*x.flat)
    if not math.isfinite(v):
        raise OverflowError("norm outside binary64")
    return v


def _schedule_norm(x):
    # Preserve the published binary64 reduction order for the coefficients
    # and charges, independently of the exact stopping predicate.
    a = float(np.max(np.abs(x)))
    if 0 < a < np.finfo(float).tiny:
        return Fraction(a)*Fraction(float(np.linalg.norm(x/a)))
    return a * float(np.linalg.norm(x/a)) if a else 0.


def _public_norm(value, g):
    """Keep ordinary floating payments, but never round an exact norm."""
    if type(value) is float or (isinstance(value, np.floating) and value.itemsize <= 8):
        size = real(value)
    else:
        size = _exact_scalar(value)
    if size < 0 or (not size and np.any(g)):
        raise ValueError("invalid gradient norm")
    return size


def _squared(x):
    if x.dtype.kind in "iu":
        return Fraction(sum(int(v)**2 for v in x.flat))
    if x.size > 16:
        z, scale = _integer(x)
        return (z*z).sum()*scale**2
    return sum((Fraction(float(v))**2 for v in x.flat), Fraction())


def fro_leq(x, bound):
    """Compare original entries to a physical radius, without rounding a norm."""
    bound = _threshold(bound)
    if x.dtype.kind in "iu":
        return _squared(x) <= bound**2
    peak = float(np.max(np.abs(x)))
    if peak > bound:
        return False
    # n*max^2 <= bound^2 whenever 2^ceil(log2(n))*max <= bound.
    if peak < math.ldexp(float(bound), -(x.size-1).bit_length()):
        return True
    return _squared(x) <= Fraction(bound)**2


class Scaled(NamedTuple):
    """Internal direction y * 2**k. Materialize only at the API boundary."""
    y: np.ndarray
    k: int


def dot(g, h):
    """Keep the shared exponent through the signed cross term."""
    y, k = g if isinstance(g, Scaled) else (_real_array(g, keep_integer=True), 0)
    h = _real_array(h, keep_integer=True)
    if y.shape != h.shape:
        raise ValueError("shape mismatch")
    if not k and y.dtype.kind != "O":
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            # Widen the operands, not just the reduction. Retain original
            # integers for the exact fallback and scaled rational actions.
            terms = np.multiply(y, h, dtype=np.float64)
            v = float(terms.sum())
        if math.isfinite(v) and not np.any((np.abs(terms) < np.finfo(float).tiny)
                                           & (y != 0) & (h != 0)):
            return v
    return (_rationals(y)*_rationals(h)).sum()*Fraction(2)**k


def _sample(g, shape=None):
    a = matrix(g, keep_integer=True)
    if shape is not None and a.shape != shape:
        raise ValueError("shape mismatch")
    return a


def _threshold(value):
    q = _exact_scalar(value)
    if q < 0:
        raise ValueError("expected a nonnegative threshold")
    return q


class BaseMetric:
    """Fallback reductions depend only on public actions of the actual metric."""
    def inner(self, g, h):
        g = matrix(g)
        return dot(g, self.inverse(_sample(h, g.shape)))

    def dual_leq(self, g, bound2):
        return Fraction(_public_norm(self.norm(g), g))**2 <= _threshold(bound2)

    def contracts(self, g, base, tol=Fraction(19, 20)):
        end = _public_norm(self.norm(g), g)
        start = _public_norm(self.norm(base), base)
        return Fraction(end) <= _threshold(tol)*Fraction(start)


class IdentityMetric(BaseMetric):
    def inner(self, g, h):
        if type(self) is not IdentityMetric and type(self).inner is IdentityMetric.inner:
            return BaseMetric.inner(self, g, h)
        return dot(matrix(g), matrix(h))

    def dual_leq(self, g, bound2):
        bound2 = _threshold(bound2)
        g = _sample(g)
        if type(self) is not IdentityMetric and type(self).dual_leq is IdentityMetric.dual_leq:
            return BaseMetric.dual_leq(self, g, bound2)
        return _squared(g) <= bound2

    def contracts(self, g, base, tol=Fraction(19, 20)):
        tol = _threshold(tol)
        g = _sample(g)
        base = _sample(base, g.shape)
        if type(self) is not IdentityMetric and type(self).contracts is IdentityMetric.contracts:
            return BaseMetric.contracts(self, g, base, tol)
        end = _squared(g)
        start = _squared(base)
        return end <= tol**2 * start

    def inverse(self, g):
        return matrix(g)

    def apply(self, g):
        return matrix(g)

    def norm(self, g):
        return norm(matrix(g))

    def prepare(self, g):
        length = _schedule_norm(matrix(g)) if type(self) is IdentityMetric else _public_norm(self.norm(g), g)
        return length, lambda: self.inverse(g)


def _factor(x):
    """Validate before NumPy can promote a mixed Python container."""
    message = "KroneckerMetric factors must be exactly representable in IEEE-754 binary64"
    _check_dtypes(x)
    if isinstance(x, np.ndarray) and x.dtype.kind == "f" and x.itemsize <= 8:
        return matrix(x).copy()
    raw = np.asarray(x, dtype=object)
    if raw.ndim != 2 or not raw.size:
        raise ValueError("expected a nonempty real matrix")
    out = np.empty(raw.shape)
    for i, v in enumerate(raw.flat):
        if isinstance(v, np.ndarray) and not v.ndim:
            v = v[()]
        try:
            q = _exact_scalar(v)
            f = float(q)
        except (ValueError, OverflowError) as exc:
            raise ValueError(message) from exc
        if f != q:
            raise ValueError(message)
        out.flat[i] = f
    return out


def _basis(a):
    # Scale by an exact power of two, including for all-subnormal factors.
    _, exponent = math.frexp(float(np.max(abs(a))))
    with np.errstate(under="ignore"):
        unit = np.ldexp(a, -exponent)
    if a.shape[0] != a.shape[1] or not np.allclose(unit, unit.T, atol=1e-14, rtol=1e-13):
        raise ValueError("not symmetric positive definite")
    if np.any((a != 0) & (np.abs(unit) < np.finfo(float).tiny)):
        raise OverflowError("unresolved mixed-scale factor")
    d, u = np.linalg.eigh(unit)
    if np.min(d) <= 0:
        raise ValueError("not positive definite")
    return u, d, exponent


def _products(a, b, exponent=0):
    """Restore only the final eigenproducts, never either individual spectrum."""
    x, i = np.frexp(a)
    y, j = np.frexp(b)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(np.outer(x, y), np.add.outer(i, j) + exponent)


_rationals = np.frompyfunc(Fraction, 1, 1)


def _whiten(a, g, *, solve=False):
    """Exact LDL^T forward elimination: overwrite g with L^-1 g, return D."""
    # eigh uses the lower triangle. Use the same symmetric input here.
    t = _rationals(np.tril(a) + np.tril(a, -1).T)
    for k in range(len(t)):
        if t[k,k] <= 0:
            raise OverflowError("uncertifiable positive definite factor")
        if k+1 < len(t) and any(t[k+1:, k]):
            c = t[k+1:, k:k+1] / t[k,k]
            t[k+1:, k+1:] -= c * t[k, k+1:]
            g[k+1:] -= c * g[k]
    if solve:
        # The upper triangle still holds D L^T. Solve against every RHS.
        for k in reversed(range(len(t))):
            g[k] = (g[k] - t[k,k+1:] @ g[k+1:]) / t[k,k]
    return t.diagonal()


def _solve_factors(a, b, g):
    h = _rationals(g)
    _whiten(a, h, solve=True)
    _whiten(b, h.T, solve=True)
    return h


def _blocks(a):
    """Connected components of the symmetric factor used by eigh and LDL."""
    edges = np.tril(a, -1) != 0
    edges = edges | edges.T
    labels = np.full(len(a), -1, dtype=int)
    for i in range(len(a)):
        if labels[i] >= 0:
            continue
        labels[i] = i
        pending = [i]
        while pending:
            neighbors = np.flatnonzero(edges[pending.pop()] & (labels < 0))
            labels[neighbors] = i
            pending.extend(neighbors)
    return labels


def _positive(w):
    if not np.isfinite(w).all() or w.min() <= 0:
        raise OverflowError("metric eigenvalues outside binary64; supply finite bounds")
    return w


def _weighted(x, scale, w, multiply=False):
    """Return y,k with y*2**k = scale*x times (or divided by) w.

    Postpone the common exponent until after the orthogonal reconstruction.
    """
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        t = x*w if multiply else x/w
        y = t*scale if scale != 1 else t
    peak = float(np.max(np.abs(y)))
    tiny = np.finfo(float).tiny
    if 1e-140 < peak < 1e140 and not np.any(
            (x != 0) & ((np.abs(t) < tiny) | (np.abs(y) < tiny))):
        return y, 0
    if not np.any(x):
        return np.zeros_like(x), 0
    a, i = np.frexp(x)
    b, j = np.frexp(w)
    c, l = math.frexp(scale)
    e = (i+j if multiply else i-j)+l
    k = int(e[x != 0].max())
    with np.errstate(under="ignore"):
        y = np.ldexp((a*b if multiply else a/b)*c, e-k)
    if np.any((np.abs(y) < tiny) & (x != 0)):
        raise OverflowError("unresolved mixed-scale spectral coordinates")
    return y, k


def _restore(y, k, nonzero):
    with np.errstate(over="ignore", under="ignore"):
        if y.dtype.kind == "O":
            out = np.asarray(y * Fraction(2)**k, dtype=float)
        else:
            out = np.ldexp(y,k) if k else y
    if (not np.isfinite(out).all() or (nonzero and not np.any(out))
            or np.any((y != 0) & (out == 0))):
        raise OverflowError("metric action outside binary64")
    return out


class KroneckerMetric(IdentityMetric):
    """Fixed SPD action X -> A X B.

    Factor entries (including integers and Fractions) must be exactly
    representable in IEEE-754 binary64. Lossy conversion raises ValueError
    before the numerical basis and exact certificate are constructed.
    """
    def __init__(self, A, B):
        self._A, self._B = _factor(A), _factor(B)
        self._coupled = any(np.any(np.tril(f, -1)) for f in (self._A, self._B))
        self.u, a, i = _basis(self._A)
        self.v, b, j = _basis(self._B)
        # Public binary64 display weights can be subnormal. Never feed their
        # quantization back into the operator. Split off an even exponent so
        # the dual square root carries precisely half of it.
        self._power = 2*((i+j)//2)
        self._weights = _positive(_products(a, b, i+j-self._power))
        if self._weights.min() < np.finfo(float).tiny:
            raise OverflowError("unresolved relative Kronecker spectrum")
        self.weights = _positive(_products(a, b, i+j))
        self._roots = np.sqrt(self._weights)
        self.roots = np.ldexp(self._roots, self._power//2)
        self._scalar = bool(self._weights.max() == self._weights.min())

    def dual_leq(self, g, bound2):
        bound2 = _threshold(bound2)
        g = _sample(g, self.weights.shape)
        if type(self) is not KroneckerMetric and type(self).dual_leq is KroneckerMetric.dual_leq:
            return BaseMetric.dual_leq(self, g, bound2)
        # Coordinate Cauchy bound rejects large gradients cheaply. For a
        # possible exit certify the original factors, not rounded eigenvectors.
        peak = (Fraction(max(abs(int(x)) for x in g.flat)) if g.dtype.kind in "iu"
                else Fraction(float(np.max(np.abs(g)))))
        diag = Fraction(float(self._A.diagonal().max())) * Fraction(float(self._B.diagonal().max()))
        if peak**2 > bound2 * diag:
            return False
        return self._energy(g) <= bound2

    def _energy(self, g):
        h = _rationals(g)
        a, b = _whiten(self._A, h), _whiten(self._B, h.T)
        return (h*h / np.outer(a,b)).sum()

    def _exact_inverse(self, g):
        if not self._coupled:
            return _rationals(g) / np.outer(_rationals(self._A.diagonal()),
                                            _rationals(self._B.diagonal()))
        return _solve_factors(self._A, self._B, g)

    @cached_property
    def _factor_blocks(self):
        return _blocks(self._A), _blocks(self._B)

    def _proposal_inverse(self, g):
        """Solve only active connected blocks, preserving structural zeros."""
        if not self._coupled or np.all(g):
            return self._exact_inverse(g)
        rows, cols = self._factor_blocks
        i, j = np.nonzero(g)
        active = set(zip(rows[i], cols[j]))
        if len(active) == len(set(rows))*len(set(cols)):
            return self._exact_inverse(g)
        out = np.full(g.shape, Fraction(), dtype=object)
        for u, v in active:
            r, c = np.flatnonzero(rows == u), np.flatnonzero(cols == v)
            block = np.ix_(r, c)
            out[block] = _solve_factors(self._A[np.ix_(r, r)], self._B[np.ix_(c, c)], g[block])
        return out

    def contracts(self, g, base, tol=Fraction(19, 20)):
        tol = _threshold(tol)
        g = _sample(g, self.weights.shape)
        base = _sample(base, g.shape)
        if type(self) is not KroneckerMetric and type(self).contracts is KroneckerMetric.contracts:
            return BaseMetric.contracts(self, g, base, tol)
        return self._energy(g) <= tol**2*self._energy(base)

    def _coordinates(self, g):
        g = matrix(g)
        if g.shape != self.weights.shape:
            raise ValueError("shape mismatch")
        if self._scalar:
            return g, 1., False
        if hasattr(self, "ref") and np.array_equal(g,self.ref):
            return self.s_unit, self.scale, True
        a = float(np.max(abs(g)))
        scale = math.ldexp(1., math.frexp(a)[1]-1) if a > 1e140 or 0 < a < 1e-140 else 1.
        with np.errstate(under="ignore"):
            t = g/scale if scale != 1 else g
        if np.any((np.abs(t) < np.finfo(float).tiny) & (g != 0)):
            raise OverflowError("unresolved mixed-scale basis input")
        return self.u.T @ t @ self.v, scale, False

    def _dual_norm(self, coords, measure):
        x, scale, diagonal = coords
        roots = self._roots.diagonal() if diagonal else self._roots
        y, k = _weighted(x, scale, roots)
        k -= self._power//2
        length = measure(y)
        v = math.ldexp(length, k)
        if measure is _schedule_norm and v < np.finfo(float).tiny and length:
            return Fraction(length)*Fraction(2)**k
        if not math.isfinite(v) or (not v and np.any(x)):
            raise OverflowError("dual norm outside binary64")
        return v

    def _action(self, coords, power):
        x, scale, diagonal = coords
        w = self._weights.diagonal() if diagonal else self._weights
        y, k = _weighted(x, scale, w, power == 1)
        k += power*self._power
        if self._scalar:
            z = y
        elif diagonal:
            n = len(y)
            z = (self.u[:,:n]*y) @ self.v[:,:n].T
        else:
            z = self.u @ y @ self.v.T
        if not np.isfinite(z).all() or (np.any(x) and not np.any(z)):
            raise OverflowError("unresolved metric action")
        return Scaled(z, k)

    def inverse(self, g):
        return _restore(*self._action(self._coordinates(g), -1), np.any(g))

    def inner(self, g, h):
        """Symmetrize the two numerical actions before final scalar rounding."""
        # Both built-ins share this implementation. A subclass that only
        # inherits it needs public dispatch; an explicit super() needs this chart.
        if (type(self) not in (KroneckerMetric, DampedPolarMetric)
                and type(self).inner is KroneckerMetric.inner):
            return BaseMetric.inner(self, g, h)
        g, h = matrix(g), matrix(h)
        a = dot(self._action(self._coordinates(h), -1), g)
        if np.array_equal(g, h):
            return a
        b = dot(self._action(self._coordinates(g), -1), h)
        return (Fraction(a) + Fraction(b))/2

    def apply(self, g):
        return _restore(*self._action(self._coordinates(g), 1), np.any(g))

    def norm(self, g):
        return self._dual_norm(self._coordinates(g), norm)

    def prepare(self, g):
        if type(self) not in (KroneckerMetric, DampedPolarMetric):
            return super().prepare(g)
        length, action = self._prepare_scaled(g)
        return length, lambda: _restore(*action(), np.any(g))

    def _prepare_scaled(self, g):
        if type(self) not in (KroneckerMetric, DampedPolarMetric):
            length, action = self.prepare(g)
            return length, lambda: Scaled(action(), 0)
        coords = self._coordinates(g)
        return self._dual_norm(coords, _schedule_norm), lambda: self._action(coords,-1)


def _svd(g, full):
    a = float(np.max(abs(g))) or 1.
    with np.errstate(under="ignore"):
        unit = g/a
    if np.any((unit == 0) & (g != 0)):
        raise OverflowError("unresolved mixed-scale SVD input")
    u, s, vt = np.linalg.svd(unit, full_matrices=full)
    return u, s, vt.T, a


def _polar_scaled(g, mode, h=1., L=1.):
    g = matrix(g)
    u,s,v,a = _svd(g,False)
    keep = s > s[0]*(max(g.shape)*np.finfo(float).eps)
    p = u[:,keep] @ v[:,keep].T
    if mode == "fixed":
        return Scaled(p, 0)
    factor = {"spectral":lambda:s[0], "nuclear":lambda:s.sum(),
              "fro":lambda:np.linalg.norm(s)}[mode]()
    mantissa, exponent = math.frexp(a)
    # A common positive multiplier preserves the ordering of magnitudes.
    # Before packing, prove that EVERY live entry stays normal in both
    # products (mantissa <= 1) and in the requested displacement. Leave a
    # binade of slack for rounding. Otherwise keep the exact product of
    # the computed binary64 operands through the half-unit test.
    least = float(np.min(np.abs(p), where=p != 0, initial=1.))
    scale = Fraction(float(factor))*Fraction(mantissa)
    lower = Fraction(least)*scale
    safe = 2*float(np.finfo(float).tiny)
    if lower < safe or lower*Fraction(h)*Fraction(2)**exponent < Fraction(safe)*Fraction(L):
        return Scaled(_rationals(p)*scale, exponent)
    return Scaled((p*factor)*mantissa, exponent)


def polar_step(g, mode):
    return _restore(*_polar_scaled(g, mode), np.any(g))


def polar(g):
    return polar_step(g,"fixed")


def _frozen(a):
    # A read-only view over immutable storage; setflags cannot unfreeze it.
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class DampedPolarMetric(KroneckerMetric):
    """One scaled SVD. Normalize whole operator eigenvalues before clipping."""
    _fields = frozenset(("ref", "u", "v", "s_unit", "scale", "weights", "roots",
                         "_power", "_weights", "_roots", "_scalar"))

    def __setattr__(self, name, value):
        if name in self._fields and name in vars(self):
            raise AttributeError("construct a new frozen spectral chart")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in self._fields:
            raise AttributeError("construct a new frozen spectral chart")
        super().__delattr__(name)

    def __init__(self, g, delta=1e-6, mu=None, Lambda=None, normalize=False, left=False):
        self.ref = _frozen(matrix(g, keep_integer=True))
        d = math.sqrt(real(delta, positive=True))
        lo = 0. if mu is None else real(mu, positive=True)
        hi = math.inf if Lambda is None else real(Lambda, positive=True)
        if lo > hi:
            raise ValueError("invalid spectral bounds")
        normalize, left = flag(normalize), flag(left)
        u, s, v, self.scale = _svd(matrix(self.ref),True)
        self.u, self.s_unit, self.v = map(_frozen, (u, s, v))
        r,c = self.ref.shape
        # sqrt(hypot(s_i,d)) fits even when s_i itself exceeds maxfloat.
        # Use a common scale for large singular values, d for null directions.
        a = self.scale
        s = self.s_unit
        roots = np.full(max(r,c), math.sqrt(d))
        with np.errstate(over="ignore", under="ignore"):
            if a >= d:
                rad = np.sqrt(np.hypot(s,d/a))*math.sqrt(a)
                roots[:len(s)] = np.maximum(rad,math.sqrt(d))
            else:
                roots[:len(s)] = np.sqrt(np.hypot(s*(a/d),1.))*math.sqrt(d)
            # Equal singular spaces must have a single weight profile, even
            # when the SVD splits a repeated root by a few rounding units.
            for i in range(1, len(roots)):
                if abs(roots[i-1]-roots[i]) <= 8*np.finfo(float).eps*roots[i-1]:
                    roots[i] = roots[i-1]
            if normalize:
                roots /= roots[0]
            w = (np.broadcast_to(roots[:r,None]**2,(r,c)) if left else
                 _products(roots[:r],roots[:c]))
            self.weights = _frozen(_positive(np.clip(w,lo,hi)))
        self._power = 0
        self._weights = self.weights
        self._roots = self.roots = _frozen(np.sqrt(self.weights))
        self._scalar = bool(self.weights.max() == self.weights.min())

    @cached_property
    def _factor_blocks(self):
        # Every projector is a polynomial in its exact Gram matrix.
        # Constant weight profiles make the corresponding basis immaterial.
        # Clearing a common dyadic scale preserves every exact Gram zero.
        a, _ = _integer(self.ref)
        rows = (np.arange(len(a)) if np.all(self.weights == self.weights[:1])
                else _blocks(a @ a.T))
        cols = (np.arange(len(a.T)) if np.all(self.weights == self.weights[:, :1])
                else _blocks(a.T @ a))
        return rows, cols

    def _coupled_entries(self, g, suspect):
        """Remove only proved scalar actions and inactive Gram blocks."""
        # Empty reference axes lie in the null singular spaces. A flat
        # null weight profile acts by scalar division across that axis,
        # even when the new sample has acquired nonzero entries there.
        rows = self.ref.any(axis=1)
        cols = self.ref.any(axis=0)
        if not np.all(self.weights[-1] == self.weights[-1, -1]):
            rows |= g.any(axis=1)
        if not np.all(self.weights[:, -1] == self.weights[-1, -1]):
            cols |= g.any(axis=0)
        live = rows[:, None] & cols[None, :]
        check = suspect & live & (g == 0)
        if check.any():
            rows, cols = self._factor_blocks
            active = np.zeros(g.shape, dtype=bool)
            i, j = np.nonzero(g)
            active[rows[i], cols[j]] = True
            i, j = np.nonzero(check)
            live[i, j] = active[rows[i], cols[j]]
        return live

    @cached_property
    def _inverse_error(self):
        """Absolute error per unit Frobenius input, in inverse-weight units."""
        low, high = map(Fraction, (float(self.weights.min()), float(self.weights.max())))
        kappa = high/low
        eps = Fraction(1, 2**52)
        if self._scalar:
            return 256*eps/low
        r, m = sorted(self.ref.shape)
        # Standard dot-product bound gamma_n <= n*eps (eps=2u_round).
        # A basis multiplication costs at most gamma_n*||Q||_F times
        # the input norm. Include four products, weighting and scaling.
        rounding = max(256, 32*m*math.isqrt(4*m))*kappa*eps
        if rounding >= 1:
            return rounding/low

        # A well-conditioned metric need not have well-separated singular
        # spaces. Bound the observed SVD backward error as well. Rounding
        # Q to its orthogonal polar factor costs <= ||Q'Q-I||_F. Allow
        # n^2*eps for that product and slack for all norm reductions.
        def defect(q):
            n = len(q)
            return 2*Fraction(float(np.linalg.norm(q.T @ q-np.eye(n)))) + 2*n*n*eps

        with np.errstate(under="ignore"):
            eta = defect(self.u)+defect(self.v)
            s = self.s_unit
            residual = self.ref.astype(float)/self.scale-(self.u[:, :r]*s) @ self.v[:, :r].T
            # E bounds ||A/scale - U_polar diag(s) V_polar'||_F.
            E = (2*Fraction(float(np.linalg.norm(residual))) +
                 (2*eta + 8*r*r*eps)*Fraction(float(s[0])))
        if eta >= Fraction(1, 8):
            return 2/low

        # On the symmetric dilation, changing one basis at a time is a
        # spectral function with the same inverse weights at ordered +/-s.
        # Between eigenvectors i,j its change is their overlap times the
        # weight difference. The overlap times the spectral gap is an
        # entry of the dilation residual (Frobenius norm <= sqrt(2)*E).
        # Weyl loses <= E of gap. Adjacent slopes bound every secant;
        # equal weight profiles need no gap, including the null space.
        values = [Fraction(float(x)) for x in s]+[Fraction(0)]*(m-r)
        # Both *orthogonal* inverse operators are between I/high and
        # I/low in Loewner order, irrespective of how a cluster rotates.
        # Their difference has norm at most 1/low-1/high. Numerical
        # nonorthogonality, reference reconstruction and rounding are
        # separate costs, outside the intersection of the two bounds.
        spread = 1-low/high
        drift = Fraction()
        for w in (self.weights, self.weights.T):
            jumps = np.max(w[:-1]-w[1:], axis=1)
            slope = Fraction()
            for i in np.flatnonzero(jumps):
                gap = values[i]-values[i+1]
                if gap <= 2*E:
                    drift = spread
                    break
                slope = max(slope, Fraction(float(jumps[i]))/low/gap)
            drift += 4*E*slope
        # At the reference, the fast action reconstructs directly from s
        # instead of projecting g. Also allow for that input perturbation.
        return (rounding + 4*eta + min(drift, spread) + 2*E/values[0])/low

    @cached_property
    def _certificate(self):
        return Certificate(self)

    def _exact_inverse(self, g):
        if self._scalar:
            return _rationals(g) / Fraction(float(self.weights.flat[0]))
        # Do not require rational roots in a disjoint active subspace
        # when the entire input lies on scalar null axes.
        if not (self._coupled_entries(g, g != 0) & (g != 0)).any():
            return _rationals(g) / Fraction(float(self.weights[-1, -1]))
        return self._certificate.inverse(g)

    def dual_leq(self, g, bound2):
        """Certify the computed chart without rounding its inverse square root."""
        bound2 = _threshold(bound2)
        g = _sample(g, self.weights.shape)
        if type(self) is not DampedPolarMetric and type(self).dual_leq is DampedPolarMetric.dual_leq:
            return BaseMetric.dual_leq(self, g, bound2)
        total = _squared(g)
        if total <= bound2 * Fraction(float(self.weights.min())):
            return True
        if total > bound2 * Fraction(float(self.weights.max())):
            return False
        return compare(self, [(1, g)], bound2)

    def contracts(self, g, base, tol=Fraction(19, 20)):
        tol = _threshold(tol)
        g = _sample(g, self.weights.shape)
        base = _sample(base, g.shape)
        if type(self) is not DampedPolarMetric and type(self).contracts is DampedPolarMetric.contracts:
            return BaseMetric.contracts(self, g, base, tol)
        num, den = tol.as_integer_ratio()
        # Cheap rigorous enclosures before refining either projection.
        low, high = map(Fraction, (float(self.weights.min()), float(self.weights.max())))
        end, start = den**2*_squared(g), num**2*_squared(base)
        if end*high <= start*low:
            return True
        if end*low > start*high:
            return False
        if end == start:
            # Exact proportional ties need no root separation.
            h, b = _rationals(g)*den, _rationals(base)*num
            if np.array_equal(h, b) or np.array_equal(h, -b):
                return True
        return compare(self, [(den**2, g), (-num**2, base)], 0)
