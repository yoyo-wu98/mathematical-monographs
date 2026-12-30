"""Row-major, two-site operators. A metric bond is not an inverse bond."""
import math
import numpy as np


def _array(x):
    x = np.asarray(x)
    if x.ndim != 2 or not min(x.shape) or np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError("expected a finite real matrix")
    return x.astype(np.float64, copy=False)


def _inputs(terms, g):
    g = _array(g)
    m, n = g.shape
    pairs = tuple((_array(a), _array(b)) for a, b in terms)
    if not pairs or any(a.shape != (m, m) or b.shape != (n, n) for a, b in pairs):
        raise ValueError("inconsistent or empty factor list")
    return pairs, g


def apply(terms, g):
    """Apply a metric (or explicitly supplied inverse factors), any bond."""
    pairs, g = _inputs(terms, g)
    return sum(a @ g @ b.T for a, b in pairs)


def _balance(a,b):
    # Shift a power of two between factors, preserving their Kronecker product.
    if not a.any() or not b.any():
        return a,b
    shift = (math.frexp(float(abs(b).max()))[1]-math.frexp(float(abs(a).max()))[1])//2
    if abs(shift)<32:
        return a,b
    with np.errstate(over="raise",under="raise"):
        return np.ldexp(a,shift),np.ldexp(b,-shift)


def _hermitian(x):
    return .5*x + .5*x.conj().T


def _whitener(a):
    if _sector(a) != 1:
        raise ValueError("anchor must be symmetric")
    w, u = np.linalg.eigh(_hermitian(a))
    if w.min() <= 0:
        raise ValueError("anchor must be positive definite")
    from .normal import small_spectrum
    if small_spectrum(w) and np.any(a != np.diag(np.diag(a))):
        raise ValueError("unresolved anchor eigenspace")
    return u / np.sqrt(w)


def denominator(x, y, skew=False):
    return 1 + (-1 if skew else 1) * x[:, None] * y[None, :]


def _sector(a):
    scale = np.max(np.abs(a))
    if scale == 0:
        return 0
    z = a / scale
    signs = [e for e in (1, -1) if np.max(np.abs(z.T - e*z)) <= 1e-11]
    if len(signs) != 1:
        raise ValueError("ambiguous transpose sector")
    return signs[0]


def factorize(terms):
    """Cache the congruence once per refresh; do not build the joint pencil."""
    pairs = tuple((_array(a), _array(b)) for a, b in terms)
    if len(pairs) not in (1, 2):
        raise ValueError("direct solve supports one or two channels")
    a, b = pairs[0]
    if any(c.shape != (len(a),)*2 or d.shape != (len(b),)*2 for c,d in pairs):
        raise ValueError("inconsistent factors")
    a, b = _balance(a,b)
    u, v = _whitener(a), _whitener(b)
    den = np.ones((1,1))
    if len(pairs) == 2 and all(t.any() for t in pairs[1]):
        c, d = _balance(*pairs[1])
        sign = _sector(c)
        if sign != _sector(d):
            raise ValueError("mixed sectors")
        skew = sign == -1
        h = 1j if skew else 1.
        x, q = np.linalg.eigh(_hermitian(h * (u.T @ c @ u)))
        y, r = np.linalg.eigh(_hermitian(h * (v.T @ d @ v)))
        u, v = u @ q, v @ r
        den = denominator(x, y, skew)
        if den.min() <= 0:
            raise ValueError("nonpositive metric")
    if not all(np.isfinite(t).all() for t in (u,v,den)):
        raise ValueError("nonfinite factorization")
    return u, v, den


def cached(factors, g):
    u, v, den = factors
    g = _array(g)
    if g.shape != (len(u),len(v)):
        raise ValueError("shape mismatch")
    # Normalize the RHS before either multiplication; avoid premature
    # underflow even if the common anchor scale is extreme.
    exponent = math.frexp(float(abs(g).max()))[1]
    with np.errstate(over="raise",invalid="raise"):
        rhs = np.ldexp(g,-exponent)
        x = u @ ((u.conj().T @ rhs @ v.conj()) / den) @ v.T
        x = np.ldexp(x.real,exponent)
    if g.any() and not x.any():
        raise FloatingPointError("unrepresentable solution")
    if not np.isfinite(x).all():
        raise FloatingPointError("nonfinite solution")
    return x.real.copy()


def solve(terms, g):
    """Solve a positive real one- or two-product pencil in row order."""
    return cached(factorize(terms), g)


def pack(a, mode="int8"):
    """One signed int16 binary exponent per matrix plus signed payload."""
    a = _array(a)
    if mode not in ("int8", "fp16"):
        raise ValueError("mode must be int8 or fp16")
    e = np.int16(math.frexp(float(abs(a).max()))[1])
    block = np.ldexp(a, -int(e))
    q = (np.rint(127*block).astype(np.int8) if mode == "int8"
         else block.astype(np.float16))
    return q, e


def unpack(block):
    q, e = block
    return np.ldexp(q.astype(float) / (127 if q.dtype == np.int8 else 1), int(e))
