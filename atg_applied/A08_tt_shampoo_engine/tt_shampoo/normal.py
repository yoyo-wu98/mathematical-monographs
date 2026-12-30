"""Scale-invariant normalizations for finite score histories and updates."""
import numpy as np
from fractions import Fraction


def unit(x, size):
    peak = np.max(np.abs(x))
    if not np.isfinite(peak):
        raise ValueError("nonfinite norm input")
    if not peak:
        return np.zeros_like(x)
    x = x / peak
    return x * (np.sqrt(size) / np.linalg.norm(x))


# Below this scale, squaring and then rotating back can amplify a single
# rounding error by two inverse marginal factors. Test BEFORE either use.
RESOLUTION = np.sqrt(np.finfo(float).eps)


def small_spectrum(values):
    return values[0] <= RESOLUTION*values[-1]


def tiny_ridge(ridge, dimension):
    # On a normalized product the upper endpoint includes the ridge too.
    return small_spectrum((ridge,dimension+ridge))


def unresolved(values, ridge, rows):
    if values[0] < (1-1e-7)*ridge or not np.isfinite(values).all():
        return True
    # If each column has at most one occupied coordinate the Gram is
    # structurally diagonal: there is no cancellation or mixed null basis.
    return (small_spectrum(values) and
            np.any(np.count_nonzero(rows,axis=1)>1))


def _integers(g):
    """One exact dyadic scale for an entire array of binary floats."""
    pairs = [float(x).as_integer_ratio() for x in g.flat]
    scale = max(b for _,b in pairs)
    return np.array([a*(scale//b) for a,b in pairs],dtype=object).reshape(g.shape)


def scalar_products(g):
    """Prove scalar left AND right Grams, without a tolerance-based tie."""
    h = _integers(g)
    for x in (h,h.transpose(0,2,1)):
        gram = (x @ x.transpose(0,2,1)).sum(0)
        if not np.array_equal(gram,gram[0,0]*np.eye(len(gram),dtype=object)):
            return False
    return True


def common_score(g):
    """Exact proportionality, including signed copies and zero slots."""
    k,i,j = np.unravel_index(np.argmax(abs(g)),g.shape)
    if not g[k,i,j]:
        return None
    h = _integers(g)
    if not np.array_equal(h*h[k,i,j],h[:,i,j,None,None]*h[k]):
        return None
    rank_one = np.array_equal(h[k]*h[k,i,j],h[k,:,j,None]*h[k,i,:])
    return g[k],rank_one


def align_repeats(g):
    """Only for unresolved Grams. Rotate a proven common score by its SVD.

    Determine null multiplicity over the original dyadics. Retain every
    nonzero mode or reject; never zero a singular value based on scale.
    """
    common = common_score(g)
    if common is None:
        raise ArithmeticError("unresolved marginal subspace")
    x,one = common
    aligned = np.zeros_like(x)
    if one:
        aligned[0,0] = 1.
        return aligned
    if max(x.shape)>64:
        raise ArithmeticError("marginal rank recovery width exceeded")
    basis = {}
    for row in _integers(x):
        v = [Fraction(a) for a in row]
        for i in range(len(v)):
            if v[i]:
                if i not in basis:
                    basis[i] = [a/v[i] for a in v]
                    break
                v = [a-v[i]*b for a,b in zip(v,basis[i])]
    rank = len(basis)
    s = np.linalg.svd(x/abs(x).max(),compute_uv=False)
    if s[rank-1] <= RESOLUTION*s[0] or np.any(s[rank:] > RESOLUTION*s[0]):
        raise ArithmeticError("unresolved singular subspace")
    np.fill_diagonal(aligned,np.pad(s[:rank],(0,len(s)-rank)))
    return aligned


def rational(a):
    return np.array([Fraction(float(x)) for x in a.flat],dtype=object).reshape(a.shape)


def encode_rhs(rhs):
    # Hex avoids decimal digit limits and pickle LONG4 on long recurrences.
    return b" ".join(f"{x.numerator:x}/{x.denominator:x}".encode("ascii") for x in rhs.flat)


def decode_rhs(payload, shape):
    def entry(token):
        num, den = token.split(b"/")
        return Fraction(int(num,16),int(den,16))
    return np.array([entry(x) for x in payload.split()],dtype=object).reshape(shape)


def accumulate(previous, gradient, momentum):
    # Hyperparameters use shortest decimal semantics (.9 means 9/10).
    # Scores, in contrast, are exactly the dyadics supplied by the user.
    rhs = rational(gradient)
    if previous is not None and momentum:
        rhs += Fraction(str(momentum))*decode_rhs(previous,gradient.shape)
    return rhs


def product_action(reference, gradient, ridge):
    """Exact rank-one anchor inverse on a new RHS; round only at output."""
    i,j = np.unravel_index(np.argmax(abs(reference)),reference.shape)
    def inverse(x,axis):
        # (lambda I + d uu'/||u||^2)^-1 via two orthogonal projectors.
        u = _integers(axis)
        d = len(u)
        lam = Fraction(float(ridge))
        c = d/((d+lam)*(u@u))
        return (x-u[:,None]*(c*(u@x)))/lam
    rhs = gradient if gradient.dtype==object else rational(gradient)
    out = inverse(inverse(rhs,reference[:,j]).T,reference[i]).T.astype(float)
    if not np.isfinite(out).all() or (rhs.any() and abs(out).max()<np.finfo(float).tiny):
        raise FloatingPointError("unrepresentable rank-one action")
    return out
