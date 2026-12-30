"""CPU rank dispatch and independent cast-input checks (no spectral floor)."""
import math
import sys
from numbers import Real
from collections.abc import Mapping, Sequence
from functools import wraps
from fractions import Fraction

import mpmath
import torch

TINY = torch.finfo(torch.float64).tiny


def _fixed_precision(fn):
    # Make the context per call (including concurrent and nested calls).
    @wraps(fn)
    def run(*args, **kwargs):
        with torch.autocast("cpu", enabled=False):
            return fn(*args, **kwargs)
    return run


def dense_cpu(t):
    # No sizes, scalar operations, or raw storage views before this gate.
    return (isinstance(t, torch.Tensor) and not t.is_nested and not t.is_quantized
            and t.layout == torch.strided and t.device.type == "cpu")


def floating(t):
    return dense_cpu(t) and t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def flags(*values):
    if any(type(v) is not bool for v in values):
        raise ValueError("expected boolean policy")


def sequence(values):
    """Freeze positional inputs; never infer order from a generic iterable."""
    if isinstance(values, (Mapping, str, bytes, bytearray, memoryview)):
        raise ValueError("expected an ordered sequence")
    if isinstance(values, torch.Tensor):
        if not dense_cpu(values) or values.ndim != 1:
            raise ValueError("expected dense CPU vector")
    elif not isinstance(values, (Sequence, torch.nn.ModuleList)):
        # NumPy is optional; do not convert an iterator or promote mixed entries.
        ndarray = getattr(sys.modules.get("numpy"), "ndarray", ())
        if not isinstance(values, ndarray) or values.ndim != 1:
            raise ValueError("expected an ordered sequence")
    return tuple(values)


def real_tensor(t, ndim):
    return (dense_cpu(t) and t.ndim == ndim and t.dtype != torch.bool
            and not t.is_complex())


def scalar(value, *, positive=False):
    """Freeze a scalar before any arithmetic, comparisons or metadata capture."""
    if isinstance(value, torch.Tensor):
        if not real_tensor(value, 0):
            raise ValueError("expected a real CPU scalar")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("invalid real scalar")
    try:
        v = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid real scalar") from exc
    # Zero selects inactive heads / a distinct ball problem. One can
    # switch off the original Gram in a shrinkage mixture. Never round
    # a different source onto either distinguished endpoint.
    if v == 0. and value != 0:
        raise ValueError("nonzero scalar lost in FP64 conversion")
    if v == 1. and value != 1:
        raise ValueError("scalar rounded to unit endpoint")
    if not math.isfinite(v) or (positive and v <= 0.):
        raise ValueError("scalar outside range")
    return v


def binary64(value, label, *, preserve_positive=False):
    """One conversion at a public boundary, never inf or an accidental zero."""
    if abs(value) > sys.float_info.max:
        raise ValueError(label+" exceeds FP64")
    v = float(value)
    if not math.isfinite(v) or (preserve_positive and value and not v):
        raise ValueError("unresolved "+label+" range")
    return v


def sqrt_fraction(square):
    if not square:
        return 0.
    if square < 0:
        raise ValueError("negative square")
    e = (square.numerator.bit_length()-square.denominator.bit_length())//2
    return math.ldexp(math.sqrt(float(square * Fraction(2)**(-2*e))), e)


def midpoint(a):
    """Preserve both signs of equal zeros. Halve before adding only near overflow."""
    if torch.equal(a, a.T):
        return a
    large = a.abs() > torch.finfo(a.dtype).max/2
    mean = torch.where(large | large.T, a*.5 + a.T*.5, (a+a.T)*.5)
    return torch.where(a == a.T, a, mean)


def rounded_entry(v, dt):
    """Single rational-to-binary conversion, including FP32 midpoint ties."""
    if not v:
        return 0.
    if abs(v) > torch.finfo(dt).max:
        raise ValueError("entry exceeds output range")
    if dt == torch.float64:
        return float(v)
    e = abs(v.numerator).bit_length()-v.denominator.bit_length()
    e -= int(abs(v) < Fraction(2)**e)
    step = Fraction(2)**max(-149,e-23)
    return float(round(v/step)*step)


def shrink(x, lam, *, dtype=None):
    """Round (1-lam) H + lam mean(H) I once, from original binary entries."""
    lam = Fraction(scalar(lam))
    if not 0 <= lam <= 1:
        raise ValueError("invalid shrinkage")
    dt = dtype or x.dtype
    d = list(map(Fraction, x.diagonal().tolist()))
    mean = sum(d)/len(d)
    if dt == torch.float64:
        diag = [float((1-lam)*v+lam*mean) for v in d]
    else:
        diag = [rounded_entry((1-lam)*v+lam*mean, dt) for v in d]
    if not lam:
        out = x.to(dtype=dt, copy=True)
    elif dt == x.dtype and Fraction(float(1-lam)) == 1-lam:
        # Exact multiplier and no cast: the hardware product is one RNE.
        out = x*float(1-lam)
    else:
        out = torch.zeros_like(x, dtype=dt)
        for i in range(1, len(x)):
            row = [rounded_entry((1-lam)*Fraction(v), dt) for v in x[i,:i].tolist()]
            out[i,:i] = out.new_tensor(row)
            out[:i,i] = out[i,:i]
    out.diagonal().copy_(out.new_tensor(diag))
    if mean > 0 and not out.diagonal().any():
        raise ValueError("positive shrink trace lost to rounding")
    return out


def weight_gram(w, lam):
    """Return a single rounded Gram and its original-W perturbation verdict.

    Lift W to a shared integer lattice. Both terms use the SAME denominator
    m*n*den(lam)*2**(2*shift). The maximum absolute error row sum bounds
    spectral error; dividing by the exact ridge bounds the relative error in
    EVERY quadratic form (including the returned map and the GL minimum).
    """
    lam = Fraction(scalar(lam, positive=True))
    if (lam > 1 or w.ndim != 2 or not min(w.shape) or not w.is_floating_point()
            or w.device.type != "cpu" or not torch.isfinite(w).all() or not w.any()):
        raise ValueError("invalid weights or shrinkage")
    m,n = w.shape
    if m*n*n > 4_000_000:
        # The former relative-error test is impossible at this size:
        # n*(m+n+8) > 4e6**(2/3). This route is diagnostic only.
        e = math.frexp(float(w.abs().max()))[1]
        z = w.double()/math.ldexp(1., e-1)
        b = midpoint((z.T @ z)/m)
        h = b*float(1-lam)
        diag = list(map(Fraction, b.diagonal().tolist()))
        mean = sum(diag)/len(diag)
        h.diagonal().copy_(b.new_tensor([float(v+lam*(mean-v)) for v in diag]))
        gram = h
        for _ in range(2):
            gram = gram*math.ldexp(1., e-1)
        if not gram.isfinite().all() or not (gram.diagonal() > 0).all():
            raise ValueError("unresolved implicit Gram range")
        return gram, False
    rows = [[v.as_integer_ratio() for v in row] for row in w.double().tolist()]
    unit = max(d for row in rows for _,d in row)
    cols = list(zip(*[[a*(unit//d) for a,d in row] for row in rows]))
    squares = [sum(a*a for a in col) for col in cols]
    ridge = lam.numerator*sum(squares)
    main = (lam.denominator-lam.numerator)*n
    den = m*n*lam.denominator*unit**2
    err = [Fraction() for _ in cols]
    values = [[0.]*n for _ in cols]
    for i,u in enumerate(cols):
        for j in range(i,n):
            dot = squares[i] if i == j else sum(a*b for a,b in zip(u,cols[j]))
            num = main*dot + (ridge if i == j else 0)
            y = binary64(Fraction(num,den), "implicit Gram")
            values[i][j] = values[j][i] = y
            delta = abs(Fraction(y)*den-num)
            err[i] += delta
            if i != j:
                err[j] += delta
    return torch.tensor(values, dtype=torch.float64), max(err)*10**11 <= ridge


def _mp():
    ctx = mpmath.mp.clone()
    ctx.dps = 90
    return ctx


def _tensor(a):
    return torch.tensor(a.tolist(), dtype=torch.float64)


def diagonal(a):
    return torch.equal(a, torch.diag(a.diagonal()))


def weak(a):
    if len(a) > 128:
        return False  # large matrices use the shifted test below
    if diagonal(a):
        return False
    v = torch.linalg.eigvalsh(a.double()/a.abs().amax().double())
    # Inexpensive small transports can escalate across the entire FP64
    # conditioning guard; larger ambiguous cases can instead abstain.
    return bool(v[0] <= (1.2e-4 if len(a) <= 4 else 1e-9)*v[-1])


def factor_resolved(a, tol):
    """Trust a positive contraction only on its actual precision path.

    Diagonal roots have componentwise relative accuracy. weak() sends small
    dense problems to independent MP contractions, not to an unchecked root.
    For every other width reserve 99% of the tolerance for downstream work.
    """
    if diagonal(a) or weak(a):
        return True
    t = a.double()
    v = torch.linalg.eigvalsh(t/t.abs().amax())
    return bool(v[0] > 0 and torch.finfo(t.dtype).eps*v[-1] < (tol/100)*v[0])


def _exact_root(a, *, psd, require_singular=False):
    """Exact LDL on ambiguous binary PSD inputs; never truncate a tiny pivot.

    Bound the dense rational work. Isolated diagonal coordinates are free of
    cancellation, so large sparse embeddings need only a small active block.
    """
    off = a.clone()
    off.diagonal().zero_()
    ids = off.any(1).nonzero().flatten()
    if len(ids) > 128:
        raise ValueError("unresolved PSD rank: dense exact check too large")
    if (a.diagonal() < 0).any():
        raise ValueError("indefinite Gram")
    out = torch.diag(a.diagonal().sqrt())
    sub = a[ids][:,ids]
    l = torch.zeros_like(sub)
    for j, row, pivot in _ldl_columns(sub):
        l[j,j] = sqrt_fraction(pivot)
        if not l[j,j] > 0:
            raise ValueError("unresolved positive pivot")
        for i in range(j+1,len(row)):
            # Scale the exact rational square before narrowing it.
            square = row[i]*row[i]/pivot
            magnitude = sqrt_fraction(square)
            if square and not magnitude:
                raise ValueError("unresolved PSD factor")
            l[i,j] = -magnitude if row[i] < 0 else magnitude
    out[ids[:,None],ids] = l
    singular = bool((out.diagonal() == 0).any())
    if not torch.isfinite(out).all() or (not psd and singular):
        raise ValueError("unresolved SPD factor or singular Gram")
    if require_singular and not singular:
        raise ValueError("unresolved SPD margin; singularity not established")
    return out


def _singular_root(a):
    return _exact_root(a, psd=True, require_singular=True)


def _ldl_columns(a):
    # Keep the pivot out of the rational column until AFTER the cross
    # contraction. Even a normal, correctly rounded root can lose all digits
    # in Lw.T @ Lx when the ranges are nearly orthogonal.
    h = [list(map(Fraction, row)) for row in a.tolist()]
    cols = []
    for j, row in enumerate(h):
        pivot = row[j]
        if pivot < 0 or (not pivot and any(row[j+1:])):
            raise ValueError("indefinite Gram")
        if pivot:
            cols.append((j, row, pivot))
            for i in range(j+1, len(h)):
                if row[i]:
                    r = row[i]/pivot
                    for k in range(i, len(h)):
                        h[i][k] -= r*row[k]
    return cols


def _exact_fidelity(x, w):
    # Deflate common isolated diagonal coordinates before bounded rational work.
    off = (x != 0) | (w != 0)
    off.diagonal().zero_()
    active = off.any(1)
    ids = active.nonzero().flatten()
    if len(ids) > 128:
        raise ValueError("unresolved shared contraction: dense exact check too large")
    c = _mp()
    def rat(v):
        return c.mpf(v.numerator)/v.denominator
    f = c.fsum(c.sqrt(c.mpf(a)*b) for a,b in
               zip(x.diagonal()[~active].tolist(), w.diagonal()[~active].tolist()))
    if len(ids):
        xs, ws = (_ldl_columns(z[ids][:,ids]) for z in (x,w))
        if xs and ws:
            cross = c.matrix(len(xs), len(ws))
            for i,(j,u,p) in enumerate(xs):
                for k,(l,v,q) in enumerate(ws):
                    dot = sum(u[t]*v[t] for t in range(max(l,j),len(ids)))
                    cross[i,k] = rat(dot)/c.sqrt(rat(p*q))
            f += c.fsum(c.svd(cross, compute_uv=False))
    # A rounded significand with UNBOUNDED exponent, not a rounded F^2.
    m,e = c.frexp(f)
    return Fraction(float(m))*Fraction(2)**int(e)


def psd_value(x, w, lx, lw, coefficient=1.):
    """Weighted fidelity squared in unbounded binary units, including PSD."""
    if not w.any():
        return Fraction()
    # Require a relative conditioning margin for the fast path. Singular,
    # nearly orthogonal or weak cases go back to both original binary Grams.
    def reliable(z):
        if diagonal(z):
            return True
        v = torch.linalg.eigvalsh(z/z.abs().amax())
        return bool(v[0] > 1e-4*v[-1])
    if diagonal(x) and diagonal(w) or not (reliable(x) and reliable(w)):
        f = _exact_fidelity(x, w)
    else:
        ax, aw = float(lx.abs().amax()), float(lw.abs().amax())
        z = (lw/aw).T @ (lx/ax)
        s = float(torch.linalg.svdvals(z).sum())
        if s <= 1e-5*len(x):
            f = _exact_fidelity(x, w)
        else:
            f = Fraction(s)*Fraction(ax)*Fraction(aw)
    if f <= 0:
        raise ValueError("unresolved independent fidelity")
    return Fraction(coefficient)*f*f


def singular_sum(total, terms):
    """Prove the singular branch belongs to the inputs, not a rounded sum."""
    factor = root(total, psd=True)
    if factor.any(0).all():
        raise ValueError("singularity not established")
    exact_sum(total, terms)
    return factor


def exact_sum(total, terms):
    """Require exact binary entry equality in either ambiguous rank branch."""
    if len(terms) == 1 and terms[0][0] == 1.:
        return
    if len(terms)*len(total)**2 > 1_000_000:
        raise ValueError("unresolved aggregate: exact check too large")
    for i, row in enumerate(total.tolist()):
        pieces = [(Fraction(c), gram[i].tolist()) for c, gram in terms]
        for j in range(i,len(row)):
            if sum(c*Fraction(v[j]) for c,v in pieces) != Fraction(row[j]):
                raise ValueError("unresolved aggregate rank: rounded weighted sum")


def check_spd_sum(total, terms):
    """A successful rounded Cholesky alone cannot prove attainment.

    For PSD summands sum c*|H_ij| <= trace(sum c*H). Bound the operator
    error by the tighter Frobenius triangle bound sum c*||H||_F <= trace.
    Reserve rounding slack for the shift and Cholesky. Near the margin
    only an exact match permits using the rounded problem.
    """
    if len(terms) == 1 and terms[0][0] == 1.:
        return
    h = total / total.diagonal().max()
    margin = 8*(len(terms)+1)*torch.finfo(h.dtype).eps*h.trace()/2e-10
    h.diagonal().sub_(margin)
    _, info = torch.linalg.cholesky_ex(h)
    if info.item():
        exact_sum(total, terms)


def _scaled_gram(a):
    """Even binary exponent: scale the Gram by s² and the root by s.

    Apply s twice: s² itself need not be representable. Reversibility
    checks include off-diagonals, not just pivots or a norm.
    """
    peak = float(a.abs().amax())
    if not 0 < peak < math.inf:
        raise ValueError("invalid Gram peak")
    s = math.ldexp(1., (math.frexp(peak)[1]-1)//2)
    if s == 1.:
        return a, s
    h = (a/s)/s
    if not torch.equal((h*s)*s, a):
        raise ValueError("unresolved Gram scaling")
    return h, s


def _restore_factor(l, s):
    out = l if s == 1. else l*s
    if (not torch.isfinite(out).all() or not (out.diagonal() > 0).all()
            or (s != 1. and not torch.equal(out/s, l))):
        raise ValueError("unresolved factor scaling")
    return out


def _shifted_factor(h):
    """One FP64 inertia gate for dense roots and standalone sketches."""
    if (h.diagonal() <= 0).any():
        return None
    # Reserve more than the normwise Cholesky backward error:
    # |E| <= gamma_(n+1) |L| |L|^T, ||E||_2 <= gamma_(n+1) tr(LL^T).
    # Use the trace before shifting, with slack for computing the shift,
    # subtracting it and roundoff in the factor. Never use fidelity as rank.
    # The O(n trace) guard belongs to the precision of this test.
    # A large, healthy FP32 projection can fail even for H near I if
    # the shift is constructed in FP32. Widen exactly before the test.
    test = h.to(torch.float64, copy=True)
    eps = torch.finfo(test.dtype).eps
    margin = 4*(len(test)+1)*eps*test.trace()
    test.diagonal().sub_(margin)
    rest = h.diagonal().double()-test.diagonal()
    if not (rest >= margin/2).all():
        return None
    shifted, info = torch.linalg.cholesky_ex(test, check_errors=False)
    if info.item() or not torch.isfinite(shifted).all() or not (shifted.diagonal() > 0).all():
        return None
    return shifted, rest


def _wide_root(a, psd):
    # Both LAPACK calls must see normal-sized data. A normal *peak*
    # alone says nothing about the size of Schur updates in source units.
    h, s = _scaled_gram(a)
    if _shifted_factor(h) is None:
        # Original binary entries, including isolated diagonal coordinates.
        return _exact_root(a, psd=psd)
    l, info = torch.linalg.cholesky_ex(h)
    if info.item():
        raise ValueError("unresolved unshifted factor")
    return _restore_factor(l, s)


def root(a, *, psd=False):
    """Cholesky or a rank-revealing PSD factor. Escalate before declaring rank."""
    if diagonal(a):
        if (a.diagonal() < 0).any() or (not psd and (a.diagonal() == 0).any()):
            raise ValueError("invalid diagonal Gram")
        return torch.diag(a.diagonal().sqrt())
    if len(a) > 128:
        return _wide_root(a, psd)
    if a.abs().amax() < torch.finfo(a.dtype).tiny:
        # Shifted tests and Cholesky both need normal-sized pivots.
        return (root(a.double()*2.**1022, psd=psd)*2.**-511).to(a)
    if weak(a):
        # An isolated diagonal block has no rank interaction with the
        # remaining coordinates. Preserve their order for Cholesky solves.
        off = a.clone()
        off.diagonal().zero_()
        ids = off.any(1).nonzero().flatten()
        if len(ids) < len(a):
            d = a.diagonal()
            if (d < 0).any() or (not psd and (d == 0).any()):
                raise ValueError("invalid diagonal Gram")
            out = torch.diag(d.sqrt())
            out[ids[:,None],ids] = root(a[ids][:,ids], psd=psd)
            return out
        ctx = _matrix_context(a)
        try:
            l = _mp_chol(ctx, ctx.matrix(a.tolist()), check_rank=True)
        except ValueError:
            if not psd:
                raise
            return _singular_root(a)
        result = _tensor(l).to(a)
        if not result.isfinite().all() or not (result.diagonal() > 0).all():
            raise ValueError("unresolved SPD factor")
        return result
    l, info = torch.linalg.cholesky_ex(a)
    if info.item() or not torch.isfinite(l.diagonal()).all():
        raise ValueError("expected a strictly positive definite Gram")
    return l


def _matrix_context(*grams):
    """Keep guard bits beyond diagonal spread for inverses and rotations."""
    c = _mp()
    for a in grams:
        d = a.diagonal()
        if d.min() > 0:
            spread = math.frexp(float(d.max()))[1]-math.frexp(float(d.min()))[1]
            c.prec = max(c.prec, 256+spread)
    return c


def _mp_chol(c, a, *, check_rank=False):
    """Peak normalization, then diagonal congruence for mixed binades.

    mpmath uses an absolute pivot cutoff. Unit diagonal also protects
    isolated positive pivots hundreds of bits below the peak.
    """
    peak = max(map(abs, a))
    if not peak or any(a[i,i] <= 0 for i in range(a.rows)):
        raise ValueError("nonpositive Gram diagonal")
    h = a/peak
    d = [c.sqrt(h[i,i]) for i in range(a.rows)]
    corr = c.matrix([[h[i,j]/(d[i]*d[j]) for j in range(a.cols)]
                     for i in range(a.rows)])
    # Inertia is invariant under positive diagonal congruence. An absolute
    # eigenvalue cutoff on h would instead reject well-conditioned correlations.
    if check_rank and c.eigsy(corr, eigvals_only=True)[0] <= c.mpf("1e-70"):
        raise ValueError("indefinite, singular or indeterminate Gram")
    return c.diag(d)*c.cholesky(corr)*c.sqrt(peak)


def mp_transport(a, b, radius):
    """MP means multiprecision direct-sum block separation, not a spectral filter.

    Only coordinates isolated in both inputs decouple. Use the full trace
    for the common shift and merge the singular values in descending order.
    """
    c = _matrix_context(a,b)
    # A ball adds ONE scalar shift from the entire weight trace, even
    # when independent coordinates are solved outside the dense block.
    shift = c.mpf(radius)/c.sqrt(c.fsum(b.diagonal().tolist()))
    off = (a != 0) | (b != 0)
    off.diagonal().zero_()
    active = off.any(1)
    ids = active.nonzero().flatten()
    if len(ids) == len(a):
        return _mp_block(c, a, b, shift)
    tx = torch.zeros_like(a, dtype=torch.float64)
    tw = torch.zeros_like(tx)
    sigma = torch.empty(len(a), dtype=torch.float64)
    for i in (~active).nonzero().flatten().tolist():
        x, w = c.mpf(float(a[i,i])), c.mpf(float(b[i,i]))
        root = c.sqrt(c.sqrt(x/w)+shift)
        tx[i,i], tw[i,i], sigma[i] = float(1/root), float(root), float(c.sqrt(x*w))
    if len(ids):
        idx = ids[:,None], ids
        tx[idx], tw[idx], sigma[ids] = _mp_block(c, a[idx], b[idx], shift)
    return tx, tw, sigma.sort(descending=True).values


def _mp_block(c, a, b, shift):
    x, w = c.matrix(a.tolist()), c.matrix(b.tolist())
    la, lb = _mp_chol(c, x), _mp_chol(c, w)
    u, s, _ = c.svd(lb.T*la)
    r = lb.T**-1*u
    m = r*c.diag(s)*r.T
    v, q = c.eigsy(m+c.eye(len(a))*shift)
    if v[len(a)-1]/v[0] > 1e10:
        # A common right rotation avoids forming two cancelling symmetric
        # factors and improves duality for severely anisotropic metrics.
        return (_tensor(q*c.diag([1/c.sqrt(t) for t in v])),
                _tensor(q*c.diag([c.sqrt(t) for t in v])), _tensor(s).flatten())
    return (_tensor(q*c.diag([1/c.sqrt(t) for t in v])*q.T),
            _tensor(q*c.diag([c.sqrt(t) for t in v])*q.T), _tensor(s).flatten())


def floor(a, b, la, lb):
    """Recompute from original entries if the factor product can cancel."""
    if not a.any() or not b.any():
        return a.new_zeros((), dtype=torch.float64)
    if weak(a) or weak(b):
        c = _matrix_context(a, b)
        x, w = (_mp_chol(c, c.matrix(z.tolist())) for z in (a,b))
        f = c.fsum(c.svd(w.T*x, compute_uv=False))
        return torch.tensor(float(f*f),dtype=torch.float64)
    return torch.linalg.svdvals(lb.T @ la).sum().square()


def positive_blocks(a, l, t, group):
    """Squared factor norms, rounding only after the complete block sum."""
    if len(a) <= 128 and torch.equal(t,torch.eye(len(a), dtype=t.dtype)):
        return a.diagonal().double().reshape(-1, group).sum(1), True
    if len(a) <= 128 and weak(a):
        c = _matrix_context(a)
        try:
            z = _mp_chol(c, c.matrix(a.tolist())).T*c.matrix(t.tolist())
        except ValueError:  # PSD root of a singular regularized problem
            pass
        else:
            values = [c.fsum(v*v for v in z[:,j:j+group])
                      for j in range(0, z.cols, group)]
            return (torch.tensor(list(map(float, values)), dtype=torch.float64),
                    all(v >= TINY for v in values))
    z = l.double().T @ t.double()
    energy = z.square().sum(0).reshape(-1, group).sum(1)
    # Only rare near-underflow blocks need a second pass. Scale the
    # unsquared factors, never the already rounded component energies.
    small = energy < (2.**-960)
    if not small.any():
        return energy, True
    cols = z.reshape(len(z), -1, group)[:, small, :]
    lifted = (cols*2.**511).square().sum((0, 2))
    energy[small] = lifted*2.**-1022
    # Even a subnormal block can be exact (integer multiples of q).
    # Refuse a lossy last rounding, including disappearance of a block.
    error = (energy[small]*2.**1022-lifted).abs()
    return energy, bool(((lifted > 0) & (error <= 1e-12*lifted)).all())


def positive(a, l, t):
    return positive_blocks(a, l, t, 1)[0]


def grouped_dot(x, y):
    value = x @ y
    if abs(float(value)) < len(x)*TINY:
        # Keep each dyadic product exact until the final FP64 rounding.
        total = sum(Fraction(u)*Fraction(v) for u,v in zip(x.tolist(), y.tolist()))
        return value.new_tensor(float(total))
    return value


def audit(a, b, m, radius, stored, gap):
    """Return relative Frobenius, relative Loewner, both BW distances, resolved.

    M, A, B and stored are read independently. Never infer feasibility from
    the solver's SVD. Whitening by a triangular root is orthogonally similar
    to symmetric whitening. For unresolved outputs return a failed predicate.
    """
    da, db = a.diagonal(), b.diagonal()
    sx, sw = a.abs().max(), b.abs().max()
    if diagonal(a) and diagonal(b) and diagonal(m) and (stored is None or diagonal(stored)):
        if (da <= 0).any() or (db <= 0).any():
            raise ValueError("singular whitening")
        # At 90 digits each product of three binary64 entries is exact.
        # Rationalize BEFORE converting to double: separately rounded roots
        # can erase a macroscopic displacement even for condition number one.
        c = _mp()
        av, bv, mv = ([c.mpf(v) for v in t.tolist()] for t in (da,db,m.diagonal()))
        shift = c.mpf(radius)/c.sqrt(c.fsum(bv))
        def distance(values):
            return float(c.norm([(y-x)/(c.sqrt(y)+c.sqrt(x))
                                 for x,y in zip(av,values)]))
        if min(mv) <= shift or (stored is not None and (stored.diagonal() <= 0).any()):
            raise ValueError("nonpositive metric or covariance")
        diff = [(t-shift)**2*w-x for t,w,x in zip(mv,bv,av)]
        rel = max(abs(z/x) for z,x in zip(diff,av))
        dm = distance(t*t*w for t,w in zip(mv,bv))
        ds = dm if stored is None else distance(map(c.mpf,stored.diagonal().tolist()))
        return float(c.norm(diff)/c.norm(av)), float(rel), dm, ds, True
    if len(a) <= 32 and (len(a) <= 4 or weak(a) or weak(b) or
                         (stored is not None and (radius < 1e-8 or weak(stored)))):
        c = _matrix_context(a,b,m)
        x, w, metric = (c.matrix(v.tolist()) for v in (a, b, m))
        n = len(a)
        def trace(z):
            return c.fsum(z[i,i] for i in range(n))
        p = metric-c.eye(n)*(c.mpf(radius)/c.sqrt(trace(w)))
        _mp_chol(c, p)
        diff = p*w*p-x
        h = _mp_chol(c, x)**-1
        rel = max(map(abs, c.eigsy(h*diff*h.T, eigvals_only=True)))
        def distance(y):
            if x == y:
                return 0.
            ly = _mp_chol(c, y)
            if n == 2:
                f = c.sqrt(trace(x*y)+2*c.sqrt(c.det(x)*c.det(y)))
            else:
                f = c.fsum(c.svd(_mp_chol(c, x).T*ly, compute_uv=False))
            return float(c.sqrt(max(0, trace(x)+trace(y)-2*f)))
        dm = distance(metric*w*metric)
        ds = dm if stored is None else distance(c.matrix(stored.tolist()))
        # The trace identity subtracts squared lengths. Reserve a physical
        # sqrt(eps) margin instead of trusting a rounded zero at huge scale.
        uncertainty = float(128*c.sqrt(c.eps)*(c.sqrt(trace(x))+radius))
        ok = uncertainty + max(abs(dm-radius), abs(ds-radius)) < gap
        return float(c.norm(diff)/c.norm(x)), float(rel), dm, ds, ok
    # Scale each operand independently; retain a physical-unit BW residual.
    x, w = a/sx, b/sw
    z = (m/sx.sqrt())*sw.sqrt()
    p = z-torch.eye(len(a), dtype=a.dtype)*(radius/sx.sqrt()/w.trace().sqrt())
    l = torch.linalg.cholesky(x)
    torch.linalg.cholesky(p)
    diff = p @ w @ p-x
    y = torch.linalg.solve_triangular(l, diff, upper=False)
    y = torch.linalg.solve_triangular(l, y.T, upper=False)
    rel = torch.linalg.matrix_norm(y, ord=2)
    def distance(y):
        ly = torch.linalg.cholesky(midpoint(y))
        u, _, vh = torch.linalg.svd(ly.T @ l)
        return float((ly @ (u @ vh)-l).norm()*sx.sqrt())
    induced = z @ w @ z
    dm = distance(induced)
    ds = dm if stored is None else distance(stored/sx)
    matrices = [x, w, induced]
    if stored is not None:
        matrices.append(stored/sx)
    conditions = [float(torch.linalg.cond(t)) for t in matrices]
    # Physical BW units. Include BOTH delivered witnesses and consumption of
    # the gap by the measured errors, also for rho=0. Never just test cond.
    scale = float(sx.sqrt())*max(float(t.trace().sqrt()) for t in [x,*matrices[2:]])
    uncertainty = 128*torch.finfo(x.dtype).eps*scale*math.sqrt(max(conditions))
    ok = (all(1 <= k <= 1e10 for k in conditions) and math.isfinite(uncertainty)
          and uncertainty + max(abs(dm-radius), abs(ds-radius)) < gap)
    return float(diff.norm()/x.norm()), float(rel), dm, ds, ok
