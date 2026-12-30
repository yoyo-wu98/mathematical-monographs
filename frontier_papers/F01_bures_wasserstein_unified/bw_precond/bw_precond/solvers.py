"""CPU calibration. Row maps X @ Tx and W @ Tw satisfy Tx @ Tw.T = I.

M = Tw Tw.T. F is scalar fidelity; N is the transport N B N = A.
Calibration and numerical certificate checks are separate from inference.
"""
import math
from numbers import Integral, Real
from fractions import Fraction
from dataclasses import dataclass, replace, field

import torch

from . import _numerics as numeric
from ._numerics import _fixed_precision


def _int(n, minimum=0):
    return type(n) is int and n >= minimum


def _sym(a):
    return numeric.midpoint(a)


def _dimension(x):
    if not numeric.floating(x) or x.ndim != 2 or not x.shape[0] or x.shape[0] != x.shape[1]:
        raise ValueError("expected nonempty square floating CPU Gram")
    return x.shape[0]


def _seed(seed):
    if type(seed) is not int or not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("invalid CPU seed")


def _precision(x, w, dtype):
    if not numeric.floating(x) or not numeric.floating(w):
        raise ValueError("expected floating CPU tensors")
    if dtype is None:
        dtype = torch.promote_types(x.dtype, w.dtype)
        dtype = torch.promote_types(dtype, torch.float32)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("expected FP32 or FP64 solver precision")
    return dtype


def _finite_entries(a):
    # aminmax propagates NaNs. Unlike isfinite(a).all(), this reduction
    # needs no input-sized temporaries during dense validation.
    lo, hi = torch.aminmax(a)
    return math.isfinite(float(lo)) and math.isfinite(float(hi))


def _matrix(a, dtype=None):
    _dimension(a)
    if not _finite_entries(a):
        raise ValueError("nonfinite Gram")
    # Check before cast, normalization or averaging. The sole exception
    # is negligible, exactly antisymmetric noise on a zero symmetric entry:
    # opposite binary values cancel exactly, even on the subnormal lattice.
    if not torch.equal(a, a.T):
        skew = a != a.T
        if (not torch.equal(a[skew], -a.T[skew])
                or a[skew].double().abs().max() > 5e-13*a.double().abs().max()):
            raise ValueError("asymmetric Gram")
        a = _sym(a.double())
    z = a.to(_precision(a, a, dtype))
    if z.dtype != a.dtype and not _finite_entries(z):
        raise ValueError("Gram outside calibration range")
    return z


def _pair(x, w, dtype=None):
    dt = _precision(x, w, dtype)
    if x.shape != w.shape:
        raise ValueError("incompatible Grams")
    return _matrix(x, dt), _matrix(w, dt)


def _chol(a):
    return numeric.root(a)


def _psd(a, scale=1.):
    # Establish inertia on source entries, never on a normalized copy.
    _root_psd(a)
    return torch.linalg.eigh(a.double()/scale)


def _root_psd(a):
    return numeric.root(a.double(), psd=True)


def _rebuild(u, v):
    return _sym((u*v) @ u.T)


def _spectral(a):
    v, u = torch.linalg.eigh(_sym(a))
    if v[0] <= 0 or not torch.isfinite(v).all():
        raise ValueError("nonpositive metric; use FP64 or explicit regularization")
    return v, u


def _transport(lx, lw):
    # Lw.T Lx = U S V.T.  N = Lw^-T U S U.T Lw^-1, without squaring S.
    u, s, _ = torch.linalg.svd(lw.T @ lx, full_matrices=False)
    root = torch.linalg.solve_triangular(lw.T, u, upper=True)*s.sqrt()
    return _sym(root @ root.T), s


def _mean(x, w):
    a, b = _sym(x), _sym(w)
    if numeric.weak(a) or numeric.weak(b):
        # Only internal projected Grams. The outer score still checks the
        # delivered factors against both original inputs.
        _chol(a)
        _chol(b)
        _, tw, s = numeric.mp_transport(a.double(), b.double(), 0.)
        return _sym(tw @ tw.T).to(x), s.to(x)
    return _transport(_chol(a), _chol(b))


def _group(n, g):
    if g is None:
        return 32 if not n % 32 else (16 if not n % 16 else n)
    if not _int(g, 1) or n % g:
        raise ValueError("incomplete groups")
    return g


@torch.no_grad()
@_fixed_precision
def compute_block_balancer(S, group_size=32):
    """Return Q with constant diag(Q.T @ S @ Q), hence equal contiguous traces.

    One eigensolve and at most d-1 rotations on diagonal compressions.
    Works even for a single short group; zero PSD input uses the identity.
    """
    a = _matrix(S, torch.float64)
    n = len(a)
    if not _int(group_size, 1) or (group_size < n and n % group_size):
        raise ValueError("invalid group size")
    peak = a.abs().amax()
    if not peak:
        return torch.eye(n, dtype=S.dtype)
    vals, q = _psd(a, peak)
    vals = vals/(a/peak).trace()
    # Fix column signs, then use a deterministic stack order within this basis.
    q = q * q[q.abs().argmax(0), torch.arange(n)].sign()
    h = 1./n
    low, high = [], []
    v = vals.tolist()
    for j, z in enumerate(v):
        (low if z < h else high).append(j)
    while low and high:
        i, j = low.pop(), high.pop()
        lo, hi = v[i], v[j]
        c = math.sqrt((hi-h)/(hi-lo))
        s = math.sqrt((h-lo)/(hi-lo))
        p, r = q[:, i].clone(), q[:, j].clone()
        q[:, i] = c*p+s*r
        q[:, j] = c*r-s*p
        v[j] = lo+(hi-h)
        (low if v[j] < h else high).append(j)
    return q.to(S.dtype)


@dataclass(frozen=True)
class BlockScore:
    x_blocks: torch.Tensor
    y_blocks: torch.Tensor
    certified: bool = field(default=False, kw_only=True)
    certification_note: str = field(default="not checked", kw_only=True)
    duality_residual: float = field(default=math.inf, kw_only=True)

    def __post_init__(self):
        # Also runs for the frozen subclasses and dataclasses.replace.
        if (not numeric.floating(self.x_blocks) or not numeric.floating(self.y_blocks)
                or any(not numeric.floating(t) for t in vars(self).values()
                       if isinstance(t, torch.Tensor))):
            raise ValueError("invalid result tensor layout")

    @property
    def trace_x(self):
        return self.x_blocks.sum()

    @property
    def trace_w(self):
        return self.y_blocks.sum()

    @property
    def J(self):
        if not self.y_blocks.any():
            return self.y_blocks.new_zeros(())
        return self.trace_x*self.trace_w

    @property
    def log_J(self):
        """Log score remains available when the positive product underflows."""
        if self.trace_x == 0 or self.trace_w == 0:
            return -math.inf
        return math.log(float(self.trace_x))+math.log(float(self.trace_w))

    @property
    def balanced_proxy(self):
        return self.J / len(self.x_blocks)

    @property
    @_fixed_precision
    def E_block(self):
        if not self.y_blocks.any():
            return self.y_blocks.new_zeros(())
        return numeric.grouped_dot(self.x_blocks, self.y_blocks)

    objective = J
    J_actual = J
    J_over_K = balanced_proxy
    e_block = E_block


def _blocks(diag, g):
    return diag.reshape(-1, g).sum(1)


def _score(x, w, tx, tw, group, *, roots=None, floor=None):
    g = _group(len(x), group)
    lx, lw = roots or (_chol(x.double()), _chol(w.double()))
    xb, x_ok = numeric.positive_blocks(x, lx, tx, g)
    yb, y_ok = numeric.positive_blocks(w, lw, tw, g)
    z = BlockScore(xb, yb)
    residual = float((tx.double() @ tw.double().T-torch.eye(len(x))).abs().max())
    if floor is None:
        floor = numeric.floor(x, w, lx, lw)
    tol = 2e-5 if tx.dtype == torch.float32 else 2e-10
    if not all(math.isfinite(float(t)) for t in (residual, z.J, z.E_block, floor)):
        raise ArithmeticError("nonfinite map, duality or objective")
    resolved = numeric.factor_resolved(x, tol) and numeric.factor_resolved(w, tol)
    valid = bool(resolved and x_ok and y_ok and residual <= tol
                 and floor >= len(xb)*numeric.TINY and z.J >= (1-tol)*floor
                 and z.E_block >= (1-tol)*floor/len(z.x_blocks))
    return replace(z, duality_residual=residual, certified=valid,
                   certification_note="dual and floors checked" if valid else
                   "unresolved conditioning of Gram factors" if not resolved else
                   "unresolved duality, grouped or GL floor")


def _scored(sol, score):
    return replace(sol, x_blocks=score.x_blocks, y_blocks=score.y_blocks,
                   certified=score.certified, certification_note=score.certification_note,
                   duality_residual=score.duality_residual)


@dataclass(frozen=True)
class BWFull(BlockScore):
    Tw: torch.Tensor
    Tx: torch.Tensor
    gl_bound: torch.Tensor
    sigma: torch.Tensor
    gl_floor: torch.Tensor
    clipped_count: int
    inverse_residual: float
    riccati_residual: float
    bw_distance_to_original: float
    objective_residual: float
    reg_eps: float | None
    rho: float
    adverse_covariance: torch.Tensor | None
    adverse_objective: torch.Tensor
    balancer: torch.Tensor | None
    base_tx: torch.Tensor | None = None
    metric_distance: float = 0.
    stored_distance: float = 0.
    loewner_residual: float = 0.

    def __iter__(self):  # preserve the four-value v1 unpacking contract
        return iter((self.Tw, self.Tx, self.gl_bound, self.sigma))

    @property
    @_fixed_precision
    def M(self):
        return self.Tw @ self.Tw.T

    @property
    def diagnostics(self):
        return {k: getattr(self, k) for k in (
            "clipped_count", "inverse_residual", "riccati_residual",
            "metric_distance", "stored_distance", "loewner_residual", "certification_note",
            "bw_distance_to_original", "objective_residual", "certified", "reg_eps", "rho")}


def _regularize(a, eps):
    if eps is None:
        l = _chol(a)
        return l, l, 0
    v, u = _psd(a)
    if v[-1] <= 0:
        raise ValueError("relative ridge requires nonzero Gram")
    low = eps*v[-1]
    return _chol(_rebuild(u, v.clamp_min(low))), _root_psd(a), int((v < low).sum())


def _trace_root(a):
    d = a.diagonal()
    peak = d.max()
    return peak.sqrt() * (d/peak).sum().sqrt()


def _full(Hx, Hw, eps, reg_eps, dtype, group_size, balance_blocks, rho=None):
    numeric.flags(balance_blocks)
    if eps is not None:
        if reg_eps is not None:
            raise ValueError("use only reg_eps")
        reg_eps = eps  # explicit legacy alias, never an implicit floor
    if reg_eps is not None:
        reg_eps = numeric.scalar(reg_eps)
    if reg_eps is not None and not 0 < reg_eps < 1:
        raise ValueError("relative regularization must be in (0,1)")
    x, w = _pair(Hx, Hw, torch.float64)
    out = _precision(Hx, Hw, dtype)
    n, g = len(x), _group(len(x), group_size)
    lx, ox, cx = _regularize(x, reg_eps)
    lw, ow, cw = _regularize(w, reg_eps)
    radius = 0. if rho is None else float(rho)
    root_w = _trace_root(w)
    root_x = _trace_root(x)
    if reg_eps is None and (numeric.weak(x) or numeric.weak(w)):
        tx, tw, sigma = numeric.mp_transport(x, w, radius)
    else:
        m, sigma = _transport(lx, lw)
        if torch.equal(x, w):
            m = torch.eye(n, dtype=x.dtype)
        if reg_eps is not None:
            sigma = torch.linalg.svdvals(ow.T @ ox)
        m.diagonal().add_(radius/root_w)
        lam, u = _spectral(m)
        tx, tw = _rebuild(u, lam.rsqrt()), _rebuild(u, lam.sqrt())
    # Preserve a resolvable unshifted P when automatic FP32 would erase
    # a positive eigenvalue on subtracting the ball shift.
    if radius and dtype is None and out == torch.float32:
        if float(torch.linalg.svdvals(tx)[0].square()*radius/root_w) > .999999:
            out = torch.float64
    q = base_tx = None
    if balance_blocks:
        z = ow.T @ tw
        q = compute_block_balancer(_sym(z.T @ z), g)
        base_tx = tx.to(out)
        tx, tw = base_tx @ q.to(out), tw @ q
    tx, tw = tx.to(out), tw.to(out)
    # Certify the matrices actually delivered, including casts and postrotation.
    fidelity = x.trace() if torch.equal(x, w) else sigma.sum()
    floor = fidelity.square()
    bound = (fidelity+radius*root_w).square() if radius else floor.clone()
    score = _score(x, w, tx, tw, g, roots=(ox, ow), floor=floor)
    delivered = tw @ tw.T
    if delivered.dtype != out or tx.dtype != out or tw.dtype != out:
        raise ArithmeticError("BW witness precision drift")
    metric = delivered.double()
    adverse = None
    if rho is not None:
        adverse = Hx.clone() if not radius else _sym((metric @ w) @ metric)
    if not all(_finite_entries(t) for t in (tx, tw, metric, sigma)
               + (() if adverse is None else (adverse,))):
        raise ArithmeticError("nonfinite metric or covariance")
    tol = 2e-5 if out == torch.float32 else 2e-10
    # A huge center must not excuse macroscopic excess over a small ball.
    gap = tol*float(root_x) if rho is None else tol*(min(1.,float(root_x))+radius)
    if radius:
        gap = min(gap, (1e-4 if out == torch.float32 else 1e-5)*radius)
    payoff = score.J
    try:
        if adverse is not None and radius:
            payoff = _score(adverse, w, tx, tw, g, floor=bound).J
        ric, rel, dm, ds, resolved = numeric.audit(x, w, metric, radius, None if adverse is None else adverse.double(), gap)
    except (ValueError, ZeroDivisionError, torch.linalg.LinAlgError):
        # Non-SPD delivered covariance or unresolved whitening: fail closed.
        # Ridge problems can have singular centers and no relative residual.
        resolved = False
        ric = float(((metric @ w @ metric-x)/x.abs().max()).norm())
        rel = math.inf
        lift = metric @ ow
        p, _, vh = torch.linalg.svd(lift.T @ ox)
        dm = float((lift @ (p @ vh)-ox).norm())
        ds = 0. if rho == 0 else dm
        if adverse is not None and radius:
            payoff = x.new_tensor(math.nan)
    inv = score.duality_residual
    if bound > 0:
        residual = float((payoff/bound-1).abs())
    elif fidelity > 0 and not radius:
        ratio = score.trace_x.sqrt()*score.trace_w.sqrt()/fidelity
        residual = float((ratio.square()-1).abs())  # unrepresentable J still fails the floor gate
    else:
        residual = math.inf
    good = (reg_eps is None and resolved and score.certified and
            (rho is None or (torch.equal(Hx,Hx.T) and torch.equal(Hw,Hw.T))) and
            all(math.isfinite(float(z)) for z in (inv, ric, residual, rel, dm, ds,
                                                   payoff, bound, floor, gap))
            and len(score.x_blocks)*numeric.TINY <= floor.sqrt() <= (1+tol)*root_x*root_w
            and rel < 1 and max(inv, ric, residual) <= tol
            and abs(dm-radius) <= gap and abs(ds-radius) <= gap)
    note = ("original inputs, duality, floors, Loewner and BW checked" if good else
            "regularized" if reg_eps is not None else
            "unrepresentable GL floor; use log_J" if floor < len(score.x_blocks)*numeric.TINY else
            "unresolved rank, distance, objective, duality or residual")
    return BWFull(score.x_blocks, score.y_blocks, tw, tx, bound, sigma, floor,
                  cx+cw, inv, ric, ds, residual, reg_eps, radius, adverse, payoff,
                  None if q is None else q.to(out), base_tx, dm, ds, rel,
                  certified=bool(good), certification_note=note, duality_residual=inv)


@torch.no_grad()
@_fixed_precision
def solve_bw_full(Hx, Hw, eps=None, *, dtype=None, reg_eps=None,
                  group_size=None, balance_blocks=False):
    """Strict SPD by default. reg_eps solves a different problem, never certified."""
    return _full(Hx, Hw, eps, reg_eps, dtype, group_size, balance_blocks)


@torch.no_grad()
@_fixed_precision
def solve_bw_minimax_ball(Hx, Hw, rho=.1, *, dtype=None, eps=None, reg_eps=None,
                          group_size=None, balance_blocks=False):
    """BW ball around Hx. J and gl_floor are nominal; gl_bound is the saddle value.

    At zero radius there is no finite trust-region multiplier. Diagnostics use
    the original center and the unshifted Riccati residual, even under a ridge.
    """
    rho = numeric.scalar(rho)
    if not 0 <= rho < math.inf:
        raise ValueError("invalid BW radius")
    return _full(Hx, Hw, eps, reg_eps, dtype, group_size, balance_blocks, rho)


def _verified_weight(solution, resolved):
    if resolved:
        return solution
    return replace(solution, certified=False,
                   certification_note="unresolved original-W Gram conversion")


@torch.no_grad()
@_fixed_precision
def solve_bw_full_lowrank_w(Hx, W, lam_w=.02, *, eps=None, dtype=None, **options):
    """Dense reference fallback: avoid subtracting near-equal inverse powers."""
    n = _dimension(Hx)
    if not numeric.floating(W) or W.ndim != 2 or W.shape[1] != n:
        raise ValueError("incompatible W")
    gram, resolved = numeric.weight_gram(W, lam_w)
    sol = solve_bw_full(Hx, gram, eps, dtype=_precision(Hx, W, dtype), **options)
    return _verified_weight(sol, resolved)


def _cs(a, b):
    if not ((a > 0) & (b > 0) & torch.isfinite(a) & torch.isfinite(b)).all():
        raise ValueError("nonpositive or nonfinite channel energy")
    # Split the exponent BEFORE division. The fourth root can be finite
    # even when neither the ratio nor its square root fits the dtype.
    x,i = torch.frexp(a)
    y,j = torch.frexp(b)
    e = i-j
    frac = torch.ldexp(x/y, e.remainder(4))
    return torch.ldexp(frac.sqrt().sqrt(), e//4)


@_fixed_precision
def cs_diagonal(Hx, Hw, *, dtype=None):
    """Weight multiplier D; require SPD before any fit-precision narrowing."""
    dt = _precision(Hx, Hw, dtype)
    x, w = _pair(Hx, Hw, torch.float64)
    _chol(x)
    _chol(w)
    if dt != torch.float64:
        x, w = _pair(x, w, dt)
        _chol(x.double())
        _chol(w.double())
    return _cs(x.diagonal(), w.diagonal())


def _equilibrate(x, w, d):
    return x/d[:, None]/d, w*d[:, None]*d


@dataclass(frozen=True)
class DLR(BlockScore):
    """Duality diagnostic, with two distinct numerical meanings.

    duality_residual is the entrywise max norm for d <= 2048 and all
    dense scores (Tx @ Tw.T - I, widening the assembled maps first).
    For standalone randomized sketches at d > 2048 it estimates the
    Frobenius norm of the formal factor residual. The contraction assumes
    exact diagonal cancellation; it is not an upper bound on the rounded
    public Tx @ Tw.T - I or on the compute-precision runtime residual.
    """
    D: torch.Tensor
    U: torch.Tensor
    eigenvalues: torch.Tensor
    tail_scale: torch.Tensor
    randomized: bool
    seed: int
    steps: int
    mode_order: str
    frame_rank: int

    @property
    def rank(self):
        return self.U.shape[1]

    @property
    def c_r(self):
        return self.tail_scale

    @property
    def D_eff(self):
        return self.D

    @property
    def alpha_x(self):
        return self.eigenvalues.rsqrt()-1

    @property
    def alpha_w(self):
        return self.eigenvalues.sqrt()-1

    @_fixed_precision
    def _dense(self, weight):
        a = _rebuild(self.U, self.alpha_w if weight else self.alpha_x)
        a.diagonal().add_(1)
        return a*self.D[:, None] if weight else a/self.D[:, None]

    @property
    def Tx(self):
        return self._dense(False)

    @property
    def Tw(self):
        return self._dense(True)


def _qr(a):
    q, r = torch.linalg.qr(a, mode="reduced")
    return q * torch.where(r.diagonal() < 0, -1., 1.)


def _normal(a, n, k, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(n, k, dtype=a.dtype, generator=generator)


def _order(v, a, b, ax, bw, rank, mode):
    if mode == "abs_log":
        return v.log().abs().argsort(descending=True, stable=True)[:rank]
    # Greedy exact drop in sqrt(J): rationalize sqrt(AB)-sqrt(ab)-sqrt(A'B').
    # A,B are remaining traces, a,b the prospective removed mode.
    used = torch.zeros_like(v, dtype=torch.bool)
    indices = []
    for _ in range(rank):
        ra, rb = (ax-a).clamp_min(0), (bw-b).clamp_min(0)
        cross = ra.sqrt()*b.sqrt()-rb.sqrt()*a.sqrt()
        denom = ax.sqrt()*bw.sqrt()+a.sqrt()*b.sqrt()+ra.sqrt()*rb.sqrt()
        gain = cross.square()/denom
        j = int(gain.masked_fill(used, -math.inf).argmax())
        indices.append(j)
        used[j] = True
        ax, bw = ra[j], rb[j]
    return indices


def _tail(t, v, rank):
    # Compensated subtraction of only the selected modes.
    return math.fsum([float(t), *(-z for z in v[:rank].tolist())])


def _project(x, w, rank, roots, randomized, seed, steps, mode_order):
    n = len(x)
    diag_w = w.diagonal()
    d = _cs(x.diagonal(), diag_w)
    dx = x.diagonal().double()/d.double()/d.double()
    dw = diag_w.double()*d.double()*d.double()

    def apply(b):
        return (x @ (b/d[:, None]))/d[:, None], d[:, None]*(w @ (d[:, None]*b))

    if rank == 0:
        e = d.new_empty(n, 0)
        return d, dx, dw, e, d.new_empty(0), e, e
    if not randomized:
        a, b = _equilibrate(x, w, d)
        m, _ = _mean(a, b)
        v, u = _spectral(m)
    else:
        # If both narrowed Grams are subnormal, even the first sketch
        # product can round to zero. A common binary lift preserves the
        # Ritz problem. Energies below still use the unscaled fit roots.
        if (n > 2048 and x.dtype == torch.float32 and
                max(x.diagonal().max(), diag_w.max()) < torch.finfo(x.dtype).tiny):
            x, w = x*2.**126, w*2.**126
        k = min(rank+12, n)
        ax, bw = apply(_normal(x, n, k, seed))
        q = _qr(ax-bw)
        width = q.shape[1]
        for _ in range(steps):
            if q.shape[1] == n:
                break
            old = q.shape[1]
            aq, bq = apply(q[:, -width:])
            q = _qr(torch.cat((q, aq-bq, aq+bq), dim=1))
            width = q.shape[1]-old
        aq, bq = apply(q)
        m, _ = _mean(q.T @ aq, q.T @ bq)
        v, basis = _spectral(m)
        u = q @ basis
    if n > 2048 and randomized:
        def energy(pair,t):
            l, rest = pair
            t = t.to(l)
            return ((l.T @ t).square().sum(0,dtype=torch.float64)
                    + (rest[:,None]*t.square()).sum(0,dtype=torch.float64))
        a = energy(roots[0],u/d[:,None])
        b = energy(roots[1],u*d[:,None])
    else:
        a = numeric.positive(x, roots[0], u.double()/d[:, None])
        b = numeric.positive(w, roots[1], u.double()*d[:, None])
    if (a <= 0).any() or (b <= 0).any():
        raise ArithmeticError("nonpositive projected energy")
    # Rayleigh quotients also enforce the trace identity for a Ritz frame.
    v = (a/b).sqrt()
    idx = _order(v, a, b, dx.sum(), dw.sum(), rank, mode_order)
    return d, dx, dw, u[:, idx], v[idx], a[idx], b[idx]


def _sketch_root(h):
    # Wide sketches are explicitly uncertified. A single shifted test
    # suffices: preserve its diagonal remainder as a second positive term.
    h, s = numeric._scaled_gram(h.double())
    factors = numeric._shifted_factor(h)
    if factors is None:
        raise ValueError("unresolved SPD margin")
    l, rest = factors
    remainder = (rest*s)*s
    if not torch.equal((remainder/s)/s, rest):
        raise ValueError("unresolved sketch shift")
    return numeric._restore_factor(l, s), remainder


def _factored_score(sol, lx, lw, g):
    """Price the source roots; estimate only the formal factor residual.

    The low-rank contraction excludes map assembly and product rounding.
    No dense d x d maps or cubic floor SVD on large standalone sketches.
    """
    u = sol.U.double()
    def blocks(pair, scale, coef):
        l, rest = pair
        z = l*scale[:, None]
        if sol.rank:
            z.addmm_(u*coef, u.T @ z)
        # Diagonal remainder under the same low-rank map. Split out
        # the diagonal before summing the off-diagonal squared mass.
        d = rest.double()*scale.double().square()
        b = u.double()*coef.double()
        t = (b*u).sum(1)
        cross = ((b @ (u.double().T @ (d[:,None]*u)))*b).sum(1)
        extra = d*(1+t).square()+(cross-d*t.square()).clamp_min(0)
        return _blocks(z.square_().sum(1, dtype=torch.float64)+extra, g)
    # Dual error = D^-1 U [Cx+Cw+Cx U.T U Cw] U.T D.
    cx, cw = sol.alpha_x.double(), sol.alpha_w.double()
    z = u.double()
    core = torch.diag(cx+cw)+cx[:,None]*(z.T @ z)*cw
    # Frobenius norm of the residual via a rank-sized reduction.
    left, right = z/sol.D[:,None], z*sol.D[:,None]
    r = left @ core
    residual = float(((r.T @ r)*(right.T @ right)).sum().clamp_min(0).sqrt())
    return replace(sol, x_blocks=blocks(lx, sol.D.reciprocal(), sol.alpha_x),
                   y_blocks=blocks(lw, sol.D, sol.alpha_w), duality_residual=residual,
                   certification_note="standalone wide sketch: formal factor residual; GL floor not computed")


@torch.no_grad()
@_fixed_precision
def _dlr_family(Hx, Hw, ranks, W=None, lam_w=.02, randomized=None, dtype=None,
                seed=0, steps=1, mode_order="gain", group_size=None):
    n = _dimension(Hx)
    _seed(seed)
    ranks = numeric.sequence(ranks)
    lam_w = numeric.scalar(lam_w)
    if (not ranks or any(not _int(r) or r > n for r in ranks) or not _int(steps)
            or mode_order not in ("gain", "abs_log") or type(seed) is not int
            or (randomized is not None and type(randomized) is not bool)):
        raise ValueError("invalid ranks, mode order, seed or projection settings")
    if (Hw is None) == (W is None):
        raise ValueError("supply exactly one of Hw or W")
    g = _group(n, group_size)
    fast = n > 2048 if randomized is None else randomized
    dt = _precision(Hx, W if Hw is None else Hw, dtype)
    wide = n > 2048 and fast
    # A downcast can hide negative inertia. Preserve every source bit.
    source_dtype = _precision(Hx, W if Hw is None else Hw, None) if wide else torch.float64
    if Hw is None:
        if W.ndim != 2 or W.shape[1] != n or not W.is_floating_point():
            raise ValueError("expected W with shape (m,d)")
        x, w = _matrix(Hx, source_dtype), None
    else:
        x, w = _pair(Hx, Hw, source_dtype)
    resolved = True
    if w is None:
        w, resolved = numeric.weight_gram(W, lam_w)
    # Fit a frame at the requested precision, but never certify the cast
    # problem. Keep the original binary Grams for both roots and all scores.
    original = x, w
    x, w = x.to(dt), w.to(dt)
    if wide:
        # A shifted root includes its measured diagonal remainder. Reuse
        # that pair for fitting only when the cast preserves every entry.
        source_roots = tuple(_sketch_root(source) for source in original)
        fit_roots = tuple(root if source is fit or torch.equal(source, fit) else _sketch_root(fit)
                          for source, fit, root in zip(original, (x, w), source_roots))
    else:
        fit_roots = _chol(x.double()), _chol(w.double())
    d, dx, dw, u, v, a, b = _project(x, w, max(ranks), fit_roots, fast, seed, steps, mode_order)
    if not wide:
        source_roots = fit_roots if dt == torch.float64 else tuple(_chol(h) for h in original)
        floor = numeric.floor(*original, *source_roots)
    del fit_roots
    u = u.double()
    results = {}
    for r in ranks:
        c = 1.
        if 0 < r < n:
            ta, tb = _tail(dx.sum(), a, r), _tail(dw.sum(), b, r)
            if min(ta/float(dx.sum()), tb/float(dw.sum())) < 64*torch.finfo(dt).eps:
                # Rare cancellation fallback: project a Gram root instead.
                def remaining(h, scale):
                    root = _chol(h.double())*scale[:, None]
                    return float((root-u[:, :r] @ (u[:, :r].T @ root)).square().sum())
                ta = remaining(x, d.double().reciprocal())
                tb = remaining(w, d.double())
            if not min(ta, tb) > 0:
                raise ArithmeticError("unresolved tail energy")
            c = math.sqrt(ta/tb)
        scale = d.new_tensor(c)
        deff = d*scale.sqrt()
        ur = u[:, :r].to(dt).clone() if r else d.new_empty((n, 0))
        ratio = (v[:r]/c).to(dt).clone()
        sol = DLR(dx, dw, deff, ur, ratio, scale, fast, seed, steps, mode_order, max(ranks))
        if wide:
            sol = _factored_score(sol, *source_roots, g)
        else:
            sol = _scored(sol, _score(*original, sol.Tx, sol.Tw, g, roots=source_roots, floor=floor))
        if (not math.isfinite(sol.duality_residual) or not torch.isfinite(sol.J) or not torch.isfinite(sol.E_block)
                or sol.x_blocks.min() <= 0 or sol.y_blocks.min() <= 0):
            raise ArithmeticError("unresolved DLR energies; increase calibration precision")
        results[r] = _verified_weight(sol, resolved)
    return results


@_fixed_precision
def solve_bw_dlr(Hx, Hw=None, rank=None, W=None, lam_w=.02, randomized=None,
                 *, dtype=None, seed=0, steps=1, force_dense=False, mode_order="gain",
                 group_size=None):
    """Nested truncation in a dense or common Gaussian Ritz frame.

    Gain ordering is greedy, not a globally optimal subset search. The
    trace-optimal rescaling is conditional on the selected modes and frame.

    None selects a sketch above 2048. False is always dense. Independent
    sketches need not be nested; use solve_bw_dlr_path for a rank sweep.
    """
    numeric.flags(force_dense)
    if randomized is not None:
        numeric.flags(randomized)
    if randomized and force_dense:
        raise ValueError("conflicting projection requests")
    rank = min(64, _dimension(Hx)) if rank is None else rank
    return _dlr_family(Hx, Hw, [rank], W, lam_w, False if force_dense else randomized,
                       dtype, seed, 1 if steps is None else steps, mode_order, group_size)[rank]


solve_bw_dlr_path = _dlr_family


@_fixed_precision
def choose_kron_factors(d, group_size=32):
    """Prefer aligned power-of-two right factors so an exact Walsh rotation exists."""
    if not _int(d, 1) or not _int(group_size, 1):
        raise ValueError("invalid dimension")
    right = d & -d
    choices = []
    while right:
        if right >= min(group_size, d & -d):
            choices.append((d//right, right))
        right //= 2
    return min(choices, key=lambda pair: (sum(pair), pair[1] % 32 != 0, pair[1]))


def _hadamard(n, like):
    h = like.new_ones((1, 1))
    while h.size(0) < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h / math.sqrt(n)


def _partial(a, b, left):
    return torch.einsum("ijkl,jl->ik" if left else "ijkl,ik->jl", a, b)


def _inv(a):
    return torch.cholesky_inverse(_chol(a))


@dataclass(frozen=True)
class Kron(BlockScore):
    D: torch.Tensor
    AxL: torch.Tensor
    AxR: torch.Tensor
    AwL: torch.Tensor
    AwR: torch.Tensor
    history: tuple
    start: str
    half_step_residuals: tuple
    stopping_reason: str
    variant: str
    seed: int

    @property
    @_fixed_precision
    def M_L(self):
        return self.AwL @ self.AwL.T

    @property
    @_fixed_precision
    def M_R(self):
        return self.AwR @ self.AwR.T

    @property
    @_fixed_precision
    def Tx(self):
        return torch.kron(self.AxL.contiguous(), self.AxR.contiguous()) / self.D[:, None]

    @property
    @_fixed_precision
    def Tw(self):
        return torch.kron(self.AwL.contiguous(), self.AwR.contiguous()) * self.D[:, None]


def _unit_det(m):
    return m * (-torch.linalg.slogdet(m).logabsdet / len(m)).exp()


def _kron_start(x, w, l, r, d, iters, update_diag, tol):
    residuals = []
    reason = "iteration_limit"
    il = torch.eye(l, device=x.device, dtype=x.dtype)
    ir = torch.eye(r, device=x.device, dtype=x.dtype)
    ml, mr, li, ri = il, ir, il, ir
    a, b = (z.reshape(l, r, l, r) for z in _equilibrate(x, w, d))
    lx, lw = _chol(x), _chol(w)
    def objective(diag):
        # Positive contractions even when selecting starts/line-search steps.
        def trace(root, multiplier, lm, rm):
            z = (multiplier[:,None]*root).T.reshape(-1,l,r)
            return (lm.T @ z @ rm).square().sum()
        return (trace(lx, diag.reciprocal(), _chol(li), _chol(ri)) *
                trace(lw, diag, _chol(ml), _chol(mr)))
    best = (a.reshape_as(x).trace()*b.reshape_as(w).trace(), d, ml, mr)
    history = [best[0]]
    for _ in range(iters):
        prev_l, prev_r, prev_d = ml, mr, d
        ml, _ = _mean(_partial(a, ri, True), _partial(b, mr, True))
        ml = _unit_det(ml)
        li = _inv(ml)
        al, bl = _partial(a, li, False), _partial(b, ml, False)
        mr, _ = _mean(al, bl)
        mr = _unit_det(mr)
        ri = _inv(mr)
        value = objective(d)
        if update_diag:
            # Jacobi log-scale direction with backtracking on the actual trace product.
            # Optional, O(d^2) storage; no materialized kron during normal calibration.
            xx = a.reshape_as(x) * torch.kron(li.contiguous(), ri.contiguous())
            ww = b.reshape_as(w) * torch.kron(ml.contiguous(), mr.contiguous())
            direction = xx.sum(1)/xx.sum() - ww.sum(1)/ww.sum()
            direction = direction / direction.abs().amax().clamp_min(1e-15)
            for j in range(14):
                ratio = (direction * (0.5**j)).exp()
                trial = objective(d*ratio)
                if trial < value:
                    d, value = d*ratio, trial
                    a, b = (z.reshape(l, r, l, r) for z in _equilibrate(x, w, d))
                    break
        if value < best[0]:
            best = (value, d, ml, mr)
        history.append(value)
        residuals.append((float((ml-prev_l).norm()/prev_l.norm()),
                          float((mr-prev_r).norm()/prev_r.norm())))
        if max(*residuals[-1], float((d/prev_d).log().abs().max())) <= tol:
            reason = "residual"
            break
    return (*best, tuple(history), tuple(residuals), reason)


@torch.no_grad()
@_fixed_precision
def solve_bw_dkron(Hx, Hw, d1=None, d2=None, iters=5, *, dtype=None, seed=0,
                   mix=True, update_diag=False, pure=False, tol=1e-9, group_size=None):
    """Alternate exact SPD factor solves. Keep best iterate across CS and identity starts."""
    x, w = _pair(Hx, Hw, torch.float64)
    out = _precision(Hx, Hw, dtype)
    _chol(x)
    _chol(w)
    numeric.flags(mix, update_diag, pure)
    _seed(seed)
    tol = numeric.scalar(tol)
    if not 0 <= tol < math.inf or (pure and update_diag):
        raise ValueError("invalid tolerance or pure/moving diagonal conflict")
    if d1 is None and d2 is None:
        d1, d2 = choose_kron_factors(len(x), group_size or 32)
    if not _int(d1, 1) or not _int(d2, 1) or d1*d2 != len(x) or not _int(iters):
        raise ValueError("invalid factors or iterations")
    if mix and d2 & (d2-1):
        raise ValueError("Walsh mixing requires power-of-two d2; pass mix=False")
    candidates = [("identity", torch.ones_like(x.diagonal()))]
    if not pure:
        candidates.append(("cs", _cs(x.diagonal(), w.diagonal())))
    results = [(_kron_start(x, w, d1, d2, d, iters, update_diag, tol), name)
               for name, d in candidates]
    (obj, d, ml, mr, hist, res, reason), start = min(results, key=lambda entry: entry[0][0])
    l, u = _spectral(ml)
    r, v = _spectral(mr)
    axl, awl = _rebuild(u, l.rsqrt()), _rebuild(u, l.sqrt())
    axr, awr = _rebuild(v, r.rsqrt()), _rebuild(v, r.sqrt())
    unmixed = axl, axr, awl, awr
    if mix:
        q = _qr(_normal(x, d1, d1, seed))
        h = _hadamard(d2, x)
        axl, awl, axr, awr = axl @ q, awl @ q, axr @ h, awr @ h
    variant = "pure" if pure else ("moving_diagonal" if update_diag else "fixed_diagonal")
    empty = x.new_empty(0)
    sol = Kron(empty, empty, *(z.to(out) for z in (d, axl, axr, awl, awr)),
               hist, start, res, reason, variant, seed)
    score = _score(x, w, sol.Tx, sol.Tw, group_size)
    # A common rotation can destroy numerical duality across widely
    # separated binades. Retry the same iterate without that rotation.
    if mix and score.duality_residual > (2e-5 if out == torch.float32 else 2e-10):
        alt = Kron(empty, empty, d.to(out), *(z.to(out) for z in unmixed),
                   hist, start, res, reason, variant+"_unmixed_retry", seed)
        check = _score(x, w, alt.Tx, alt.Tw, group_size)
        if check.duality_residual < score.duality_residual:
            return _scored(alt, check)
    return _scored(sol, score)


@dataclass(frozen=True)
class Shared:
    solution: BWFull | None
    penalty_ratio: torch.Tensor | None
    aggregate: torch.Tensor
    weights: tuple
    gl_bound: torch.Tensor
    infimum_only: bool

    def __post_init__(self):
        if (not numeric.floating(self.aggregate) or not numeric.floating(self.gl_bound)
                or self.penalty_ratio is not None and not numeric.floating(self.penalty_ratio)
                or any(isinstance(v, torch.Tensor) and not numeric.floating(v)
                       for v in vars(self).values())):
            raise ValueError("invalid shared result tensor layout")

    @property
    def attained(self):
        return not self.infimum_only

    @property
    def certified(self):
        return self.solution is not None and self.solution.certified

    @property
    def certification_note(self):
        return "infimum only" if self.infimum_only else self.solution.certification_note

    @property
    def gl_floor(self):
        return self.gl_bound

    def __getattr__(self, name):
        if name in ("Tx", "Tw", "M", "E_block", "J", "objective", "balanced_proxy",
                    "x_blocks", "y_blocks", "certified", "gl_floor", "J_over_K"):
            if self.solution is None:
                raise ValueError("singular aggregate: infimum only")
            return getattr(self.solution, name)
        raise AttributeError(name)


def _coefficients(values, size, *, integral=False):
    """Freeze a real vector without type promotion across its entries."""
    if isinstance(values, torch.Tensor):
        if not numeric.real_tensor(values, 1):
            raise ValueError("invalid coefficient tensor")
        values = values.tolist()
    values = numeric.sequence(values)
    if len(values) != size:
        raise ValueError("incorrect coefficient count")
    result = []
    for v in values:
        if isinstance(v, torch.Tensor):
            if not numeric.real_tensor(v, 0):
                raise ValueError("invalid coefficient")
            v = v.item()
        if isinstance(v, bool) or not isinstance(v, Real):
            raise ValueError("expected non-boolean real coefficient")
        if isinstance(v, Integral) and integral:
            value = int(v)
        else:
            value = numeric.scalar(v)
            if (int(v) if isinstance(v, Integral) else v) != value:
                raise ValueError("inexact coefficient conversion")
        if value < 0:
            raise ValueError("negative coefficient")
        result.append(value)
    if not any(result):
        raise ValueError("zero coefficient vector")
    return tuple(result)


def _aggregate(Hx, grams, weights, dtype):
    if not grams:
        raise ValueError("empty Gram list")
    coeff = (1.,)*len(grams) if weights is None else _coefficients(weights, len(grams))
    if not sum(coeff) < math.inf:
        raise ValueError("invalid sharing weights")
    dt = _precision(Hx, Hx, dtype)
    total = torch.zeros_like(Hx, dtype=torch.float64)
    terms = []
    for c, gram in zip(coeff, grams):
        if not numeric.floating(gram) or gram.shape != Hx.shape:
            raise ValueError("incompatible Grams")
        if c == 0:
            continue
        if dtype is None:
            dt = torch.promote_types(dt, gram.dtype)
        a = _matrix(gram, torch.float64)
        root = _root_psd(a)
        d = a.diagonal()
        if c != 1. and ((d > 0) & (d*c < numeric.TINY)).any():
            raise ValueError("unresolved aggregate: weighted diagonal underflow")
        terms.append((c, root))
        total.add_(a, alpha=c)
    if not torch.isfinite(total).all():
        raise ValueError("nonfinite weighted aggregate")
    return total, coeff, terms, dt


def _sum_rank(agg, weights, grams, *, strict):
    """Resolve rank on the FP64 sum and original summands, never a fit cast."""
    inputs = [(c, _matrix(h, torch.float64)) for c,h in zip(weights,grams) if c > 0]
    try:
        la = _chol(agg)
    except ValueError as exc:
        if strict:
            raise ValueError("strict fit requires a resolved SPD aggregate") from exc
        return numeric.singular_sum(agg, inputs), inputs, True
    numeric.check_spd_sum(agg, inputs)
    return la, inputs, False


@torch.no_grad()
@_fixed_precision
def solve_bw_shared(Hx, Hw_list, weights=None, *, dtype=None, group_size=None,
                    balance_blocks=False):
    """Active PSD terms, SPD Hx. Nonzero singular sums have only an infimum."""
    x = _matrix(Hx, torch.float64)
    lx = _chol(x)
    numeric.flags(balance_blocks)
    g = _group(len(x), group_size)
    Hw_list = numeric.sequence(Hw_list)
    agg, weights, terms, dt = _aggregate(Hx, Hw_list, weights, dtype)
    if not agg.any():
        if any(factor.any() for _, factor in terms):
            raise ValueError("unresolved aggregate: active terms underflowed")
        # Every metric minimizes. There is no defined sharing ratio.
        identity = torch.eye(len(x), dtype=dt)
        # Identity energies are diagonal sums. A diagnostic block or total
        # may be +inf, but the objective is exactly zero before any product.
        xb = _blocks(x.diagonal(), g)
        z = BlockScore(xb, torch.zeros_like(xb), duality_residual=0.)
        zero = x.new_zeros(())
        distance = float(_trace_root(x))
        sol = BWFull(z.x_blocks, z.y_blocks, identity, identity, zero, x.new_zeros(len(x)),
                     zero, 0, 0., 1., distance, 0., None,
                     0., None, zero, None, certified=False,
                     metric_distance=distance, stored_distance=distance, loewner_residual=1.,
                     certification_note="zero aggregate: any metric minimizes; no SPD certificate",
                     duality_residual=z.duality_residual)
        return Shared(sol, None, agg, weights, zero, False)
    la, inputs, singular = _sum_rank(agg, weights, Hw_list, strict=False)

    independent = sum(numeric.psd_value(x,h,lx,l,c)
                      for (c,h), (_,l) in zip(inputs, terms))
    joint = numeric.psd_value(x,agg,lx,la)
    if independent <= 0 or joint <= 0:
        raise ValueError("unresolved sharing objective")
    value = numeric.binary64(joint, "shared floor", preserve_positive=True)
    r = numeric.binary64(joint/independent, "sharing penalty")
    if r < 1-2e-11 or (len(inputs) == 1 and abs(r-1) > 2e-11):
        raise ValueError("unresolved shared/independent objective comparison")
    # Enforce the analytic inequality only within the verified roundoff band.
    ratio = x.new_tensor(max(1., r))
    if singular:
        return Shared(None, ratio, agg, weights, x.new_tensor(value), True)
    sol = solve_bw_full(x, agg, dtype=dt, group_size=group_size, balance_blocks=balance_blocks)
    if not math.isclose(float(sol.gl_bound), value, rel_tol=2e-10):
        raise ValueError("unresolved aggregate fidelity")
    return Shared(sol, ratio, agg, weights, sol.gl_bound, False)


@torch.no_grad()
@_fixed_precision
def solve_bw_minimax_shrink(Hx, lam_x=.05, *, dtype=None):
    """Box ceiling only, not a shrink-segment minimax solve."""
    lam_x = numeric.scalar(lam_x)
    if not 0 <= lam_x <= 1:
        raise ValueError("invalid shrinkage")
    x = _matrix(Hx, torch.float64)
    _root_psd(x)  # validate before narrowing
    result = numeric.shrink(x, lam_x, dtype=_precision(Hx, Hx, dtype))
    _root_psd(result)  # entrywise rounding need not preserve PSD
    return result


def _lattice(values):
    ratios = [v.as_integer_ratio() for v in values]
    unit = max(d for _,d in ratios)
    return [p*(unit//d) for p,d in ratios], unit


def _fisher_tensor(entries, dt):
    """One rounding of each rational; reject lost components, not just lost trace."""
    limit = torch.finfo(dt)
    def narrow(v):
        if not v:
            return 0.
        if abs(v) > limit.max:
            raise ValueError("Fisher entry exceeds output range")
        y = numeric.rounded_entry(v, dt)
        if abs(Fraction(y)-v) > abs(v)*Fraction(limit.eps)*4:
            raise ValueError("unresolved Fisher entry after rounding")
        return y
    return torch.tensor([[narrow(v) for v in row] for row in entries], dtype=dt)


@torch.no_grad()
@_fixed_precision
def compute_fisher_weight_gram(W, out_fisher_diag, lam_w=.02, *, dtype=None,
                               normalize=True, return_info=False):
    """Exact binary contraction, mass division and ridge before output rounding.

    Return raw-unit evidence separately: raw_exact and ridge_bias_exact
    are immutable rational rows. A missing tensor projection (None) means
    it cannot faithfully represent that evidence in the selected dtype.
    """
    lam = Fraction(numeric.scalar(lam_w))
    numeric.flags(normalize, return_info)
    if (not numeric.floating(W) or W.ndim != 2 or not min(W.shape) or not W.is_floating_point() or W.device.type != "cpu"
            or not 0 <= lam <= 1 or not torch.isfinite(W).all()):
        raise ValueError("invalid weight or shrinkage")
    dt = _precision(W, W, dtype)
    m,n = W.shape
    f = _coefficients(out_fisher_diag, m, integral=True)
    if m*n*n > 4_000_000:
        raise ValueError("unresolved Fisher contraction: exact work limit")
    coeff, uf = _lattice(f)
    mass = Fraction(sum(coeff), uf) if normalize else Fraction(1)
    data, uw = _lattice(W.flatten().tolist())
    cols = [data[i::n] for i in range(n)]
    raw = [[None]*n for _ in cols]
    for i, col in enumerate(cols):
        weighted = [c*v for c,v in zip(coeff,col)]
        for j in range(i,n):
            dot = sum(a*b for a,b in zip(weighted,cols[j]))
            raw[i][j] = raw[j][i] = Fraction(dot, uf*uw**2)
    mean = sum(raw[i][i] for i in range(n))/n
    if not mean/mass > 0:
        raise ValueError("zero or invalid Fisher energy; no relative ridge exists")
    shrunk = [[(1-lam)*v + (lam*mean if i==j else 0)
               for j,v in enumerate(row)] for i,row in enumerate(raw)]
    h = _fisher_tensor([[v/mass for v in row] for row in shrunk], dt)
    if not 0 < h.trace() < math.inf:
        raise ValueError("invalid delivered Fisher trace")
    _root_psd(h)
    if not return_info:
        return h
    norm = numeric.binary64(mass, "Fisher normalization", preserve_positive=True)
    bias = [[a-b for a,b in zip(x,y)] for x,y in zip(shrunk,raw)]
    def evidence(rows, gram=False):
        if any(abs(v) > torch.finfo(dt).max for row in rows for v in row):
            raise ValueError("raw Fisher evidence exceeds output range")
        try:
            t = _fisher_tensor(rows, dt)
            if gram:
                _root_psd(t)
            return t
        except ValueError:
            return None  # exact rational provenance remains available
    return h, dict(raw=evidence(raw, True), normalization=norm, normalization_exact=mass,
                   ridge_bias=evidence(bias),
                   raw_exact=tuple(map(tuple,raw)), ridge_bias_exact=tuple(map(tuple,bias)))
