"""Frozen inference modules. Weights are QDQ buffers, not native packed GEMMs."""
from dataclasses import dataclass
from collections import OrderedDict
from collections.abc import Mapping
import hashlib
from types import MappingProxyType

from ._numerics import dense_cpu, scalar, _fixed_precision, floating, flags, sequence
import math

import torch
from torch import nn
from torch.nn import functional as F

from .quant import ScaleAudit, MX_RMS_C, NV_RMS_C, quantize_mxfp4, quantize_nvfp4
from .solvers import (_seed, _dimension, BWFull, DLR, Kron, Shared, _aggregate, _sum_rank, _coefficients, _int, cs_diagonal, choose_kron_factors, solve_bw_dlr, solve_bw_dkron,
                      solve_bw_full, solve_bw_shared)


def rotate_butterfly(x, width=None):
    """Normalized Walsh transform on contiguous power-of-two chunks."""
    if not floating(x) or not x.ndim or not x.size(-1) or not x.isfinite().all():
        raise ValueError("expected finite CPU activation with positive width")
    n = x.size(-1)
    width = (n & -n) if width is None else width
    if not _int(width, 1) or not x.is_floating_point() or width & (width-1) or n % width:
        raise ValueError("butterfly width must be a power of two dividing d")
    z = x.float() if x.element_size() < 4 else x
    step = 1
    while step < width:
        a, b = z.reshape(-1, 2, step).unbind(1)
        z = torch.stack((a+b, a-b), dim=1)
        step *= 2
    y = (z.reshape_as(x) * (1/math.sqrt(width))).to(x.dtype)
    if not torch.isfinite(y).all():
        raise ArithmeticError("butterfly output outside destination range")
    return y


def rotate_h32(x):
    return rotate_butterfly(x, 32)


def smooth_diagonal(x_peak, w_peak, alpha=.5):
    alpha = scalar(alpha)
    if (not floating(x_peak) or not floating(w_peak) or not 0 <= alpha <= 1
            or x_peak.shape != w_peak.shape or x_peak.ndim != 1 or not x_peak.numel()):
        raise ValueError("expected peak vectors and 0 <= alpha <= 1")
    if not bool(((x_peak > 0) & (w_peak > 0) & torch.isfinite(x_peak) & torch.isfinite(w_peak)).all()):
        raise ValueError("peaks must be positive finite")
    result = x_peak.pow(alpha) / w_peak.pow(1-alpha)
    if not ((result > 0) & result.isfinite()).all():
        raise ValueError("unrepresentable smoothing")
    return result


def _kron(x, l, r):
    z = x.reshape(-1, l.shape[0], r.shape[0])
    return ((l.T @ z) @ r).reshape_as(x)


@dataclass(frozen=True)
class Flops:
    baseline: int
    matmul: int
    elementwise: int
    parameters: int

    @property
    def extra(self):
        return self.matmul + self.elementwise

    @property
    def overhead(self):
        return self.extra / self.baseline

    @property
    def matmul_percent(self):
        return 100*self.matmul/self.baseline

    @property
    def percent(self):
        return 100*self.overhead

    @property
    def parameter_percent(self):
        return 200*self.parameters/self.baseline


def compute_layer_flops_overhead(m, d, kind, *, rank=None, d1=None, d2=None, balance_blocks=False):
    """One token, 2 FLOPs/MAC; m=sum of output widths when sharing.

    Extra floating scalars are resident transform buffers only. No bias,
    data moves, scale-code construction, quantizer arithmetic, or offline calibration.
    """
    flags(balance_blocks)
    if type(kind) is not str or not _int(m, 1) or not _int(d, 1):
        raise ValueError("positive dimensions required")
    mm = ew = storage = 0
    if kind == "quarot":
        ew = d*((d & -d).bit_length()-1 + 2)  # sign, butterfly stages, normalization
        storage = d
    elif kind == "sq_h32":
        if d % 32:
            raise ValueError("expected multiple of 32")
        ew, storage = 7*d, d
    elif kind == "cs_diag":
        ew, storage = d, d
    elif kind == "bw_dlr":
        rank = min(64, d) if rank is None else rank
        if not _int(rank) or rank > d:
            raise ValueError("invalid rank")
        mm, ew, storage = 4*d*rank, 2*d+rank, d+d*rank+rank
    elif kind == "bw_dkron":
        if d1 is None and d2 is None:
            d1, d2 = choose_kron_factors(d)
        if not _int(d1, 1) or not _int(d2, 1) or d1*d2 != d:
            raise ValueError("invalid factors")
        mm, ew, storage = 2*d*(d1+d2), d, d+d1*d1+d2*d2
    elif kind in ("bw_full", "shared_bw_full"):
        mm, storage = 2*d*d, d*d
    elif kind != "identity":
        raise ValueError("unknown transform")
    if balance_blocks:
        if kind not in ("bw_full", "shared_bw_full"):
            raise ValueError("A2 equalizer is a full-solver option")
        mm += 2*d*d
        storage += d*d
    return Flops(2*m*d, mm, ew, storage)


def _signs(d, seed, like):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(2, (d,), generator=gen)*2-1).to(like)


def _policy(quantizer, mode, rms_c, tensor_gain):
    if quantizer == "mxfp4":
        if tensor_gain is not None:
            raise ValueError("tensor_gain applies only to NVFP4")
        g, c, modes = 32, MX_RMS_C, ("ocp", "rms", "opt_e8m0")
    elif quantizer == "nvfp4":
        g, c, modes = 16, NV_RMS_C, ("max", "rms", "opt_e4m3", "opt_e4m3_local")
        if tensor_gain is not None and not 0 < tensor_gain < math.inf:
            raise ValueError("invalid tensor gain")
    else:
        raise ValueError("unknown quantizer")
    mode = modes[0] if mode is None else mode
    c = c if rms_c is None else scalar(rms_c, positive=True)
    if mode not in modes or not 0 < c < math.inf:
        raise ValueError("invalid mode or multiplier")
    return g, mode, c


@dataclass(frozen=True)
class _Pending:
    owner: nn.Module
    buffers: dict
    snapshot: tuple | None
    digest: str | None
    assign: bool


def _metadata(meta):
    if type(meta) is not dict:
        raise RuntimeError("invalid frozen module metadata")
    # Consume the recursive transient even before a failing version check.
    assign = meta.pop("assign_to_params_buffers", False)
    if (type(meta.get("version", 1)) is not int or meta.get("version", 1) != 1
            or type(assign) is not bool):
        raise RuntimeError("invalid frozen module metadata")
    return assign


class _Input(nn.Module):
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # The recursive loader may fail even BEFORE entering this child
        # (e.g. assign=True with malformed metadata). No earlier writes.
        pending = state_dict.get(prefix+"_pending")
        if type(pending) is not _Pending or pending.owner.input is not self:
            raise RuntimeError("load the complete frozen operator")
        _metadata(local_metadata)
        pending.owner._commit(pending)


    def __init__(self, contract, buffers, audit, dtype):
        super().__init__()
        self._contract = contract.copy()
        self.audit = audit
        if str(dtype) != contract["compute_dtype"]:
            raise ValueError("inconsistent compute dtype")
        for name, tensor in buffers.items():
            self.register_buffer(name, tensor.detach().clone(memory_format=torch.contiguous_format))

    # Dispatch and export read the same policy, with no writable mirror.
    kind = property(lambda self: self._contract["kind"])
    quantizer = property(lambda self: self._contract["quantizer"])
    mode = property(lambda self: self._contract["mode"])
    dtype = property(lambda self: {"torch.float32": torch.float32,
                                   "torch.float64": torch.float64}[self._contract["compute_dtype"]])

    @property
    def contract(self):
        return MappingProxyType(self._contract)

    def _apply(self, fn, recurse=True):
        # Probe even identity operators, which own no transform buffers.
        probe = fn(torch.empty(0, dtype=self.dtype, device="cpu"))
        if probe.dtype != self.dtype or probe.device.type != "cpu":
            raise RuntimeError("frozen precision/device; rebuild from calibration")
        return super()._apply(fn, recurse)

    @_fixed_precision
    def quantize(self, x):
        if x.dtype != self.dtype:
            raise ValueError("transform precision drift")
        result = self._quantize(x)
        if result.dtype != self.dtype:
            raise ValueError("QDQ precision drift")
        return result

    def _quantize(self, x):
        kw = dict(mode=self.mode, rms_c=self.contract["rms_c"], audit=self.audit)
        if self.quantizer == "mxfp4":
            return quantize_mxfp4(x, **kw)
        return quantize_nvfp4(x, tensor_gain=self.contract["tensor_gain"],
                              arithmetic_mode=self.contract["arithmetic_mode"], **kw)

    @_fixed_precision
    def transform(self, x):
        if (not floating(x) or not x.ndim
                or x.shape[-1] != self.contract["d"]):
            raise ValueError("incompatible activation")
        x = x.to(self.dtype)
        if self.kind == "identity":
            return x
        if self.kind in ("bw_full", "shared_bw_full"):
            y = x @ self.matrix
            return y @ self.post if self.contract["balance_blocks"] else y
        z = x * self.scale
        if self.kind == "quarot":
            return rotate_butterfly(z)
        if self.kind == "sq_h32":
            return rotate_h32(z)
        if self.kind == "bw_dlr":
            return z + ((z @ self.U)*self.coef) @ self.U.T
        if self.kind == "bw_dkron":
            return _kron(z, self.left, self.right)
        return z

    @_fixed_precision
    def forward(self, x):
        return self.quantize(self.transform(x))


def _validate_solution(kind, solution, d):
    typ = {"bw_full": BWFull, "shared_bw_full": BWFull, "bw_dkron": Kron,
           "bw_dlr": DLR, "sq_h32": torch.Tensor, "cs_diag": torch.Tensor}.get(kind)
    if typ is None or not isinstance(solution, typ):
        raise ValueError("unexpected solution type")
    # Validate *all* tensor layouts first, including auxiliary score
    # fields. rank and len(AxL) themselves read backend-specific sizes.
    tensors = (solution,) if typ is torch.Tensor else tuple(
        t for t in vars(solution).values() if isinstance(t, torch.Tensor))
    if not all(floating(t) for t in tensors):
        raise ValueError("invalid solution tensor layout")
    positive = ()
    if typ is DLR:
        if not floating(solution.U) or solution.U.ndim != 2:
            raise ValueError("invalid DLR frame")
        r = solution.rank
        if r > d:
            raise ValueError("invalid DLR rank")
        fields = [(solution.D, (d,)), (solution.U, (d, r)), (solution.eigenvalues, (r,)),
                  (solution.tail_scale, ())]
        positive = solution.D, solution.eigenvalues, solution.tail_scale
    elif typ is Kron:
        if not all(floating(t) and t.ndim == 2 for t in (solution.AxL, solution.AxR)):
            raise ValueError("invalid Kron factors")
        l, r = len(solution.AxL), len(solution.AxR)
        if l*r != d:
            raise ValueError("invalid Kron dimensions")
        fields = [(solution.D, (d,)), (solution.AxL, (l,l)), (solution.AwL, (l,l)),
                  (solution.AxR, (r,r)), (solution.AwR, (r,r))]
        positive = (solution.D,)
    elif typ is BWFull:
        fields = [(solution.Tx, (d,d)), (solution.Tw, (d,d))]
        if solution.balancer is not None:
            fields.extend([(solution.base_tx, (d,d)), (solution.balancer, (d,d))])
    else:
        fields = [(solution, (d,))]
        positive = (solution,)
    if any(not floating(a) or a.shape != shape or a.dtype != fields[0][0].dtype
           or not a.isfinite().all() for a, shape in fields):
        raise ValueError("invalid solution dimensions, precision or values")
    if any((a <= 0).any() for a in positive):
        raise ValueError("nonpositive solution factor")
    return fields[0][0].dtype


@_fixed_precision
def _check_factors(buffers, error, solver_dtype):
    """Reject impossible maps before construction or a checkpoint commit."""
    for name in ("matrix", "left", "right"):
        if name not in buffers:
            continue
        a = buffers[name].double()
        # Equilibrate both axes before numerical rank testing so a wide
        # diagonal spread alone cannot make a column look dependent.
        for axis in (1, 0):
            scale = a.abs().amax(axis, keepdim=True)
            if not (scale > 0).all():
                raise error("zero row or column in "+name)
            a = a/scale
        if torch.linalg.matrix_rank(a) != len(a):
            raise error("singular or unresolved "+name)
    for name in ("post", "U"):
        if name not in buffers or not buffers[name].numel():
            continue
        a = buffers[name]
        tol = 2e-10 if a.dtype == torch.float64 and solver_dtype == str(torch.float64) else 2e-5
        residual = a.double().T @ a.double()-torch.eye(a.shape[1], dtype=torch.float64)
        if not (residual.abs() <= tol).all():
            raise error("nonorthogonal "+name)
    if "coef" in buffers and (buffers["coef"] <= -1).any():
        raise error("nonpositive DLR multiplier")
    if "coef" in buffers and buffers["coef"].numel():
        _positive_core(buffers["U"], buffers["coef"], error)


def _positive_core(u, coef, error):
    """I + U C U.T acts as I off span(Q) and I + R C R.T on it."""
    # Widen the delivered entries, not the pre-cast solution. Near-unit
    # columns do not make a nearly cancelling negative update positive.
    _, r = torch.linalg.qr(u.double(), mode="reduced")
    c = coef.double()
    core = (r*c) @ r.T
    core = core*.5 + core.T*.5
    core.diagonal().add_(1)
    # Reserve delivery-precision slack for both dot products and the
    # final addition. Bound |A| |C| |A|.T by its largest row sum without
    # forming a d x d matrix (A = U for application, R for assembly).
    def envelope(a):
        b = a.abs()
        return (b @ (c.abs()*b.sum(0))).max()
    size = 1 + torch.maximum(envelope(u.double()), envelope(r))
    margin = 4*(sum(u.shape)+2)*torch.finfo(u.dtype).eps*size
    core.diagonal().sub_(margin)
    if not core.isfinite().all() or torch.linalg.cholesky_ex(core).info.item():
        raise error("unresolved positive DLR core")


def _check_pair(op, solution, transform):
    """Check both delivered sides before any weight QDQ or audit commit."""
    dt = op.dtype
    solver = op.contract["solver_dtype"]
    d = op.contract["d"]
    tol = 2e-5 if dt == torch.float32 else 2e-10
    if isinstance(solution, BWFull):
        tw = solution.Tw.to(dt)
        _check_factors(dict(matrix=tw), ValueError, solver)
        tx = op.matrix
        if solution.balancer is not None:
            tx = op.matrix @ op.post
            claimed = solution.Tx.to(dt)
            if (not torch.equal(solution.Tx, solution.base_tx @ solution.balancer)
                    or not torch.allclose(claimed, tx, rtol=tol, atol=tol)):
                raise ValueError("inconsistent balanced Tx")
            _check_factors(dict(matrix=claimed), ValueError, solver)
    elif isinstance(solution, Kron):
        _check_factors(dict(left=solution.AwL.to(dt), right=solution.AwR.to(dt)),
                       ValueError, solver)
    elif isinstance(solution, DLR):
        cw = solution.alpha_w.to(dt)
        _check_factors(dict(U=op.U, coef=cw), ValueError, solver)
    else:
        return

    def dual(product):
        product.diagonal().sub_(1)
        if not (product.abs() <= tol).all():
            raise ValueError("paired duality failed at compute precision")

    if isinstance(solution, DLR) and d > 2048:
        # Apply the transposed partner in tiles, in both directions. No
        # dense cubic multiply on a wide standalone sketch.
        u = op.U
        for start in range(0, d, 256):
            stop = min(start+256, d)
            rows = u.new_zeros((stop-start, d))
            rows[:, start:stop].fill_diagonal_(1)
            for z, c, scale in ((op.transform(rows), cw, solution.D.to(dt)),
                                (transform(rows), op.coef, op.scale)):
                residual = (z + ((z @ u)*c) @ u.T)*scale - rows
                if not (residual.abs() <= tol).all():
                    raise ValueError("wide paired duality failed at compute precision")
        return
    if not isinstance(solution, BWFull):
        eye = torch.eye(d, dtype=dt)
        tx, tw = op.transform(eye), transform(eye)
    dual(tx @ tw.T)


@torch.no_grad()
@_fixed_precision
def _preflight(kind, solution, d, dtype, seed, balance_blocks, *, input_dtype=torch.float32):
    """Build and check the actual row maps without weights, QDQ or audit writes.

    A fixed compute dtype overrides promotion. Keep the cloned activation
    buffers and the partner callable: construction uses exactly this pair.
    """
    full = kind in ("bw_full", "shared_bw_full")
    if solution is None and kind not in ("identity", "quarot"):
        raise ValueError("missing transform solution")
    dt = torch.promote_types(input_dtype, torch.float32)
    solver_dtype = None
    if solution is not None:
        solver_dtype = _validate_solution(kind, solution, d)
        dt = torch.promote_types(dt, solver_dtype)
    if dtype is not None:
        dt = dtype
    if balance_blocks and (not full or solution.balancer is None):
        raise ValueError("requested equalizer missing from solution")
    balance_blocks = full and solution.balancer is not None
    buffers = {}
    rank_path = None
    if kind == "identity":
        def transform(w):
            return w
    elif kind == "quarot":
        signs = _signs(d, seed, torch.empty(0, dtype=dt))
        buffers = dict(scale=signs)

        def transform(w):
            return rotate_butterfly(w*signs)
    elif kind in ("sq_h32", "cs_diag"):
        diag = solution.to(dt)
        buffers = dict(scale=diag.reciprocal())

        def transform(w):
            z = w*diag
            return rotate_h32(z) if kind == "sq_h32" else z
    elif kind == "bw_dlr":
        rank, seed = solution.rank, solution.seed
        rank_path = (rank, solution.frame_rank, solution.randomized, solution.steps,
                     solution.mode_order, float(solution.tail_scale))
        u = solution.U.to(dt)
        cw = solution.alpha_w.to(dt)
        if not (1 + cw > 0).all():
            raise ValueError("nonpositive converted DLR weight multiplier")
        buffers = dict(scale=solution.D.to(dt).reciprocal(), U=u, coef=solution.alpha_x.to(dt))

        def transform(w):
            z = w*solution.D.to(dt)
            return z + ((z @ u)*cw) @ u.T
    elif kind == "bw_dkron":
        seed = solution.seed
        buffers = dict(scale=solution.D.to(dt).reciprocal(), left=solution.AxL.to(dt),
                       right=solution.AxR.to(dt))

        def transform(w):
            return _kron(w*solution.D.to(dt), solution.AwL.to(dt), solution.AwR.to(dt))
    elif full:
        if balance_blocks:
            buffers = dict(matrix=solution.base_tx.to(dt), post=solution.balancer.to(dt))
        else:
            buffers = dict(matrix=solution.Tx.to(dt))

        def transform(w):
            return w @ solution.Tw.to(dt)
    else:
        raise ValueError("unknown transform")
    # Check the buffers actually used, not only their source precision.
    if any(t.dtype != dt or not t.isfinite().all() for t in buffers.values()):
        raise ValueError("nonfinite transform after cast or inversion")
    if "scale" in buffers and (buffers["scale"] == 0).any():
        raise ValueError("zero transform after cast or inversion")
    if full:
        paired = (solution.Tw,)
    elif kind == "bw_dlr":
        paired = (solution.D, solution.alpha_w)
    elif kind == "bw_dkron":
        paired = (solution.D, solution.AwL, solution.AwR)
    else:
        paired = ()
    if any(not t.to(dt).isfinite().all() for t in paired):
        raise ValueError("weight map outside compute precision")
    _check_factors(buffers, ValueError, str(solver_dtype))
    contract = dict(kind=kind, d=d, balance_blocks=balance_blocks, seed=seed,
                    rank_path=rank_path, solver_dtype=str(solver_dtype), compute_dtype=str(dt))
    op = _Input(contract, buffers, None, dt)
    _check_pair(op, solution, transform)
    return op, transform


@torch.no_grad()
@_fixed_precision
def _prepare(matrices, *, kind="identity", quantizer="mxfp4", mode=None, solution=None,
             Hx=None, Hw=None, x_peak=None, w_peak=None, alpha=.5, rank=None, seed=0,
             d1=None, d2=None, iters=5, rms_c=None, tensor_gain=None, weights=None,
             audit=None, balance_blocks=False, randomized=None, steps=1, mode_order="gain",
             dtype=None, compute_dtype=None, weight_cast_policy="to_compute",
             arithmetic_mode="reference", audit_policy=None, fisher_normalization=1.,
             calibration_id=None):
    if calibration_id is not None and (type(calibration_id) is not bytes or len(calibration_id) != 32):
        raise ValueError("invalid Fisher calibration ID")
    _seed(seed)
    flags(balance_blocks)
    if randomized is not None:
        flags(randomized)
    alpha = scalar(alpha)
    if (not 0 <= alpha <= 1 or not _int(iters) or not _int(steps)
            or type(kind) is not str or type(quantizer) is not str):
        raise ValueError("invalid layer policy")
    if compute_dtype is not None:
        if dtype is not None and dtype != compute_dtype:
            raise ValueError("ambiguous compute dtype")
        dtype = compute_dtype
    if (dtype not in (None, torch.float32, torch.float64)
            or weight_cast_policy != "to_compute"
            or arithmetic_mode not in ("reference", "fp32_fast")
            or quantizer != "nvfp4" and arithmetic_mode != "reference"):
        raise ValueError("unsupported precision, cast or arithmetic policy")
    if audit_policy is None:
        audit_policy = "deferred" if audit is not None else "raise"
    if audit_policy == "deferred" and audit is None:
        audit = ScaleAudit()
    if (audit_policy not in ("raise", "deferred") or
            (audit is not None and (audit_policy != "deferred" or not isinstance(audit, ScaleAudit)))):
        raise ValueError("inconsistent scale audit policy")
    if tensor_gain is not None:
        tensor_gain = scalar(tensor_gain, positive=True)
    fisher_normalization = scalar(fisher_normalization, positive=True)
    group, mode, rms_c = _policy(quantizer, mode, rms_c, tensor_gain)
    ref = matrices[0]
    if (not floating(ref) or ref.ndim != 2 or ref.device.type != "cpu" or not ref.is_floating_point()
            or not ref.shape[1] or ref.shape[1] % group or type(seed) is not int):
        raise ValueError("invalid weight, seed or quantizer width")
    d = ref.shape[1]
    if any(not floating(w) or w.ndim != 2 or w.shape[1] != d or not len(w) or w.device != ref.device
           or w.dtype != ref.dtype or not torch.isfinite(w).all() for w in matrices):
        raise ValueError("incompatible group weights")
    if weights is not None:
        weights = _coefficients(weights, len(matrices))
    if isinstance(solution, Shared):
        if solution.infimum_only:
            raise ValueError("no finite shared solution")
        if weights is not None and tuple(weights) != solution.weights:
            raise ValueError("shared weights disagree")
        weights, solution = _coefficients(solution.weights, len(matrices)), solution.solution
    full = kind in ("bw_full", "shared_bw_full")
    if Hx is not None and _dimension(Hx) != d:
        raise ValueError("incompatible calibration width")
    if isinstance(Hw, torch.Tensor) and _dimension(Hw) != d:
        raise ValueError("incompatible weight Gram")
    fit_dtype = dtype
    if Hw is not None and not isinstance(Hw, torch.Tensor):
        Hw = sequence(Hw)
        if len(Hw) != len(matrices) or Hx is None:
            raise ValueError("one Gram per output required")
        if solution is None and full:
            p = solve_bw_shared(Hx, Hw, weights, dtype=dtype, group_size=group,
                                balance_blocks=balance_blocks)
            if p.infimum_only:
                raise ValueError("singular aggregate has no finite optimum")
            solution, weights = p.solution, p.weights
        else:
            grams = Hw
            Hw, weights, terms, target = _aggregate(Hx, grams, weights, dtype)
            del terms
            if solution is None and kind in ("cs_diag", "bw_dlr", "bw_dkron"):
                _sum_rank(Hw, weights, grams, strict=True)
                fit_dtype = target
    elif weights is not None and solution is None and Hw is not None:
        raise ValueError("supply individual Grams for weighted fitting")
    if weights is not None:
        weights = tuple(map(float, weights))
        if (len(weights) != len(matrices) or not all(0 <= c < math.inf for c in weights)
                or not 0 < sum(weights) < math.inf):
            raise ValueError("invalid output weights")
    if not 0 < fisher_normalization < math.inf:
        raise ValueError("invalid Fisher mass")
    if solution is None and kind not in ("identity", "quarot"):
        if kind == "sq_h32":
            if x_peak is None or d % 32:
                raise ValueError("SmoothQuant requires peaks and 32-lane groups")
            if w_peak is None:
                w_peak = torch.stack([w.abs().amax(0) for w in matrices]).amax(0)
            solution = smooth_diagonal(x_peak, w_peak, alpha)
        elif Hx is None or Hw is None:
            raise ValueError("pass a solution or both Grams")
        elif kind == "cs_diag":
            solution = cs_diagonal(Hx, Hw, dtype=fit_dtype)
        elif kind == "bw_dlr":
            solution = solve_bw_dlr(Hx, Hw, rank, randomized=randomized, dtype=fit_dtype,
                                    seed=seed, steps=steps, mode_order=mode_order, group_size=group)
        elif kind == "bw_dkron":
            solution = solve_bw_dkron(Hx, Hw, d1, d2, iters, seed=seed, dtype=fit_dtype, group_size=group)
        elif full:
            solution = solve_bw_full(Hx, Hw, dtype=dtype, group_size=group,
                                     balance_blocks=balance_blocks)
        else:
            raise ValueError("unknown transform")
    op, transform = _preflight(kind, solution, d, dtype, seed, balance_blocks, input_dtype=ref.dtype)
    dt = op.dtype
    balance_blocks = op.contract["balance_blocks"]
    if kind == "bw_dlr":
        rank = solution.rank
    elif kind == "bw_dkron":
        d1, d2 = len(solution.AxL), len(solution.AxR)
    op._contract.update(version=3, schema_version=3, arithmetic_mode=arithmetic_mode,
                        calibration_id=calibration_id, weight_cast_policy=weight_cast_policy,
                        audit_policy=audit_policy, outputs=tuple(map(len, matrices)),
                        quantizer=quantizer, mode=mode, rms_c=rms_c, tensor_gain=tensor_gain,
                        weights=weights, weight_dtype=str(ref.dtype),
                        fisher_normalization=float(fisher_normalization))
    flops = compute_layer_flops_overhead(sum(map(len, matrices)), d, kind, rank=rank,
                                         d1=d1, d2=d2, balance_blocks=balance_blocks)
    cast = [w.to(dt) for w in matrices]
    if any(not w.isfinite().all() for w in cast):
        raise ValueError("weight outside compute precision")
    # Constructor evidence is independent of activation history, including
    # when callers supply one accumulator for several layers.
    op.audit = ScaleAudit() if audit is not None else None
    transformed = [transform(w) for w in cast]
    if any(t.dtype != dt or not torch.isfinite(t).all() for t in transformed):
        raise ValueError("transformed weight outside compute precision")
    packed = [op.quantize(t).contiguous() for t in transformed]
    op.weight_audit = None
    if audit is not None:
        op.weight_audit = (op.audit.groups, *op.audit.counts.tolist())
        op._pending_audit = audit
    return op, packed, flops


def _bias(b, w, dtype):
    if b is None:
        return None
    if (not floating(b) or b.shape != (len(w),) or b.device != w.device or b.dtype != w.dtype
            or not b.isfinite().all()):
        raise ValueError("invalid bias")
    result = b.detach().to(dtype).clone(memory_format=torch.contiguous_format)
    if not result.isfinite().all():
        raise ValueError("bias outside compute precision")
    return result


class _Frozen(nn.Module):
    _damaged = False

    def load_state_dict(self, state_dict, strict=True, assign=False):
        flags(strict, assign)
        if not isinstance(state_dict, Mapping):
            raise RuntimeError("expected frozen state mapping")
        # Direct loads get a private metadata tree, explicitly stripping
        # stale flags. Recursive parents dispatch via _metadata instead.
        private = OrderedDict(state_dict)
        meta = getattr(state_dict, "_metadata", {})
        if not isinstance(meta, Mapping):
            raise RuntimeError("invalid metadata mapping")
        private._metadata = {}
        for key, value in meta.items():
            if type(value) is not dict:
                raise RuntimeError("invalid frozen metadata")
            local = value.copy()
            _metadata(local)
            private._metadata[key] = local
        return super().load_state_dict(private, strict=strict, assign=assign)

    def _layout(self, widths, biases):
        if any(t.dtype != self.input.dtype for t in self.buffers()):
            raise ValueError("registered buffer precision drift")
        self.input._contract.update(out_features=widths, has_bias=tuple(b is not None for b in biases),
                                   bias_shape=tuple(None if b is None else tuple(b.shape) for b in biases),
                                   operator=type(self).__name__)
        self._bound_digest = self._weight_digest(self.input.weight_audit, dict(self.named_buffers()))
        # Commit exactly once, after all heads, biases and metadata validate.
        if self.input.weight_audit is not None:
            external = self.input._pending_audit
            staged = self.input.audit
            external._commit(staged.groups, staged.counts)
            self.input.audit = external
            del self.input._pending_audit

    def _weight_digest(self, snapshot, buffers):
        # Integrity binding, not authentication. Include the ordered weights
        # so that copying a clean module's metadata cannot clear a failure.
        calibration = self.input.contract["calibration_id"]
        if snapshot is None and calibration is None:
            return None
        h = hashlib.sha256(repr((snapshot, calibration)).encode("ascii"))
        # Fisher-bound replay includes the complete owned buffer set,
        # even in immediate mode, so metadata and factors cannot drift.
        for name in sorted(k for k in buffers if calibration is not None or k.startswith("weight")):
            t = buffers[name]
            if not floating(t):
                raise ValueError("invalid frozen buffer layout")
            h.update(repr((name, t.dtype, tuple(t.shape))).encode("ascii"))
            raw = t.detach().contiguous().reshape(-1).view(torch.uint8)
            for chunk in raw.split(1 << 18):
                h.update(bytes(chunk.tolist()))
        return h.hexdigest()

    def _check_weights(self):
        if self._damaged:
            raise RuntimeError("unverified rollback: rebuild frozen unit")
        if self._bound_digest is not None:
            if self._bound_digest != self._weight_digest(self.input.weight_audit, dict(self.named_buffers())):
                raise RuntimeError("bound buffers changed after validation")

    def get_extra_state(self):
        self._check_weights()
        return dict(self.input.contract, weight_audit=self.input.weight_audit,
                    weight_digest=self._bound_digest)

    def _validate_state(self, state, buffers):
        if not isinstance(state, dict):
            raise RuntimeError("missing bw_precond v3 operator contract")
        contract = state.copy()
        snapshot = contract.pop("weight_audit", False)
        digest = contract.pop("weight_digest", False)
        if (contract.keys() != self.input.contract.keys() or any(
                type(v) is not type(self.input.contract[k]) or repr(v) != repr(self.input.contract[k])
                for k,v in contract.items())):
            raise RuntimeError("incompatible bw_precond v3 operator contract")
        old = self.input.weight_audit
        if old is not None:
            if (type(snapshot) is not tuple or len(snapshot) != len(old)
                    or snapshot[0] != old[0]
                    or not all(type(v) is int and 0 <= v <= old[0] for v in snapshot)):
                raise RuntimeError("missing or malformed deferred weight audit")
        elif snapshot is not None:
            raise RuntimeError("incompatible weight audit")
        if type(digest) not in (str, type(None)):
            raise RuntimeError("invalid weight digest")
        if digest != self._weight_digest(snapshot, buffers):
            raise RuntimeError("weight audit does not match checkpoint")
        return snapshot

    def set_extra_state(self, state):
        snapshot = self._validate_state(state, dict(self.named_buffers()))
        self._commit(_Pending(self, {}, snapshot, state["weight_digest"], False))

    @torch.no_grad()
    def _commit(self, pending):
        """Only the leaf can publish. All validation and allocation precede writes."""
        if self._damaged:
            raise RuntimeError("unverified rollback: rebuild frozen unit")
        old, snapshot = self.input.weight_audit, pending.snapshot
        targets = dict(self.named_buffers())
        audit = self.input.audit
        if old is not None:
            targets["audit"] = audit.counts
        if not torch.is_inference_mode_enabled() and any(
                torch.is_inference(t) for t in targets.values()):
            raise RuntimeError("inference tensor destination requires inference mode")
        if any(type(t) is not torch.Tensor or not dense_cpu(t)
               or not t.is_contiguous() for t in targets.values()):
            raise RuntimeError("unsupported frozen destination")
        if old is not None:
            # Replace only the constructor contribution, preserving siblings
            # and activation history. Do not update the shared accumulator yet.
            counts = audit.counts.clone()
            if counts.dtype != torch.long or counts.shape != (len(old)-1,):
                raise RuntimeError("invalid audit destination")
            counts.add_(counts.new_tensor(snapshot[1:])-counts.new_tensor(old[1:]))
            if (counts < 0).any() or (counts > audit.groups).any():
                raise RuntimeError("invalid audit transition")

        writes, swaps = [], []
        for name, value in pending.buffers.items():
            if pending.assign:
                owner, key = (self.input, name[6:]) if name.startswith("input.") else (self, name)
                swaps.append((owner._buffers, key, value, targets[name]))
            else:
                writes.append((targets[name], value, targets[name].clone()))
        if old is not None:
            writes.append((audit.counts, counts, audit.counts.clone()))
        # Copy preserves destination identity; assignment owns private tensors.
        # The snapshots also cover an unexpected late copy error.
        old_digest = self._bound_digest
        applied = 0
        try:
            for dst, value, _ in writes:
                applied += 1
                dst.copy_(value)
            for table, key, value, _ in swaps:
                table[key] = value
            self.input.weight_audit = snapshot
            self._bound_digest = pending.digest
        except BaseException:
            # A persistent fault may fire before OR after the copy.
            # Neither can prevent independent restoration of other writes.
            self._damaged = True
            try:
                for table, key, _, previous in swaps:
                    table[key] = previous
                for dst, _, previous in reversed(writes[:applied]):
                    try:
                        dst.copy_(previous)
                    except BaseException:
                        continue  # verify actual postcondition below
            finally:
                self.input.weight_audit = old
                self._bound_digest = old_digest
            intact = (all(table[key] is previous for table,key,_,previous in swaps)
                      and all(torch.equal(dst.view(torch.uint8), previous.view(torch.uint8))
                              for dst,_,previous in writes[:applied]))
            if not intact:
                raise RuntimeError("rollback integrity lost: rebuild frozen unit")
            self._damaged = False
            raise

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # Validate the entire payload before copying, even for nested modules
        # and strict=False. Never attach evidence to a partially loaded group.
        # PyTorch always passes strict=True to recursive loaders, collecting
        # unexpected keys for a later error. Require a complete local unit
        # even on a non-strict parent load. Ignore unrelated sibling prefixes.
        assign = _metadata(local_metadata)
        if tuple(self._modules) != ("input",) or self.input._modules:
            raise RuntimeError("unexpected frozen submodules")
        if any(m._load_state_dict_pre_hooks or m._load_state_dict_post_hooks
               for m in (self, self.input)):
            raise RuntimeError("load hooks are unsupported on a frozen unit")
        allowed = {prefix+name for name,_ in self.named_buffers()} | {prefix+"_extra_state"}
        extras = [k for k in state_dict if k.startswith(prefix) and k not in allowed]
        if extras:
            raise RuntimeError("Unexpected key(s) in frozen state: "+repr(extras))
        for i, present in enumerate(self.input.contract["has_bias"]):
            name = "bias" if isinstance(self, BWLinear) else f"bias_{i}"
            if (prefix+name in state_dict) != present:
                raise RuntimeError("incompatible bias layout")
        buffers = {}
        for name, buf in self.named_buffers():
            src = state_dict.get(prefix+name)
            if isinstance(src, torch.Tensor) and not dense_cpu(src):
                raise ValueError("missing or incompatible buffer: "+name)
            if (type(src) not in (torch.Tensor, nn.Parameter) or src.shape != buf.shape
                    or src.dtype != buf.dtype or not torch.isfinite(src).all()):
                raise RuntimeError("missing or incompatible buffer")
            # Snapshot every source, not just assign=True. An incoming key
            # may be a live view of a different destination in this module.
            if name == "input.scale":
                if self.input.kind == "quarot":
                    if (src.abs() != 1).any():
                        raise RuntimeError("expected Walsh signs")
                elif (src <= 0).any():
                    raise RuntimeError("expected positive transform scale")
            with torch.inference_mode(False):
                buffers[name] = src.detach().clone().contiguous()
        _check_factors({k[6:]:v for k,v in buffers.items() if k.startswith("input.")},
                       RuntimeError, self.input.contract["solver_dtype"])
        state = state_dict.get(prefix+"_extra_state")
        snapshot = self._validate_state(state, buffers)
        # PyTorch gives us a private mapping and passes prefixed entries to
        # the child even under Sequential. Never store pending state on a
        # live module or defer validation to a post-load hook.
        state_dict[prefix+"input._pending"] = _Pending(
            self, buffers, snapshot, state["weight_digest"], assign)


class BWLinear(_Frozen):
    """Frozen CPU QDQ simulation; pass an Option's runtime_kwargs() for replay."""

    def __init__(self, weight, bias=None, **options):
        super().__init__()
        if isinstance(weight, nn.Linear):
            if bias is not None:
                raise ValueError("duplicate bias")
            weight, bias = weight.weight, weight.bias
        self.input, (w,), self.flops = _prepare([weight], **options)
        self.out_features, self.in_features = w.shape
        self.register_buffer("weight", w)
        self.register_buffer("bias", _bias(bias, weight, w.dtype))
        self._layout((self.out_features,), (bias,))

    @classmethod
    def from_linear(cls, linear, **options):
        return cls(linear, **options)

    @_fixed_precision
    def forward(self, x):
        self._check_weights()
        return F.linear(self.input(x), self.weight, self.bias)


class BWSharedInputGroup(_Frozen):
    """One activation QDQ, ordered floating projections, optional output weights."""

    def __init__(self, linears, **options):
        super().__init__()
        modules = sequence(linears)
        if not modules or not all(isinstance(m, nn.Linear) for m in modules):
            raise ValueError("expected one or more nn.Linear modules")
        self.input, ws, self.flops = _prepare([m.weight for m in modules], **options)
        self.count = len(ws)
        for i, (w, m) in enumerate(zip(ws, modules)):
            self.register_buffer(f"weight_{i}", w)
            self.register_buffer(f"bias_{i}", _bias(m.bias, m.weight, w.dtype))
        self._layout(tuple(map(len, ws)), tuple(m.bias for m in modules))

    @_fixed_precision
    def forward(self, x):
        self._check_weights()
        y = self.input(x)
        return tuple(F.linear(y, getattr(self, f"weight_{i}"), getattr(self, f"bias_{i}"))
                     for i in range(self.count))

