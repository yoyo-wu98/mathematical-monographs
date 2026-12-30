"""Grouped trace scores, private Gaussian channels and conditional loss are distinct."""
from dataclasses import dataclass, fields, is_dataclass, replace
from copy import deepcopy
from collections.abc import Mapping, Sequence
import hashlib
from decimal import Context, Decimal
from fractions import Fraction
import math

import torch

from . import _numerics as numeric
from .quant import NV_RMS_C_FIRST_CELL, pack_nvfp4, ScaleAudit
from .layers import (_fixed_precision, Flops, _policy, _preflight, _signs, compute_layer_flops_overhead,
                     rotate_butterfly, rotate_h32, smooth_diagonal)
from .solvers import (_dimension, _seed, BlockScore, _dlr_family, _group, _int, _pair, _psd, _score,
                      choose_kron_factors, solve_bw_dkron, solve_bw_full, solve_bw_shared)


@dataclass(frozen=True)
class Option:
    kind: str
    distortion: float                 # E_block in input Gram units
    flops: Flops
    method: str
    rank: int = 0
    factors: tuple = ()
    solution: object = None
    score: BlockScore | None = None
    seed: int = 0
    weights: tuple | None = None
    quantizer: str = "mxfp4"
    mode: str | None = None
    rms_c: float | None = None
    tensor_gain: float | None = None
    balance_blocks: bool = False
    fisher_normalization: float = 1.
    d: int = 0
    m: int = 0
    dtype: torch.dtype | None = None
    version: int = 3
    schema_version: int = 3
    compute_dtype: torch.dtype | None = None
    weight_cast_policy: str = "to_compute"
    has_bias: tuple = ()
    bias_shape: tuple = ()
    out_features: tuple = ()
    audit_policy: str = "raise"
    arithmetic_mode: str = "reference"
    certified: bool = False
    certification_note: str = "unverified"
    duality_residual: float = math.inf

    fisher_score: float | None = None
    calibration_id: bytes | None = None
    _binding: bytes | None = None
    fisher_interval: tuple | None = None

    def binding(self):
        # A menu may explicitly demote certification, never promote it or
        # substitute a different scored transform. The plan binds ALL fields.
        return _fingerprint(tuple((f.name,getattr(self,f.name)) for f in fields(self)
                                  if f.name not in ("_binding","certified","certification_note")))

    def validate(self):
        self._validate_binding()
        self._preflight()

    def _preflight(self):
        _preflight(self.kind, self.solution, self.d, self.compute_dtype, self.seed, self.balance_blocks)

    def _validate_binding(self):
        if (type(self.fisher_normalization) is not float or not 0 < self.fisher_normalization < math.inf
                or type(self.certified) is not bool or type(self.balance_blocks) is not bool):
            raise ValueError("invalid scalar policy")
        if type(self.calibration_id) is not bytes or len(self.calibration_id) != 32:
            raise ValueError("unbound calibration")
        if self._binding is None or self._binding != self.binding():
            raise ValueError("option differs from scored transform")
        if (self.version != 3 or self.schema_version != 3 or self.dtype != self.compute_dtype
                or self.compute_dtype not in (torch.float32, torch.float64)
                or self.weight_cast_policy != "to_compute" or self.audit_policy not in ("raise", "deferred")
                or self.arithmetic_mode not in ("reference", "fp32_fast")
                or not self.out_features or sum(self.out_features) != self.m
                or len(self.has_bias) != len(self.out_features)
                or self.bias_shape != tuple((m,) if b else None for b,m in zip(self.has_bias,self.out_features))):
            raise ValueError("invalid v3 option schema")
        if (not isinstance(self.score, BlockScore) or self.distortion != float(self.score.E_block)
                or (self.certified and not self.score.certified)):
            raise ValueError("invalid certification")


    @property
    def E_block(self):
        return self.distortion

    @property
    def J(self):
        return float(self.score.J)

    @property
    def balanced_proxy(self):
        return float(self.score.balanced_proxy)

    @property
    def x_blocks(self):
        return self.score.x_blocks

    @property
    def y_blocks(self):
        return self.score.y_blocks

    J_over_K = balanced_proxy
    e_block = E_block

    def runtime_kwargs(self):
        self.validate()
        return dict(calibration_id=self.calibration_id if self.fisher_score is not None else None,
                    compute_dtype=self.compute_dtype, weight_cast_policy=self.weight_cast_policy,
                    audit_policy=self.audit_policy, arithmetic_mode=self.arithmetic_mode, kind=self.kind, solution=self.solution, seed=self.seed, weights=self.weights,
                    quantizer=self.quantizer, mode=self.mode, rms_c=self.rms_c,
                    tensor_gain=self.tensor_gain, balance_blocks=self.balance_blocks,
                    fisher_normalization=self.fisher_normalization, dtype=self.dtype)

    def _check_layout(self, module, **kwargs):
        self._validate_binding()
        shared = not isinstance(module, (torch.Tensor, torch.nn.Linear))
        mods = numeric.sequence(module) if shared else (module,)
        if shared != (self.weights is not None) or len(mods) != len(self.out_features):
            raise ValueError("output count mismatch")
        for obj,m,shape in zip(mods,self.out_features,self.bias_shape):
            weight = getattr(obj, "weight", obj)
            bias = getattr(obj, "bias", kwargs.get("bias"))
            if (not numeric.floating(weight) or (bias is not None and not numeric.floating(bias))
                    or tuple(weight.shape) != (m,self.d)
                    or (None if bias is None else tuple(bias.shape)) != shape):
                raise ValueError("weight or bias layout differs from scored plan")
        return shared

    def replay(self, module, **kwargs):
        from .layers import BWLinear, BWSharedInputGroup
        shared = self._check_layout(module, **kwargs)
        layer = BWSharedInputGroup if shared else BWLinear
        result = layer(module, **self.runtime_kwargs(), **kwargs)
        if result.flops != self.flops or result.input.contract["d"] != self.d:
            raise ValueError("input or total output width differs from scored plan")
        return result


TransformOption = Option


def _fingerprint(obj):
    """Value binding, not authentication. Include typed structure and tensor bytes."""
    h = hashlib.sha256()
    def feed(v):
        h.update(type(v).__qualname__.encode()+b":")
        if isinstance(v, torch.Tensor):
            if not numeric.dense_cpu(v):
                raise ValueError("invalid replay tensor")
            h.update(repr((v.dtype,tuple(v.shape))).encode())
            raw = v.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)
            for chunk in raw.split(1 << 18):
                h.update(bytes(chunk.tolist()))
        elif is_dataclass(v):
            for f in fields(v):
                feed(f.name)
                feed(getattr(v,f.name))
        elif isinstance(v, Mapping):
            for k,val in v.items():
                feed(k)
                feed(val)
        elif isinstance(v, Sequence) and not isinstance(v, (bytes, str)):
            for item in v:
                feed(item)
        else:
            value = v.hex() if type(v) is float else repr(v)
            h.update(len(value).to_bytes(8,"big")+value.encode())
        h.update(b";")
    feed(obj)
    return h.digest()


def _cost(op):
    args = dict(rank=op.rank, balance_blocks=op.balance_blocks)
    if op.factors:
        args.update(d1=op.factors[0], d2=op.factors[1])
    return compute_layer_flops_overhead(op.m,op.d,op.kind,**args)


def _value(op, objective):
    if objective == "fisher":
        if op.fisher_score is None:
            raise ValueError("missing Fisher score")
        return Fraction(op.fisher_score)
    return Fraction(getattr(op, objective))*Fraction(op.fisher_normalization)


class LayerPlan(dict):
    """An owned snapshot with a checked value binding for every replay."""
    def replay(self, modules, **kwargs):
        if (getattr(self,"_seal",None) != _fingerprint(self)
                or self.get("version") != 3 or self.get("schema_version") != 3):
            raise ValueError("changed plan or incompatible schema")
        selected = self["selected"]
        spent = base = 0
        score = Fraction()
        for key, op in selected.items():
            op.validate()
            name = f"bw_dlr({op.rank})" if op.kind == "bw_dlr" else op.kind
            cost = _cost(op)
            if (self["assignment"][key] != name or cost != op.flops
                    or any(self[field][key] != getattr(op,field) for field in _BOUND)):
                raise ValueError("inconsistent option metadata")
            spent += cost.extra if self["basis"] == "total" else cost.matmul
            base += cost.baseline
            score += _value(op,self["objective"])
        if (spent != self["spent"] or spent > self["budget"] or base != self["baseline_flops"]
                or float(score) != self["distortion"]
                or any(not op.certified for op in selected.values()) != self["uncertified_selected"]):
            raise ValueError("plan totals or certification changed")
        for key, op in selected.items():
            op._check_layout(modules[key], **kwargs)
        return {key: op.replay(modules[key], **kwargs) for key, op in selected.items()}


_BOUND = ("compute_dtype", "weight_cast_policy", "out_features", "has_bias",
          "bias_shape", "audit_policy", "arithmetic_mode")


def _spectrum(sigma, rate):
    if isinstance(sigma, torch.Tensor) and (not numeric.dense_cpu(sigma) or sigma.ndim != 1):
        raise ValueError("expected real CPU spectrum vector")
    values = [numeric.scalar(s) for s in numeric.sequence(sigma)]
    if not 0 <= rate < math.inf or not values or any(not 0 <= s < math.inf for s in values):
        raise ValueError("invalid rate or spectrum")
    return values


def _sum_powers(terms):
    """Scale the total, not each tiny term, into the subnormal range."""
    peak = max(v for v,_ in terms)
    if peak == -math.inf:
        return 0.
    shift = math.floor(peak)
    if shift < -1200:  # even sys.maxsize lanes with factor 2 round to zero
        return 0.
    try:
        return math.ldexp(math.fsum(c*2.**(v-shift) for v,c in terms), shift)
    except OverflowError as exc:
        raise ValueError("Gaussian total exceeds FP64") from exc


def _gaussian_total(x):
    """Handle exact dyadics and high-precision boundary checks without double rounding."""
    try:
        if x > float.fromhex("0x1.fffffffffffffp+1023"):
            raise OverflowError
        if 0 < x < numeric.TINY:
            scaled = x*2**1074
            # mpf.__round__ goes through binary64, erasing the deciding bit.
            units = round(scaled) if isinstance(scaled,Fraction) else int(x.context.nint(scaled))
            return math.ldexp(units, -1074)
        return float(x)
    except OverflowError as exc:
        raise ValueError("Gaussian total exceeds FP64") from exc


def gaussian_rate_distortion(sigma, rate):
    """One-sided Gaussian L(R), total weight-metric MSE, bits per input lane."""
    rate = numeric.scalar(rate)
    values = _spectrum(sigma, rate)
    v = sorted((s for s in values if s > 0), reverse=True)
    if not v or rate > 2048:
        return 0.
    if not rate:
        return _gaussian_total(sum(Fraction(s)**2 for s in v))
    if v[0] == v[-1] and math.frexp(v[0])[0] == .5 and len(v) == len(values) and (2*rate).is_integer():
        return _sum_powers([(2*(math.frexp(v[0])[1]-1)-2*rate,len(v))])
    # A one-funded-lane dyadic level and its entire inactive tail are
    # rational. Compare with the exact FP64 ceiling BEFORE any conversion.
    twice = 2*Fraction(rate)*len(values)
    if twice.denominator == 1 and twice <= 4200:
        level = Fraction(v[0])**2 / (1 << int(twice))
        if len(v) == 1 or level >= Fraction(v[1])**2:
            remaining = sum(Fraction(s)**2 for s in v[1:])
            return _gaussian_total(level + remaining)

    # The tail is independent of multiplier accuracy. Never pass it through
    # logs; include its lowest possible bit (2^-2148) even at DBL_MAX.
    c = numeric._mp()
    squares = [c.mpf(s)**2 for s in v]
    product = c.power(2, -c.mpf(twice.numerator)/twice.denominator)
    for count, x in enumerate(squares, 1):
        product *= x
        if count == len(v) or product >= squares[count]**count:
            break
    remaining = sum(Fraction(s)**2 for s in v[count:])
    c.prec = 3584
    product = c.power(2, -c.mpf(twice.numerator)/twice.denominator)*c.fprod(squares[:count])
    theta = c.root(product, count)
    total = count*theta + c.mpf(remaining.numerator)/remaining.denominator
    return _gaussian_total(total)


def _bilinear_f(rx, rw):
    u, v = 2.**(-2*rx), 2.**(-2*rw)
    return u+v-u*v


def _attenuation(twice, digits):
    """Outward rational bounds on 2^-twice. Keep integer exponents exact."""
    if twice > 16384:
        return Fraction(), Fraction(1, 1 << 16384)
    if twice.denominator == 1:
        u = Fraction(1, 1 << int(twice))
        return u, u
    # Decimal ln/exp are correctly rounded. Widen each of the three
    # operations by one adjacent decimal on each side. Form the exact
    # binary exponent as a finite decimal without relying on ambient state.
    c = Context(prec=digits)
    k = twice.denominator.bit_length()-1
    r = Decimal(str(twice.numerator*5**k)+"e-"+str(k))
    log2 = c.ln(Decimal(2))
    a = c.next_minus(c.multiply(r, c.next_minus(log2)))
    b = c.next_plus(c.multiply(r, c.next_plus(log2)))
    return (Fraction(c.next_minus(c.exp(b.copy_negate()))),
            min(Fraction(1), Fraction(c.next_plus(c.exp(a.copy_negate())))))


def gaussian_spectrum_free_bound(sigma, rate, rate_w=None):
    """B1 structural lower bound, nearest binary64 (not directed rounding)."""
    rate = numeric.scalar(rate)
    values = _spectrum(sigma, rate)
    n = len(values)
    rw = rate if rate_w is None else numeric.scalar(rate_w)
    if rw < 0:
        raise ValueError("invalid rate")
    lo, hi = sorted((2*n*Fraction(rate), 2*n*Fraction(rw)))
    if lo > 4096:  # n < 2^63 and max(sigma) < 2^1024
        return 0.
    scale = sum(map(Fraction, values))**2

    def bound(u, v):
        f = u+v-u*v
        return scale*f/(1+(n-1)*f)

    # Both u+v-uv and f/(1+(n-1)f) are nondecreasing on the unit interval.
    # Return only if both endpoints agree on range and the rounded result.
    maximum = Fraction(float.fromhex("0x1.fffffffffffffp+1023"))
    for digits in (90, 360, 1440, 5760):
        u0, u1 = _attenuation(lo, digits)
        v0, v1 = _attenuation(hi, digits)
        lower, upper = bound(u0, v0), bound(u1, v1)
        if lower > maximum:
            raise ValueError("Gaussian total exceeds FP64")
        if upper <= maximum:
            a, b = _gaussian_total(lower), _gaussian_total(upper)
            if a == b:
                return a
            # For a vanishing second term the lower endpoint is open.
            # A positive correction to an exact midpoint rounds upwards.
            if (hi > 16384 and u0 == u1 and u0 < 1 and scale and
                    math.nextafter(a, math.inf) == b and 2*lower == Fraction(a)+Fraction(b)):
                return b
    raise ValueError("unresolved Gaussian rounding or FP64 range")


def _funded(c, square, bits, count):
    r = 2*bits/count
    if r > 4200:
        return Fraction()
    if r.denominator == 1:
        u = Fraction(1, 1 << int(r))
        return count*square*u*(2-u)
    u = c.power(2, -c.mpf(r.numerator)/r.denominator)
    return count*(c.mpf(square.numerator)/square.denominator)*u*(2-u)


def _ceiling_prefix(v, k, total, tail):
    """Enclose a marginal nonuniform KKT prefix, including its exact tail.

    On the concave branch u_i=(1-sqrt(1-4*mu/lambda_i))/2 increases
    with mu, as do both prod(u_i) and the loss. Bisect the normalized
    multiplier 4*mu/lambda_min using outward integer square roots.
    """
    lam = [Fraction(s)**2 for s in v[:k]]
    maximum = Fraction(float.fromhex("0x1.fffffffffffffp+1023"))
    pl, ph = _attenuation(2*total, 1200)
    lo, hi = Fraction(), Fraction(1)
    for bits in (128, 512, 2048, 3712):
        unit = 1 << bits
        def bracket(t):
            low = high = tail
            a = b = Fraction(1)
            for x in lam:
                sq = (1-t*lam[-1]/x)*unit**2
                r = math.isqrt(sq.numerator//sq.denominator)
                u = Fraction(unit-r-int(r*r != sq), 2*unit)
                w = Fraction(unit-r, 2*unit)
                a *= u
                b *= w
                low += x*u*(2-u)
                high += x*w*(2-w)
            return a, b, low, high
        if bracket(hi)[1] < pl:
            return maximum+1  # infeasible prefix
        for _ in range(bits):
            m = (lo+hi)/2
            a, b, _, _ = bracket(m)
            if b < pl:
                lo = m
            elif a > ph:
                hi = m
            else:
                break
        lower, upper = bracket(lo)[2], bracket(hi)[3]
        if lower > maximum:
            return lower
        if upper <= maximum and float(lower) == float(upper) and bracket(hi)[0] >= ph:
            return upper
    raise ValueError("unresolved Gaussian ceiling")


def _boundary_prefix(c, v, k, total):
    """Re-solve a marginal nonuniform candidate using original significands."""
    tail = sum((Fraction(s)**2 for s in v[k:]), Fraction())
    if v[0] == v[k-1] and (2*total/k).denominator == 1:
        return _funded(c, Fraction(v[0])**2, total, k) + tail
    squares = [c.mpf(s)**2 for s in v]
    budget = c.log(4)*total.numerator/total.denominator
    hi = c.log(squares[k-1]/4)
    lo = hi-budget/k-c.log(4)
    def allocation(mu):
        q = c.exp(mu)
        return [2*q/(x*(1+c.sqrt(max(0,1-4*q/x)))) for x in squares[:k]]
    for _ in range(240):
        mid = (hi+lo)/2
        u = allocation(mid)
        if -c.fsum(c.log(t) for t in u) > budget:
            lo = mid
        else:
            hi = mid
    loss = c.fsum(x*t*(2-t) for x,t in zip(squares,u))+c.mpf(tail.numerator)/tail.denominator
    if abs(loss/float.fromhex("0x1.fffffffffffffp+1023")-1) < c.mpf("1e-32"):
        return _ceiling_prefix(v, k, total, tail)
    # For subnormal totals only a near-half-integer needs a deeper
    # solve. Keep both the KKT constraint and the tail at that precision.
    if loss >= numeric.TINY or abs(c.frac(loss*2**1074)-c.mpf(".5")) > c.mpf("1e-40"):
        return loss
    return _midpoint_prefix(v,k,total)


def _midpoint_prefix(v, k, total):
    """Resolve a subnormal midpoint in the multiplier, not rounded log rates.

    For t=(prod(lambda)*4^-bits)^(1/k), write u_i=mu/lambda_i*f_i,
    f_i=2/(1+sqrt(1-4*mu/lambda_i)). Thus mu=t/geomean(f).
    On [0,t] with t/min(lambda)<1/16 this is a contraction. Else use
    monotonicity of prod(u) on the concave branch and bisect in mu.
    """
    c = numeric._mp()
    # lambda <= 2^2048: a relative correction of order 2^-3200
    # can decide the last subnormal bit. Include guard bits for reductions.
    c.prec = 3584
    xs = [c.mpf(s)**2 for s in v]
    funded = xs[:k]
    product = c.power(2,-2*c.mpf(total.numerator)/total.denominator)
    t = c.root(c.fprod(funded)*product,k)
    def factors(mu):
        return [2/(1+c.sqrt(max(0,1-4*mu/x))) for x in funded]
    if 16*t < funded[-1]:
        mu = t
        for _ in range(c.prec):
            nxt = t/c.root(c.fprod(factors(mu)),k)
            if abs(nxt-mu) <= 16*c.eps*t:
                break
            mu = nxt
        else:
            raise ValueError("unresolved Gaussian multiplier")
    else:
        lo, hi = c.zero, funded[-1]/4
        for _ in range(c.prec):
            mu = (hi+lo)/2
            if c.fprod(mu*f/x for x,f in zip(funded,factors(mu))) < product:
                lo = mu
            else:
                hi = mu
    u = [mu*f/x for x,f in zip(funded,factors(mu))]
    return c.fsum(x*a*(2-a) for x,a in zip(funded,u))+c.fsum(xs[k:])


def gaussian_bilinear_converse(sigma, rate):
    """B1 two separate equal-rate Gaussian messages: fixed-spectrum D_* (total).

    AM-GM gives equal per-lane rates on the two sides. Fund a sorted prefix.
    In z=log(4)*r maximize sum lambda*(1-exp(-z))^2. At an optimum with
    >=2 active lanes no z < log(2): moving that lane to another active lane
    gains at least common_derivative*(1-exp(-z)), more than the lost term.
    Thus each prefix uses the concave branch. Solve its multiplier in log
    space; compare all feasible prefixes unless a global tangent proves optimal.
    """
    rate = numeric.scalar(rate)
    values = _spectrum(sigma, rate)
    v = sorted((s for s in values if s > 0), reverse=True)
    if not v or rate > 2048:
        return 0.
    bits = Fraction(rate)*len(values)
    c = numeric._mp()
    # Give the largest equal lanes the *entire* budget and ignore the
    # remainder. At >=1 bit/lane the supporting tangent proves this lower
    # bound. Avoid allocating millions of rational squares on certain overflow.
    repeated = v.count(v[0])
    if bits >= repeated and v[0] > 2.**470 and repeated > 1024:
        lower = _funded(c, Fraction(v[0])**2, bits, repeated)
        if lower > float.fromhex("0x1.fffffffffffffp+1023"):
            raise ValueError("Gaussian total exceeds FP64")
    squares = [Fraction(s)**2 for s in v]
    if not rate:
        return _gaussian_total(sum(squares))
    # Resolve a small subtraction from a subnormal midpoint before rounding.
    if v[0] == v[-1] and (bits >= len(v) or len(v) == 1):
        return _gaussian_total(_funded(c, squares[0], bits, len(v)))

    def candidate(value):
        try:
            return _gaussian_total(value)
        except ValueError:
            return math.inf

    tail = sum(squares[1:])
    if (2*bits).denominator == 1:
        best = candidate(_funded(c, squares[0], bits, 1)+tail)
    else:
        # The first prefix has no KKT loop to refine it. Compute its
        # reduction exactly from rational bounds on u: 1-u(2-u)=(1-u)^2.
        # At tiny positive rates this can be 2148 bits below the total.
        for digits in (90, 360, 1440):
            lo_u, hi_u = _attenuation(2*bits, digits)
            lower = candidate(tail+squares[0]*(1-(1-lo_u)**2))
            upper = candidate(tail+squares[0]*(1-(1-hi_u)**2))
            if lower == upper:
                best = lower
                break
        else:
            raise ValueError("unresolved first Gaussian prefix")
    logs = 2*torch.tensor(v, dtype=torch.float64).log()
    budget = math.log(4.)*float(bits)
    log2 = math.log(2.)
    for k in range(int(min(len(v), 2*bits)), 1, -1):
        l = logs[:k]

        def allocation(log_mu):
            # exp(-z)*(1-exp(-z)) = mu/lambda; use smaller root.
            a = log_mu-l
            return (1+(1-4*a.exp()).clamp_min(0).sqrt()).log()-log2-a

        hi = float(l[-1])-2*log2
        if float(allocation(hi).sum()) > budget+1e-12:
            continue
        lo = hi-budget/k-2*log2
        for _ in range(64):
            mid = (lo+hi)/2
            if allocation(mid).sum() > budget:
                lo = mid
            else:
                hi = mid
        z = allocation((lo+hi)/2)
        u = (-z).exp()
        # Retain the exact tail even for discarded candidates. Re-solve
        # in MP when a binary64 range decision could affect the answer.
        peak = float((l-z).max())
        if peak > 695 or peak < -695 or (k < len(v) and v[k] > 1e150):
            loss = candidate(_boundary_prefix(c,v,k,bits))
        else:
            try:
                funded = math.fsum(((l-z).exp()*(2-u)).tolist())
            except OverflowError:
                loss = math.inf  # discard only this prefix
            else:
                loss = candidate(Fraction(funded)+sum(squares[k:]))
        best = min(best, loss)
        # A supporting tangent at every funded lane (including z=0),
        # and an upper slope bound 1/2 for the best unfunded lane.
        if (1-u[-1] >= 2*u[-1]*z[-1] and (k == len(v) or hi >= logs[k]-2*log2)):
            break
    if not math.isfinite(best):
        raise ValueError("Gaussian total exceeds FP64")
    return best


# Rounded midpoints of the B3 Arb enclosures reproduced in Codex R1, panel R1.
# These are data, not a new interval proof. Only the unit-gain Gaussian model.
def gaussian_codec_moments():
    rows = {
        "mxfp4": {"std": (.97409070092790836151, .98043596933716242679),
                  "rms": (.98852847833914940525, .98791765031973578049)},
        "nvfp4": {"std": (1.0000305836030107551, .99549266040316561790),
                  "rms": (.98798510095401343957, .98792626675303896219),
                  "rms2": (.98789447349751846118, .98788107110763044337)}}
    result = {}
    for fmt, policies in rows.items():
        rate = 4.25 if fmt == "mxfp4" else 4.5
        result[fmt] = {}
        for name, (b, c) in policies.items():
            d = 1+b-2*c
            lane = 1+b*b-2*c*c
            result[fmt][name] = dict(D=d, B_q=b, C_q=c, lane_loss=lane, tensor_gain=1.,
                                     scalar_ratio=d*2**(2*rate),
                                     bilinear_ratio=lane/_bilinear_f(rate, rate),
                                     rms_c=_policy(fmt, "rms", None, None)[2] if name == "rms" else
                                     NV_RMS_C_FIRST_CELL if name == "rms2" else None)
    return result


def _noise_snapshot(model):
    """Read each supported field once; never hash a mapping's display text."""
    if model is None:
        return None
    if not isinstance(model, Mapping):
        raise ValueError("invalid Fisher noise model")
    fields = ("alpha_x", "alpha_w", "ppl0", "error_bound")
    keys = set(model)
    if not set(fields[:2]) <= keys <= set(fields):
        raise ValueError("invalid Fisher noise model")
    frozen = []
    for key in fields:
        value = model[key] if key in keys else None
        if key in fields[2:] and value is None:
            frozen.append(None)
            continue
        v = numeric.scalar(value, positive=key == "ppl0")
        if v < 0:
            raise ValueError("negative Fisher noise parameter")
        frozen.append(v or 0.)  # canonicalize signed zero
    if (frozen[2] is None) != (frozen[3] is None):
        raise ValueError("PPL requires both baseline and error bound")
    return tuple(frozen)


def _ppl_interval(baseline, score, error):
    # Neither exp(score) nor a rounded score+error needs to fit binary64.
    # exp(1500) times even the least positive binary64 exceeds DBL_MAX.
    ctx = Context(prec=100)
    base = Decimal.from_float(baseline)
    def endpoint(offset):
        v = ctx.add(Decimal.from_float(score), Decimal.from_float(offset))
        if v > 1500:
            raise OverflowError
        if not v:
            return baseline
        scaled = ctx.multiply(base, ctx.exp(v))
        if scaled > float.fromhex("0x1.fffffffffffffp+1023"):
            raise OverflowError
        return float(scaled)
    high = endpoint(error)
    return endpoint(-error), high


def fisher_loss_proxy(E_block, group_size, alpha_x, alpha_w, *, normalization=1.,
                      ppl0=None, error_bound=None):
    """Conditional B4 only. Requires centered independent isotropic errors and
    no cross-block/layer terms. error_bound must include model and Taylor error.
    """
    E, norm, a, b = (Fraction(numeric.scalar(v)) for v in
                     (E_block, normalization, alpha_x, alpha_w))
    if not _int(group_size, 1) or norm <= 0 or min(E, a, b) < 0:
        raise ValueError("invalid B4 parameters")
    score = numeric.binary64(E*norm*(a+b+a*b)/(2*group_size), "Fisher score",
                             preserve_positive=True)
    interval = None
    if ppl0 is not None or error_bound is not None:
        baseline = numeric.scalar(ppl0, positive=True)
        error = numeric.scalar(error_bound)
        if error < 0:
            raise ValueError("negative residual envelope")
        try:
            interval = _ppl_interval(baseline, score, error)
        except OverflowError as exc:
            raise ValueError("PPL interval exceeds FP64") from exc
        if not all(math.isfinite(v) for v in interval):
            raise ValueError("PPL interval exceeds FP64")
    return dict(conditional_quadratic=score, conditional_ppl_interval=interval)


def measured_qdq_loss(clean, reconstructed):
    """Direct empirical output MSE, not inferred from a Gram or Gaussian table."""
    pairs = clean, reconstructed
    if (not all(numeric.dense_cpu(t) for t in pairs)
            or not all(numeric.floating(t) or t.dtype in
                       (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                       for t in pairs) or clean.shape != reconstructed.shape or not clean.numel()
            or not all(t.isfinite().all() for t in pairs)):
        raise ValueError("expected paired finite real CPU outputs")
    def exact():
        a, b = (t.flatten().tolist() for t in pairs)
        total = sum((Fraction(x)-Fraction(y))**2 for x,y in zip(a,b))
        return numeric.binary64(total/clean.numel(), "measured MSE")
    if not all(t.is_floating_point() for t in pairs):
        return exact()
    diff = clean.double()-reconstructed.double()
    peak = float(diff.abs().max())
    if not math.isfinite(peak):
        raise ValueError("nonfinite paired outputs or out-of-range difference")
    if not peak:
        return 0.
    # Direct dyadic sum on marginal results avoids double rounding and
    # underflow before division. Normal workloads use a scaled reduction.
    if peak > 2.**490 or peak < 2.**-490:
        return exact()
    return float((diff/peak).square().mean())*peak*peak


def orthogonal_wall(Hx, Hw, group_size=32):
    """Exact O(d) (orthogonal group) Haar mean and separate-orbit lower envelope.

    Linear reduction after sorted spectra and trace invariants are available;
    reading arbitrary dense inputs costs quadratic work, eigensolves cubic.
    """
    x, w = _pair(Hx, Hw, torch.float64)
    n = len(x)
    g = _group(n, group_size)
    k = n//g
    def trace(t):
        return sum(map(Fraction,t.diagonal().tolist()))
    def spectrum(t):
        if numeric.diagonal(t):
            if t.diagonal().min() < 0:
                raise ValueError("indefinite Gram")
            v = list(map(Fraction,sorted(t.diagonal().tolist())))
        else:
            scale = float(t.abs().amax())
            eig = _psd(t, scale)[0]
            # Backward error is absolute, not relative to the smallest mode.
            # Withhold the envelope if that mode is numerically unreliable.
            if eig[0] <= 64*n*torch.finfo(t.dtype).eps*eig[-1]/1e-6:
                return None
            v = [Fraction(z)*Fraction(scale) for z in eig.tolist()]
        return [sum(v[i:i+g]) for i in range(0,n,g)]
    ex, ew = spectrum(x), spectrum(w)
    product = trace(x)*trace(w)
    inv = product/k
    if n == g:
        haar = product
    else:
        if numeric.diagonal(x) or numeric.diagonal(w):
            xs, ws = x.diagonal(), w.diagonal()
        else:
            xs, ws = x.flatten(), w.flatten()
        if len(xs) <= 16384:
            inner = sum(Fraction(a)*Fraction(b) for a,b in zip(xs.tolist(),ws.tolist()))
        else:
            a,b = float(xs.abs().amax()), float(ws.abs().amax())
            inner = (Fraction(float((xs/a) @ (ws/b)))*Fraction(a)*Fraction(b)
                     if a and b else Fraction())
        correction = Fraction(2*(n-g),(n-1)*(n+2))
        haar = inv + correction*(inner-product/n)
    orbit = product if k == 1 else (None if ex is None or ew is None else
                                  sum(a*b for a,b in zip(ex,reversed(ew))))
    return dict(haar=numeric.binary64(haar,"Haar mean"),
                schur_horn=None if orbit is None else numeric.binary64(orbit,"orbit"),
                trace_invariant=numeric.binary64(inv,"trace invariant"))


@torch.no_grad()
@_fixed_precision
def predict_layer(Hx, Hw, m=None, *, quantizer="mxfp4", ranks=None,
                  x_peak=None, w_peak=None, alpha=.5, iters=5, weights=None,
                  randomized=None, dtype=None, seed=0, steps=1, mode_order="gain",
                  balance_blocks=False, mode=None, rms_c=None, tensor_gain=None,
                  fisher_normalization=1., fisher_noise=None, measured_outputs=None,
                  compute_dtype=None, weight_cast_policy="to_compute", out_features=None,
                  has_bias=False, audit_policy="raise", arithmetic_mode="reference",
                  scale_sample=None):
    """Default planning score is actual grouped trace loss, not J/K or measured MSE."""
    if tensor_gain is not None:
        tensor_gain = numeric.scalar(tensor_gain, positive=True)
    fisher_normalization = numeric.scalar(fisher_normalization, positive=True)
    noise = _noise_snapshot(fisher_noise)
    g, mode, rms_c = _policy(quantizer, mode, rms_c, tensor_gain)
    if scale_sample is not None and g != 16:
        raise ValueError("scale_sample applies only to NVFP4")
    n = _dimension(Hx)
    _seed(seed)
    alpha = numeric.scalar(alpha)
    if not 0 <= alpha <= 1 or not _int(iters):
        raise ValueError("invalid smoothing or iteration count")
    k = n//_group(n, g)
    if compute_dtype is not None:
        if dtype is not None and dtype != compute_dtype:
            raise ValueError("ambiguous dtype")
        dtype = compute_dtype
    if (weight_cast_policy != "to_compute" or audit_policy not in ("raise", "deferred")
            or arithmetic_mode not in ("reference", "fp32_fast")
            or g != 16 and arithmetic_mode != "reference"):
        raise ValueError("unsupported replay policy")
    if not isinstance(Hw, torch.Tensor):
        Hw = list(numeric.sequence(Hw))
    heads = Hw if isinstance(Hw, list) else [Hw]
    if any(_dimension(h) != n for h in heads):
        raise ValueError("incompatible Grams")
    count = len(heads)
    if out_features is None:
        m = n if m is None else m
        if not count or not _int(m, 1) or m % count:
            raise ValueError("specify ordered out_features for unequal heads")
        widths = (m//count,)*count
    else:
        widths = (out_features,) if type(out_features) is int else numeric.sequence(out_features)
        if not all(_int(v,1) for v in widths):
            raise ValueError("invalid head widths")
        if m is None:
            m = sum(widths)
    biases = (has_bias,)*count if type(has_bias) is bool else numeric.sequence(has_bias)
    if (not _int(m, 1) or len(widths) != count or len(biases) != count or any(type(b) is not bool for b in biases)
            or not all(_int(v,1) for v in widths) or sum(widths) != m):
        raise ValueError("invalid output layout")
    shapes = tuple((v,) if b else None for v,b in zip(widths,biases))
    if not _int(m, 1) or not 0 < fisher_normalization < math.inf:
        raise ValueError("invalid width or Fisher normalization")
    if x_peak is not None or w_peak is not None:
        if (not numeric.floating(x_peak) or not numeric.floating(w_peak) or x_peak.shape != (n,)
                or w_peak.shape != (n,) or n % 32):
            raise ValueError("SQ-H32 requires two peak vectors and width divisible by 32")
    # Capture individual, ordered sources BEFORE sharing/aggregation.
    source = _fingerprint((Hx, Hw))
    penalty = None
    if isinstance(Hw, (list, tuple)):
        shared = solve_bw_shared(Hx, Hw, weights, dtype=dtype, group_size=g,
                                 balance_blocks=balance_blocks)
        if shared.infimum_only or shared.penalty_ratio is None:
            raise ValueError("planning requires SPD aggregate")
        full = shared.solution
        weights, Hw = shared.weights, shared.aggregate
        penalty = float(shared.penalty_ratio)
    else:
        if weights is not None:
            raise ValueError("weights require multiple Grams")
        full = solve_bw_full(Hx, Hw, dtype=dtype, group_size=g, balance_blocks=balance_blocks)
    x, w = _pair(Hx, Hw, torch.float64)
    dt = full.Tx.dtype
    wall = orthogonal_wall(x, w, g)
    gl = float(full.gl_floor)/k
    options, rejected = {}, {}
    tol = 2e-5 if dt == torch.float32 else 2e-10
    floor_resolved = (math.isfinite(gl) and gl >= numeric.TINY and numeric.factor_resolved(x,tol)
                      and numeric.factor_resolved(w,tol))
    wall["lower_bound"] = (max(gl, wall["schur_horn"])
                           if floor_resolved and wall["schur_horn"] is not None else None)
    unresolved_scale = float(full.sigma.min()) < float(full.sigma.max())*1e-6
    contract = dict(compute_dtype=dt, weight_cast_policy=weight_cast_policy, out_features=widths,
                    has_bias=biases, bias_shape=shapes, audit_policy=audit_policy,
                    arithmetic_mode=arithmetic_mode)

    calibration_id = _fingerprint((source, weights, contract, quantizer, g, mode,
                                   rms_c, tensor_gain, fisher_normalization, noise,
                                   x_peak, w_peak, alpha, balance_blocks, seed, iters,
                                   randomized, steps, mode_order))
    def add(kind, score, solution, method, rank=0, factors=(), balance=False):
        args = dict(rank=rank, balance_blocks=balance)
        if factors:
            args.update(d1=factors[0], d2=factors[1])
        flops = compute_layer_flops_overhead(m, n, kind, **args)
        name = f"bw_dlr({rank})" if kind == "bw_dlr" else kind
        if (score.J < (1-tol)*full.gl_floor or score.E_block < (1-tol)*gl or
                (score.J < full.gl_floor and (not score.certified or unresolved_scale))):
            # A loss of duality can make the actual rounded maps cheaper
            # than a feasible pair. Never clamp that cost or offer it.
            rejected[name] = dict(certified=False, certification_note="rounded score below GL floor",
                                  duality_residual=score.duality_residual)
            return
        # Widened score qualification is necessary but does not check the
        # operation order, converted cores or compute-precision pair.
        try:
            _preflight(kind, solution, n, dt, seed, balance)
        except (ValueError, ArithmeticError, torch.linalg.LinAlgError) as exc:
            rejected[name] = _delivery_rejection(score, exc)
            return
        options[name] = Option(kind, float(score.E_block), flops, method, rank, factors,
                               solution, score, seed, weights, quantizer, mode, rms_c,
                               tensor_gain, balance, fisher_normalization, n, m, dt,
                               **contract, calibration_id=calibration_id, certified=score.certified,
                               certification_note=score.certification_note,
                               duality_residual=score.duality_residual)

    eye = torch.eye(n, dtype=dt)
    add("identity", _score(x, w, eye, eye, g, floor=full.gl_floor), None, "no transform")
    rotation = rotate_butterfly(eye*_signs(n, seed, eye))
    add("quarot", _score(x, w, rotation, rotation, g, floor=full.gl_floor), None, "signed chunk Walsh")
    if ranks is None:
        ranks = tuple(min(n,r) for r in (16,32,64,128))
    ranks = numeric.sequence(ranks)
    if any(not _int(r) or r > n for r in ranks):
        raise ValueError("nonnegative integer ranks required")
    valid = sorted(set(ranks)-{0})
    path = _dlr_family(x, w, [0]+valid, randomized=randomized, steps=steps,
                       mode_order=mode_order, seed=seed, dtype=dt, group_size=g)
    cs_score = _score(x,w,path[0].Tx,path[0].Tw,g,floor=full.gl_floor) if n > 2048 else path[0]
    add("cs_diag", cs_score, path[0].D, "CS / DLR rank zero")
    for r in valid:
        sol = path[r]
        if sol.randomized and n > 2048:
            from .solvers import _scored
            sol = _scored(sol, _score(x, w, sol.Tx, sol.Tw, g, floor=full.gl_floor))
        add("bw_dlr", sol, sol, "Ritz" if sol.randomized else "spectral", r)
    pair = choose_kron_factors(n, g)
    kron = solve_bw_dkron(x, w, *pair, iters, seed=seed, dtype=dt, group_size=g)
    add("bw_dkron", kron, kron, kron.variant, factors=pair)
    add("shared_bw_full" if penalty is not None else "bw_full", full, full,
        "A2 equalized" if balance_blocks else "canonical", balance=balance_blocks)
    smooth = None
    if x_peak is not None or w_peak is not None:
        diag = smooth_diagonal(x_peak.to(dt), w_peak.to(dt), alpha)
        h = rotate_h32(eye)
        score = _score(x, w, h/diag[:, None], h*diag[:, None], g, floor=full.gl_floor)
        add("sq_h32", score, diag, "SmoothQuant + H32")
        smooth = float(score.E_block)
    rates = {"mxfp4": 4.25, "nvfp4": 4.5}
    spectrum = full.sigma.tolist()
    def channel(fn):
        return {fmt: fn(spectrum, rate) for fmt, rate in rates.items()}
    one = channel(gaussian_rate_distortion)
    two = channel(gaussian_bilinear_converse)
    b4 = None if noise is None else {}
    for key, op in options.items():
        if noise is not None:
            ax, aw, base, error = noise
            proxy = fisher_loss_proxy(op.E_block, g, ax, aw, normalization=fisher_normalization,
                                      ppl0=base, error_bound=error)
            b4[key] = dict(proxy, calibration_id=calibration_id)
            op = replace(op, fisher_score=proxy["conditional_quadratic"],
                         fisher_interval=proxy["conditional_ppl_interval"])
        options[key] = replace(op, _binding=op.binding())
    measured = None
    if measured_outputs is not None:
        if not isinstance(measured_outputs, Mapping):
            raise ValueError("expected named output pairs")
        measured = {}
        for name, output in measured_outputs.items():
            pair = numeric.sequence(output)
            if len(pair) != 2:
                raise ValueError("expected clean and reconstructed outputs")
            measured[name] = measured_qdq_loss(*pair)
    bits, wire_ok, sample_audit = 0, None, None
    if g == 16:
        if scale_sample is not None:
            if not numeric.floating(scale_sample) or not torch.isfinite(scale_sample).all():
                raise ValueError("invalid scale sample")
            sample = scale_sample.to(dt)
            if not torch.isfinite(sample).all():
                raise ValueError("scale sample outside compute precision")
            audit = ScaleAudit()
            wire = pack_nvfp4(sample, mode, rms_c, audit,
                              tensor_gain=tensor_gain, arithmetic_mode=arithmetic_mode)
            sample_audit = audit.finish(strict=False)
            bits, wire_ok = wire.global_scale_bits, wire.wire_fp32_representable
        elif dt == torch.float64 or mode == "rms" or tensor_gain is not None:
            bits = 64
        else:
            bits = (32,64)  # dynamic range not determined by Grams
    return dict(version=3, schema_version=3, **contract, calibration_id=calibration_id, rejected=rejected, m=m, d=n, K=k, group_size=g, gl_floor=gl, gl_floor_resolved=floor_resolved, certified=full.certified,
                orthogonal=wall, smoothquant=smooth, sharing_penalty=penalty,
                options=options, ranking=sorted(options, key=lambda key: options[key].E_block),
                gaussian_rd=one, one_sided_rd=one, two_message_rd=two, D_star=two,
                spectrum_free_bound=channel(gaussian_spectrum_free_bound),
                gaussian_moments=gaussian_codec_moments(), fisher_proxy=b4, measured_qdq=measured,
                units=dict(gaussian_rd="total", two_message_rd="total", gaussian_moments="per lane, unit gain",
                           gl_floor="F^2/K", distortion="actual block trace product sum"),
                nominal_bits=rates, global_scale_bits=bits,
                dynamic_scale_bits_per_tensor=bits if tensor_gain is None else 0,
                wire_scale_bits_fp32_policy=32 if g == 16 else 0,
                wire_fp32_representable=wire_ok, scale_sample_audit=sample_audit,
                scale_scope="per supplied post-transform sample; otherwise conditional on range. "
                            "FP32 wire requires finite positive scale and reciprocal; rounding may change codes.")


def _delivery_rejection(score, exc):
    return dict(certified=False, certification_note="delivery preflight: "+str(exc),
                duality_residual=score.duality_residual)


def _predict_row(stats):
    if not isinstance(stats, Mapping):
        raise ValueError("expected calibration mapping")
    try:
        return predict_layer(**stats)
    except TypeError as exc:
        raise ValueError("invalid calibration arguments") from exc


def predict_model(layer_stats):
    if not isinstance(layer_stats, Mapping):
        raise ValueError("expected layer mapping")
    return {name: _predict_row(stats) for name, stats in layer_stats.items()}


def design_optimal_plan(layer_stats, max_flops_overhead=.04, *, basis="total",
                        perplexity_model=None, objective="E_block", allow_uncertified=False):
    """Exact multiple-choice knapsack on the supplied finite menu (no interpolation).

    The frontier can be exponential in item count (at most the product
    of menu sizes and at most cap+1 distinct integer costs).
    Each group is one item. Accept raw predict_layer kwargs or a previously scored
    report per item. 'total' charges elementwise work, 'matmul' only extra GEMMs.
    Optional perplexity_model takes the selected and all-CS scores, returns a drop.
    """
    max_flops_overhead = numeric.scalar(max_flops_overhead)
    numeric.flags(allow_uncertified)
    if not isinstance(layer_stats, Mapping) or not layer_stats or not 0 <= max_flops_overhead < math.inf or basis not in ("total","matmul"):
        raise ValueError("invalid planning inputs")
    if perplexity_model is not None and not callable(perplexity_model):
        raise ValueError("expected callable perplexity model")
    if objective not in ("E_block", "balanced_proxy", "fisher"):
        raise ValueError("unknown planning score")
    items = []
    rejected = {}
    base = 0
    for name, row in layer_stats.items():
        if not isinstance(row, Mapping):
            raise ValueError("invalid layer entry")
        row = row if "options" in row else _predict_row(row)
        if row.get("version") != 3 or row.get("schema_version") != 3:
            raise ValueError("incompatible prediction schema")
        row = dict(row)
        menu = row["options"]
        if not isinstance(menu, Mapping) or not menu:
            raise ValueError("invalid menu")
        menu = dict(menu)
        rejected[name] = deepcopy(dict(row.get("rejected", {})))
        proxies = row.get("fisher_proxy")
        if type(row.get("calibration_id")) is not bytes:
            raise ValueError("unbound calibration")
        for key, op in menu.items():
            if not isinstance(op, Option):
                raise ValueError("invalid option")
            if op.calibration_id != row.get("calibration_id"):
                raise ValueError("foreign calibration in scored menu")
            if op.fisher_score is None and proxies is None:
                continue
            entry = proxies.get(key) if isinstance(proxies, Mapping) else None
            if not isinstance(entry, Mapping) or op.fisher_score is None:
                raise ValueError("missing Fisher proxy")
            entry = dict(entry)
            if (entry.get("calibration_id") != op.calibration_id
                    or type(entry.get("conditional_quadratic")) is not float
                    or entry["conditional_quadratic"] != op.fisher_score
                    or "conditional_ppl_interval" not in entry
                    or _fingerprint(entry["conditional_ppl_interval"]) != _fingerprint(op.fisher_interval)):
                raise ValueError("changed or foreign Fisher proxy")
        if type(row.get("gl_floor")) not in (float,int) or not 0 <= row["gl_floor"] < math.inf:
            raise ValueError("invalid GL floor")
        for key, op in tuple(menu.items()):
            op._validate_binding()
            if (type(row.get("K")) is not int or row["K"] != len(op.x_blocks)
                    or row["K"] != len(op.y_blocks) or row["K"] < 1):
                raise ValueError("invalid grouped score length")
            tol = 2e-5 if op.compute_dtype == torch.float32 else 2e-10
            if op.certified and (row.get("gl_floor_resolved") is not True
                    or not numeric.TINY <= row["gl_floor"] < math.inf
                    or op.J < (1-tol)*row["gl_floor"]*row["K"]
                    or op.E_block < (1-tol)*row["gl_floor"]
                    or not 0 <= op.score.duality_residual <= tol):
                raise ValueError("unresolved or inconsistent certified score")
            label = f"bw_dlr({op.rank})" if op.kind == "bw_dlr" else op.kind
            if label != key or _cost(op) != op.flops:
                raise ValueError("inconsistent menu operator or FLOPs")
            if any(getattr(op, field) != row.get(field) for field in _BOUND):
                raise ValueError("inconsistent menu layout")
            # A cached menu can predate the delivery gate. Integrity or
            # floor errors above are fatal; only delivery failures are pruned.
            try:
                op._preflight()
            except (ValueError, ArithmeticError, torch.linalg.LinAlgError) as exc:
                rejected[name][key] = _delivery_rejection(op.score, exc)
                del menu[key]
        if "cs_diag" not in menu or (objective == "fisher" and not row.get("fisher_proxy")):
            raise ValueError("missing baseline or noise model")
        scores = {key: _value(op, objective) for key,op in menu.items()}
        baseline = menu["cs_diag"].flops.baseline
        if (not _int(baseline, 1) or any(op.flops.baseline != baseline
                or not _int(op.flops.baseline, 1) or not _int(op.flops.matmul)
                or not _int(op.flops.elementwise) or not _int(op.flops.parameters)
                or not 0 <= scores[key] < math.inf for key, op in menu.items())):
            raise ValueError("inconsistent menu")
        base += baseline
        items.append((name, menu, scores))
    cap = int(Fraction(str(max_flops_overhead))*base)
    # At a fixed cost keep the best predecessor. A more costly prefix with
    # no smaller score can never win under an upper budget.
    items.sort(key=lambda item: (type(item[0]).__qualname__,repr(item[0])))
    frontier = {0: (Fraction(), None)}
    for name, menu, scores in items:
        next_states = {}
        for key, op in menu.items():
            if not op.certified and allow_uncertified is not True:
                continue
            extra = op.flops.extra if basis == "total" else op.flops.matmul
            for cost, (value, chain) in frontier.items():
                c, v = cost+extra, value+scores[key]
                if c <= cap and (c not in next_states or v < next_states[c][0]):
                    next_states[c] = (v, (name, key, chain))
        if not next_states:
            raise ValueError("budget infeasible even for cheapest transforms")
        best = math.inf
        frontier = {}
        for c in sorted(next_states):
            if next_states[c][0] < best:
                frontier[c] = next_states[c]
                best = next_states[c][0]
    spent = max(frontier)
    score, chain = frontier[spent]
    assignment = {}
    while chain is not None:
        name, key, chain = chain
        assignment[name] = key
    cs = sum(scores["cs_diag"] for _, _, scores in items)
    score = numeric.binary64(score, "plan total", preserve_positive=True)
    cs = numeric.binary64(cs, "CS total", preserve_positive=True)
    selected = {name: deepcopy(menu[assignment[name]]) for name, menu, _ in items}
    info = {field: {key: getattr(op, field) for key, op in selected.items()} for field in _BOUND}
    plan = LayerPlan(assignment={name: assignment[name] for name, _, _ in items}, selected=selected,
                rejected=rejected, version=3, schema_version=3, objective=objective, **info,
                uncertified_selected=any(not op.certified for op in selected.values()),
                distortion=score, cs_distortion=cs, budget=cap, spent=spent,
                baseline_flops=base, overhead=spent/base, basis=basis,
                perplexity_drop=None if perplexity_model is None else perplexity_model(score, cs))
    plan._seal = _fingerprint(plan)
    return plan
