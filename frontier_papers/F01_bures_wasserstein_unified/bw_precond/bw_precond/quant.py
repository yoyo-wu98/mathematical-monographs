"""Row-major microscaling. QDQ returns floats; packers expose logical (not swizzled) bytes."""
import math
from fractions import Fraction

from . import _numerics as numeric
from ._numerics import scalar, TINY, floating, flags
from typing import NamedTuple

import torch

# B3: raw scale y = gain*target/6. Definition 1 requires 8/512 <= y <= 448
# (normal neighbours); Definition 2 admits the full byte-8 cell from 7.5/512.
NV_RMS_C = 2.6202729976050
NV_RMS_C_FIRST_CELL = 2.613021075233637
NV_RMS = NV_RMS_C
MX_RMS_C = MX_RMS = 2.8371223993264
_FP32_MAX = torch.finfo(torch.float32).max


class ScaleAudit:
    """Count affected groups. Check finish() before consuming audited results.

    An audit defers nonfinite errors; invalid groups are zeroed, not trusted.
    Clipping individual lanes to E2M1 is normal and is not scale overflow.
    """
    names = ("zero", "underflow", "overflow", "nonfinite", "subnormal_scale")

    def __init__(self, device="cpu"):
        if not isinstance(device, (str, torch.device)):
            raise ValueError("expected CPU audit device")
        try:
            dev = torch.device(device)
        except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError("invalid audit device") from exc
        if dev.type != "cpu":
            raise ValueError("expected CPU audit device")
        self.groups = 0
        # An accumulator outlives the inference context that created a layer.
        with torch.inference_mode(False):
            self.counts = torch.zeros(len(self.names), dtype=torch.long, device=dev)

    def _commit(self, groups, delta):
        # Validate a private candidate, including the int64 overflow boundary.
        current = self.counts
        if (type(current) is not torch.Tensor or not numeric.dense_cpu(current)
                or current.dtype != torch.long or current.shape != (len(self.names),)
                or not current.is_contiguous()
                or (torch.is_inference(current) and not torch.is_inference_mode_enabled())
                or type(self.groups) is not int or self.groups < 0
                or self.groups + groups > torch.iinfo(torch.long).max
                or (current < 0).any() or (current > self.groups).any()
                or (delta < 0).any() or (delta > groups).any()):
            raise ValueError("invalid or overflowing scale counters")
        total = self.groups + groups
        before = current.clone()
        try:
            current.add_(delta)
        except RuntimeError as exc:
            current.copy_(before)
            raise ValueError("scale counter commit failed") from exc
        self.groups = total

    def record(self, zero, low, high, bad, subnormal):
        """One identically shaped boolean mask per event, no broadcasting."""
        masks = zero, low, high, bad, subnormal
        if (not all(numeric.dense_cpu(t) for t in masks)
                or any(t.dtype != torch.bool or t.shape != zero.shape for t in masks)):
            raise ValueError("expected matching dense CPU boolean masks")
        delta = torch.stack([mask.sum() for mask in (zero & ~bad, low, high, bad, subnormal)])
        self._commit(zero.numel(), delta)

    def update(self, peak, e):
        """Floating peaks and signed integer exponents. Nonfinite peaks are events.

        Direct calls count raw, unmasked exponent predicates: e == -127
        (subnormal_scale), e < -127 (underflow) and e > 127 (overflow).
        They can overlap zero or nonfinite peak events. Internal quantizers
        supply their own masks to record().
        """
        if (not floating(peak) or not numeric.dense_cpu(e) or peak.shape != e.shape
                or e.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                or ((peak < 0) & peak.isfinite()).any()):
            raise ValueError("expected nonnegative CPU peaks and matching signed exponents")
        self.record(peak == 0, e < -127, e > 127, ~torch.isfinite(peak), e == -127)

    def finish(self, *, strict=True):
        flags(strict)
        report = dict(zip(self.names, self.counts.tolist()))
        report["groups"] = self.groups
        if strict and any(report[k] for k in self.names[1:]):
            raise ArithmeticError(report)
        return report


def _validate(x, group, c, mode, modes):
    if mode not in modes or not 0 < c < math.inf:
        raise ValueError("invalid scale mode or RMS constant")
    if not floating(x) or not x.ndim or not x.size(-1) or x.size(-1) % group:
        raise ValueError(f"expected floating tensor, last dimension a positive multiple of {group}")


def _round4(x):
    # The step changes at representable values, so round-even works at all ties.
    a = x.abs()
    step = torch.where(a < 2, .5, torch.where(a < 4, 1., 2.))
    return (torch.round(x / step) * step).clamp(-6, 6)


def _pairs(q):
    a = q.abs()
    mag = torch.where(a <= 2, 2*a, torch.where(a <= 4, a+2, 7.))
    nib = mag.byte() | (torch.signbit(q).byte() << 3)
    return nib[:, ::2] | (nib[:, 1::2] << 4)


def _finite(z, audit):
    if audit is not None and not isinstance(audit, ScaleAudit):
        raise ValueError("expected ScaleAudit")
    peak = z.abs().amax(-1, keepdim=True)
    bad = ~torch.isfinite(peak)
    if bad.any():
        if audit is None:
            raise ValueError("nonfinite input")
        z, peak = z.masked_fill(bad, 0.), peak.masked_fill(bad, 0.)
    return z, peak, bad


def _exact_rms(row, c):
    """Round sqrt(sum(z²)*c²/G) to the nearest binary64 lattice point."""
    sq = sum(Fraction(v)**2 for v in row)*Fraction(c)**2/len(row)
    if not sq:
        return 0.
    e = (sq.numerator.bit_length()-sq.denominator.bit_length())//2
    if sq < Fraction(2)**(2*e):
        e -= 1
    shift = max(-1074, e-52)
    units = sq*Fraction(2)**(-2*shift)
    i = math.isqrt(units.numerator//units.denominator)
    diff = 4*units-(2*i+1)**2
    i += int(diff > 0 or (not diff and i%2))
    try:
        return math.ldexp(i, shift)
    except OverflowError:
        return math.inf


def _rms(z, peak, c):
    # Keep both exponents off the datapath until the multiplier is included.
    unit = z / torch.where(peak == 0, 1., peak)
    pm, pe = torch.frexp(peak)
    cm, ce = math.frexp(c)
    y = torch.ldexp(unit.square().mean(-1, keepdim=True).sqrt()*pm*cm, pe+ce)
    mant = torch.frexp(y).mantissa
    edge = ((peak < TINY) | (y < TINY) | ~torch.isfinite(y)
            | (mant <= .5+2e-15) | (mant >= 1-2e-15))
    for i in (edge & (peak > 0)).flatten().nonzero().flatten().tolist():
        y[i,0] = _exact_rms(z[i].tolist(), c)
    return y


def _mx_search(v, e, s, q, narrow):
    lo, hi = _round4(v*2), _round4(v*.5)
    def delta(y):
        return ((y-q)*(y+q-2*v)).sum(1, True)
    dl, du = delta(lo*.5), delta(hi*2)
    allow_hi = e < 127
    if narrow:
        allow_hi &= ((hi*(2*s)).abs() <= _FP32_MAX).all(1, True)
    dl.masked_fill_(e <= -127, math.inf)
    du.masked_fill_(~allow_hi, math.inf)
    down = (dl <= 0) & (dl <= du)
    up = ~down & (du < 0)
    # In-range inputs have |v| < 8. A conservative reduction error band
    # covers 32 lanes, both subtractions and both product sums.
    ambiguous = ((dl.abs() <= 2e-11) | (du.abs() <= 2e-11)
                 | ((dl-du).abs() <= 2e-11)) & (v.abs().amax(1, True) <= 8)
    for i in ambiguous.flatten().nonzero().flatten().tolist():
        row = list(map(Fraction, v[i].tolist()))
        choices = [(0, q[i])]
        if e[i] > -127:
            choices.append((-1, lo[i]*.5))
        if allow_hi[i]:
            choices.append((1, hi[i]*2))
        _, direction = min((sum((x-Fraction(b))**2 for x,b in zip(row,a.tolist())), d)
                           for d,a in choices)
        down[i], up[i] = direction < 0, direction > 0
    return (e+up.int()-down.int(), torch.where(up, 2*s, torch.where(down, .5*s, s)),
            torch.where(up, hi, torch.where(down, lo, q)))


def _mx(x, mode, c, audit):
    c = scalar(c, positive=True)
    _validate(x, 32, c, mode, ("ocp", "rms", "opt_e8m0"))
    z, maximum, bad = _finite(x.reshape(-1, 32).double(), audit)
    peak = _rms(z, maximum, c) if mode == "rms" else maximum
    invalid = ~torch.isfinite(peak)
    if invalid.any():
        if audit is None:
            raise ArithmeticError("MX scale outside FP64")
        z, peak = z.masked_fill(invalid, 0.), peak.masked_fill(invalid, 0.)
    raw = torch.frexp(peak).exponent-3
    e = torch.where(peak == 0, -127, raw.clamp(-127, 127))
    s = torch.ldexp(torch.ones_like(peak), e)
    v = z/s
    q = _round4(v)
    if mode == "opt_e8m0":
        # At m in [4s,8s), s/4 loses >=5.25s^2 vs s/2 on m alone.
        # Larger scales beyond 2s offer only a subset of useful levels.
        # Evaluate in ascending byte order, including ties and boundary clamps.
        e, s, q = _mx_search(v, e, s, q, x.dtype != torch.float64)
    overflow = ((q*s).abs() > (_FP32_MAX if x.dtype != torch.float64 else math.inf)).any(1, True)
    if audit is not None:
        lost = (maximum > 0) & (peak == 0) & ~invalid
        low = lost | (raw < -127)
        audit.record(maximum == 0, low, invalid | (raw > 127) | overflow,
                     bad, (e == -127) & (peak > 0) & ~low)
        q = q.masked_fill(overflow, 0.)
    elif overflow.any():
        raise ArithmeticError("MX reconstruction overflow")
    return q, s, (e+127).byte()


def quantize_mxfp4(x, mode="ocp", rms_c=MX_RMS, audit=None):
    """OCP exponent floor; FP64 decisions. FP64 in/out; narrower types return FP32."""
    q, s, _ = _mx(x, mode, rms_c, audit)
    result = (q*s).reshape_as(x).to(torch.float64 if x.dtype == torch.float64 else torch.float32)
    if not torch.isfinite(result).all():
        raise ArithmeticError("MX reconstruction overflow")
    return result


def pack_mxfp4_with_scale(x, mode="ocp", rms_c=MX_RMS, audit=None):
    """[..., groups, 17]: E8M0 (zero block = byte 0), then low-lane-first pairs."""
    q, _, code = _mx(x, mode, rms_c, audit)
    return torch.cat((code, _pairs(q)), 1).view(*x.shape[:-1], x.size(-1)//32, 17)


def decode_e4m3(code):
    """Nonnegative finite E4M3FN bytes including zero and subnormals."""
    if (not numeric.dense_cpu(code)
            or code.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
        raise ValueError("expected integer scale codes")
    if ((code < 0) | (code > 126)).any():
        raise ValueError("positive finite E4M3 codes are 0..126")
    return _decode(code.int())


def _decode(c):
    exp = c >> 3
    significand = (c & 7).float() + (exp > 0).float()*8
    return significand * torch.exp2(exp.clamp_min(1).float() - 10)


def encode_e4m3(x):
    """Positive scale, nearest-even, saturate at 448. No FP64 downcast at ties."""
    if not floating(x) or ((x < 0) | ~torch.isfinite(x)).any():
        raise ValueError("expected nonnegative finite scale")
    return _encode(x.double()).byte()


def _encode(x):
    x = x.clamp(0, 448)
    power = (torch.frexp(x).exponent-1).clamp(-6, 8)
    code = (power+6)*8 + torch.ldexp(x, 3-power).round().int()
    return torch.where(x == 0, 0, code.clamp_max(126))


class NVFP4(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor


    @property
    def global_scale_bits(self):
        return self.global_scale.element_size()*8

    @property
    def wire_fp32_representable(self):
        s = self.global_scale.float()
        return bool(0 < s < math.inf and torch.isfinite(s.reciprocal()))


def unpack_nvfp4(wire, dtype=torch.float32):
    """Logical decoder: multiply scale first in its stored dtype, then lanes."""
    if not isinstance(wire, NVFP4) or dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("invalid NV wire or output precision")
    b, codes, scale = wire
    if not all(numeric.dense_cpu(t) for t in wire) or b.dtype != torch.uint8 or codes.dtype != torch.uint8:
        raise ValueError("expected byte payloads")
    if (not b.ndim or not b.size(-1) or b.size(-1) % 8
            or codes.shape != (*b.shape[:-1], b.size(-1)//8)):
        raise ValueError("one E4M3 scale per eight packed bytes required")
    if (not floating(scale) or scale.dtype not in (torch.float32, torch.float64)
            or scale.ndim or not 0 < float(scale) < math.inf):
        raise ValueError("invalid global decoder scale")
    step = decode_e4m3(codes).to(scale).reshape(-1, 1)*scale
    if not step.isfinite().all():
        raise ValueError("nonfinite NV decoder step")
    nib = torch.stack((b & 15, b >> 4), -1).reshape(-1, 16)
    levels = wire.global_scale.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    q = levels[(nib & 7).long()]
    result = (torch.where(nib >= 8, -q, q)*step).to(dtype)
    if not result.isfinite().all():
        raise ValueError("NV decoder overflow")
    return result.reshape(*b.shape[:-1], b.size(-1)*2)


def _scale_codes(raw, target, gain, scale):
    # Cross-multiply *only* ambiguous midpoint comparisons as rational
    # integers. This also handles gain=3 and neighbors of 800.
    from fractions import Fraction
    code = _encode(raw)
    for direction in (-1, 1):
        other = (code+direction).clamp(0, 126)
        mid = (_decode(code).double()+_decode(other).double())*.5
        near = ((raw-mid).abs() <= mid*2e-15) & (code != other)
        for i in near.flatten().nonzero().flatten().tolist():
            y = Fraction(float(target[i,0]))
            y *= Fraction(float(gain)) if gain is not None else 1/Fraction(float(scale))
            d = y-6*Fraction(float(mid[i,0]))
            if d*direction > 0 or (d == 0 and int(code[i,0])%2):
                code[i,0] = other[i,0]
    return code


def _lanes(block, step):
    # Division can round to an exact midpoint from either side. At a
    # midpoint compare the binary operands as rationals, not their ratio.
    from fractions import Fraction
    v = block/step.double()
    q = _round4(v)
    if step.dtype == torch.float32 and block.dtype == torch.float32:
        return q
    a = v.abs()
    hit = ((a == .25) | (a == .75) | (a == 1.25) | (a == 1.75) |
           (a == 2.5) | (a == 3.5) | (a == 5.))
    if hit.any():
        src, den = torch.broadcast_tensors(block, step)
        for idx in hit.nonzero().tolist():
            i = tuple(idx)
            delta = Fraction(float(src[i]))-Fraction(float(v[i]))*Fraction(float(den[i]))
            if delta:
                q[i] = _round4(v.new_tensor(math.nextafter(float(v[i]), math.copysign(math.inf, delta))))
    return q


def _exact_sse(row, decoded):
    # Common binary denominator for actual reconstructed lane values.
    pairs = [(a.as_integer_ratio(), b.as_integer_ratio()) for a,b in zip(row,decoded)]
    unit = max(max(d,e) for (_,d),(_,e) in pairs)
    total = sum((a*(unit//d)-b*(unit//e))**2 for (a,d),(b,e) in pairs)
    return Fraction(total, unit**2)


def _choose_nv(block, codes, decoded, steps):
    """Block-local binary scaling; settle overlapping SSE bands exactly."""
    peak = block.abs().amax(-1, keepdim=True)
    power = torch.frexp(peak).exponent-1
    unit = torch.ldexp(torch.ones_like(peak), power)
    # Subtract before division: a nearby subnormal difference is exact.
    error = (decoded.double()-block)/unit
    scores = error.square().sum(-1)
    scores.masked_fill_(~torch.isfinite(steps.squeeze(-1)) | ~torch.isfinite(scores), math.inf)
    best, index = scores.min(1, keepdim=True)
    # With peak in [1,2), 64 eps covers subtraction, squaring and the
    # 16-lane reduction on both sides. Include an absolute underflow band.
    near = (scores <= best*(1+64*torch.finfo(torch.float64).eps)+1e-300)
    ambiguous = (near.sum(1) > 1) & best.isfinite().flatten()
    for i in ambiguous.nonzero().flatten().tolist():
        row = block[i,0].tolist()
        if best[i] == 0 and decoded[i,index[i,0]].tolist() == row:
            continue
        choices = near[i].nonzero().flatten().tolist()
        index[i,0] = min(choices, key=lambda j: _exact_sse(row,decoded[i,j].tolist()))
    return codes.gather(1,index)


def _nv(x, mode, c, audit, tensor_gain, arithmetic_mode):
    if arithmetic_mode not in ("reference", "fp32_fast"):
        raise ValueError("invalid NV arithmetic mode")
    c = scalar(c, positive=True)
    if tensor_gain is not None:
        tensor_gain = scalar(tensor_gain, positive=True)
    _validate(x, 16, c, mode, ("max", "rms", "opt_e4m3", "opt_e4m3_local"))
    if tensor_gain is not None and not 0 < tensor_gain < math.inf:
        raise ValueError("gain must be positive and finite")
    z, peak, bad = _finite(x.reshape(-1, 16).double(), audit)
    target = _rms(z, peak, c) if mode == "rms" else peak
    dynamic = tensor_gain is None
    invalid = ~torch.isfinite(target)
    # Exclude invalid groups BEFORE deriving a shared multiplier. Do not
    # charge them as zero inputs or let their peak destroy a valid neighbor.
    if invalid.any():
        if audit is None:
            raise ArithmeticError("NV target overflow")
        z, target = z.masked_fill(invalid, 0.), target.masked_fill(invalid, 0.)
    ref = (torch.maximum(peak, target).masked_fill(invalid, 0.).amax()
           if peak.numel() else z.new_tensor(0.))
    # A zero tensor uses decoder scale one. No inconsistent reciprocal clamp.
    scale = (ref/2688 if ref > 0 else z.new_tensor(1.)) if dynamic else z.new_tensor(1/tensor_gain)
    # Dynamic FP64 subnormal multipliers must still COVER the reference.
    # Divide upward exactly on this lattice (not for ordinary FP32 rounding).
    if dynamic and ref > 0 and scale < TINY:
        q = math.ulp(0.)
        units = math.ceil(Fraction(float(ref))/(2688*Fraction(q)))
        scale = z.new_tensor(units*q)
    if not 0 < scale < math.inf:
        raise ArithmeticError("NV tensor scale outside FP64 range")
    normal32 = (dynamic and x.dtype != torch.float64 and mode != "rms"
                and 512/_FP32_MAX <= scale
                and ref <= _FP32_MAX/448 and ref > 0)
    if normal32:
        scale = ref.float()/2688
    fast = arithmetic_mode == "fp32_fast" and normal32
    if fast:
        raw = target.float()*(scale.reciprocal()*(1/6))
    else:
        raw = (target/scale)/6
    if not torch.isfinite(raw).all():
        if audit is None:
            raise ArithmeticError("NV target outside scale range")
        invalid |= ~torch.isfinite(raw)
        raw, z = raw.masked_fill(invalid, 0.), z.masked_fill(invalid, 0.)
    if mode == "rms":
        # Resolve comparisons close enough to a byte boundary for RMS
        # reduction error to matter, then use the rational midpoint rule.
        k = _encode(raw)
        ties = torch.zeros_like(k, dtype=torch.bool)
        for direction in (-1,1):
            other = (k+direction).clamp(0,126)
            mid = (_decode(k).double()+_decode(other).double())*.5
            ties |= (k != other) & ((raw-mid).abs() <= 5e-15*mid)
        if not dynamic:
            ties |= (raw-448).abs() <= 5e-15*448
        for i in ties.flatten().nonzero().flatten().tolist():
            target[i,0] = _exact_rms(z[i].tolist(), c)
        raw = (target/scale)/6
    center = _encode(raw) if fast else _scale_codes(raw, target, tensor_gain, scale)

    def candidate(block, k):
        step = _decode(k).to(scale)*scale
        usable = (step > 0) & torch.isfinite(step)
        safe = torch.where(usable, step, 1.)
        if fast:
            q = _round4(block.float()*safe.reciprocal())
        else:
            q = _lanes(block if x.dtype == torch.float64 else block.float(), safe).to(scale)
        q = torch.where(usable, q, torch.copysign(torch.zeros_like(q), q))
        return q, (q*safe).to(x.dtype), step

    code = center
    if mode.startswith("opt_e4m3") and len(z):
        # Bound working memory. One vectorized reduction per tile; ascending
        # codes and argmin give lowest-byte ties, including scale zero.
        chosen = []
        grid = torch.arange(127, dtype=torch.int32)
        for start in range(0, len(z), 256):
            block = z[start:start+256, None, :]
            if mode == "opt_e4m3":
                codes = grid.expand(len(block), -1)
            else:
                codes = (center[start:start+256]+torch.arange(-4, 5)).clamp(0, 126)
            _, y, steps = candidate(block, codes[..., None])
            chosen.append(_choose_nv(block, codes, y, steps))
        code = torch.cat(chosen)
    q, result, step = candidate(z, code)
    invalid |= ~torch.isfinite(step)
    overflow = invalid | ~torch.isfinite(result).all(1, True)
    underflow = (peak > 0) & ((target == 0) | (step <= 0)) & ~overflow
    # A widened decoder scale is intentional for inputs outside the FP32
    # reciprocal range. Flag this for wire users, even when QDQ is accurate.
    tiny = dynamic and x.dtype != torch.float64 and scale < 1/_FP32_MAX
    if audit is not None:
        code = code.masked_fill(overflow, 0)
        low = underflow | ((peak > 0) & tiny & ~overflow)
        high = overflow.clone()
        if not dynamic:
            # Range evidence uses the nominal binary gain, not its rounded
            # reciprocal. The reciprocal may itself be subnormal.
            saturated = raw > 448
            near = (raw-448).abs() <= 5e-15*448
            for i in near.flatten().nonzero().flatten().tolist():
                saturated[i,0] = Fraction(float(target[i,0]))*Fraction(tensor_gain) > 2688
            high |= saturated
        audit.record(peak == 0, low, high, bad,
                     (code > 0) & (code < 8) & ~low & ~high)
        result = result.masked_fill(overflow, 0.)
        q = q.masked_fill(overflow, 0.)
    elif overflow.any():
        raise ArithmeticError("NV reconstruction overflow")
    if audit is None and tiny:
        raise ArithmeticError("NV encoding gain exceeds FP32; pass ScaleAudit for widened QDQ")
    return result, q, code.byte(), scale


def quantize_nvfp4(x, mode="max", rms_c=NV_RMS_C, audit=None, *, tensor_gain=None, arithmetic_mode="reference"):
    """G=16, output dtype = input dtype. None: dynamic gain; 1: B3 reference.

    Reference resolves rational byte ties and quantizes against the stored
    step. fp32_fast uses FP32 reciprocal multiplies on the normal32 path;
    widened paths remain reference. Neither mode emulates a device kernel.
    RMS uses max(global amax, max target). opt_e4m3 checks every finite
    nonnegative code; opt_e4m3_local checks the max-centered +/-4 window.
    """
    return _nv(x, mode, rms_c, audit, tensor_gain, arithmetic_mode)[0].reshape_as(x)


def pack_nvfp4(x, mode="max", rms_c=NV_RMS_C, audit=None, *, tensor_gain=None, arithmetic_mode="reference"):
    """Logical E2M1 pairs, E4M3 bytes and decoder multiplier (not gain).

    FP32 for ordinary dynamic non-RMS inputs of at most FP32 precision;
    FP64 for RMS, fixed gain, zeros, FP64 inputs and widened extremes.
    Decode with unpack_nvfp4(wire, x.dtype); count wire.global_scale_bits.
    """
    _, q, code, scale = _nv(x, mode, rms_c, audit, tensor_gain, arithmetic_mode)
    return NVFP4(_pairs(q).view(*x.shape[:-1], x.size(-1)//2),
                 code.view(*x.shape[:-1], x.size(-1)//16), scale)

