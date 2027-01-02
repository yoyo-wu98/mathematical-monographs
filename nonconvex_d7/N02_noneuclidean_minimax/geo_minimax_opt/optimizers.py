"""CPU, functional updates: step(parameter, gradient) returns a new array."""
from decimal import Decimal, MAX_EMAX, MIN_EMIN, localcontext
from fractions import Fraction
from numbers import Real
import math
import numpy as np


def _product(numerator, denominator=(), exponent=0):
    """Combine short lists of finite factors without overflow before division."""
    mantissa = 1.
    for factors, sign in ((numerator, 1), (denominator, -1)):
        for f in factors:
            m, e = math.frexp(f)
            mantissa = mantissa*m if sign == 1 else mantissa/m
            exponent += sign*e
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)


def _checked(y):
    if not np.isfinite(y).all():
        raise FloatingPointError("unrepresentable optimizer state or proposal")
    return y


def _update(x, rate, d):
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        delta = rate*d
        # A few SVD roundoff entries can be subnormal on a sparse matrix.
        if rate and not delta.any() and d.any():
            raise FloatingPointError("entire update underflowed")
        return _checked(x - delta)


def _check_dtype(dtype, scalar):
    if dtype.kind == "b":
        raise ValueError("expected numeric data, not bool")
    if dtype.kind == "c":
        if scalar:
            raise ValueError("expected real scalar")
        raise TypeError("expected real data")
    if dtype.subdtype:
        _check_dtype(dtype.subdtype[0], scalar)
    for name in dtype.names or ():
        _check_dtype(dtype[name], scalar)


def _validate_real(x, scalar=False):
    """Inspect leaves before a mixed sequence can promote a bool or complex."""
    if isinstance(x, np.ma.MaskedArray):
        raise ValueError("masked data are unsupported")
    if isinstance(x, (bool, np.bool_)):
        raise ValueError("expected numeric data, not bool")
    if isinstance(x, (int, float, str, bytes)):
        return
    if isinstance(x, complex):
        _check_dtype(np.dtype(complex), scalar)
    if not isinstance(x, (np.ndarray, np.generic)):
        # Providers (including rank-zero tensors) are typed leaves. Inspect
        # them before a containing sequence can coerce their dtype.
        if (isinstance(x, np.flatiter) or hasattr(x, "__array__")
                or hasattr(x, "__array_interface__") or hasattr(x, "__array_struct__")):
            x = np.asarray(x)
        else:
            try:
                view = memoryview(x)
            except TypeError:
                if hasattr(x, "__len__") and hasattr(x, "__getitem__"):
                    for item in x:
                        _validate_real(item, scalar)
                return
            x = np.asarray(view)  # parse fields, not punctuation in their names
    _check_dtype(x.dtype, scalar)
    if x.dtype.hasobject:
        if x.dtype.names:
            for name in x.dtype.names:
                _validate_real(x[name], scalar)
        else:
            for item in x.flat:
                _validate_real(item, scalar)


def _real_scalar(value):
    """Only real numbers and rank-zero numeric arrays, never parsed text."""
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError("masked data are unsupported")
    if isinstance(value, np.ndarray):
        if value.ndim or value.dtype.kind not in "iufO":
            raise ValueError("expected real scalar")
        # Inspect an object box once; do not coerce an arbitrary payload.
        value = value.item()
    if isinstance(value, np.generic):
        # In particular, timedelta64 can satisfy numbers.Real.
        if value.dtype.kind not in "iuf":
            raise ValueError("expected real scalar")
    elif isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
        raise ValueError("expected real scalar")
    return value


def _positive(v, allow_zero=False):
    source = _real_scalar(v)
    try:
        v = float(source)
    except OverflowError as exc:
        raise ValueError("invalid scalar hyperparameter") from exc
    # A negative rational can narrow to -0.0 even where zero is allowed.
    if not math.isfinite(v) or v < 0 or (v == 0 and (not allow_zero or source < 0)):
        raise ValueError("invalid scalar hyperparameter")
    return v


def _real(x):
    _validate_real(x)
    a = np.asarray(x)
    if a is not x:
        _validate_real(a)
    return np.asarray(a, dtype=np.float64)


def _array(x):
    a = _real(x)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("expected nonempty finite data")
    return a


def _pair(x, g):
    x, g = _array(x), _array(g)
    if x.shape != g.shape:
        raise ValueError("gradient shape mismatch")
    return x, g


def _validated_field(name, convert):
    """Validate before storing, retaining the original instance keys for pickle."""
    def get(self):
        return self.__dict__[name]

    def set_value(self, value):
        self.__dict__[name] = convert(value)

    return property(get, set_value)


class EuclideanGD:
    lr = _validated_field("lr", _positive)

    def __init__(self, lr=1.):
        self.lr = lr

    def step(self, x, grad):
        x, g = _pair(x, grad)
        with np.errstate(over="raise", invalid="raise", under="raise"):
            return _checked(x-self.lr*g)


def _parts(x):
    """Finite binary64 significands with per-coordinate signed exponents."""
    m, e = np.frexp(x)
    return m, e.astype(np.int64)


def _align(a, ea, b, eb):
    # A zero's conventional exponent 0 must never dominate a live tail.
    top = np.where(a == 0, eb, np.where(b == 0, ea, np.maximum(ea, eb)))
    return np.minimum(ea-top, 0), np.minimum(eb-top, 0), top


def _check_active(g, beta):
    # Retain the public contract for a wholly unprojectable fresh input.
    if (np.max(np.abs(g)) < np.finfo(float).tiny and g.any()
            and not ((1.-beta)*g).any()
            and not float((1-Fraction(beta))*Fraction(float(np.max(np.abs(g)))))):
        raise FloatingPointError("entire active input underflowed")


def _two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s-z)) + (b-z)


def _two_product(a, b):
    """Dekker product of bounded operands, without a platform FMA dependency."""
    def split(x):
        c = 134217729. * x
        hi = c - (c-x)
        return hi, x-hi
    p = a*b
    ah, al = split(a)
    bh, bl = split(b)
    return p, (((ah*bh-p) + ah*bl) + al*bh) + al*bl


def _normalized(m, e):
    h, k = _parts(m)
    return h, np.where(h == 0, 0, e+k)


def _scaled_sum(a, ea, b, eb):
    """Error-free sum of two bounded limbs, retaining the error's own scale.

    Inputs are normalized or products (including Dekker errors) of normalized
    operands. Even the smallest nonzero product error is at least 2**-106.
    Beyond a gap of 256 the smaller term is *entirely* the residual. Clip
    the shift for TwoSum and put the omitted bits back in its exponent.
    """
    left, right, top = _align(a, ea, b, eb)
    x = np.ldexp(a, np.maximum(left, -256))
    y = np.ldexp(b, np.maximum(right, -256))
    s, r = _two_sum(x, y)
    extra = np.minimum(np.minimum(left, right) + 256, 0)
    return (*_normalized(s, top), *_normalized(r, top+extra))


class _Expansion:
    """Two signed limbs and an outward-rounded absolute error, all scaled.

    Iteration exposes the original four arrays. An exact override is needed
    only if a replay result cannot be represented by those arrays alone.
    """
    def __init__(self, limbs, error=None):
        self.limbs = tuple(map(np.asarray, limbs))
        self.err_man, self.err_exp = (map(np.asarray, error) if error is not None
                                      else map(np.zeros_like, self.limbs[:2]))
        self.exact = {}

    def __getitem__(self, item):
        return self.limbs[item]


def _at(state, i):
    h, he, l, le = (x.flat[i] for x in state)
    return (Fraction(float(h)) * Fraction(2)**int(he)
            + Fraction(float(l)) * Fraction(2)**int(le))


def _value(state, i):
    if isinstance(state, _Expansion) and i in state.exact:
        return state.exact[i]
    return _at(state, i)


def _radius(state, i):
    return Fraction(float(state.err_man.flat[i])) * Fraction(2)**int(state.err_exp.flat[i])


def _split(value):
    """Nearest normalized binary64 limb of a dyadic, without exponent limits."""
    if not value:
        return 0., 0
    e = abs(value.numerator).bit_length() - value.denominator.bit_length() + 1
    m, shift = math.frexp(float(value * Fraction(2)**-e))
    return m, e + shift


def _seed(state, i, value, uncertainty=0, *, retain=False):
    """Repair a pending coordinate, never a committed array."""
    residual = value
    for m, e in (state[:2], state[2:]):
        x, k = _split(residual)
        m.flat[i], e.flat[i] = x, k
        residual -= Fraction(x) * Fraction(2)**k
    if retain and residual and not uncertainty:
        state.exact[i] = value
    else:
        state.exact.pop(i, None)
    bound = abs(residual) + uncertainty
    r, k = _split(bound)
    if r:
        r, shift = math.frexp(r * (1. + 2.**-50))
        k += shift
    state.err_man.flat[i], state.err_exp.flat[i] = r, k


def _propagate(old, b, k, drop, exponent):
    # Both terms are nonnegative. Clipping a shift *increases* the smaller
    # one. The 8 unit roundoffs cover the product, addition, final scaling
    # and at most 2 unit roundoffs in the leading dropped word below.
    drop, exponent = _normalized(drop, exponent)
    a = old.err_man*b
    left, right, top = _align(a, old.err_exp+k, drop, exponent)
    total = np.ldexp(a, np.maximum(left, -256)) + np.ldexp(drop, np.maximum(right, -256))
    return _normalized(total*(1. + 2.**-50), top)


def _accumulate(old, beta, hi, exp, lo=None):
    """Compress beta*(high+low) + (hi+lo)*2**exp, tracking every residual."""
    if old is None or not beta:
        if lo is None:
            return _Expansion((hi, exp, np.zeros_like(hi), np.zeros_like(exp)))
        return _Expansion(_scaled_sum(hi, exp, lo, exp))

    m, me, tail, te = old
    b, k = math.frexp(beta)
    if b == .5 and lo is None:
        # Exact exponent shift. In particular a fading tail can be millions
        # of bits below the other limb even on an ordinary sparse trace.
        s, se, c, ce = _scaled_sum(m, me+k-1, hi, exp)
        r, re, d, _ = _scaled_sum(c, ce, tail, te+k-1)
        if not d.any():
            return _Expansion(_scaled_sum(s, se, r, re),
                              (old.err_man.copy(), np.where(old.err_man, old.err_exp+k-1, 0)))

    # Align in a *local* frame. Products have no bits below -106; all
    # TwoSums are exact here. Wider gaps use independent dyadic exponents
    # below, never the (possibly flushed) provisional result.
    left, right, top = _align(m, me+k, hi, exp)
    shift = te+k-top
    wide = (((m != 0) & (left < -768)) | ((hi != 0) & (right < -768))
            | ((tail != 0) & (shift < -768)))
    p, pe = _two_product(np.ldexp(m, left), b)
    q, qe = _two_product(np.ldexp(tail, np.minimum(shift, 0)), b)
    s, c = _two_sum(p, np.ldexp(hi, right))
    r, d = _two_sum(c, pe)
    r, f = _two_sum(r, q)
    if lo is not None:
        r, extra = _two_sum(r, np.ldexp(lo, right))
    h, l = _two_sum(s, r)
    d, f = _two_sum(d, f)
    d, t = _two_sum(d, qe)
    if lo is not None:
        d, extra = _two_sum(d, extra)
    l, d = _two_sum(l, d)
    h, l = _two_sum(h, l)
    # Exact remainder = d + f + t [+ extra]. Distill once more, then
    # certify *both* rounding cells before discarding any of these bits.
    f, t = _two_sum(f, t)
    d, f = _two_sum(d, f)
    rest = np.abs(f) + np.abs(t)
    if lo is not None:
        rest = rest + np.abs(extra)
    drop = np.abs(d)
    hard = wide | (rest > drop*2.**-53)
    if drop.any():
        gap = np.abs(np.nextafter(l, np.copysign(np.inf, d))-l)
        edge = np.nextafter(h, np.copysign(np.inf, l))-h
        low_tie = (2*drop >= gap*(1.-2.**-51)) & ((rest != 0) | (l+d != l))
        high_tie = (2*l == edge) & (np.signbit(d) == np.signbit(l))
        hard |= (drop != 0) & (low_tie | high_tie)
    state = _Expansion((*_normalized(h, top), *_normalized(l, top)),
                       _propagate(old, b, k, drop, top))
    if hard.any():
        # Includes a midpoint of the high limb with a sticky third bit.
        # Reconstruct the local operation, not the gradient history.
        a = Fraction(beta)
        for i in np.flatnonzero(hard):
            x = Fraction(float(hi.flat[i]))
            if lo is not None:
                x += Fraction(float(lo.flat[i]))
            value = a*_at(old, i) + x*Fraction(2)**int(exp.flat[i])
            _seed(state, i, value, a*_radius(old, i))
    return state


def _uncertain(state):
    """Is |high + low| <= 16 * error? Compare in the high limb's frame."""
    m, e = state[:2]
    r = state.err_man
    possible = np.asarray((r != 0) & ((m == 0) | (e <= state.err_exp+5)))
    if possible.any():
        for i in np.flatnonzero(possible):
            possible.flat[i] = abs(_at(state, i)) <= 16*_radius(state, i)
    return possible


def _rounded_root(square):
    """Correctly round a nonnegative rational sqrt, including the last cell."""
    n, d = square.numerator, square.denominator
    if not n:
        return 0.
    # Work in units of one binary64 tick in the root's binade.
    e = n.bit_length() - d.bit_length()
    if (n << max(-e, 0)) < (d << max(e, 0)):
        e -= 1
    tick = max(-1074, e//2 - 52)
    n <<= max(-2*tick, 0)
    d <<= max(2*tick, 0)
    k = math.isqrt(n//d)
    side = 4*n - d*(2*k+1)**2
    k += int(side > 0 or (side == 0 and k % 2))
    return _narrow(k * Fraction(2)**tick, allow_zero=True)


def _project_scaled(state, beta, take_sqrt=False, *, snapshot=False):
    """Project the uncorrected moment; never feed this rounding back."""
    h, e, _, _ = state
    with np.errstate(over="ignore", under="ignore"):
        x = h * (1-beta)
        if take_sqrt:
            x = np.sqrt(np.ldexp(x, e % 2))
        result = np.asarray(np.ldexp(x, e//2 if take_sqrt else e))
    # A rounded complement or leading limb can cross either endpoint.
    scale = 2 if take_sqrt else 1
    check = ((e >= 1020*scale) | ~np.isfinite(result)
             | ((h != 0) & (e >= -1075*scale) & (np.abs(result) < np.finfo(float).tiny)))
    if snapshot and beta:
        # A momentum write converts exactly this physical value. Do not
        # expose a different pre-write snapshot due to a rounded weight.
        check |= (h != 0) & (e >= -1075)
    if check.any():
        weight = 1 - Fraction(beta)
        for i in np.flatnonzero(check):
            value = weight * _value(state, i)
            result.flat[i] = (_rounded_root(value) if take_sqrt
                              else _narrow(value, allow_zero=True))
    return _checked(result)


# Keep directed enclosures of the unit sums as fixed-point integers. Unlike
# the moments they are positive, between 1 and 2**53 after the first step.
_UNIT = 1 << 192
_OVERFLOW = Fraction((1 << 1024) - (1 << 970))
_HALF_TICK = Fraction(1, 1 << 1075)


def _weight(old, beta):
    n, d = beta.as_integer_ratio()
    lower = _UNIT + old[1]*n//d
    upper = _UNIT - (-old[2]*n//d)
    return lower/_UNIT, lower, upper


def _compare(num, square, eps, q):
    """Sign of |num|/(sqrt(square)+eps) - q, without rounding the root."""
    if not q:
        return int(bool(num))
    rhs = abs(num)/q - eps
    if rhs < 0:
        return -1
    diff = rhs*rhs - square
    return (diff > 0) - (diff < 0)


def _ratio_round(num, square, eps, estimate):
    """Round |num|/(sqrt(square)+eps) by exact rational midpoint tests."""
    sign = -1 if num < 0 else 1

    def compare(q):
        return _compare(num, square, eps, q)

    if compare(_OVERFLOW) >= 0:
        raise FloatingPointError("AdamW update overflow")
    maximum = float(np.finfo(float).max)
    x = min(abs(estimate), maximum)
    # A replay after severe cancellation can move far from the estimate.
    # After two local corrections bracket by ordered positive float bits.
    attempts = 0
    while True:
        if attempts == 2:
            lo, hi = 0, 0x7ff0000000000000
            while hi-lo > 1:
                bits = (lo+hi)//2
                value = float(np.uint64(bits).view(np.float64))
                if compare(Fraction(value)) >= 0:
                    lo = bits
                else:
                    hi = bits
            x = float(np.uint64(lo).view(np.float64))
        other = math.nextafter(x, math.inf if compare(Fraction(x)) > 0 else 0.)
        end = Fraction(other) if math.isfinite(other) else Fraction(1 << 1024)
        mid = (Fraction(x)+end)/2
        side = compare(mid)
        if not side:
            return sign*_narrow(mid, allow_zero=True)
        if (side > 0) != (other > x):
            return sign*x
        if not math.isfinite(other):
            raise FloatingPointError("AdamW update overflow")
        x = other
        attempts += 1


def _repair_adam(state, old, beta, g, retain, squared=False):
    """Consume overrides even when this step can no longer keep new ones."""
    if not beta or old is None:
        return
    # In the window, old is exact and every inexact lane needs repair.
    # At the transition only old.exact needs re-seeding: the other lanes
    # already used both limbs. From then on keep the outward radius only.
    lanes = np.flatnonzero(state.err_man) if retain else old.exact
    if len(lanes):
        b = Fraction(beta)
        for i in lanes:
            x = Fraction(float(g.flat[i]))
            _seed(state, i, b*_value(old, i) + (x*x if squared else x), retain=retain)


def _certify_interval(first, second, w1, w2, i, rate, eps, magnitude, top, base, estimate):
    """Check both edges of the *ratio* interval, including weight errors."""
    s, ds = abs(_at(first, i)), _radius(first, i)
    small = rate*max(0, s-ds)*_UNIT/w1[2]
    large = rate*(s+ds)*_UNIT/w1[1]
    if magnitude:
        lower = upper = Fraction(float(magnitude))**2
    else:
        v, dv = _at(second, i), _radius(second, i)
        lower = max(0, v-dv)*_UNIT/w2[2]
        upper = (v+dv)*_UNIT/w2[1]
    if top:
        if _compare(large, lower, eps, _OVERFLOW) >= 0:
            raise FloatingPointError("AdamW update overflow or uncertified endpoint")
        # Once cancellation has been excluded, the numerator's sign is
        # fixed. The far edge uses the largest numerator and smallest
        # denominator, rounded *before* the signed subtraction.
        if base and (base < 0) != (first[0].flat[i] < 0):
            edge = _ratio_round(large, lower, eps, estimate)
            if Fraction(abs(base)) + Fraction(edge) >= _OVERFLOW:
                raise FloatingPointError("uncertified AdamW parameter overflow")
    if (_compare(small, upper, eps, _HALF_TICK) <= 0
          and _compare(large, lower, eps, _HALF_TICK) > 0):
        raise FloatingPointError("uncertified entire update underflow at half a tick")


def _adam_delta(first, second, w1, w2, lr, eps, signed, magnitude, alternating,
                history, b1, base):
    """Divide in a common exponent frame; narrow only the final step."""
    m, me, _, _ = first
    v, ve, _, _ = second
    rate, re = math.frexp(lr)
    epsilon, ee = math.frexp(eps)
    root = np.sqrt(np.ldexp(v/w2[0], ve % 2))
    a, b, top = _align(root, ve//2, epsilon, ee)
    denom = np.ldexp(root, a) + np.ldexp(epsilon, b)
    with np.errstate(over="ignore"):
        delta = np.asarray(np.ldexp((m/w1[0])*rate/denom, me+re-top))

    if not history and _uncertain(first).any():
        raise FloatingPointError("uncertified AdamW cancellation beyond double-double precision")
    # An outward displacement as small as 2**970 can overflow a finite
    # parameter. Screen the actual (already decayed) base as well.
    large = ((np.abs(delta) >= 2.**969) | ~np.isfinite(delta)
             | (np.abs(base) >= 2.**1023))
    boundary = (np.abs(delta) <= 4*np.finfo(float).tiny) | large
    active = np.asarray(m != 0)
    certify = active & (boundary | (np.abs(me) >= 1022) | (np.abs(ve) >= 1022))
    if not certify.any():
        return delta, active.any()

    rate, epsilon = Fraction(lr), Fraction(eps)
    if history:
        # The moments already advance by the recorded coefficients (see
        # _repair_adam). Their bias denominators must follow the same path.
        weight1 = weight2 = 0
        for _, b, c in history:
            weight1 = Fraction(b)*weight1 + 1
            weight2 = Fraction(c)*weight2 + 1
    else:
        weight1, weight2 = (Fraction(w[1]+w[2], 2*_UNIT) for w in (w1, w2))

    # A broadcast stream needs just one certificate, even at large sizes.
    shared = False
    if not history and m.size > 32 and certify.all():
        arrays = [*first, first.err_man, first.err_exp, *second, second.err_man,
                  second.err_exp, signed, magnitude, base]
        if alternating is not None:
            arrays.append(alternating)
        shared = all(np.all(x == x.flat[0]) for x in arrays)
    for i in ([0] if shared else np.flatnonzero(certify)):
        if signed.flat[i] or (not b1 and magnitude.flat[i]):
            g = Fraction(math.copysign(float(magnitude.flat[i]), m.flat[i]))
            delta.flat[i] = _narrow(rate*g/(abs(g)+epsilon), allow_zero=True)
            continue
        if alternating is not None and alternating.flat[i]:
            beta = Fraction(b1)
            mean = Fraction(float(alternating.flat[i]))*(1-beta)/(1+beta)
            square = Fraction(float(magnitude.flat[i]))**2
        else:
            # Even max(lr)/min(eps) cannot recover half a tick below this.
            if me.flat[i] < -3174:
                continue
            if boundary.flat[i] and not history:
                _certify_interval(first, second, w1, w2, i, rate, epsilon,
                                  magnitude.flat[i], large.flat[i],
                                  float(base.flat[i]), float(delta.flat[i]))
            mean = _value(first, i)/weight1
            square = (Fraction(float(magnitude.flat[i]))**2 if magnitude.flat[i]
                      else _value(second, i)/weight2)
        delta.flat[i] = _ratio_round(rate*mean, square, epsilon, float(delta.flat[i]))
    if shared:
        delta.fill(delta.flat[0])
    return delta, active.any()


def _beta(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("expected numeric beta, not bool")
    beta = _positive(value, allow_zero=True)
    # Reject even a rational just below one if it rounds to one.
    if beta >= 1.:
        raise ValueError("betas must be in [0,1)")
    return beta


class AdamWRef(EuclideanGD):
    """Bias-corrected Adam with decoupled decay and extended exponent sums."""
    def __init__(self, lr=1e-3, betas=(.9, .999), eps=1e-8, weight_decay=.01):
        super().__init__(lr)
        if isinstance(betas, (str, bytes, bytearray)):
            raise ValueError("expected two real scalar betas")
        # A typed pair (including a CPU tensor) yields numeric leaves.
        # Never coerce an individual property assignment or a mixed list.
        if isinstance(betas, memoryview) or hasattr(betas, "__array__"):
            _validate_real(betas, scalar=True)
            betas = np.asarray(betas)
        try:
            self.b1, self.b2 = tuple(betas)
        except (TypeError, NotImplementedError) as exc:
            # Preserve the constructor's ValueError for malformed pairs.
            raise ValueError("expected two real scalar betas") from exc
        self.eps = eps
        self.wd = weight_decay
        self.t, self.m, self.v = 0, None, None
        self._first = self._second = None
        self._const_signed = self._const_abs = self._alternating = None
        self._hist_g = []
        self._w1 = self._w2 = (0., 0, 0)
        self._last_b1 = None

    eps = _validated_field("eps", _positive)
    wd = _validated_field("wd", lambda v: _positive(v, allow_zero=True))
    weight_decay = wd

    @property
    def b1(self):
        return self._b1

    @b1.setter
    def b1(self, value):
        self._b1 = _beta(value)

    @property
    def b2(self):
        return self._b2

    @b2.setter
    def b2(self, value):
        self._b2 = _beta(value)

    beta1 = b1
    beta2 = b2

    @np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
    def step(self, x, grad):
        x, g = _pair(x, grad)
        if self.t and self.m.shape != g.shape:
            raise ValueError("one optimizer per tensor")
        _check_active(g, self.b1)
        # Advance unweighted sums and matching unit weights. With constant
        # betas this factors (1-beta) out of moments and bias corrections.
        h, e = _parts(g)
        first = _accumulate(self._first, self.b1, h, e)
        square, error = _two_product(h, h)
        second = _accumulate(self._second, self.b2, square, 2*e, error)
        w1, w2 = _weight(self._w1, self.b1), _weight(self._w2, self.b2)
        # Zero is a sentinel; an all-zero stream needs no tie decision.
        magnitude = np.abs(g)
        if not self.t:
            signed = alternating = g.copy()
        else:
            signed = np.where(g == self._const_signed, g, 0.)
            # A changed coefficient invalidates the geometric pair shortcut
            # for the entire stream, even if it is later changed back.
            alternating = (np.where(g == -self._alternating, g, 0.)
                           if self.b1 == self._last_b1 and self._alternating is not None
                           else None)
            magnitude = np.where(magnitude == self._const_abs, magnitude, 0.)
        history = (self._hist_g + [(g.copy(), self.b1, self.b2)]
                   if g.size <= 32 and self.t < 64 else [])
        _repair_adam(first, self._first, self.b1, g, bool(history))
        _repair_adam(second, self._second, self.b2, g, bool(history), squared=True)
        base = _checked(np.asarray((1-self.lr*self.wd)*x))
        delta, active = _adam_delta(first, second, w1, w2, self.lr, self.eps,
                                    signed, magnitude, alternating if self.t % 2 else None,
                                    history, self.b1, base)
        if not delta.any() and active:
            raise FloatingPointError("entire update underflowed")
        y = _checked(base - delta)
        m = _project_scaled(first, self.b1)
        v = _project_scaled(second, self.b2, take_sqrt=True)
        self.t, self.m, self.v = self.t+1, m, v
        self._first, self._second = first, second
        self._const_signed, self._const_abs = signed, magnitude
        self._alternating, self._hist_g = alternating, history
        self._w1, self._w2, self._last_b1 = w1, w2, self.b1
        return y


def _method(value):
    if not isinstance(value, str) or value not in ("svd", "ns"):
        raise ValueError("expected method svd/ns")
    return value


def _iterations(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("expected positive integer iteration count")
    return value


def _narrow(value, allow_zero=False):
    """Narrow only a final component, never an intermediate."""
    try:
        result = float(value)
    except OverflowError as exc:
        raise FloatingPointError("component overflow") from exc
    if not math.isfinite(result) or (value and not result and not allow_zero):
        raise FloatingPointError("component outside binary64 range")
    return result


class _PolarAmbiguity(FloatingPointError):
    """Retry the pending tensor from its exact anchor before deciding range."""


def _entry(g, state, i):
    if state is None:
        return Fraction(float(g.flat[i])), 0
    return _value(state, i), (0 if i in state.exact else _radius(state, i))


def _polar_range(value, error):
    """Enclose a magnitude at both closed rejection endpoints."""
    lo, hi = max(0, abs(value)-error), abs(value)+error
    if lo <= _HALF_TICK < hi or lo < _OVERFLOW <= hi:
        raise _PolarAmbiguity("uncertified polar coefficient endpoint")
    if lo >= _OVERFLOW:
        raise FloatingPointError("unrepresentable polar coefficient: component overflow")


def _polar_components(shape, products, fading=None, base=None):
    """Round once, after multiplying. A wide active lane may not disappear."""
    delta = np.empty(shape)
    lost = False
    for i, (value, error) in enumerate(products):
        _polar_range(value, error)
        if error and base is not None and base.flat[i]:
            # Subtraction is monotone in the *rounded* displacement.
            # Even a displacement far below H can overflow a base at H.
            x = Fraction(float(base.flat[i]))
            lo = x - Fraction(float(value+error))
            hi = x - Fraction(float(value-error))
            if lo <= -_OVERFLOW or hi >= _OVERFLOW:
                raise _PolarAmbiguity("uncertified polar parameter overflow")
            if lo <= 0 <= hi and lo != hi:
                raise _PolarAmbiguity("uncertified polar parameter cancellation")
        delta.flat[i] = _narrow(value, allow_zero=True)
        if value and not delta.flat[i] and fading is not None and not fading.flat[i]:
            lost = True
    if not delta.any():
        raise FloatingPointError("entire update underflowed (polar coefficient)")
    if lost:
        raise FloatingPointError("active component outside binary64 range")
    return delta, 1.


def _row_products(g, state, lr, L, beta, fading, base):
    # Use physical entries before either decomposition or common-frame
    # scaling. With L the norm and its reciprocal cancel identically.
    weight = Fraction(lr)*(1-Fraction(beta))/Fraction(L)
    products = ((weight*x, weight*r) for x, r in
                (_entry(g, state, i) for i in range(g.size)))
    return _polar_components(g.shape, products, fading, base)


def _unit_row(g, state, lr, fading, base):
    """Round lr*x/||x|| directly when the normalized row could lose a lane."""
    entries = [_entry(g, state, i) for i in range(g.size)]
    squares = [(x*x, max(0, abs(x)-r)**2, (abs(x)+r)**2) for x, r in entries]
    total, lower, upper = map(sum, zip(*squares))
    rate2 = Fraction(lr)**2
    out = np.zeros(g.shape)
    for i, (x2, lo, hi) in enumerate(squares):
        if not hi:
            continue
        # Companions take opposite extremes in the two quotient bounds.
        if rate2*lo <= _HALF_TICK**2*(lo+upper-hi) and (
                rate2*hi > _HALF_TICK**2*(hi+lower-lo)):
            raise _PolarAmbiguity("uncertified polar coefficient endpoint")
        if base is not None and base.flat[i] and lower != upper:
            # For fixed sign the rounded quotient is monotone in the
            # numerator magnitude and antitone in the companion norm.
            # The largest magnitude is the only outward endpoint.
            b = float(base.flat[i])
            if (b < 0) != (entries[i][0] < 0):
                edge = _rounded_root(rate2*hi/(hi+lower-lo))
                if Fraction(abs(b)) + Fraction(edge) >= _OVERFLOW:
                    raise _PolarAmbiguity("uncertified polar parameter overflow")
        y = _rounded_root(rate2*x2/total)
        if x2 and not y and fading is not None and not fading.flat[i]:
            raise FloatingPointError("active component outside binary64 range")
        out.flat[i] = -y if entries[i][0] < 0 else y
    if not out.any():
        raise FloatingPointError("entire update underflowed (polar coefficient)")
    return out, 1.


def _one_axis(g, state):
    """The row identity survives transposition and exact zero padding."""
    if min(g.shape) == 1:
        return True
    live = g != 0 if state is None else (state[0] != 0) | (state.err_man != 0)
    return any(np.count_nonzero(live.any(axis=k)) == 1 for k in (0, 1))


def _nuclear_interval(shape, entries, decomposition):
    """Enclose the physical nuclear norm, not a null-space completion."""
    x = np.array([v for v, _ in entries], dtype=object).reshape(shape)
    live = x != 0
    if all(np.max(live.sum(axis=k)) <= 1 for k in (0, 1)):
        # Signed rectangular diagonal, up to independent permutations.
        return sum(abs(v) for v, _ in entries), 0

    # A computed decomposition is only a witness. Bound its dual norm
    # and charge the *actual* reconstruction residual, including any
    # entry that vanished in the normalization frame. All arithmetic
    # here is rational, including products of the binary64 witnesses.
    u, s, v, scale = decomposition
    u, s, v = (np.vectorize(Fraction, otypes=[object])(a) for a in (u, s, v))
    q = u @ v
    gram = q.T @ q if shape[0] >= shape[1] else q @ q.T
    bound = max(1, max(abs(gram).sum(axis=1)))  # >= ||q||_2
    lower = max(0, (q*x).sum()/bound)
    # ||uv^T||_* <= (||u||^2+||v||^2)/2; each matrix unit costs one.
    sigma = s*scale
    upper = (sigma*((u*u).sum(axis=0)+(v*v).sum(axis=1))).sum()/2
    upper += abs(x-(u*sigma) @ v).sum()
    return (lower+upper)/2, (upper-lower)/2


def _paired_products(shape, entries, weight, factor, decomposition=None, fading=None,
                     base=None):
    """Enclose the length, then each product with the computed direction."""
    if decomposition is None:
        center = sum(x*u for (x, _), u in zip(entries, factor))
        radius = sum(r*abs(u) for (_, r), u in zip(entries, factor))
    else:
        center, radius = _nuclear_interval(shape, entries, decomposition)
        radius += sum(r for _, r in entries)
    length, error = weight*max(0, center), weight*radius
    return _polar_components(shape, ((length*u, error*abs(u)) for u in factor), fading, base)


def _wide_ns(g, iterations, lr, L, fading, state, beta, ray=None, base=None):
    # Keep both exponent-separated limbs (or the retained exact override).
    # The normalized polynomial is approximate; certify the range for that
    # computed factor with exact rational products, not a rounded length.
    multiplier = Fraction(lr)
    if L is not None:
        multiplier *= (1-Fraction(beta))/Fraction(L)
    entries = [_entry(g, state, i) for i in range(g.size)]
    with localcontext() as ctx:
        # On the unit ball each cubic costs at most log10(3) digits
        # of absolute accuracy. Reserve that growth even for a null mode.
        ctx.prec = max(128, 48 + (iterations+1)//2)
        ctx.Emin, ctx.Emax = MIN_EMIN, MAX_EMAX
        if ray is None:
            z = np.array([Decimal(x.numerator)/Decimal(x.denominator)
                          for x, _ in entries], dtype=object).reshape(g.shape)
        else:
            z = np.array([Decimal(float(x)) for x in ray.flat], dtype=object).reshape(g.shape)
        a = z if g.shape[0] <= g.shape[1] else z.T
        symmetric = a.shape[0] == a.shape[1] and np.array_equal(a, a.T)
        a = a / (a*a).sum().sqrt()
        for _ in range(iterations):
            a = (3*a - (a @ a.T) @ a)/2
            if symmetric:
                # The exact polynomial is symmetric. Antisymmetric
                # rounding noise would persist even at convergence.
                a = (a+a.T)/2
        p = a if a.shape == g.shape else a.T
        factor = [Fraction(x) for x in p.flat]
    if L is None:
        return _polar_components(g.shape, ((multiplier*u, 0) for u in factor), fading)
    return _paired_products(g.shape, entries, multiplier, factor, fading=fading, base=base)


def _ns_polynomial(g, z, scale, iterations, grad, lr, L, peak, moment, beta, physical):
    """Return a scaled factor and its scale, or request wide evaluation."""
    # Projection onto high limbs is a distinct perturbation even if
    # accumulation was exact. Normalization costs <= 2 and a cubic <= 3.
    # Through 12 passes 2*3**k*2**-53 < 2**-32; below-frame entries
    # also have the independent exponent guard below. Beyond that budget
    # evaluate the polynomial from the unprojected entries, even on replay.
    if iterations > 12 and min(g.shape) > 1:
        return None
    norm = float(np.sqrt(np.sum(z*z)))
    a = z/norm
    cutoff = 2.**-340 if min(g.shape) > 1 else np.finfo(float).tiny
    magnitude = np.abs(a)
    boost = 1.
    # Bound length by lr * ||EMA||_F * sqrt(rank) / L. In the
    # ordinary regime reserve 128 bits for length and 113 for 1.5^192.
    gain = lr if L is None else _product(
        (lr, 1-beta, physical, norm, math.sqrt(min(g.shape))), (L,), peak)
    amplified = gain > 2.**128 or iterations > 192
    if magnitude.min() < cutoff or (1 < gain and not amplified):
        live = (g if moment is None else moment[0]) != 0
        risk = live & (magnitude < cutoff)
        if risk.any() and (amplified or grad is None or np.any(risk & (grad != 0))):
            return None
        # A hole can acquire cubic fill on any pass. Keep spare exponent
        # bits for the whole polynomial, not just for occupied EMA slots.
        if not amplified:
            boost = 2.**256
            if moment is None:
                scaled = g*boost/scale if scale < 1 else g/(scale/boost)
            else:
                scaled = np.ldexp(moment[0], moment[1]-peak+256)/scale
            a = scaled/norm

    if g.shape[0] > g.shape[1]:
        a = a.T
    half = .5/(boost*boost)
    for i in range(iterations):
        if amplified and i and np.any((a != 0) & (np.abs(a) < cutoff)):
            return None
        a = 1.5*a - half*((a @ a.T) @ a)
    return (a if a.shape == g.shape else a.T), boost


def _sqrt_bounds(q, bits):
    """Dyadic enclosure without a binary64 exponent limit."""
    n, d = q.numerator, q.denominator
    e = (n.bit_length() - d.bit_length())//2 - bits
    tick = Fraction(2)**e
    n <<= max(-2*e, 0)
    d <<= max(2*e, 0)
    k = math.isqrt(n//d)
    return k*tick, (k + (k*k*d != n))*tick


def _svd_blocks(g, state, ray, lr, L, beta, base):
    """Exact support decomposition of a direct sum of rank-one blocks.

    Rows in a block have identical support and proportional entries.
    Distinct supports must be disjoint. This includes arbitrary orientation,
    padding, signs and permutations, with no numerical rank decision.
    """
    entries = [_entry(g, state, i) for i in range(g.size)]
    values = ([x for x, _ in entries] if ray is None else
              [Fraction(float(t)) for t in ray.flat])
    blocks, used = {}, set()
    for start in range(0, g.size, g.shape[1]):
        row = values[start:start+g.shape[1]]
        cols = tuple(j for j, x in enumerate(row) if x)
        if not cols:
            continue
        if cols not in blocks:
            if used.intersection(cols):
                return None
            used.update(cols)
            blocks[cols] = row, []
        pivot, indices = blocks[cols]
        if any(row[j]*pivot[cols[0]] != pivot[j]*row[cols[0]] for j in cols):
            return None
        indices.extend(start+j for j in cols)

    groups = [indices for _, indices in blocks.values()]
    squares = [sum(values[i]**2 for i in group) for group in groups]
    cutoff = max(squares) * Fraction(max(g.shape), 1 << 52)**2
    rate = Fraction(lr)
    if L is None:
        out = np.zeros(g.shape)
        for group, square in zip(groups, squares):
            if square > cutoff:
                for i in group:
                    y = _rounded_root((rate*values[i])**2/square)
                    out.flat[i] = -y if values[i] < 0 else y
        if not out.any():
            raise FloatingPointError("entire update underflowed (polar coefficient)")
        return out, 1.

    weight = rate*(1-Fraction(beta))/Fraction(L)
    # A certified ray needs only its scalar multiplier. Otherwise bound
    # nuclear perturbation by the sum of the entry radii.
    scale, noise = 1, sum(r for _, r in entries)
    if ray is not None:
        # Intersect the scalar enclosures. Tied maxima may have different
        # residuals; no row/column order gets to select the witness.
        bounds = [(x/v, r/abs(v)) for (x, r), v in zip(entries, values) if v]
        lower = max(a-b for a, b in bounds)
        upper = min(a+b for a, b in bounds)
        if lower > upper:
            raise _PolarAmbiguity("uncertified polar ray")
        scale, noise = (lower+upper)/2, (upper-lower)/2
    for bits in (128, 4608):
        roots = [_sqrt_bounds(q, bits) for q in squares]
        low, high = map(sum, zip(*roots))
        if ray is None:
            low, high = max(0, low-noise), high+noise
        else:
            low, high = low*(scale-noise), high*(scale+noise)
        products = [(0, 0)]*g.size
        for group, square, (lo, hi) in zip(groups, squares, roots):
            if square <= cutoff:
                continue
            left, right = weight*low/hi, weight*high/lo
            for i in group:
                x = values[i]
                products[i] = x*(left+right)/2, abs(x)*(right-left)/2
        try:
            return _polar_components(g.shape, products, base=base)
        except _PolarAmbiguity:
            if bits != 128:
                raise


def _two_axis_polar(x, rank, cutoff):
    """Small-side 2 x n polar without dividing a repaired vector by LAPACK σ.

    Use the exact Gram entries and bounded-precision scalar roots. For an
    isolated block the squared singular ratio can be compared to the global
    squared cutoff using determinant and trace alone.
    """
    def root(q):
        lo, hi = _sqrt_bounds(q, 160)
        return (lo+hi)/2

    if x.shape[0] != 2:
        return _two_axis_polar(x.T, rank, cutoff).T
    (a, c), (_, b) = x @ x.T
    det, trace = a*b-c*c, a+b
    if cutoff is not None:
        rank = 1 + int(det*(1+cutoff)**2 > cutoff*trace**2)
    if rank == 2 and det:
        # sqrt(G) = (G + sqrt(det G) I) / sqrt(tr G + 2 sqrt(det G)).
        d = root(det)
        inv = np.array([[b+d, -c], [-c, a+d]], dtype=object)
        return (inv @ x)/(d*root(trace+2*d))
    # Only the dominant mode survives. Form its projector, not a
    # null-space completion. The gap is evaluated without subtraction.
    gap = root((a-b)**2+4*c*c)
    if not gap:
        raise _PolarAmbiguity("uncertified polar singular subspace")
    # Rationalize the smaller diagonal to avoid gap - |a-b|.
    big = gap + abs(a-b)
    small = 4*c*c/big
    p, q = (big, small) if a >= b else (small, big)
    proj = np.array([[p, 2*c], [2*c, q]], dtype=object)
    return (proj @ x)/(2*gap*root((trace+gap)/2))


def _weak_svd(z, values, decomposition, keep):
    """Keep disconnected support blocks separate, with one global cutoff."""
    x = np.array(values, dtype=object).reshape(z.shape)
    live = x != 0
    todo = live.any(axis=1)
    out = np.zeros(z.shape, dtype=object)
    u, s, v = decomposition
    ratio = Fraction(max(z.shape), 1 << 52)
    while todo.any():
        rows = np.zeros_like(todo)
        rows[np.flatnonzero(todo)[0]] = True
        while True:
            cols = live[rows].any(axis=0)
            more = live[:, cols].any(axis=1)
            if np.array_equal(rows, more):
                break
            rows = more
        todo &= ~rows
        idx = np.ix_(rows, cols)
        single = np.array_equal(rows, live.any(axis=1))
        if single and rows.all() and cols.all():
            left, right, mask = u, v, keep
        else:
            # Never slice padded singular vectors: a weak retained mode
            # can leak into an empty axis. Factor the live block intact.
            left, sigma, right = _reduced_svd_checked(z[idx])
            mask = sigma > s[0]*float(ratio)
        rank = int(mask.sum())
        if not rank:
            continue  # deliberately omitted, still in the nuclear length
        block = x[idx]
        if min(block.shape) == 1:
            lo, hi = _sqrt_bounds(sum(t*t for t in block.flat), 160)
            out[idx] = 2*block/(lo+hi)
        elif min(block.shape) == 2:
            out[idx] = _two_axis_polar(block, rank, ratio**2 if single else None)
        else:
            # No component substitutions: retain both orthonormal bases.
            block = left[:, mask] @ right[mask]
            out[idx] = np.vectorize(Fraction, otypes=[object])(block)
    return list(out.flat)


@np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
def _factor(g, method, iterations, lr=1., L=None, grad=None, peak=0, moment=None, beta=0.,
            state=None, *, ray=None, base=None):
    if g.ndim != 2:
        raise ValueError("expected matrix")
    # Keep the direction input separate from the physical peak used to
    # scale lengths and reconstruction witnesses. On a certified ray the
    # normalization must not depend on either the step number or L.
    physical = float(np.max(np.abs(g)))
    if not physical:
        return np.zeros_like(g), 0.
    direction = g if ray is None else ray
    scale = physical if ray is None else float(np.max(np.abs(ray)))
    z = direction/scale
    live = direction != 0 if state is None else np.atleast_2d(state[0]) != 0
    row = L is not None and _one_axis(g, state)
    weak = live & (np.abs(z) <= 2.**-40)
    fading = None
    if method == "ns":
        # A zero axis must not change the meaning of an active lane.
        # The ordinary history-free, well-scaled paired row is just a
        # direct scaled gradient; there partial subnormal rounding is OK.
        if not (row and state is None and not weak.any()):
            fading = ~live if grad is None else ~live | (grad == 0)
    if row and (state is not None or np.count_nonzero(g) > 1):
        return _row_products(g, state, lr, L, beta, fading, base)
    boost = 1.
    if L is None and (lr >= 2.**969 or lr <= 2.**-1018 or weak.any()):
        if _one_axis(g, state):
            return _unit_row(direction, state if ray is None else None, lr, fading, base)

    # Both lengths are bounded by the entrywise one-norm, since each
    # direction coefficient has magnitude <= 1 in exact arithmetic.
    # Reserve slack for projection and for the per-entry radius screen.
    # An uncertain matrix can change *direction*, not just length. In
    # the upper danger zone replay or fail closed rather than treating a
    # computed direction as independent of the accumulation error.
    bound = lr if L is None else _product((lr, 1-beta, physical, g.size), (L,), peak)
    danger = (bound >= 2.**1021 or (bound >= 2.**968 and base is not None
                                   and np.max(np.abs(base)) >= 2.**1023))
    uncertain = False
    if danger:
        uncertain = state is not None and ray is None and any(
            i not in state.exact for i in np.flatnonzero(state.err_man))
        if uncertain:
            worst = Fraction(lr)
            if L is not None:
                entries = (_entry(g, state, i) for i in range(g.size))
                worst *= (1-Fraction(beta))*sum(abs(x)+r for x, r in entries)/Fraction(L)
            largest = 0 if base is None else Fraction(float(np.max(np.abs(base))))
            if worst >= _OVERFLOW or largest + Fraction(float(worst)) >= _OVERFLOW:
                raise _PolarAmbiguity("uncertified polar direction at parameter overflow boundary")
    if danger and not uncertain:
        # In rank one both paired methods reduce to the physical matrix.
        # Use this identity only on a proven ray, never on a noisy center.
        source = state if ray is None else None
        values = [_entry(direction, source, i)[0] for i in range(g.size)]
        a = np.array(values, dtype=object).reshape(g.shape)
        i, j = divmod(next(k for k, v in enumerate(values) if v), g.shape[1])
        if all(a[r,c]*a[i,j] == a[r,j]*a[i,c] for r,c in np.ndindex(g.shape)):
            if L is not None:
                return _row_products(g, state, lr, L, beta, fading, base)
            return _unit_row(direction, source, lr, fading, base)
    if method == "svd":
        # Also take the exact disjoint-axis path for balanced rows.
        disjoint = (min(g.shape) > 1 and
                    any(live.sum(axis=k).max() <= 1 and live.sum(axis=1-k).max() > 1
                        for k in (0, 1)))
        if disjoint or weak.any():
            result = _svd_blocks(g, state, ray, lr, L, beta, base)
            if result is not None:
                return result
            if moment is not None and ray is None:
                # Divide in each lane's local frame before narrowing.
                z = np.ldexp(moment[0]/scale, moment[1]-peak)
        u, s, v = _reduced_svd_checked(z)
        keep = s > s[0]*max(g.shape)*np.finfo(float).eps
        p, numerator = u[:, keep] @ v[keep], float(s.sum())
        if weak.any():
            entries = [_entry(g, state, i) for i in range(g.size)]
            values = ([x for x, _ in entries] if ray is None else
                      [Fraction(float(t)) for t in ray.flat])
            unit = Fraction(physical)*Fraction(2)**peak
            factor = _weak_svd(z, values, (u, s, v), keep)
            if L is None:
                return _polar_components(g.shape, ((Fraction(lr)*t, 0) for t in factor))
            weight = Fraction(lr)*(1-Fraction(beta))/Fraction(L)
            return _paired_products(g.shape, entries, weight, factor, (u,s,v,unit), base=base)
    else:
        result = _ns_polynomial(direction, z, scale, iterations, grad, lr, L, peak,
                                moment if ray is None else None, beta, physical)
        if result is None:
            if fading is None:
                fading = ~live
            return _wide_ns(g, iterations, lr, L, fading, state, beta, ray, base)
        p, boost = result
        numerator = max(0., float(np.sum(z*p))/boost) if L is not None else 0.
    length = lr if L is None else _product((lr, 1-beta, physical, numerator), (L,), peak)
    if L is not None:
        boundary = (not math.isfinite(length) or length >= 2.**969
                    or length <= 4*np.finfo(float).tiny
                    or (base is not None and np.max(np.abs(base)) >= 2.**1023))
        if not boundary:
            limit = _product((2.**-1065, boost), (length,))
            boundary = limit and np.any((p != 0) & (np.abs(p) <= limit))
        if boundary:
            if row:
                return _row_products(g, state, lr, L, beta, fading, base)
            weight = Fraction(lr)*(1-Fraction(beta))/Fraction(L)
            entries = [_entry(g, state, i) for i in range(g.size)]
            factor = [Fraction(float(x))/Fraction(boost) for x in p.flat]
            witness = None
            if method == "svd":
                witness = u, s, v, Fraction(physical)*Fraction(2)**peak
            return _paired_products(g.shape, entries, weight, factor, witness, fading, base)
    if boost != 1. and length < boost*np.finfo(float).tiny:
        scale = Fraction(length)/Fraction(boost)
        return _polar_components(g.shape, ((scale*Fraction(float(x)), 0) for x in p.flat),
                                 fading)
    rate = length/boost
    if (fading is not None and rate < 1.
            and np.any((p != 0) & ~fading & (rate*p == 0))):
        raise FloatingPointError("active component outside binary64 range")
    return p, rate


def polar(g, method="svd", iterations=12):
    """Numerical partial polar. NS converges in exact arithmetic only;
    finite depth can miss small modes and roundoff can populate null modes.
    Prefer cutoff SVD when support matters.
    """
    _method(method)
    _iterations(iterations)
    factor, scale = _factor(_array(g), method, iterations)
    with np.errstate(under="ignore"):
        return factor if scale == 1. else factor*scale


def _finite_svd_array(a, shape):
    return (isinstance(a, np.ndarray) and a.shape == shape
            and a.dtype.kind == "f" and np.isfinite(a).all())


def _valid_spectrum(matrix, s):
    return (_finite_svd_array(s, (min(matrix.shape),))
            and s[-1] >= 0 and (s[:-1] >= s[1:]).all()
            and (s[0] > 0 or not matrix.any()))


def _reduced_svd_checked(matrix):
    """Check this decomposition before masking, even after exact EMA replay."""
    try:
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise FloatingPointError("reduced SVD did not converge") from exc
    if not _valid_spectrum(matrix, s):
        raise FloatingPointError("unreliable singular values from reduced SVD")
    if not (_finite_svd_array(u, (matrix.shape[0], s.size))
            and _finite_svd_array(vt, (s.size, matrix.shape[1]))):
        raise FloatingPointError("unreliable reduced SVD factors")
    return u, s, vt


def _singular_values_checked(matrix):
    """Retry unusable values-only output with the checked reduced driver."""
    try:
        s = np.linalg.svd(matrix, compute_uv=False)
    except (np.linalg.LinAlgError, FloatingPointError):
        pass
    else:
        if _valid_spectrum(matrix, s):
            return s
    return _reduced_svd_checked(matrix)[1]


def _polar_separation(frame, peak, state, method, iterations):
    """Weyl test in the factor's power-of-two frame, before any commit."""
    radius = state.err_man
    if not radius.any() or min(frame.shape) == 1:
        return
    if state.exact:
        radius = radius.copy()
        for i in state.exact:
            radius.flat[i] = 0.
        if not radius.any():
            return

    # Clipping tiny positive radii upwards keeps their squares normal.
    # The inflation covers the reduction and square root. Weyl moves each
    # singular value by <= ||E||_2 <= ||E||_F, and the cutoff by at most
    # max(shape)*eps times this amount.
    eps = np.finfo(float).eps
    r = np.ldexp(radius, np.maximum(state.err_exp-peak, -500))
    err = math.sqrt(float(np.sum(r*r))) * (1 + 4*(r.size+2)*eps)
    margin = 64*err
    n = max(frame.shape)
    if method == "ns":
        # Normalization costs <= 2/||S||_F <= 4 in this frame.
        # On the spectral unit ball the cubic is 3-Lipschitz in
        # Frobenius norm. This certificate needs no sparsity assumption.
        if iterations <= 192 and 4*3.**iterations*err < eps/2:
            return
        if frame.shape[0] == frame.shape[1]:
            # Row dominance bounds the infinity norm from below. For a
            # nonsymmetric matrix the 2-norm bound needs the sqrt(n) loss.
            a = np.abs(frame)
            gap = float(np.min(2*a.diagonal()-a.sum(axis=1))) - 4*n*n*eps
            if gap > math.sqrt(n)*(margin+n*n*eps):
                return

    # Exact zero rows/columns cannot acquire new modes under the enclosed
    # perturbation. Drop only these axes, keeping the original cutoff size.
    live = (state[0] != 0) | (radius != 0)
    diagonal = live.shape[0] == live.shape[1] and np.count_nonzero(live) == live.trace()
    if diagonal:
        # Exact singular values of this frame; don't decompose a diagonal.
        s = np.abs(frame.diagonal()[live.diagonal()])
    else:
        active = frame[np.ix_(live.any(axis=1), live.any(axis=0))]
        if min(active.shape) == 1 and margin < .25:
            return  # the single singular value is at least the peak (>= 1/2)
        try:
            s = _singular_values_checked(active)
        except FloatingPointError as exc:
            raise _PolarAmbiguity("uncertified polar singular subspace") from exc
    cutoff = s.max()*n*eps
    # Only SVD discards a whole interval below cutoff. For deep NS
    # even a computed zero on live axes can become a saturated mode.
    # Include the resolution of the separation SVD in that zero test.
    unresolved = method == "ns" and s.min() <= margin + (0 if diagonal else cutoff)
    if unresolved or np.any(np.abs(s-cutoff) <= margin):
        raise _PolarAmbiguity("uncertified polar singular subspace")


class PolarMuon(EuclideanGD):
    """Multiply the factor by lr. If L is given, also multiply by the
    nuclear norm (SVD) or positive pairing (NS) divided by L. With momentum
    both quantities refer to the EMA, not a current-gradient certificate.
    """
    L = _validated_field("L", lambda v: None if v is None else _positive(v))
    method = _validated_field("method", _method)
    iterations = _validated_field("iterations", _iterations)

    def __init__(self, lr=1., *, L=None, method="svd", iterations=12, momentum=0.):
        super().__init__(lr)
        self.L = L
        self.method, self.iterations = method, iterations
        self._constant = self._moment = self._anchor = None
        self._factored = True
        self._hist_g, self._steps = [], 0
        self.momentum = momentum

    @property
    def momentum(self):
        return self._momentum

    @momentum.setter
    def momentum(self, value):
        value = _positive(value, True)
        if value >= 1:
            raise ValueError("momentum must be in [0,1)")
        if self._moment is not None and value != self._momentum:
            # Materialize the best physical anchor *before* clearing the
            # old log. Never replay in place into a committed expansion.
            old = self._moment
            b = Fraction(self._momentum)
            if self._factored and self._constant is not None and self._steps <= 64:
                weight = 1-b**self._steps
                state = _Expansion(tuple(np.empty_like(x) for x in old))
                for i, x in enumerate(self._constant.flat):
                    _seed(state, i, weight*Fraction(float(x)), retain=True)
            else:
                if old.err_man.any() and self._can_replay(self._hist_g):
                    old = _Expansion(tuple(np.empty_like(x) for x in old))
                    self._replay(old, self._hist_g, "uncertified polar anchor")
                state = old
                if self._factored:
                    state = _Expansion(tuple(np.empty_like(x) for x in old))
                    for i in range(old[0].size):
                        x, r = _entry(None, old, i)
                        _seed(state, i, (1-b)*x, (1-b)*r, retain=True)
            self._moment = self._anchor = state
            self._factored = False
            self._hist_g, self._steps = [], 0
        self._momentum = value

    beta = momentum

    @property
    def m(self):
        """Rounded binary64 projection, never used to advance the EMA."""
        if self._moment is None:
            return None
        return _project_scaled(self._moment, self.momentum if self._factored else 0., snapshot=True)

    @m.setter
    def m(self, value):
        # A supplied physical state does not share the input coefficient.
        state = None if value is None else _accumulate(None, 0., *_parts(_array(value)))
        self._constant = None
        self._moment = self._anchor = state
        self._factored = value is None
        self._hist_g, self._steps = [], 0

    def _ema(self, grad):
        b = self.momentum
        _check_active(grad, b)
        if self._moment is not None and self._moment[0].shape != grad.shape:
            raise ValueError("one optimizer per tensor")
        h, e = _parts(grad)
        if self._factored:
            return _accumulate(self._moment, b, h, e)
        c, residual = _two_sum(1., -b)
        a, k = math.frexp(c)
        p, err = _two_product(h, a)
        state = _accumulate(self._moment, b, p, e+k, err)
        if residual:
            a, k = math.frexp(residual)
            p, err = _two_product(h, a)
            state = _accumulate(state, 1., p, e+k, err)
        return state

    def _can_replay(self, history):
        start = self._anchor
        return bool(history) and (start is None or all(
            i in start.exact for i in np.flatnonzero(start.err_man)))

    def _replay(self, state, history, reason):
        if not self._can_replay(history):
            raise FloatingPointError(reason)
        start = self._anchor
        b = Fraction(self.momentum)
        weight = 1 if self._factored else 1-b
        # A partial correction can change matrix inertia. Replace all lanes
        # of this uncommitted expansion, then choose a new frame and factor.
        for i in range(state[0].size):
            s = 0 if start is None else _value(start, i)
            for g in history:
                s = b*s + weight*Fraction(float(g.flat[i]))
            _seed(state, i, s, retain=True)

    def _proposal(self, moment, matrix, constant, replayable, base):
        m, e = map(np.atleast_2d, moment[:2])
        live = m != 0
        peak = int(e[live].max()) if live.any() else 0
        frame = np.ldexp(m, e-peak)
        if moment.err_man.any():
            if _uncertain(moment).any():
                raise _PolarAmbiguity("uncertified EMA cancellation beyond double-double precision")
            # The exact EMA of a constant input is a positive multiple
            # of that input. Its null space cannot acquire a new mode,
            # even where the finite-depth NS bound is inconclusive.
            if not constant:
                _polar_separation(frame, peak, moment, self.method, self.iterations)
            # A sign or a spectral gap cannot certify physical magnitude.
            # Compare lanes in their own frames, even on a one-axis input.
            # Outside the log bound relative magnitude error by 2**-12.
            # Even smaller errors go through the signed endpoint tests.
            gap = 53 if replayable else (12 if self.L is not None else 6)
            if np.any((moment.err_man != 0) & (moment[1] <= moment.err_exp+gap)):
                raise _PolarAmbiguity("uncertified polar EMA magnitude")
        return _factor(frame, self.method, self.iterations, self.lr,
                       self.L, matrix, peak, (m, e),
                       self.momentum if self._factored else 0., moment,
                       ray=matrix if constant else None, base=base)

    @np.errstate(over="raise", invalid="raise", divide="raise", under="ignore")
    def step(self, x, grad):
        x, g = _pair(x, grad)
        if g.ndim not in (1, 2):
            raise ValueError("expected vector or matrix")
        matrix = np.atleast_2d(g)
        if self.momentum:
            moment = self._ema(g)
            history = (self._hist_g + [g.copy()] if g.size <= 32 and self._steps < 64 else [])
            if self._moment is not None and self._moment.exact:
                # Consume the full previous value even on the first step
                # beyond the log. Do not retain unbounded exact histories.
                b = Fraction(self.momentum)
                weight = 1 if self._factored else 1-b
                for i, old in self._moment.exact.items():
                    value = b*old + weight*Fraction(float(g.flat[i]))
                    _seed(moment, i, value, retain=bool(history))
            constant = self._moment is None or (
                self._constant is not None and np.array_equal(self._constant, g))
            replayable = self._can_replay(history)
            try:
                d, length = self._proposal(moment, matrix, constant, replayable, x)
            except _PolarAmbiguity as exc:
                self._replay(moment, history, str(exc))
                d, length = self._proposal(moment, matrix, constant, replayable, x)
        else:
            d, length = _factor(matrix, self.method, self.iterations, self.lr, self.L, base=x)
        y = _update(x, length, d.reshape(g.shape))
        if self.momentum:
            if self._moment is None:
                self._constant = g.copy()
            elif not constant:
                self._constant = None
            self._moment, self._hist_g = moment, history
            self._steps += 1
            if not history:
                self._anchor = None
        else:
            # A successful zero-coefficient step replaces *all* history.
            self.m = g
        return y


def _symmetric(a):
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("expected square symmetric matrix")
    if np.array_equal(a, a.T):
        return a
    scale = max(1., float(np.max(np.abs(a))))
    with np.errstate(under="ignore"):
        z = a/scale
    if np.linalg.norm(z-z.T) > 1e-12*max(1/scale, np.linalg.norm(z)):
        raise ValueError("skew exceeds 1e-12 times max(1, Frobenius norm)")
    # Halve before adding only where overflow would otherwise be possible.
    with np.errstate(under="ignore"):
        if scale <= 1e307:
            return (a+a.T)*.5
        large = np.maximum(abs(a), abs(a.T)) > 1e307
        out = np.add(a, a.T, where=~large, out=np.zeros_like(a))*.5
        out[large] = a[large]*.5 + a.T[large]*.5
        return out


def _integer_grid(a):
    """Return integer matrix Z and power-of-two q with a = Z/q exactly."""
    ratios = [float(x).as_integer_ratio() for x in a.flat]
    q = max(d for _, d in ratios)
    return np.array([n*(q//d) for n, d in ratios], dtype=object).reshape(a.shape), q


def _ldl(a):
    """Exact rational LDLᵀ on the stored damped entries.

    Fraction-free Schur updates: the trailing integer block represents the
    remaining Schur complement times q*previous. Each division is exact.
    Only the reusable unit-lower multipliers and pivots need Fractions.
    """
    work, q = _integer_grid(a)
    previous = 1
    columns = []
    for i in range(len(a)):
        pivot = work[i, i]
        if pivot <= 0:
            raise ValueError("expected positive definite input after damping")
        col = work[i+1:, i]
        columns.append((Fraction(pivot, q*previous),
                        np.array([Fraction(x, pivot) for x in col], dtype=object)))
        block = work[i+1:, i+1:]
        block[:] = (pivot*block - col[:, None]*col) // previous
        previous = pivot
    return columns


def _certified_cholesky(a, chol):
    """Verify a posteriori with integer products, independent of BLAS error.

    If ||I - R L||_F < 1/2, then sigma_min(L) > 1/(2 ||R||_F).
    Bound both the squared condition and the residual using this witness.
    """
    inv = _checked(np.linalg.solve(chol, np.eye(len(a))))
    r, qr = _integer_grid(inv)
    l, ql = _integer_grid(chol)
    z, qz = _integer_grid(a)

    def norm2(x, q):
        return Fraction((x*x).sum(), q*q)

    defect = r @ l
    defect[np.diag_indices(len(a))] -= qr*ql
    if 4*norm2(defect, qr*ql) >= 1:
        return False
    lower = 1/(4*norm2(r, qr))
    if norm2(l, ql) > 10**8*lower:
        return False
    residual = (l @ l.T)*qz - z*(ql*ql)
    return norm2(residual, ql*ql*qz) < lower*lower


def _spd(a, damp):
    a = _array(a)
    if a.ndim == 1:
        with np.errstate(over="raise"):
            v = _checked(a+damp)
        if np.min(v) <= 0:
            raise ValueError("nonpositive diagonal")
        return v, None
    with np.errstate(over="raise"):
        a = _checked(_symmetric(a) + damp*np.eye(len(a)))
    # The diagonal case is already an exact LDL with L = I.
    if np.count_nonzero(a) == np.count_nonzero(a.diagonal()):
        if a.diagonal().min() <= 0:
            raise ValueError("expected positive definite input after damping")
        return a, None
    factors = _ldl(a) if len(a) <= 64 else None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            chol = _checked(np.linalg.cholesky(a))
            minimum = float(chol.diagonal().min())
            if minimum**2 > 1e-8*float(np.max(np.abs(a))):
                if factors is not None:
                    if np.linalg.cond(chol) <= 1e4:
                        return a, None
                elif _certified_cholesky(a, chol):
                    return a, None
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError):
        pass  # An inconclusive floating factorization cannot decide the sign.
    return a, factors if factors is not None else _ldl(a)


def _extreme(x):
    # Bound nonzero entries, not just the largest norm. Four such factors
    # (gradient, two diagonal inverses, rate) fit with exponent headroom.
    a = np.abs(x)
    return a.max() > 2.**200 or np.any((a != 0) & (a < 2.**-200))


def _exact_solve(factors, rhs):
    """Forward substitution, pivot division, then backward substitution."""
    y = rhs.copy()
    for i, (pivot, col) in enumerate(factors):
        y[i+1:] -= col[:, None]*y[i]
        y[i] /= pivot
    for i in reversed(range(len(factors)-1)):
        y[i] -= factors[i][1] @ y[i+1:]
    return y


def _left(a, g, solve=False, factors=None):
    if len(a) != g.shape[0]:
        raise ValueError("factor shape mismatch")
    if a.ndim == 1:
        d = a[:, None]
        return g/d if solve else g*d
    if not solve:
        return a @ g
    if g.dtype == object:
        return _exact_solve(factors if factors is not None else _ldl(a), g)
    y = _checked(np.linalg.solve(a, g))
    # LAPACK may silently flush a coordinate. Recompute the entire chain
    # before the next solve if even one active RHS has a suspect result.
    if _extreme(y) or np.any((y == 0) & np.any(g != 0, axis=0)):
        raise FloatingPointError("replay dense solve with wide intermediates")
    return y


def _diagonal(a):
    if a.ndim == 2 and np.count_nonzero(a) == len(a):
        return a.diagonal()  # SPD: each diagonal entry is nonzero
    return a


def _descent(g, v):
    """Certify the sign on the returned binary64 data, not an ideal solve."""
    if not g.any():
        return True
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        products = g*v
        dot = float(np.sum(products))
        mass = float(np.sum(np.abs(products)))
    # Allow for n additions and n gradual-underflow errors. The absolute
    # floor matters even for a seemingly well-separated subnormal dot.
    tol = max(1e-8, 4*g.size*np.finfo(float).eps)
    if (tol < .5 and math.isfinite(dot) and dot > tol*mass
            and dot > g.size*np.finfo(float).tiny):
        return True
    return sum(Fraction(float(x))*Fraction(float(y))
               for x, y in zip(g.flat, v.flat) if x and y) > 0


class BWPrecondGD(EuclideanGD):
    """Frozen metrics. Choose exactly one:
    metric=M: inverse SPD on flattened data (diagonal vector accepted);
    bw=A: inverse BW metric on symmetric tangents, 2(AG+GA);
    kron=(A,B): inverse product A^-1 G B^-1;
    bw_kron=(A,B): BW block 2(AG+GB). Damping shifts each supplied factor.
    No projection or transport. A one-dimensional factor denotes a diagonal.
    """
    def __init__(self, lr=1., *, metric=None, bw=None, kron=None, bw_kron=None, damping=0.):
        super().__init__(lr)
        damping = _positive(damping, True)
        opts = {k:v for k,v in dict(metric=metric,bw=bw,kron=kron,bw_kron=bw_kron).items()
                if v is not None}
        if len(opts) != 1:
            raise ValueError("select exactly one metric")
        self.mode, v = next(iter(opts.items()))
        if isinstance(v, np.ma.MaskedArray):
            raise ValueError("masked data are unsupported")
        a, b = v if self.mode in ("kron","bw_kron") else (v,v)
        self.a, left = _spd(a, damping)
        self.b, right = (self.a, left) if a is b else _spd(b, damping)
        self._exact_ldl = (left, right)

    def _apply(self, g, rate):
        original = g
        if self.mode == "bw":
            g = _symmetric(g)
        a, b = _diagonal(self.a), _diagonal(self.b)
        if (not any(self._exact_ldl) and 2.**-200 <= rate <= 2.**200 and not _extreme(g)
                and not _extreme(a) and not _extreme(b)):
            try:
                result = _checked(rate*self._operator(a, b, g))
                if _descent(original, result):
                    return result
            except (FloatingPointError, np.linalg.LinAlgError):
                pass  # Retry from the original RHS, not a damaged intermediate.

        # Rare range path: do not materialize G/scale, A^-1 G or even
        # A^-1 G B^-1 in binary64. Fold the rate in before narrowing once.
        exact = np.frompyfunc(Fraction.from_float, 1, 1)
        rhs = (exact(g.reshape(-1)) * Fraction.from_float(rate)).reshape(g.shape)
        left = exact(a)
        right = left if self.mode in ("metric", "bw") else exact(b)
        value = self._operator(left, right, rhs)
        result = _checked(np.vectorize(_narrow, otypes=[float])(value))
        if not _descent(original, result):
            raise FloatingPointError("binary64 rounding lost SPD descent pairing")
        return result

    def direction(self, grad):
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            return self._apply(_array(grad), 1.)

    def _operator(self, a, b, g):
        first, second = self._exact_ldl
        if self.mode == "metric":
            return _left(a, g.reshape(-1,1), True, first).reshape(g.shape)
        if g.ndim != 2:
            raise ValueError("expected a matrix")
        if self.mode == "kron":
            return _left(b, _left(a, g, True, first).T, True, second).T
        left = _left(a, g)
        right = left.T if self.mode == "bw" else _left(b, g.T).T
        return 2*(left+right)

    def step(self, x, grad):
        x, g = _pair(x, grad)
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            return _checked(x - self._apply(g, self.lr))


# Fraction bits, minimum normal exponent, maximum exponent, maximum finite.
_FORMATS = {"fp32":(23,-126,127,(2-2.**-23)*2.**127),
            "fp16":(10,-14,15,65504.), "bf16":(7,-126,127,(2-2.**-7)*2.**127),
            "e4m3":(3,-6,8,448.)}


def _bernoulli(p, rng):
    # Compare infinite random binary digits with a finite binary64 probability.
    # Refine only tied prefixes (important for very small subnormal probabilities).
    prob = p.ravel()
    out = np.zeros(prob.size, dtype=bool)
    idx = np.flatnonzero(prob > 0)
    prob = prob[idx]
    while idx.size:
        a = np.ldexp(prob, 52)
        prefix = np.floor(a)
        draw = rng.integers(1 << 52, size=len(idx))
        out[idx[draw < prefix]] = True
        tie = (draw == prefix) & (a > prefix)
        prob = (a-prefix)[tie]
        idx = idx[tie]
    return out.reshape(p.shape)


class LowPrecisionAdapter:
    """Round binary64 inputs directly. E4M3FN saturates unless saturate=False.
    IEEE overflow uses the next virtual endpoint mapped to infinity.
    step rounds optional gradients, then the returned parameter, not hidden state.
    """
    def __init__(self, fmt="bf16", rounding="rne", *, seed=0, gradients=False, saturate=None):
        self.fmt = fmt.lower().replace("fp8-","").replace("e4m3fn","e4m3")
        if self.fmt not in _FORMATS or rounding not in ("rne","stochastic"):
            raise ValueError("expected fp32/fp16/bf16/e4m3 and rne/stochastic")
        self.rounding, self.gradients = rounding, gradients
        _validate_real(seed)
        self.rng = np.random.default_rng(seed)
        self.bits, self.emin, self.emax, self.top = _FORMATS[self.fmt]
        self.saturate = self.fmt == "e4m3" if saturate is None else saturate

    def spacing(self, x):
        """Outward binade spacing (before overflow)."""
        a = np.abs(_real(x))
        exponent = np.where(a < 2.**self.emin, self.emin, np.frexp(a)[1]-1)
        return np.ldexp(1., np.clip(exponent, self.emin, self.emax)-self.bits)

    def quantize(self, x):
        x = _real(x)
        end = self.top + 2.**(self.emax-self.bits)
        a = np.minimum(np.where(np.isnan(x), 0., np.abs(x)), end)
        h = self.spacing(a)
        y = a/h
        if self.rounding == "rne":
            z = h*np.rint(y)
        else:
            lo = np.floor(y)
            z = h*(lo+_bernoulli(y-lo, self.rng))
        overflow = self.top if self.saturate else (np.nan if self.fmt=="e4m3" else np.inf)
        return np.copysign(np.where(np.isnan(x), np.nan, np.where(z>self.top, overflow, z)), x)

    def step(self, optimizer, x, grad):
        g = self.quantize(grad) if self.gradients else grad
        return self.quantize(optimizer.step(x, g))
