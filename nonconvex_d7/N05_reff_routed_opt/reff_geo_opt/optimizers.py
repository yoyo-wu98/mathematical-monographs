"""CPU-only in-place optimizers. Binary64 with extended-range intermediates."""
import math
from copy import copy, deepcopy
from decimal import Decimal as D, DecimalException, ROUND_CEILING, ROUND_FLOOR, localcontext
from ._exact import Q, lift, lift_parts, inner, multiple
from collections import Counter, defaultdict
from time import perf_counter_ns
import numpy as np
from .spectral_gate import SpectralGate, array, matrix, number, scaled


def positive(x):
    x = number(x)
    if x == 0:
        raise ValueError("strictly positive value required")
    return x


def decay(x):
    x = number(x, 0, 1)
    if x == 1:
        raise ValueError("decay must be less than one")
    return x


class _Action:
    """An unscaled direction: numerator / (sqrt(square) + eps).

    Keep the operands through the affine proposal. A scalar square broadcasts;
    nonzero eps denotes Adam, whose displacement is rounded before subtraction.
    """
    def __init__(self, numerator, square=1, eps=0., *, root=None):
        self.num = numerator
        self.square = np.broadcast_to(np.asarray(square, dtype=object), numerator.shape)
        self.eps = Q(eps)
        self.shape = numerator.shape
        self.root = root
        self.raw_bw = False

    def __getitem__(self, key):
        part = _Action(self.num[key], self.square[key], self.eps,
                       root=None if self.root is None else self.root[key])
        part.raw_bw = self.raw_bw
        return part


def _rounded(x):
    try:
        return float(x)
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def _rational_root(square):
    p, q = square.numerator, square.denominator
    a, b = math.isqrt(p), math.isqrt(q)
    return Q(a, b) if a*a == p and b*b == q else None


def _affine(base, num, square, eps, roots=None):
    """Round base - num/(sqrt(square)+eps) from rational operands.

    Channels with a common denominator share its tightest radical grid.
    The cache is local to this proposal, never part of optimizer state.
    """
    if not num:
        return _rounded(base)
    if square == 1:
        return _rounded(base - num/(1+eps))
    if roots is not None and square in roots:
        lower, unit, bits = roots[square]
    else:
        lower = _rational_root(square)
        unit, bits = 0, 0
    if lower is not None and not unit:
        if roots is not None:
            roots[square] = lower, unit, bits
        return _rounded(base - num/(lower+eps))
    # isqrt gives a rigorous dyadic enclosure by exact rational squaring.
    # An irrational result cannot coincide with a binary64 midpoint.
    exponent = (square.numerator.bit_length()-square.denominator.bit_length())//2
    while True:
        if lower is None:
            bits = 2*bits if bits else 64
            unit = Q(2)**(exponent - bits)
            lower = math.isqrt(square // (unit*unit))*unit
            if roots is not None:
                roots[square] = lower, unit, bits
        x = _rounded(base - num/(lower+eps))
        y = _rounded(base - num/(lower+unit+eps))
        if x == y and math.copysign(1., x) == math.copysign(1., y):
            return x
        lower = None


def _propose(value, direction, lr, wd):
    if direction.shape != value.shape:
        raise ValueError("update shape mismatch")
    rate = Q(lr)
    factor = 1 - rate*Q(wd)
    if isinstance(direction, _PolarBlocks):
        direction = direction.action(value, rate, factor)
    if isinstance(direction, (_PolarChannels, _PolarBlocks, _BWContraction)):
        out = direction.propose(value, rate, factor)
        if not np.isfinite(out).all():
            raise FloatingPointError("update not representable")
        return out
    out = np.empty_like(value, dtype=float)
    # Preserve the raw BW all-underflow guard independently of decay.
    # This is an exact comparison with half a subnormal, never an array cast.
    roots = None if direction.eps else {}
    vanished = direction.raw_bw and bool(direction.num.any())
    for i in np.ndindex(value.shape):
        if not direction.num[i] and not value[i]:
            out[i] = 0.
            continue
        base = Q(float(value[i]))*factor
        num = rate*Q(direction.num[i])
        square = Q(direction.square[i])
        if vanished and num and (num*(1 << 1075))**2 > square:
            vanished = False
        if direction.root is not None:
            delta = num/(Q(float(direction.root[i])) + direction.eps)
            rounded = _rounded(delta)
            out[i] = _rounded(base - (Q(rounded) if math.isfinite(rounded) else delta))
            continue
        if direction.eps:
            delta = _affine(0, -num, square, direction.eps)
            if math.isfinite(delta):
                out[i] = _rounded(base - Q(delta))
                continue
        out[i] = _affine(base, num, square, direction.eps, roots)
    if vanished:
        raise FloatingPointError("BW action rounded to zero")
    if not np.isfinite(out).all():
        raise FloatingPointError("update not representable")
    return out


class _PolarChannels:
    """Independent quintics on a common squared-magnitude grid.

    For y=x² in [0,1], F(y)=p(x)² is increasing (p'=15(1-x²)²/8).
    Hence evaluating F at the two endpoints and rounding outwards
    encloses every sweep, including the strict upper bound p(x)<15x/8 for x>0.
    """
    def __init__(self, x, channel, energies, steps, normalize, rank=None):
        self.shape = x.shape
        active = [i for i, z in enumerate(energies) if z]
        self.energy = [energies[i] for i in active]
        channels = {i: j for j, i in enumerate(active)}
        self.rank = rank  # flat spectrum: one shared level of multiplicity q
        self.entries = [(i, 0 if rank else channels[channel(i)], x[i])
                        for i in zip(*np.nonzero(x))]
        self.steps = steps
        self.size = x.size if normalize else None
        # ||G||_F² in integer units, counting every active level.
        self.cap = sum(self.energy)*(rank or 1)

    @staticmethod
    def _numerator(n, d):
        # F(n/d) has denominator 64 d^5.
        return n*(15*d*d - 10*n*d + 3*n*n)**2

    def _flat_bounds(self):
        # One finite level s_k, not its limit. Enclose 1/sqrt(q) by
        # adjacent decimal grid points. p is increasing; a quintic of
        # a d-place decimal divided by 8 is exact at 5d+12 digits.
        for digits in (64, 360, 720):
            grid = 10**digits
            lo = math.isqrt(grid*grid//self.rank)
            hi = lo+1
            with localcontext() as ctx:
                ctx.prec = 5*digits+12

                def sweep(n, rounding):
                    s = D(n)/grid
                    y = (15*s-10*s**3+3*s**5)/8
                    return int((y*grid).to_integral_value(rounding))

                for _ in range(self.steps):
                    lo = sweep(lo, ROUND_FLOOR)
                    hi = sweep(hi, ROUND_CEILING)
            yield [lo*lo], [hi*hi], grid*grid

    def _bounds(self):
        if self.rank:
            yield from self._flat_bounds()
            energy, total = [1], self.rank
        else:
            yield from self._channel_bounds()
            energy, total = self.energy, self.cap
        # A true tie/zero need not separate. Resolve it with the exact
        # rational squared recurrence, never a tolerance or precision cap.
        for _ in range(self.steps):
            energy = [self._numerator(n, total) for n in energy]
            total = 64*total**5
        yield energy, energy, total

    def _channel_bounds(self):
        energy, total = self.energy, self.cap
        bits = 96 + total.bit_length() - min(energy).bit_length()
        for _ in range(8):
            grid = 1 << bits
            lo = [z*grid//total for z in energy]
            hi = [-(-z*grid//total) for z in energy]
            shift = 4*bits + 6
            for _ in range(self.steps):
                lo = [self._numerator(n, grid) >> shift for n in lo]
                hi = [-(-self._numerator(n, grid) >> shift) for n in hi]
            yield lo, hi, grid
            bits *= 2

    def propose(self, value, rate, factor):
        out = np.zeros(self.shape)
        for i in zip(*np.nonzero(value)):
            out[i] = _rounded(Q(float(value[i]))*factor)
        size = self.size or 1
        pending = []
        # Initially sum(x_i²)=1; x <= p(x) <= 1 preserves the lower
        # bound on this sum. Thus normalization cannot undo the strict
        # coordinate bound from p(x)<15x/8, even at half a subnormal.
        growth = (rate * Q(15, 8)**self.steps * (1 << 1075))**2 * size
        for i, j, v in self.entries:
            base = Q(float(value[i]))*factor
            if not base and growth*v*v <= self.cap:
                out[i] = -0. if rate*v > 0 else 0.
            else:
                pending.append((i, j, base, rate*v))
        for lo, hi, grid in self._bounds():
            low, high = (sum(lo), sum(hi)) if self.size else (grid, grid)
            unresolved = []
            roots = {}
            for i, j, base, num in pending:
                # The squared coordinate is v² / S_j times the channel
                # energy. Never materialize v/sqrt(S_j) in binary64.
                e = self.energy[j]
                a = _affine(base, num, Q(e*high, size*lo[j]), 0, roots)
                b = _affine(base, num, Q(e*low, size*hi[j]), 0, roots)
                if (a == b == 0 and not self.size and (self.rank or len(lo) > 1) and
                        base*num > 0 and base*base*e == num*num):
                    # p(x) < 1 for 0 < x < 1 even if hi/grid == 1.
                    a = b = -0. if base < 0 else 0.
                if a == b and math.copysign(1., a) == math.copysign(1., b):
                    out[i] = a
                else:
                    unresolved.append((i, j, base, num))
            if not unresolved:
                return out
            pending = unresolved
        raise ArithmeticError("unresolved polar channel")


def _positive_multiple(x, y):
    """Exact y = c x, c > 0, on exact nonzero arrays, including x's zeros."""
    i = next(i for i, t in enumerate(x.flat) if t)
    c = Q(y.flat[i], x.flat[i])
    if c > 0 and all(b == c*a for a, b in zip(x.flat, y.flat)):
        return c
    return None


def _flat_spectrum(x):
    """Squared level of an exact flat integer lift, or None."""
    f = x if x.shape[0] <= x.shape[1] else x.T
    # Reject ordinary inputs on one nonzero column in O(mn). Even
    # rejection uses integers: a scaled frame can lose a small entry.
    j = next(i % f.shape[1] for i, t in enumerate(f.flat) if t)
    v = f[:, j]
    c = _positive_multiple(v, f @ (f.T @ v))
    # A rational eigenvalue of an integer Gram is integral.
    if c is not None and c.denominator == 1 and np.array_equal((f @ f.T) @ f, c.numerator*f):
        return c.numerator
    return None


def _flat_action(x, c, total, steps, normalize):
    q, rem = divmod(total, c)
    if rem or q < 1:
        raise ArithmeticError("invalid flat rank")
    # The common physical exponent cancels in X/sqrt(c).
    if normalize or q == 1:
        return _Action(x, Q(total, x.size if normalize else 1))
    return _PolarChannels(x, None, [c], steps, False, rank=q)


def _polar_action(m, steps, normalize, frame=None):
    """Preserve independent channels through the final affine rounding."""
    if frame is None:
        frame, _ = m.frame()
    active = m.man != 0
    if not active.any():
        return _Action(frame)
    v, _ = lift_parts(m.man, m.exp)
    x = np.asarray(v, object).reshape(m.shape)
    if _rank_one(frame, v):
        total = inner(v, v)
        return _flat_action(x, total, total, steps, normalize)
    for axis, energies in enumerate(_orthogonal_energies(v, m.shape)):
        if energies is not None:
            levels = set(energies) - {0}
            if len(levels) == 1:
                return _flat_action(x, levels.pop(), sum(energies), steps, normalize)
            return _PolarChannels(x, lambda i: i[axis], energies, steps, normalize)
    c = _flat_spectrum(x)
    if c is not None:
        return _flat_action(x, c, inner(v, v), steps, normalize)
    return _PolarBlocks(x, inner(v, v), steps, normalize)


def _primitive(x):
    """Clear denominators and a common factor; used only for zero tests."""
    d = math.lcm(*(t.denominator for t in x.flat))
    z = [t.numerator*(d//t.denominator) for t in x.flat]
    c = math.gcd(*z) or 1
    return np.array([t//c for t in z], object).reshape(x.shape)


def _power_support(a, x, b=None):
    """Union of exact supports of A^k X B^l. None means the identity.

    Cayley-Hamilton makes these finite tests sufficient for *all* matrix
    polynomials, including spectral functions of the two symmetric Grams.
    A nonzero here only permits fill-in; it does not require it.
    """
    live = x != 0
    if live.all():
        return live
    u = _primitive(x)
    left = _primitive(a) if a is not None else None
    right = _primitive(b) if b is not None else None
    for k in range(len(a) if a is not None else 1):
        if k:
            u = left @ u
        v = u
        for j in range(len(b) if b is not None else 1):
            if j:
                v = v @ right
            live |= v != 0
            if live.all():
                return live
    return live


def _orthogonal_groups(h):
    # Avoid allocating a square Gram on the longer side.
    remaining = set(range(len(h)))
    groups = []
    while remaining:
        group = [remaining.pop()]
        for i in group:
            adjacent = [j for j in remaining if inner(h[i], h[j])]
            remaining.difference_update(adjacent)
            group.extend(adjacent)
            if not remaining:
                break
        groups.append(group)
    return groups


def _polar_blocks(x):
    """Separate bipartite components, then exact orthogonal summands.

    Split only one Gram at a time: after a row split recompute column
    inner products on that slice, never on a different summand.
    """
    mask = x != 0
    rows, cols = (np.flatnonzero(mask.any(axis=k)) for k in (1, 0))
    todo = [(rows, cols, True)]
    while todo:
        rows, cols, graph = todo.pop()
        block = x[np.ix_(rows, cols)]
        trans = len(rows) > len(cols)
        f = block.T if trans else block
        if graph:
            edges = f != 0
            groups = _components(edges @ edges.T, len(f))
            if len(groups) > 1:
                for group in groups:
                    i = list(group)
                    j = np.flatnonzero(edges[i].any(axis=0))
                    r, c = (j, i) if trans else (i, j)
                    todo.append((rows[r], cols[c], False))
                continue
        gram = f @ f.T
        for axis, h in ((trans, f), (not trans, f.T)):
            groups = (_components(gram, len(f)) if axis == trans
                      else _orthogonal_groups(h))
            if len(groups) > 1:
                for group in groups:
                    i = list(group)
                    j = np.flatnonzero((h[i] != 0).any(axis=0))
                    r, c = (j, i) if axis else (i, j)
                    todo.append((rows[r], cols[c], False))
                break
        else:
            live = _power_support(gram, f)
            yield np.ix_(rows, cols), (live.T if trans else live), trans


class _PolarBlocks:
    """Enclose dense odd sweeps on a common dyadic grid, without clipping."""
    def __init__(self, x, total, steps, normalize):
        self.x, self.shape = x, x.shape
        self.total, self.steps = total, steps
        self.blocks = list(_polar_blocks(x))
        self.normalize = normalize

    def action(self, value, rate, factor):
        # A rank-one summand is a channel in any basis. Its sole squared
        # singular level is its entire integer energy; entries retain their
        # exact proportions. The partition has disjoint coordinate sets.
        if len(self.blocks) > 1:
            labels = np.empty(self.shape, dtype=np.intp)
            energies = []
            for index, _, _ in self.blocks:
                block = self.x[index]
                if not _rank_one(block, block.ravel()):
                    break
                labels[index] = len(energies)
                energies.append(inner(block.flat, block.flat))
            else:
                return _PolarChannels(self.x, labels.__getitem__, energies,
                                      self.steps, self.normalize)
        if not self.normalize:
            return self
        # Keep the common grid for independent or embedded sweeps: a
        # change of basis can mix a dormant axis into the active support.
        if factor and value.any():
            if len(self.blocks) > 1 or self.blocks[0][1].sum() != self.x.size:
                return self
        raw = self._grid(np.zeros(self.shape), Q(-1), Q(0), False)
        if any(np.any(live & (abs(raw[index]) <= np.finfo(float).tiny))
               for index, live, _ in self.blocks):
            return self
        rms2 = sum(Q(t)**2 for t in raw.flat)/raw.size
        # For normal entries projection perturbs the normalized step D
        # by at most 2u/(1-u) times |D|, u=2^-53. Limit amplification by
        # subtraction to 16: |base-D| > |D|/16. A sign check alone can
        # lose most of the residual and reverse a linear measurement.
        # Compare squared magnitudes exactly; refine the entire matrix.
        for i in zip(*np.nonzero(value)):
            base, num = factor*Q(float(value[i])), rate*Q(raw[i])
            if base*num > 0:
                x, y = base*base*rms2, num*num
                if 15**2*y <= 16**2*x <= 17**2*y:
                    return self
        return _Action(raw, rms2)

    def _sweep(self, bits):
        # floor(|x| * grid / ||X||_F) is exact even across exponent frames.
        grid = 1 << bits
        y = np.zeros(self.shape, object)
        for i in zip(*np.nonzero(self.x)):
            t = self.x[i]
            z = math.isqrt((t*t << (2*bits))//self.total)
            y[i] = -z if t < 0 else z
        unit = math.isqrt(y.size)+1
        error = unit
        for _ in range(self.steps):
            for index, live, trans in self.blocks:
                h = y[index]
                f = h.T if trans else h
                a = f @ f.T
                # Evaluate the entire quintic before one grid rounding.
                f = (15*grid**4*f + (3*(a @ a)-10*grid**2*a) @ f)//(8*grid**4)
                y[index] = np.where(live, f.T if trans else f, 0)
            # Exact operator norm <= 1; grid norm <= 2 while error < grid.
            # Telescope products of length 1,3,5 in Frobenius norm:
            # (15 + 30*2^2 + 15*2^4)/8 < 47. Projection is nonexpansive.
            error = 47*error + unit
            if error >= grid:
                raise FloatingPointError("insufficient polar grid")
        return y, error, grid

    def propose(self, value, rate, factor):
        return self._grid(value, rate, factor, self.normalize)

    def _grid(self, value, rate, factor, normalize):
        result = np.zeros(self.shape)
        for i in zip(*np.nonzero(value)):
            result[i] = _rounded(Q(float(value[i]))*factor)
        pending = np.zeros(self.shape, bool)
        for index, live, _ in self.blocks:
            pending[index] = live
        for bits in (160, 320, 640, 1280, 2560, 5120):
            y, error, grid = self._sweep(bits)
            square = Q(grid*grid)
            if normalize:
                # In units of ||Y||, replacing X/||X|| by Y/||Y||
                # costs at most 2 ||X-Y||, by the reverse triangle inequality.
                square = Q(inner(y.flat, y.flat), y.size)
                error *= 2
            roots = {}
            for i in zip(*np.nonzero(pending)):
                base = Q(float(value[i]))*factor
                lo = _affine(base, rate*(y[i]-error), square, 0, roots)
                hi = _affine(base, rate*(y[i]+error), square, 0, roots)
                if lo == hi:
                    result[i] = lo if lo or abs(y[i]) > error else 0.
                    pending[i] = False
            if not pending.any():
                return result
        raise FloatingPointError("unresolved polar rounding")


def polar_ns(g, steps=5):
    """Odd quintic NS with Frobenius initialization, on the smaller side."""
    steps = number(steps, 5, 6, integer=True)
    action = _polar_action(_Wide(matrix(g)), steps, False)
    return _propose(np.zeros(action.shape), action, -1., 0.)


def _decimal(q):
    return D(q.numerator)/D(q.denominator)


def _integers(x):
    v, e = lift(x)
    return np.array(v, object).reshape(x.shape), e


def _solve(gram, shift, rhs):
    """Exact SPD solve for the physical RMS of a partially isolated block."""
    a, y = gram.copy(), rhs.copy()
    for i in range(len(a)):
        a[i, i] += shift
    # Positive damping guarantees nonzero leading pivots.
    for i in range(len(a)):
        for j in range(i+1, len(a)):
            if a[j, i]:
                factor = a[j, i]/a[i, i]
                a[j, i:] -= factor*a[i, i:]
                y[j] -= factor*y[i]
    for i in reversed(range(len(a))):
        for j in range(i+1, len(a)):
            if a[i, j]:
                y[i] -= a[i, j]*y[j]
        y[i] = y[i]/a[i, i]
    return y


def _components(gram, n):
    """Connected components of the exact support, in canonical index order."""
    if gram is None:
        return tuple((i,) for i in range(n))
    unseen = set(range(n))
    blocks = []
    for i in range(n):
        if i not in unseen:
            continue
        unseen.remove(i)
        block = [i]
        for j in block:  # breadth-first: newly found vertices join this queue
            neighbors = [k for k in unseen if gram[j, k]]
            unseen.difference_update(neighbors)
            block.extend(neighbors)
        blocks.append(tuple(sorted(block)))
    return tuple(blocks)


def _scalar_on(gram, shift, data):
    """Test (gram + shift I) X = a X, including the zero coordinates.

    X is exact. Reject as soon as one dot product disagrees;
    typical dense histories need only two dots, not a second matrix product.
    """
    eigen = None
    for v in data.T:
        nz = [(i, t) for i, t in enumerate(v) if t]
        if not nz:
            continue
        if eigen is None:
            i, pivot = nz[0]
            eigen = sum(gram[i, k]*t for k, t in nz)/pivot
        for row, x in zip(gram, v):
            if sum(row[k]*t for k, t in nz) != eigen*x:
                return None
    if eigen is not None and eigen + shift > 0:
        return eigen + shift
    return None


_MAX_JACOBI = 12
_JACOBI_DIGITS = 4000
_PAIR_DIGITS = 10000


def _binade(q):
    """Exact floor(log2(q)) for a positive rational; no float conversion."""
    e = q.numerator.bit_length() - q.denominator.bit_length()
    return e - (q < Q(2)**e)


def _damped(gram, shift):
    a = gram.copy()
    for i in range(len(a)):
        a[i, i] += shift
    return a


def _spacing(a):
    """Minimum nonzero spacing, including opposite signs and zero.

    Adjacent distinct magnitudes cover differences as well as sums
    of opposite-signed entries. Subtract before Decimal conversion.
    """
    levels = sorted({abs(t) for t in a.flat} | {0})
    return min(y-x for x, y in zip(levels, levels[1:]))


def _jacobi_precision(a):
    k = len(a)
    edge = min(abs(a[i, j]) for j in range(k) for i in range(j) if a[i, j])
    top = _binade(max(a.diagonal()))
    # Budget for a path of k-1 edges AND for cancellation between
    # entries. This is a starting budget, not an accuracy certificate.
    bits = max((k-1)*(top-_binade(edge)), top-_binade(_spacing(a)))
    return max(280, 200+(35*bits+99)//100)


def _jacobi(a, precision):
    """Cyclic symmetric Jacobi in the caller's extended Decimal context."""
    n = len(a)
    v = np.full(a.shape, D(0), object)
    np.fill_diagonal(v, D(1))
    tol = max(a.diagonal()) * D(10)**(8-precision)
    for _ in range(64):
        rotated = False
        for j in range(1, n):
            for i in range(j):
                b = a[i, j]
                if abs(b) <= tol:
                    continue
                rotated = True
                tau = (a[j, j] - a[i, i])/(2*b)
                t = (1 if tau >= 0 else -1)/(abs(tau) + (1 + tau*tau).sqrt())
                c = 1/(1+t*t).sqrt()
                s = t*c
                a[i, i] -= t*b
                a[j, j] += t*b
                a[i, j] = a[j, i] = D(0)
                for k in range(n):
                    if k != i and k != j:
                        x, y = a[k, i], a[k, j]
                        a[k, i] = a[i, k] = c*x - s*y
                        a[k, j] = a[j, k] = s*x + c*y
                    x, y = v[k, i], v[k, j]
                    v[k, i], v[k, j] = c*x - s*y, s*x + c*y
        if not rotated:
            w = a.diagonal()
            if min(w) <= 0:
                break
            root = (v * [1/z.sqrt() for z in w]) @ v.T
            return list(map(Q, w)), (root + root.T)/2
    raise FloatingPointError("unresolved BW Jacobi block")


def _root_budget(a, shift):
    exps = [_decimal(abs(z)).adjusted() for z in a.flat if z]
    span = max(exps) - min(min(exps), _decimal(shift).adjusted())
    digits = max(250, 2*span + 120, 1200 if span >= 290 else 0)
    if len(a) == 2:
        return digits, _PAIR_DIGITS
    return max(digits, _jacobi_precision(a)), _JACOBI_DIGITS


def _physical_root(gram, shift, minimum=0):
    """Principal inverse root of a small threatened block, in physical units."""
    if len(gram) > _MAX_JACOBI:
        raise FloatingPointError("unresolved BW block range")
    a = _damped(gram, shift)
    digits, cap = _root_budget(a, shift)
    if digits > cap:
        raise FloatingPointError("unresolved BW block range")
    with localcontext() as ctx:
        ctx.prec = max(digits, min(minimum, cap))
        if len(a) == 2:
            x, b, y = a[0, 0], a[0, 1], a[1, 1]
            det = x*y - b*b  # exact, before conversion
            d = _decimal(det)
            s = d.sqrt()
            tr = _decimal(x+y)
            denom = (d*(tr + 2*s)).sqrt()
            off = -_decimal(b)
            root = np.array([[_decimal(y)+s, off], [off, _decimal(x)+s]], object)/denom
            high = Q((tr + _decimal((x-y)**2 + 4*b*b).sqrt())/2)
            return [det/high, high], root
        return _jacobi(np.vectorize(_decimal, otypes=[object])(a), ctx.prec)


def _root_radius(a, x):
    """Bound each entry of X - A^(-1/2), using only rational arithmetic.

    For SPD X and r = ||XAX-I||_inf <= 1/2, conjugate by X^(-1)
    and use order reversal of the inverse square root:
      X/sqrt(1+r) <= A^(-1/2) <= X/sqrt(1-r).
    Thus -rX <= error <= rX, so |error_ij| <= r max_i X_ii.
    """
    if not np.array_equal(x, x.T):
        raise FloatingPointError("asymmetric BW inverse root")
    # Positive Schur pivots certify that this is the positive branch.
    if not all(2*d > row for d, row in zip(x.diagonal(), abs(x).sum(axis=1))):
        y = x.copy()
        for i in range(len(y)):
            if y[i, i] <= 0:
                raise FloatingPointError("nonpositive BW inverse root")
            for j in range(i+1, len(y)):
                y[j, i+1:] -= (y[j, i]/y[i, i])*y[i, i+1:]
    residual = x @ a @ x
    for i in range(len(x)):
        residual[i, i] -= 1
    r = max(abs(residual).sum(axis=1))
    if 2*r > 1:
        raise FloatingPointError("unresolved BW inverse root")
    return r*max(x.diagonal())


def _common_root(a):
    """A cached common-radical factor must work on the whole component."""
    j = next(j for j in range(1, len(a)) if a[0, j])
    t = inner(a[0], a[j])/a[0, j]
    d = t*a[0, 0] - inner(a[0], a[0])
    if d <= 0 or t <= 0:
        return None
    s = _rational_root(d)
    if s is None:
        return None
    eye = np.eye(len(a), dtype=object)
    if not np.array_equal(a @ a, t*a - d*eye):
        return None
    return (t+s)*eye-a, d*(t+2*s)


def _quadratic_form(a, g):
    """Exact inverse-root form on the invariant span generated by G.

    A²G = t AG - d G restricts the active spectrum to two levels.
    The identity is preserved by any right action on G. This form is
    local to the current pair and never enters the factor cache.
    """
    # Eliminate d using one nonzero pivot. Check the result on every
    # entry, including zeros: a tiny third level must never be discarded.
    ag = a @ g
    i = next(i for i, v in enumerate(g.flat) if v)
    x, y = g.flat[i], ag.flat[i]
    for j, (v, w) in enumerate(zip(g.flat, ag.flat)):
        det = x*w-y*v
        if det:
            break
    else:
        return None  # scalar action handled by _scalar_on
    aag = a @ ag
    t = (x*aag.flat[j]-v*aag.flat[i])/det
    d = (t*y-aag.flat[i])/x
    if d <= 0 or t <= 0 or not np.array_equal(aag, t*ag - d*g):
        return None
    return t*np.eye(len(a), dtype=object)-a, d, d*t, 2*d


def _surd_sign(a, b, d):
    """Sign of a + b sqrt(d); square only terms of opposite sign."""
    if not b or not d:
        return (a > 0) - (a < 0)
    if not a or a*b > 0:
        return 1 if b > 0 else -1
    diff = a*a-d*b*b
    return ((diff > 0) - (diff < 0)) * (1 if a > 0 else -1)


def _two_surd_sign(a, b, c, h, d, e):
    """Sign of (a+b sqrt(d)) + (c+h sqrt(d)) sqrt(e), even for d=e."""
    x = _surd_sign(a, b, d)
    y = _surd_sign(c, h, d) if e else 0
    if not x or not y or x == y:
        return x or y
    return x*_surd_sign(a*a+d*b*b-e*(c*c+d*h*h), 2*(a*b-e*c*h), d)


def _wide_unit(a, shift):
    """Physical squared unit of one component, independent of other axes."""
    return Q(2)**_binade(max(a.diagonal()) + shift)


def _wide_root(a, seed):
    """Refine a binary64 *candidate*; only the exact residual certifies it.

    For XAX=I the linearized correction solves XA D + D AX = I-XAX.
    In a basis of the inverse root, the reciprocal Sylvester divisors
    are w_i w_j/(w_i+w_j). Reuse the approximate basis for a fixed
    number of corrections. This is not an extended Jacobi solve.
    """
    if not np.isfinite(seed).all() or np.any(seed.diagonal() <= 0):
        raise FloatingPointError("invalid wide BW factor")
    w, v = np.linalg.eigh(seed)
    if not np.isfinite(w).all() or not np.isfinite(v).all() or min(w) <= 0:
        raise FloatingPointError("unresolved wide BW spectrum")
    with localcontext() as ctx:
        ctx.prec = 64
        dec = np.vectorize(D, otypes=[object])
        x, v = dec(seed), dec(v)
        w = dec(w)
        coeff = w[:, None]*w/(w[:, None]+w)
        matrix = np.vectorize(_decimal, otypes=[object])(a)
        eye = np.eye(len(a), dtype=object)
        for _ in range(4):
            residual = eye - x @ matrix @ x
            x += v @ ((v.T @ residual @ v)*coeff) @ v.T
            x = (x+x.T)/2
    return np.vectorize(Q, otypes=[object])(x)


class _BWContraction:
    """Plan only active pairs of exact connected components.

    Different pairs have disjoint output coordinates. They share a single
    physical RMS and the raw underflow guard, but no basis requirement or
    precision decision. Plan *before* refreshing or consulting the cache.
    """
    def __init__(self, state, data, normalize):
        self.state, self.shape = state, data.shape
        self.raw_bw = not normalize
        self.required = (set(), set())
        self.blocks = []
        self.factors = {}
        owners = [{i: c for c in side for i in c} for side in state.components]
        active = {(owners[0][i], owners[1][j]) for i, j in zip(*np.nonzero(data))}
        # An active Gram may touch many opposite components. Slice once.
        parts = {(axis, c): state.grams[axis][np.ix_(c, c)]
                 for axis in (0, 1) for c in {pair[axis] for pair in active}}
        for pair in sorted(active):
            g = data[np.ix_(*pair)]
            grams = tuple(parts[axis, c] for axis, c in enumerate(pair))
            eigen = tuple(_scalar_on(a, s, x) for a, s, x in
                          zip(grams, state.shifts, (g, g.T)))
            intertwined = False
            if eigen == (None, None):
                a, b = grams
                left_shift, right_shift = state.shifts
                ag = a @ g + left_shift*g
                joint = _positive_multiple(g, ag @ b + right_shift*ag)
                if joint is not None:
                    # The entire pair has divisor sqrt(joint).
                    eigen = (joint, Q(1))
                else:
                    intertwined = np.array_equal(ag, g @ b + right_shift*g)
            for axis, z in enumerate(eigen):
                if z is None:
                    self.required[axis].add(pair[axis])
            self.blocks.append((pair, grams, g, eigen, intertwined))

    def _prepare(self, pair, grams, g, eigen, intertwined):
        # Only after availability checks: AG=GB implies f(A)G=Gf(B).
        # Thus the two inverse roots compose to a rational SPD solve.
        if intertwined:
            if len(grams[0]) <= len(grams[1]):
                g = _solve(grams[0], self.state.shifts[0], g)
            else:
                g = _solve(grams[1], self.state.shifts[1], g.T).T
            eigen = (Q(1), Q(1))
        power = 0
        if not self.raw_bw:
            # tr(G^T A^-1 G B^-1); scalar sides need no solve.
            u, v = (x/z if z is not None else _solve(a, s, x)
                    for a, s, x, z in zip(grams, self.state.shifts, (g, g.T), eigen))
            power = inner(u.flat, v.T.flat)
        return (pair, g, eigen), power

    def _factor(self, axis, indices, eigen, minimum):
        if eigen is not None:
            # AG=aG is preserved by every right action, and conversely.
            return None, eigen, None, 0
        key = axis, indices, 0 if len(indices) > _MAX_JACOBI else minimum
        if key in self.factors:
            return self.factors[key]
        state = self.state
        block = np.ix_(indices, indices)
        gram, shift = state.grams[axis][block], state.shifts[axis]
        a = _damped(gram, shift)
        exact = _common_root(a)
        if exact is not None:
            # No interval around an exact halfway value: _affine rounds
            # the rational result once, including after decay and RMS.
            factor = (*exact, None, 0)
        elif len(indices) > _MAX_JACOBI:
            unit = _wide_unit(gram, shift)
            scaled = a/unit
            seed = (state.left, state.right)[axis][block]
            f = _wide_root(scaled, seed)
            error = np.full(f.shape, _root_radius(scaled, f), object)
            factor = f, unit, error, 0
        else:
            digits, cap = _root_budget(a, shift)
            matrix = state.precise[axis].get(indices)
            if matrix is None or minimum > digits:
                _, matrix = _physical_root(gram, shift, minimum)
            f = np.vectorize(Q, otypes=[object])(matrix)
            error = np.full(f.shape, _root_radius(a, f), object)
            work = max(digits, minimum)
            factor = f, Q(1), error, min(cap, 2*work) if work < cap else 0
        self.factors[key] = factor
        return factor

    def _contract(self, pair, g, eigen, minimum):
        out = g
        err = np.zeros(g.shape, object)
        square = self.rms2
        next_digits = 0
        for axis in (0, 1):
            f, divisor, radius, more = self._factor(axis, pair[axis], eigen[axis], minimum)
            square *= divisor
            next_digits = max(next_digits, more)
            if f is None:
                continue
            # Propagate |F| E + dF (|Y| + E), including the cross term.
            # Transpose after the left product to reuse that same rule.
            if axis:
                out, err = out.T, err.T
            bound = abs(f) @ err
            if radius is not None:
                bound += radius @ (abs(out)+err)
            out, err = f @ out, bound
            if axis:
                out, err = out.T, err.T
        # Test exact invariance only if an interval includes zero. A
        # positive result is a polynomial identity, not a magnitude test.
        if np.any((err > 0) & (abs(out) <= err)):
            left, right = (self.state.grams[k][np.ix_(c, c)] if eigen[k] is None
                           else None for k, c in enumerate(pair))
            forced = ~_power_support(left, g, right)
            out[forced] = err[forced] = 0
        return out, err, square, next_digits

    def propose(self, value, rate, factor):
        prepared, power = [], Q(0)
        for block in self.blocks:
            piece, energy = self._prepare(*block)
            prepared.append(piece)
            power += energy
        self.rms2 = Q(1) if self.raw_bw else power/value.size
        result = np.zeros(self.shape)
        for i in zip(*np.nonzero(value)):
            result[i] = _rounded(Q(float(value[i]))*factor)
        if self.rms2 <= 0:
            raise FloatingPointError("invalid active BW energy")
        survives = False
        pending = [(piece, 0) for piece in prepared]
        while pending:
            uncertain = []
            for piece, minimum in pending:
                index = np.ix_(*piece[0])
                while True:
                    out, err, square, more = self._contract(*piece, minimum)
                    rounded = self._round(value[index], rate, factor, out, err, square, piece)
                    if rounded is not None:
                        break
                    if not more:
                        raise FloatingPointError("unresolved BW contraction at precision limit")
                    minimum = more
                result[index], live, possible = rounded
                survives |= live
                if possible and not live:
                    uncertain.append((piece, more))
            if survives:
                return result
            if any(not more for _, more in uncertain):
                raise FloatingPointError("unresolved BW contraction at precision limit")
            pending = uncertain
        raise FloatingPointError("BW action rounded to zero")

    def _compare(self, piece, position, target):
        """Compare a physical, RMS-adjusted coordinate with a rational target."""
        pair, g, eigen = piece
        forms = []
        for axis, indices in enumerate(pair):
            if eigen[axis] is not None:
                form = np.eye(len(indices), dtype=object), 0, eigen[axis], 0
            else:
                gram = self.state.grams[axis][np.ix_(indices, indices)]
                form = _quadratic_form(_damped(gram, self.state.shifts[axis]),
                                       g.T if axis else g)
                if form is None:
                    return None
            forms.append(form)
        (left, d, u, v), (right, e, w, z) = forms
        i, j = position
        # N = a + b sqrt(d) + c sqrt(e) + h sqrt(de).
        row = left[i] @ g
        a, b, c, h = row @ right[j], g[i] @ right[j], row[j], g[i, j]
        sign = _two_surd_sign(a, b, c, h, d, e)
        if not target:
            return sign
        if sign*target <= 0:
            return 1 if target < 0 else -1
        # Same sign: compare N² with target² times the positive divisor².
        k = target*target*self.rms2
        return sign*_two_surd_sign(
            a*a+d*b*b+e*c*c+d*e*h*h-k*u*w,
            2*(a*b+e*c*h)-k*v*w, 2*(a*c+d*b*h)-k*u*z,
            2*(a*h+b*c)-k*v*z, d, e)

    def _round(self, value, rate, factor, out, err, square, piece):
        result = np.empty(value.shape)
        roots = {}
        live = False
        possible = False
        for i in np.ndindex(value.shape):
            base = Q(float(value[i]))*factor
            num, rad = rate*out[i], abs(rate)*err[i]
            a = _affine(base, num-rad, square, 0, roots)
            b = _affine(base, num+rad, square, 0, roots) if rad else a
            if a != b:
                # The endpoints are ordered b < a. A positive radius
                # cannot settle a true tie; decide the separating boundary.
                if math.nextafter(b, a) != a:
                    return None
                if math.isfinite(a) and math.isfinite(b):
                    mid = (Q(a)+Q(b))/2
                else:
                    mid = Q(2**1024-2**970)*(1 if a > 0 else -1)
                cmp = self._compare(piece, i, (base-mid)/rate)
                if cmp is None:
                    return None
                a = _rounded(mid) if not cmp else (b if rate*cmp > 0 else a)
            result[i] = 0. if a == b == 0 and abs(num) <= rad and not base else a
            if not live:
                # Raw survival includes the rate; for normalized actions
                # verify the unit direction independently of a tiny lr.
                size, delta = (abs(num), rad) if self.raw_bw else (abs(out[i]), err[i])
                live = size > delta and ((size-delta)*(1 << 1075))**2 > square
                if not live and ((size+delta)*(1 << 1075))**2 > square:
                    edge = Q(1, 1 << 1075)/(abs(rate) if self.raw_bw else 1)
                    above = self._compare(piece, i, edge)
                    if above is None:
                        possible = True
                    else:
                        live = above > 0 or self._compare(piece, i, -edge) < 0
        return result, live, possible


class BWState:
    """Trace-damped EMA factors in units of scale**2. One state per block."""
    def __init__(self, beta=.9, alpha=.2, floor=1e-8, frozen=False):
        self.beta, self.alpha, self.floor = decay(beta), positive(alpha), positive(floor)
        if type(frozen) is not bool:
            raise ValueError("expected boolean frozen")
        self.frozen, self.ready = frozen, False
        self.scale = math.sqrt(self.floor)

    def _moments(self, g, beta):
        """Update physical Grams exactly; only exact zeros imply decoupling."""
        b = Q(beta) if self.ready else Q(0)
        weight = 1-Q(beta)
        sparse = all(np.max(np.count_nonzero(g, axis=i)) <= 1 for i in (0, 1))
        if sparse and (not b or self.diag is not None):
            sides = [[weight*Q(float(z))**2 for z in np.max(abs(g), axis=i)]
                     for i in (1, 0)]
            if b:
                sides = [[x+b*y for x, y in zip(now, old)]
                         for now, old in zip(sides, self.diag)]
            self.diag, self.grams = sides, None
        else:
            x, e = _integers(g)
            unit = weight*Q(2)**(2*e)
            grams = [(x @ x.T)*unit, (x.T @ x)*unit]
            if b:
                prior = self.grams if self.diag is None else [
                    np.diag(np.array(side, object)) for side in self.diag]
                grams = [a + b*old for a, old in zip(grams, prior)]
            sides = [a.diagonal().tolist() for a in grams]
            if all(np.array_equal(a, np.diag(a.diagonal())) for a in grams):
                self.diag, self.grams = sides, None
            else:
                self.diag, self.grams = None, grams

        self.shifts, self.exact = [], []
        for side in sides:
            lam = Q(self.floor)
            if not self.frozen:
                lam = max(lam, Q(self.alpha)*sum(side)/len(side))
            self.shifts.append(lam)
            self.exact.append([z+lam for z in side])
        self.exact = tuple(self.exact)
        self.components = tuple(_components(None if self.diag is not None else
                                            self.grams[i], n) for i, n in enumerate(g.shape))
        self.precise = ({}, {})
        self.deferred = (set(), set())
        scale2 = Q(self.scale)**2
        if self.diag is not None:
            self.L, self.R = (np.diag([float(z/scale2) for z in s]) for s in sides)
        else:
            self.L, self.R = (np.asarray(a/scale2, float) for a in self.grams)

    def _component_root(self, a, axis, indices):
        block = np.ix_(indices, indices)
        physical = self.grams[axis][block]
        scale2 = Q(self.scale)**2
        lam = self.shifts[axis]
        wide = len(indices) > _MAX_JACOBI
        if wide:
            scale2 = _wide_unit(physical, lam)
        smallest = min(abs(t) for t in physical.flat if t)
        # Use the closed determinant form for every pair, including
        # ordinary ones. Wider caches may still use relative eigenvectors.
        threatened = len(indices) == 2 or smallest < scale2*Q(1e-290)
        if len(indices) <= _MAX_JACOBI:
            damped = _damped(physical, lam)
            threatened |= min(smallest, _spacing(damped))*(1 << 48) < max(damped.diagonal())
        if not threatened:
            local = np.asarray(physical/scale2, float) if wide else a[block]
            w, v = np.linalg.eigh(local)
            if not np.isfinite(w).all() or not np.isfinite(v).all():
                raise FloatingPointError("invalid BW spectrum")
            values = [Q(float(z))*scale2 + lam for z in np.maximum(w, 0.)]
            if len(indices) > _MAX_JACOBI and max(values) > 10**14*min(values):
                raise FloatingPointError("unresolved dense BW eigenspace")
            if len(indices) > _MAX_JACOBI or max(values) <= 10**12*min(values):
                return values, v
        values, matrix = _physical_root(physical, lam)
        self.precise[axis][indices] = matrix
        return values, None

    def _root(self, a, axis, required):
        """Retain the axis minimum for diagnostics, not wide contraction."""
        scale2 = Q(self.scale)**2
        lam = self.shifts[axis]
        spectrum = self.exact[axis].copy()
        isolated = np.ones(len(a), dtype=bool)
        eigenvectors = {}
        deferred_high = lam
        for indices in self.components[axis]:
            if len(indices) == 1:
                continue
            isolated[list(indices)] = False
            try:
                values, vectors = self._component_root(a, axis, indices)
            except (FloatingPointError, DecimalException, np.linalg.LinAlgError):
                if indices in required:
                    raise
                # A proved scalar action needs no basis, regardless of the
                # block size or which numerical limit made it unavailable.
                self.deferred[axis].add(indices)
                trace = sum(self.grams[axis][i, i] for i in indices)
                deferred_high = max(deferred_high, lam + trace)
                values = [lam]*len(indices)
            else:
                if vectors is not None:
                    eigenvectors[indices] = vectors
            for i, z in zip(indices, values):
                spectrum[i] = z
        low, high = min(spectrum), max(max(spectrum), deferred_high)
        ratios = np.array([float(_decimal(low/z).sqrt()) for z in spectrum])
        root = np.diag(ratios)
        for indices in self.deferred[axis]:
            root[np.ix_(indices, indices)] = 0.
        for indices, v in eigenvectors.items():
            block = np.ix_(indices, indices)
            if len(indices) > _MAX_JACOBI:
                # The local unit is reproducible from immutable physical
                # data on frozen reuse. Never scale via a dormant minimum.
                unit = _wide_unit(self.grams[axis][block], lam)
                weights = [float(_decimal(unit/spectrum[i]).sqrt()) for i in indices]
                if not all(weights):
                    raise FloatingPointError("vanished wide BW factor")
                seed = (v*weights) @ v.T
                root[block] = (seed+seed.T)/2
            else:
                root[block] = (v*ratios[list(indices)]) @ v.T
        for indices, matrix in self.precise[axis].items():
            root[np.ix_(indices, indices)] = np.asarray(matrix*_decimal(low).sqrt(), float)
        if not np.isfinite(root).all():
            raise FloatingPointError("invalid BW factor")
        dims = [_decimal(z).sqrt() for z in spectrum] if self.diag is not None else None
        return (root, _diagnostic(_decimal(high/low)), _diagnostic(_decimal(lam/scale2)),
                low, dims, isolated)

    def _validate(self, shape):
        """Check all ready cache layouts, including inactive mixed blocks."""
        if self.shape != shape or len(shape) != 2:
            raise ValueError("cached BW block shape mismatch")
        if not isinstance(getattr(self, "exact", None), tuple) or len(self.exact) != 2:
            raise ValueError("cached BW energy shape mismatch")
        source = self.diag if self.diag is not None else self.grams
        if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in
               (source, self.shifts, self.components, self.precise,
                self.extended_blocks, self.deferred, self.unavailable)):
            raise ValueError("cached BW metadata shape mismatch")
        for axis, (gram, root, dims, axes) in enumerate((
                (self.L, self.left, self.rows, self.row_axes),
                (self.R, self.right, self.cols, self.col_axes))):
            n = shape[axis]
            if (not isinstance(self.exact[axis], list) or len(self.exact[axis]) != n or
                    any(not isinstance(z, Q) or z <= 0 for z in self.exact[axis])):
                raise ValueError("cached BW energy shape mismatch")
            if (np.shape(gram) != (n, n) or np.shape(root) != (n, n) or
                    np.shape(axes) != (n,)):
                raise ValueError("cached BW factor shape mismatch")
            physical = None
            if self.diag is not None:
                if np.shape(source[axis]) != (n,) or np.shape(dims) != (n,):
                    raise ValueError("cached BW diagonal shape mismatch")
                energy = source[axis]
            else:
                physical = source[axis]
                if (not isinstance(physical, np.ndarray) or physical.shape != (n, n) or
                        physical.dtype != object or not np.array_equal(physical, physical.T)):
                    raise ValueError("cached BW physical shape mismatch")
                energy = physical.diagonal()
            if any(z != t+self.shifts[axis] for z, t in zip(self.exact[axis], energy)):
                raise ValueError("cached BW inconsistent energy")
            blocks = _components(physical, n)
            singletons = {c[0] for c in blocks if len(c) == 1}
            precise = self.precise[axis]
            deferred = self.deferred[axis]
            if (not isinstance(deferred, set) or deferred != self.unavailable[axis] or
                    any(c not in blocks or len(c) < 2 or root[np.ix_(c, c)].any()
                        for c in deferred)):
                raise ValueError("cached BW deferred component mismatch")
            if (self.components[axis] != blocks or set(np.flatnonzero(axes)) != singletons
                    or not isinstance(precise, dict) or tuple(precise) != self.extended_blocks[axis]
                    or any(c not in blocks or c in deferred or len(c) < 2 or np.shape(a) != (len(c), len(c))
                           or not all(isinstance(z, D) and z.is_finite() for z in a.flat)
                           for c, a in precise.items())):
                raise ValueError("cached BW component shape mismatch")

    def apply(self, g, normalize=False):
        if self.ready:
            self._validate(self.shape)
        trial = copy(self)
        action = trial._action(g, normalize)
        result = _propose(np.zeros(action.shape), action, -1., 0.)
        self.__dict__.update(trial.__dict__)
        return result

    def _action(self, g, normalize):
        """Stage a transport on a private state; do not form lr * action."""
        if type(normalize) is not bool:
            raise ValueError("expected boolean normalize")
        g = matrix(g)
        if self.ready and g.shape != self.shape:
            raise ValueError("block shape changed")
        with localcontext() as ctx, np.errstate(over="raise", invalid="raise",
                                               divide="raise", under="ignore"):
            ctx.prec = 120
            action = self._apply(g, normalize)
            action.raw_bw = not normalize
            return action

    def _apply(self, g, normalize):
        d = float(np.max(abs(g)))
        refresh = not (self.frozen and self.ready)
        if refresh:
            b = 0. if self.frozen else self.beta
            self.scale = max(self.scale*math.sqrt(b), d, math.sqrt(self.floor))
            self._moments(g, b)

        required = (set(), set())
        if d and self.diag is None:
            x, e = _integers(g)
            action = _BWContraction(self, x*Q(2)**e, normalize)
            required = action.required
        if refresh:
            self.left, kl, ll, self.ld_sq, self.rows, self.row_axes = self._root(
                self.L, 0, required[0])
            self.right, kr, lr, self.rd_sq, self.cols, self.col_axes = self._root(
                self.R, 1, required[1])
            self.condition, self.damping = (kl, kr), (ll, lr)
            self.extended_blocks = tuple(tuple(c) for c in self.precise)
            self.unavailable = tuple(map(frozenset, self.deferred))
            self.ready, self.shape = True, g.shape
            # Retain the aggregate diagnostic; only local guards control reuse.
            self.singular = max(kl, kr) > 1e14 and any(
                len(c) > 1 and c not in self.precise[axis]
                for axis, side in enumerate(self.components) for c in side)
        if not d:
            return _Action(np.zeros_like(g))
        if self.diag is not None:
            # Square the divisor, not the action: the RMS squared is rational.
            # Unequal factors need just one radical at the final coordinate.
            left, right = self.exact
            square = np.full(g.shape, 1, dtype=object)
            active = np.nonzero(g)
            for i, j in zip(*active):
                square[i, j] = left[i]*right[j]
            if normalize:
                power = sum(Q(float(g[i]))**2/square[i] for i in zip(*active))
                square[active] *= power/g.size
            return _Action(g, square)
        if any(need & missing for need, missing in zip(required, self.deferred)):
            raise FloatingPointError("unresolved BW block range")
        return action


def _diagnostic(x):
    # Decimal is necessary for e.g. 1e408 on arm64 macOS (longdouble=double).
    f = float(x)
    return f if math.isfinite(f) and f else x


def _rank_one(g, x=None):
    if x is None:
        x, _ = lift(g)
    n = g.shape[1]
    i, j = divmod(int(np.argmax(abs(g))), n)
    pivot = x[i*n+j]
    return all(z*pivot == x[r*n+j]*x[i*n+c]
               for t,z in enumerate(x) for r,c in [divmod(t,n)])


def _orthogonal_energies(v, shape):
    """Yield integer diagonal energies for each Gram, or None if not diagonal."""
    n = shape[1]
    rows = [v[i:i+n] for i in range(0, len(v), n)]
    for side in (rows, list(zip(*rows))):
        # Disjoint supports (including permutations) cost one pass.
        used, active = set(), []
        disjoint = True
        for x in side:
            support = {j for j, t in enumerate(x) if t}
            if support:
                active.append(x)
                disjoint &= used.isdisjoint(support)
                used.update(support)
        if len(active) > len(used) or (not disjoint and any(
                inner(x, active[j]) for i, x in enumerate(active) for j in range(i))):
            yield None
        else:
            yield [inner(x, x) for x in side]


def _operator_square(v, y, ey):
    # Every active coordinate has its own rounding boundary. Recognize
    # exact structures before using a numerical singular value at all.
    if _rank_one(y, v):
        return inner(v, v), False
    for energies in _orthogonal_energies(v, y.shape):
        if energies:
            return max(energies), False
    a, d = scaled(y)
    return (Q(float(np.linalg.norm(a, 2)))*Q(d)*Q(2)**(-ey))**2, True


def model_step(g, direction, smoothness=1., geometry="fro"):
    """Displacement to subtract. Pairing and final scaling are exact until rounding."""
    g, y = matrix(g), matrix(direction)
    L = positive(smoothness)
    if g.shape != y.shape or geometry not in ("fro", "op"):
        raise ValueError("invalid shape or geometry")
    if not g.any():
        return np.zeros_like(g)
    x, ex = lift(g)
    v, ey = lift(y)
    dot = inner(x, v)
    if dot <= 0:
        raise ValueError("non-descent direction")
    unresolved = False
    if geometry == "fro" or min(y.shape) == 1:
        norm2 = inner(v, v)
    else:
        norm2, unresolved = _operator_square(v, y, ey)
    try:
        out = multiple(v, ex, Q(dot)/(norm2*Q(L)), g.shape)
        if not out.any():
            raise FloatingPointError("displacement rounded to zero")
        return out
    except FloatingPointError as exc:
        if unresolved:
            raise FloatingPointError("unresolved numerical operator norm at range boundary") from exc
        raise


class _Wide:
    """Elementwise binary64 significands with independent int64 exponents.

    Normalize after every operation. A zero has exponent zero and never
    determines the alignment of a nonzero operand. No state is reconstructed
    from the bounded frame used for matrix products.
    """
    def __init__(self, x, exponent=0):
        self.man, shift = np.frexp(np.asarray(x, dtype=np.float64))
        self.exp = np.where(self.man != 0, np.add(exponent, shift, dtype=np.int64), 0)

    @property
    def shape(self):
        return self.man.shape

    def __getitem__(self, key):
        return _Wide(self.man[key], self.exp[key])

    def item(self):
        return math.ldexp(self.man.item(), self.exp.item())

    def values(self, offset=0):
        return np.ldexp(self.man, self.exp-offset)

    def frame(self):
        active = self.exp[self.man != 0]
        if not active.size:
            return self.man.copy(), _Wide(1.)
        peak = int(active.max())
        scale = np.max(abs(self.man[self.exp == peak]))
        # Divide by the leading significand before shifting. Otherwise even
        # diag(1, min_subnormal) loses its tail on the shift by one bit.
        return np.ldexp(self.man/scale, self.exp-peak), _Wide(scale, peak)

    def mul(self, other):
        y = other if isinstance(other, _Wide) else _Wide(other)
        return _Wide(self.man*y.man, self.exp+y.exp)

    def rational(self, i):
        return Q(float(self.man[i]))*Q(2)**int(self.exp[i])

    def put(self, i, value):
        """Project one exact dyadic without ever materializing its magnitude."""
        e = value.numerator.bit_length() - value.denominator.bit_length()
        m, shift = math.frexp(float(value / Q(2)**e))
        self.man[i], self.exp[i] = m, e + shift if m else 0


def _two_prod(x, y):
    """Dekker product of normalized significands; no split can overflow."""
    def split(a):
        c = (2**27 + 1.)*a
        h = c - (c-a)
        return h, a-h
    a, b = split(x.man)
    c, d = split(y.man)
    p = x.man*y.man
    err = ((a*c-p + a*d) + b*c) + b*d
    e = x.exp + y.exp
    return _Wide(p, e), _Wide(err, e)


def _two_sum(x, y):
    """Knuth TwoSum in a shared normal binade, or keep distant limbs intact."""
    swap = (x.man == 0) | ((y.man != 0) & (x.exp < y.exp))
    a, b = np.where(swap, y.man, x.man), np.where(swap, x.man, y.man)
    e, f = np.where(swap, y.exp, x.exp), np.where(swap, x.exp, y.exp)
    far = e-f > 54
    t = np.ldexp(b, np.clip(f-e, -54, 0))
    h = a+t
    v = h-a
    l = (a-(h-v)) + (t-v)
    return _Wide(np.where(far, a, h), e), _Wide(np.where(far, b, l), np.where(far, f, e))


class _Expansion:
    """Two independent wide limbs plus exact spill for longer dyadic sums.

    No fixed limb count can distinguish all future cancellations. Keep a
    remainder only where compressing a third term would throw bits away.
    """
    def __init__(self, hi, lo=None):
        self.hi = hi
        self.lo = lo if lo is not None else _Wide(np.zeros(hi.shape))
        self.spill = {}

    def rational(self, i):
        return self.hi.rational(i) + self.lo.rational(i) + self.spill.get(i, 0)

    def put(self, i, x):
        self.hi.put(i, x)
        x -= self.hi.rational(i)
        self.lo.put(i, x)
        rest = x - self.lo.rational(i)
        if rest:
            self.spill[i] = rest

    def physical(self, beta):
        """One rounding of (1-beta) * (hi+lo+spill), even for tiny beta."""
        factor = 1-Q(beta)
        m = self.hi.mul(float(factor))
        mask = self.lo.man != 0
        if Q(float(factor)) != factor:
            mask |= self.hi.man != 0
        for i in zip(*np.nonzero(mask)):
            m.put(i, self.rational(i)*factor)
        return m

    def array(self, factor=1):
        return np.array([self.rational(i)*factor for i in np.ndindex(self.hi.shape)],
                        dtype=object).reshape(self.hi.shape)


def _ema(old, sample, beta):
    """Unweighted S <- beta*S + sample. Samples are exact g, g² or 1."""
    if old is None or not beta:
        return sample
    b = _Wide(beta)
    p, pe = _two_prod(old.hi, b)
    t, te = _two_prod(old.lo, b)
    h, l = _two_sum(p, sample.hi)
    # Opposing leading products with overlapping binades: reduce all
    # original operands exactly, including any previous sub-limb remainder.
    recover = (p.man*sample.hi.man < 0) & (abs(p.exp-sample.hi.exp) <= 1)
    for term in (pe, t, te, sample.lo):
        l, rest = _two_sum(l, term)
        recover |= rest.man != 0
    result = _Expansion(*_two_sum(h, l))
    for i in old.spill:
        recover[i] = True
    for i in zip(*np.nonzero(recover)):
        result.put(i, Q(beta)*old.rational(i) + sample.rational(i))
    return result


def _overlap_2d(shape, strides):
    """Collision of element offsets; either sign of each difference is allowed."""
    m, n = shape
    if not m or not n:
        return False
    r, c = map(abs, strides)
    if (m > 1 and not r) or (n > 1 and not c):
        return True
    if m == 1 or n == 1:
        return False
    g = math.gcd(r, c)
    return c//g < m and r//g < n


def _storage(p):
    if isinstance(p, np.ndarray):
        raw = np.asarray(p)
    else:
        import torch
        if (p.device.type != "cpu" or p.layout != torch.strided or
                p.dtype not in (torch.float32, torch.float64) or p.is_inference()
                or p.is_neg() or p.is_conj()):
            raise ValueError("mutable dense CPU float32/64 tensor required")
        # A DLPack alias owns a separate StorageImpl over the same memory.
        # Exporting that alias leaves the caller's resizable flag intact.
        raw = torch.from_dlpack(p.detach()).numpy()
    if (raw.dtype not in (np.float32, np.float64) or not raw.flags.writeable
            or raw.ndim not in (1, 2) or not raw.size):
        raise ValueError("writable float32/64 vector or matrix required")
    if raw.ndim == 2 and all(b % raw.itemsize == 0 for b in raw.strides):
        if _overlap_2d(raw.shape, tuple(b//raw.itemsize for b in raw.strides)):
            raise ValueError("overlapping parameter entries")
        return raw
    # Conservative byte spans for vectors and unaligned strides.
    span = raw.itemsize
    for stride, size in sorted(zip(map(abs, raw.strides), raw.shape)):
        if size > 1:
            if stride < span:
                raise ValueError("potentially overlapping parameter entries")
            span += stride*(size-1)
    return raw


class _Optimizer:
    kind = None

    def __init__(self, params, lr=.003, weight_decay=0., momentum=.9,
                 beta2=.999, eps=1e-8, ns_steps=5, beta=.9, alpha=.2,
                 floor=1e-8, normalize=True, **routing):
        self.params = list(params)
        if not self.params or len(set(map(id, self.params))) != len(self.params):
            raise ValueError("expected distinct parameters")
        for p in self.params:
            if not isinstance(p, np.ndarray) and not hasattr(p, "detach"):
                raise TypeError("expected CPU tensors or numpy arrays")
            if array(p).ndim not in (1, 2):
                raise ValueError("expected vectors and matrices")
            _storage(p)
        self._spec = tuple((id(p), tuple(p.shape), p.dtype) for p in self.params)
        self.lr, self.wd = positive(lr), number(weight_decay)
        self.momentum, self.beta2, self.eps = decay(momentum), decay(beta2), positive(eps)
        self.ns_steps = number(ns_steps, 5, 6, integer=True)
        if type(normalize) is not bool:
            raise ValueError("expected boolean normalize")
        self.normalize = normalize
        self.bw_args = dict(beta=decay(beta), alpha=positive(alpha), floor=positive(floor),
                            frozen=self.kind == "frozen_bw")
        self.gate = SpectralGate(**routing)
        self.state = defaultdict(dict)
        self.counts, self.times = defaultdict(Counter), Counter()
        self.calls = 0

    def zero_grad(self):
        for p in self.params:
            if hasattr(p, "detach"):
                p.grad = None

    def _adam(self, s, g):
        b, c = self.momentum, self.beta2
        x = _Wide(g)
        s["t"] = s.get("t", 0) + 1
        s["S"] = _ema(s.get("S"), _Expansion(x), b)
        s["V"] = _ema(s.get("V"), _Expansion(*_two_prod(x, x)), c)
        s["m"] = s["S"].physical(b)
        s["v"] = s["V"].physical(c)
        # The common factors (1-beta) cancel before bias correction.
        for key, mass, beta in (("W1", "mass1", b), ("W2", "mass2", c)):
            s[key] = _ema(s.get(key), _Expansion(_Wide([1.])), beta)
            s[mass] = s[key].physical(beta).item()
        w1, w2 = (s[key].rational((0,)) for key in ("W1", "W2"))
        first = s["t"] == 1
        numerator = g if first or not b else s["S"].array(1/w1)
        if first or not c:
            # Here sqrt(V/W2) is exactly abs(g), including subnormals.
            return _Action(numerator, eps=self.eps, root=np.abs(g))
        return _Action(numerator, s["V"].array(1/w2), self.eps)

    def _dir(self, i, g):
        """Return unscaled operands, never a pre-rounded rate product."""
        s = self.state[i]
        route = self.kind if g.ndim == 2 else "adam"
        if route in ("routed", "polar_ns", "fast_gd"):
            s["S"] = _ema(s.get("S"), _Expansion(_Wide(g)), self.momentum)
            s["m"] = m = s["S"].physical(self.momentum)
            frame, _ = m.frame()
            s["v"] = frame
            if route == "routed":
                start = perf_counter_ns()
                route = self.gate._route(frame, i, (m.man, m.exp))
                self.times["gate"] += perf_counter_ns()-start
        start = perf_counter_ns()
        if route == "adam":
            u = self._adam(s, g)
        elif route in ("streaming_bw", "frozen_bw"):
            if "bw" not in s:
                s["bw"] = BWState(**self.bw_args)
            u = s["bw"]._action(g, self.normalize)
        elif route == "polar_ns":
            u = _polar_action(m, self.ns_steps, self.normalize, frame)
        elif self.normalize:
            x = s["S"].array()
            u = _Action(x, sum((x*x).flat)/x.size or 1)
        else:
            u = _Action(s["S"].array(1-Q(self.momentum)))
        self.times[route] += perf_counter_ns()-start
        if g.ndim == 2:
            self.counts[i][route] += 1
        return u

    def _check_block(self, i, p, shape):
        if (id(p), shape, p.dtype) != self._spec[i]:
            raise ValueError("parameter identity, shape or dtype changed")
        state = self.state.get(i, {})
        if "root" in state or "v_physical" in state:
            raise ValueError("incompatible legacy moment state")
        for key in ("m", "v"):
            if key in state:
                z = state[key]
                if z.shape != shape or (isinstance(z, _Wide) and z.exp.shape != shape):
                    raise ValueError("cached moment shape mismatch")
        for key in ("S", "V", "W1", "W2"):
            if key in state:
                expected = (1,) if key.startswith("W") else shape
                pair = state[key]
                if not isinstance(pair, _Expansion) or any(
                        limb.shape != expected or limb.exp.shape != expected
                        for limb in (pair.hi, pair.lo)):
                    raise ValueError("cached moment shape mismatch")
        if i in self.gate.vectors and self.gate.vectors[i].shape != (shape[-1],):
            raise ValueError("cached power vector shape mismatch")
        bw = state.get("bw")
        if bw is not None and bw.ready:
            bw._validate(shape)

    def step(self, grads=None):
        start = perf_counter_ns()
        if grads is None:
            if any(not hasattr(p, "detach") for p in self.params):
                raise ValueError("supply gradients for NumPy")
            grads = [p.grad for p in self.params]
        grads = list(grads)
        if len(grads) != len(self.params) or len(self.params) != len(self._spec):
            raise ValueError("gradient count mismatch")
        for i, p in enumerate(self.params):
            self._check_block(i, p, tuple(p.shape))
        batch, buffers = [], []
        for i, (p, grad) in enumerate(zip(self.params, grads)):
            raw = _storage(p)
            if any(np.shares_memory(raw, r) for r in buffers):
                raise ValueError("aliased parameters")
            buffers.append(raw)
            value = array(raw)
            if grad is not None:
                g = array(grad)
                if g.shape != value.shape:
                    raise ValueError("gradient shape mismatch")
                batch.append((i, p, raw, value, g))

        trial = copy(self)
        trial.state, trial.gate, trial.counts, trial.times = deepcopy(
            (self.state, self.gate, self.counts, self.times))
        pending, tensors = [], []
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for i, p, raw, value, g in batch:
                u = trial._dir(i, g)
                result = _propose(value, u, self.lr, self.wd if g.ndim == 2 else 0.)
                if (not np.isfinite(result).all() or
                        np.max(np.abs(result)) > float(np.finfo(raw.dtype).max)):
                    raise FloatingPointError("update not representable")
                cast = result.astype(raw.dtype, copy=False)
                if cast.shape != raw.shape or cast.dtype != raw.dtype:
                    raise ValueError("staged write mismatch")
                pending.append((raw, cast, raw.copy()))
                if not isinstance(p, np.ndarray):
                    tensors.append(p)

        # CPU NumPy views share tensor storage. Defer Torch version bumps
        # until every copy succeeds, including for mixed-backend batches.
        if tensors:
            from torch.autograd.graph import increment_version
        trial.calls += 1
        trial.times["total"] += perf_counter_ns()-start
        try:
            for dest, result, _ in pending:
                np.copyto(dest, result, casting="no")
            if tensors:
                increment_version(tensors)
        except BaseException:
            for dest, _, original in pending:
                dest[...] = original
            raise
        self.state, self.gate = trial.state, trial.gate
        self.counts, self.times = trial.counts, trial.times
        self.calls = trial.calls

    def telemetry(self):
        cnt = sum(self.counts.values(), Counter())
        n = sum(cnt.values())
        times = dict(self.times)
        times["other"] = 2*times.get("total", 0)-sum(times.values())
        return dict(steps=self.calls, layers={i: dict(c) for i, c in self.counts.items()},
                    times_ns=times, matrix_calls=n, polar_calls=cnt["polar_ns"],
                    bypass_pct=100*(1-cnt["polar_ns"]/n) if n else None)


class AdamWBaseline(_Optimizer):
    kind = "adam"


class PurePolarMuon(_Optimizer):
    kind = "polar_ns"


class StreamingDampedBW(_Optimizer):
    kind = "streaming_bw"


class FrozenBW(_Optimizer):
    kind = "frozen_bw"


class ReffRoutedOptimizer(_Optimizer):
    kind = "routed"


class NormalizedGD(_Optimizer):
    kind = "fast_gd"
