"""Standard-library reference kernels for a binary prefix design."""
from functools import lru_cache
import heapq
import math
from numbers import Real


def real(x):
    """One finite binary64 scalar. In particular, never alias True with 1."""
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError("expected a real scalar")
    try:
        x = float(x)
    except OverflowError as exc:
        raise ValueError("unrepresentable scalar") from exc
    if not math.isfinite(x):
        raise ValueError("expected a finite scalar")
    return x


def resistance_tuple(values):
    v = tuple(map(real, values))
    if not v or not all(1e-40 <= x <= 1e40 for x in v):
        raise ValueError("resistances must be in [1e-40,1e40]")
    return v


def _masses(values):
    w = tuple(map(real, values))
    if not all(0 <= x <= 1 for x in w) or not math.isclose(sum(w), 1., rel_tol=1e-6):
        raise ValueError("expected normalized masses")
    return w


def profile(variances, beta=1.0):
    """Return hull endpoints, level clocks, residual and suffix diagnostic in nats."""
    beta = real(beta)
    variances = tuple(map(real, variances))
    if beta < 0 or not variances:
        raise ValueError("invalid beta or empty profile")
    h = math.log(2)
    blocks = []
    for v in variances:
        if v < 0:
            raise ValueError("variances must be nonnegative and finite")
        # Exact least-subnormal units: even a pooled rise or both
        # cross-products above DBL_MAX cannot overflow or hide a tie.
        numerator, denominator = v.as_integer_ratio()
        units = numerator << (1075 - denominator.bit_length())
        blocks.append((1, units))
        while len(blocks) > 1:
            i, u = blocks[-2]
            j, w = blocks[-1]
            if u * j > w * i:
                break
            blocks[-2:] = [(i+j, u+w)]
    theta, knots = [], []
    for width, total in blocks:
        # Undo the integer scale *after* limiting the exponent. Keep
        # the shift even; the square root itself always fits binary64.
        shift = max(0, (total.bit_length() - 2074 + 1) // 2) * 2
        root = math.ldexp(math.sqrt(total / (1 << (1074 + shift))), shift // 2)
        theta.extend([math.sqrt(2 * h * width) / root if total else math.inf] * width)
        knots.append(len(theta))
    s = [0.0]
    for v, t in zip(variances, theta):
        try:
            cost = real(0.5 * (math.sqrt(v) * min(t, beta))**2) if v else 0.
        except OverflowError as exc:
            raise ValueError("unrepresentable clock") from exc
        s.append(max(0.0, s[-1] + h - cost))
    r = s.copy()
    for i in reversed(range(len(theta))):
        r[i] = min(s[i], r[i+1])
    return dict(knots=knots, theta=theta, S=s, R=r)


def choose_cut(summary):
    """Deepest hull endpoint near half depth, with a bounded fallback."""
    depth = len(summary["theta"])
    mid = depth // 2
    if depth < 2:
        raise ValueError("need at least four keys")
    near = [l for l in summary["knots"] if max(1, mid-1) <= l <= min(depth-1, mid+1)]
    return max(near, default=mid)


def network(resistances):
    """Validate and convert *before* lookup: equal scalar keys can have different arithmetic."""
    return _network(resistance_tuple(resistances))


@lru_cache(maxsize=128)
def _network(resistances):
    """Immutable FP64 totals and separately propagated increments."""
    g = [0., 1. / resistances[-1]]
    delta = g[1:]
    for v in reversed(resistances[:-1]):
        # F(y)-F(x)=(y-x)/((1+vx)(1+vy)); avoid subtracting rounded F's.
        u = [g[j//2] + g[(j+1)//2] for j in range(2*len(g)-1)]
        den = [1 + v * parallel for parallel in u]
        g = [a/b for a, b in zip(u, den)]
        inc = [delta[i//2] / (den[i]*den[i+1]) for i in range(len(u)-1)]
        for i, x in enumerate(inc):
            if not math.isfinite(x) or x <= 0 or not math.isfinite(g[i+1]):
                raise ValueError("unrepresentable network")
            if i and x > inc[i-1] * (1+1e-12):
                raise ValueError("nonmonotone marginals")
            if i:
                inc[i] = min(inc[i-1], x)
            g[i+1] = max(g[i], g[i+1])
        delta = inc
    return tuple(g), tuple(delta)


# Keep the public cache controls without admitting unvalidated keys.
network.cache_clear = _network.cache_clear
network.cache_info = _network.cache_info


def conductance(resistances):
    return network(resistances)[0]


def minimax_counts(masses, k, resistances):
    """Floating-point heap counts for uniform tails, common level variances, no upper charge."""
    g, delta = network(resistances)
    if type(k) is not int or not 0 <= k <= len(masses)*(len(g)-1):
        raise ValueError("budget out of range")
    masses = _masses(masses)
    queue = [(-float(w)**2 * delta[0], i) for i, w in enumerate(masses)]
    heapq.heapify(queue)
    counts = [0] * len(masses)
    for _ in range(k):
        _, i = heapq.heappop(queue)
        counts[i] += 1
        j = counts[i]
        if j+1 < len(g):
            gain = float(masses[i])**2 * delta[j]
            heapq.heappush(queue, (-gain, i))
    return counts


def balanced_offsets(depth):
    """Bit-reversal order: every initial segment splits recursively by halves."""
    if type(depth) is not int or depth < 0:
        raise ValueError('invalid depth')
    offsets = [0]
    for _ in range(depth):
        offsets = [2*i for i in offsets] + [2*i+1 for i in offsets]
    return offsets


def minimax_coefficients(masses, counts, resistances):
    """Optimal linear estimator, in group then balanced-offset order."""
    masses = _masses(masses)
    v = resistance_tuple(resistances)
    g = _network(v)[0]
    c = sum(a / (2**i) for i, a in enumerate(v))

    def flow(z, n, tail):
        if not n:
            return []
        if len(tail) == 1:
            return [z]
        a, b = (n+1)//2, n//2
        sub = _network(tail[1:])[0]
        left = z * sub[a] / (sub[a] + sub[b])
        l = flow(left, a, tail[1:])
        r = flow(z-left, b, tail[1:])
        return [x for pair in zip(l, r) for x in pair] + l[b:]

    if len(masses) != len(counts) or any(type(n) is not int or not 0 <= n < len(g) for n in counts):
        raise ValueError("invalid counts")
    return [x for w, n in zip(masses, counts) for x in flow(w*c*g[n], n, v)]
