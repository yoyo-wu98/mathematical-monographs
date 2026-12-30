"""Single-query CPU search on a complete binary KV tree."""
import math
import numpy as np
import torch
from .geometry import (balanced_offsets, choose_cut, minimax_coefficients,
                       network, profile, real, resistance_tuple)


def _finite(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite FP64 routing quantity")
    return x


def _scores(x, t):
    with np.errstate(over="ignore", invalid="ignore"):
        return _finite(x @ t)


def softmax(x):
    _finite(x)
    with np.errstate(over="ignore"):
        a = np.exp(x - np.max(x))
    return a / a.sum()


def _array(a):
    if torch.is_tensor(a):
        if a.device.type != "cpu":
            raise ValueError("CPU tensors only")
        if a.is_complex() or a.dtype == torch.bool:
            raise ValueError("expected real numeric tensor")
        a = a.detach().double().numpy()  # includes CPU bfloat16
    a = np.asarray(a)
    if a.dtype.kind not in "iuf":
        raise ValueError("expected real numeric array")
    return np.asarray(a, dtype=np.float64)


def _expanded(logits, correction):
    # A large common offset must not round the log expansion away.
    with np.errstate(over="ignore"):
        centered = logits - np.max(logits)
    return centered + correction


def winners(priority, k):
    """Indices in row-major order. Ties take the earliest free slots."""
    if type(k) is not int or not 1 <= k <= priority.size:
        raise ValueError("invalid budget")
    flat = _finite(priority).ravel()
    threshold = np.partition(flat, len(flat)-k)[len(flat)-k]
    mask = flat >= threshold
    ids = np.flatnonzero(mask)
    if ids.size > k:
        ties = np.flatnonzero(flat == threshold)
        mask[ties[-(ids.size-k):]] = False
        ids = np.flatnonzero(mask)
    return ids


class UltrametricPrefixAttention:
    """Read-only key snapshot. Rebuild after modifying keys.

    Use order='prefix' for already grouped records or 'median' for recursive
    highest-variance coordinate splits. Query scores use q @ key / sqrt(d).
    Passing values= at build stores a detached finite FP64 snapshot; pass None
    to attend to use it. External arrays and differentiable CPU tensors are
    scanned on every call. Selection is non-differentiable.
    """
    @np.errstate(over="ignore", invalid="ignore")
    def __init__(self, keys, *, values=None, order="prefix", value_variances=None):
        k = _array(keys).copy()
        if k.ndim != 2 or not np.isfinite(k).all() or not k.shape[1]:
            raise ValueError("expected finite [N,d] keys")
        n, d = self.n, self.d = k.shape
        if n < 4 or n & (n-1):
            raise ValueError("N must be a power of two >= 4")
        self.values = None
        if values is not None:
            a = _array(values).copy()
            if a.ndim != 2 or len(a) != n or not a.shape[1] or not np.isfinite(a).all():
                raise ValueError("expected finite values [N,dv]")
            a.flags.writeable = False
            self.values = a
        self.depth = n.bit_length()-1
        self.keys = k
        self.keys.flags.writeable = False
        order_idx = np.arange(n)
        if order == "median":
            for level in range(self.depth):
                blocks = order_idx.reshape(1 << level, -1)
                for block in blocks:
                    x = k[block]
                    axis = _finite(x.var(0)).argmax()
                    block[:] = block[np.argsort(x[:, axis], kind="stable")]
        elif order != "prefix":
            raise ValueError("unknown ordering")
        self.ids = order_idx
        self.centroids = [None] * self.depth + [k[order_idx]]
        scatter = []
        for l in range(self.depth, 0, -1):
            children = self.centroids[l].reshape(-1, 2, d)
            self.centroids[l-1] = _finite(children.mean(axis=1))
            delta = (children[:, 0] - children[:, 1]) / 2
            scatter.append((delta.T @ delta) / len(delta))
        self.scatter = _finite(np.stack(scatter[::-1]))
        self.v = resistance_tuple([1.0]*self.depth if value_variances is None else value_variances)
        if len(self.v) != self.depth:
            raise ValueError("one variance per level")
        self.offset = {l: np.asarray(balanced_offsets(self.depth-l))
                       for l in range(1, self.depth)}

        self.delta = {l: np.array(network(self.v[l-1:])[1]) for l in self.offset}
        self.divisor = {l: np.arange(1, len(row)+1, dtype=float)
                        for l, row in self.delta.items()}

    def _query(self, q):
        q = _array(q)
        if q.shape != (self.d,) or not np.isfinite(q).all():
            raise ValueError("expected one finite query")
        return q / math.sqrt(self.d)

    def clock(self, q):
        t = self._query(q)
        with np.errstate(over="ignore", invalid="ignore"):
            variance = np.maximum(_finite((self.scatter @ t) @ t), 0.0)
        return dict(variance=variance, **profile(variance))

    def plan(self, q, k, *, cut=None, allocator="minimax", offsets="balanced"):
        if type(k) is not int or not 1 <= k <= self.n:
            raise ValueError("expected integer budget in [1,N]")
        stat = self.clock(q) if cut is None else None
        l = choose_cut(stat) if cut is None else cut
        if type(l) is not int or not 0 < l < self.depth:
            raise ValueError("invalid centroid depth")
        mass = softmax(_scores(self.centroids[l], self._query(q)))
        m = self.n >> l
        if allocator == "minimax":
            priority = np.square(mass[:, None]) * self.delta[l]
        elif allocator == "proportional":
            priority = mass[:, None] / self.divisor[l]
        else:
            raise ValueError("invalid allocator")
        slots = winners(priority, k)
        groups, ranks = np.divmod(slots, m)
        counts = np.bincount(groups, minlength=len(mass))
        if offsets == "balanced":
            idx = groups*m + self.offset[l][ranks]
        elif offsets == "first":
            idx = slots
        elif offsets == "spaced":
            idx = groups*m + ranks*m//counts[groups]
        else:
            raise ValueError("invalid offsets")
        return dict(indices=self.ids[idx], counts=counts.tolist(), mass=mass, cut=l,
                    correction=np.log(m / counts[groups]), profile=stat)

    def attend(self, q, values, k, *, estimator="ratio", return_plan=False, cut=None,
               allocator="minimax", offsets="balanced"):
        if values is None:
            values = self.values
            if values is None:
                raise ValueError("no static values")
        else:
            if torch.is_tensor(values):
                if (values.device.type != "cpu" or not values.is_floating_point()
                        or not torch.isfinite(values.detach()).all()):
                    raise ValueError("expected finite floating CPU tensor")
            else:
                values = _array(values)
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite values")
            if values.ndim != 2 or len(values) != self.n or not values.shape[1]:
                raise ValueError("expected values [N,dv]")
        p = self.plan(q, k, cut=cut, allocator=allocator, offsets=offsets)
        idx = p["indices"]
        if estimator == "minimax":
            if offsets != "balanced":
                raise ValueError("proxy requires balanced offsets")
            weights = np.asarray(minimax_coefficients(p["mass"], p["counts"], self.v[p["cut"]-1:]))
        elif estimator in ("ratio", "selected"):
            logits = _scores(self.keys[idx], self._query(q))
            if estimator == "ratio":
                logits = _expanded(logits, p["correction"])
            weights = softmax(logits)
        else:
            raise ValueError("unknown estimator")
        if torch.is_tensor(values):
            result = torch.as_tensor(weights, dtype=values.dtype) @ values[idx]
        else:
            result = weights @ values[idx]
        if return_plan:
            return result, dict(p, weights=weights)
        return result

    __call__ = attend


class StratifiedAttention:
    """Direct one-cut ratio estimator. Supports arbitrary nonempty clusters.

    Snapshot only visible KV rows. The optional detector charges a full
    static value scan and keeps its scalar statistic, not value centroids.
    Scalar groups must be Python or NumPy integers, never booleans.
    """
    def __init__(self, keys, values, groups, *, detect=False, thresholds=(.65, .65),
                 residual_limit=None):
        self.x, self.v = _array(keys).copy(), _array(values).copy()
        x, v = self.x, self.v
        if (x.ndim != 2 or v.ndim != 2 or not min(x.shape) or not v.shape[1]
                or len(x) != len(v) or not np.isfinite(x).all() or not np.isfinite(v).all()):
            raise ValueError("expected finite aligned matrices")
        x.flags.writeable = v.flags.writeable = False
        n, d = x.shape
        if isinstance(groups, (bool, np.bool_)):
            raise ValueError("invalid groups")
        if isinstance(groups, (int, np.integer)):
            groups = int(groups)
            if not 1 <= groups <= n or n % groups:
                raise ValueError("equal group count must divide N")
            self.ids = None
            self.m = n//groups
            self.centers = x.reshape(groups, self.m, d).mean(1)
            self.divisor = np.arange(1, self.m+1, dtype=float)
        else:
            if np.isscalar(groups) or (isinstance(groups, np.ndarray) and not groups.ndim):
                raise ValueError("expected integer divisor or partition")
            groups = [np.asarray(a) if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)
                      for a in groups]
            if any(a.ndim != 1 or (a.dtype.kind not in "iu" and
                       (a.dtype.kind != "O" or any(isinstance(i, (bool, np.bool_)) or
                        not isinstance(i, (int, np.integer)) for i in a))) for a in groups):
                raise ValueError("expected integer row IDs")
            groups = [a.astype(np.intp, copy=False) for a in groups]
            sizes = self.sizes = np.array([len(a) for a in groups], dtype=np.intp)
            if not len(sizes) or min(sizes) < 1:
                raise ValueError("empty cluster")
            self.ids = np.concatenate(groups)
            if self.ids.dtype.kind not in "iu" or not np.array_equal(np.sort(self.ids), np.arange(n)):
                raise ValueError("expected partition of rows")
            self.start = sizes.cumsum()-sizes
            self.centers = np.add.reduceat(x[self.ids], self.start, axis=0)/sizes[:, None]
            self.labels = np.repeat(np.arange(len(sizes)), sizes)
            self.divisor = np.arange(1, n+1) - self.start[self.labels]
        self.scale = math.sqrt(d)
        self.detect = detect
        _finite(self.centers)
        self.thresholds = tuple(map(real, thresholds))
        if len(self.thresholds) != 2 or not all(0 <= a <= 1 for a in self.thresholds):
            raise ValueError("expected two fractions")
        self.max_residual = None
        self.eligible = True
        if residual_limit is not None:
            residual_limit = real(residual_limit)
            if not detect or self.ids is not None or residual_limit < 0:
                raise ValueError("residual limit needs detection and a nonnegative finite bound")
            # Static veto: maximum per-coordinate squared distance to group mean.
            residuals = x.reshape(groups, self.m, d) - self.centers[:, None, :]
            self.max_residual = real(np.max(np.einsum("ijk,ijk->ij", residuals, residuals))/d)
            self.eligible = self.max_residual <= residual_limit
        if detect:
            if self.ids is not None:
                raise ValueError("detector requires equal groups and two fractions")
            # Same residuals for total and between. Scaling is detector-only.
            def centered(a):
                scale = float(np.max(np.abs(a))) or 1.
                u = a / scale
                u -= u[0].copy()
                return u - u.mean(0)

            u = centered(x)
            z = u.reshape(groups, self.m, d).mean(1)
            self.total = (u.T @ u)/n
            self.between = (z.T @ z)/groups
            self.roundoff = 32 * np.finfo(float).eps
            self.cancel = self.roundoff*(n+d)*np.abs(self.total)
            y = centered(v)
            means = y.reshape(groups, self.m, -1).mean(1)
            total = float((y*y).sum())
            self.alignment = self._fraction(self.m*float((means*means).sum()),
                                            total, y.size*self.roundoff**2)
            self.eligible = self.eligible and self.alignment > 0

    @staticmethod
    def _fraction(between, total, floor):
        if not math.isfinite(total) or not math.isfinite(between) or total <= floor or between <= floor:
            return 0.
        return min(1., max(0., between / total))

    def strength(self, t):
        if not self.detect:
            raise ValueError("no detector")
        t = _array(t)
        if t.shape != (self.x.shape[1],) or not np.isfinite(t).all():
            raise ValueError("invalid direction")
        t = t / (float(np.max(np.abs(t))) or 1.)
        a = np.abs(t)
        floor = (self.roundoff * a.sum())**2 + a @ self.cancel @ a
        return self._fraction(float(t @ self.between @ t), float(t @ self.total @ t), floor)

    def accepts(self, t):
        if not self.eligible or self.alignment < self.thresholds[1]:
            return False
        score = self.strength(t)
        return score > 0 and score >= self.thresholds[0]

    def _sparse(self, t, k):
        score = _scores(self.centers, t)
        if self.ids is None:
            priority = np.exp(score-score.max())[:, None]/self.divisor
            ids = winners(priority, k)
            group = ids//self.m
            correction = self.m/np.bincount(group)[group]
        else:
            mass = np.exp(score-score.max())*self.sizes
            slot = winners(mass[self.labels]/self.divisor, k)
            group, ids = self.labels[slot], self.ids[slot]
            correction = self.sizes[group]/np.bincount(group)[group]
        return softmax(_expanded(_scores(self.x[ids], t), np.log(correction))) @ self.v[ids]

    def __call__(self, q, k, *, exact=False, return_route=False):
        """exact=True forces dense; detector rejection also uses dense."""
        q = _array(q)
        if q.shape != (self.x.shape[1],) or not np.isfinite(q).all():
            raise ValueError("expected one finite query")
        if type(k) is not int or not 1 <= k <= len(self.x):
            raise ValueError("invalid budget")
        t = q / self.scale
        sparse = not exact and (not self.detect or self.accepts(t))
        y = self._sparse(t, k) if sparse else softmax(_scores(self.x, t)) @ self.v
        return (y, sparse) if return_route else y
