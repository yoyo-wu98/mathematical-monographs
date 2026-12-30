"""Price one observed score at a time. Never threshold the input into bits."""
from dataclasses import dataclass
from math import isfinite, log, log1p

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _logit(p):
    return log(p) - log1p(-p)


def _score(x):
    x = float(x)
    if not 0 <= x <= 1:
        raise ValueError("score outside [0,1]")
    return x


def effective_sample_size(k, rho):
    if type(k) is not int or k < 1 or not 0 <= rho <= 1:
        raise ValueError("need positive integer k and correlation in [0,1]")
    return k / (1 + (k-1)*rho)


@dataclass(frozen=True)
class LogisticLLR:
    slope: float
    offset: float

    def __call__(self, score):
        return self.slope * _score(score) + self.offset

    @classmethod
    def fit(cls, scores, labels, weights):
        """Ridge on slope only. Subtract the *same weighted sample's* prior."""
        x, y, w = map(lambda a: np.asarray(a, dtype=float), (scores, labels, weights))
        if (x.ndim != 1 or not len(x) or x.shape != y.shape or x.shape != w.shape
                or not np.all((x >= 0) & (x <= 1)) or not np.all((y == 0) | (y == 1))
                or not np.all(np.isfinite(w) & (w > 0)) or y.min() == y.max()):
            raise ValueError("need finite scores, positive weights and both classes")
        prior = _logit(float(np.average(y, weights=w)))

        def loss(params):
            a, b = params
            z = a*x + b
            residual = w*(expit(z)-y)
            return (w @ (np.logaddexp(0, z)-y*z) + .005*a*a,
                    np.array([residual @ x + .01*a, residual.sum()]))

        fit = minimize(loss, [0., prior], jac=True, method="L-BFGS-B",
                       bounds=[(0., None), (None, None)], options={"ftol": 1e-13})
        if not fit.success:
            raise RuntimeError(fit.message)
        a, b = map(float, fit.x)
        return cls(a, b-prior) if a else cls(0., 0.)


def _trace(label, scores):
    seq = tuple(map(_score, scores))
    if not seq or label not in (0, 1):
        raise ValueError("expected trusted binary label and nonempty score trace")
    return int(label), seq


class ContinuousCalibration:
    """Fit on independently labeled traces; online updates use external audits only.

    Depth-specific density ratios where both classes have support. A pooled fit
    backs off sparse steps. The EB prior is the calibration empirical distribution
    with 'strength' pseudo-traces. One audit discounts all earlier audits by decay.
    Ingest between requests, not concurrently with scoring.
    """
    def __init__(self, traces, *, strength=64., decay=.98, min_per_class=8):
        if (not isfinite(strength) or strength <= 0 or not 0 < decay <= 1
                or type(min_per_class) is not int or min_per_class < 1):
            raise ValueError("invalid calibration controls")
        self._base = tuple(_trace(y, s) for y, s in traces)
        if len({y for y, _ in self._base}) != 2:
            raise ValueError("need both trace outcomes")
        self._audits = []
        self.strength, self.decay, self.minimum = strength, decay, min_per_class
        self._fit()

    def _fit(self):
        weight = self.strength / len(self._base)
        data = [(y, s, weight) for y, s in self._base] + self._audits
        self.q = sum(w*y for y, _, w in data) / sum(w for _, _, w in data)
        pooled, depths = [], {}
        for y, seq, w in data:
            for t, x in enumerate(seq):
                pooled.append((x, y, w))
                depths.setdefault(t, []).append((x, y, w))
        self.pooled = LogisticLLR.fit(*zip(*pooled))
        self.by_step = {}
        for t, rows in depths.items():
            n = sum(y for _, y, _ in rows)
            if min(n, len(rows)-n) >= self.minimum:
                self.by_step[t] = (self.pooled if len(rows) == len(pooled)
                                   else LogisticLLR.fit(*zip(*rows)))
        # Symmetrized, class-centered pooled pair correlation. Remove between-
        # class signal; never estimate rho from a single test trajectory.
        means = {y: np.average([self.pooled(x) for x, c, _ in pooled if c == y],
                               weights=[w for _, c, w in pooled if c == y]) for y in (0, 1)}
        cross = norm = 0.
        for y, seq, w in data:
            residuals = [self.pooled(x)-means[y] for x in seq]
            ss = sum(r*r for r in residuals)
            cross += w*(sum(residuals)**2-ss)
            norm += w*(len(seq)-1)*ss
        self.rho = max(0., min(1., cross/norm)) if norm > 0 else 0.

    def llr(self, score, step=0):
        """Log posterior odds less log prior odds, using zero-based step."""
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        return self.by_step.get(step, self.pooled)(score)

    def observe(self, valid, scores):
        """Add a delayed, independently audited random proposal, never a winner."""
        y, seq = _trace(valid, scores)
        self._audits = [(c, s, w*self.decay) for c, s, w in self._audits
                        if w*self.decay > 1e-10]
        self._audits.append((y, seq, 1.))
        self._fit()


@dataclass(frozen=True)
class ContinuousResult:
    index: int | None
    status: str
    checks: int
    llr: float | None
    depth: int


class ContinuousLLRScheduler:
    """Serial two-sided exits over lazy score streams with terminal-best fallback.

    A and B are positive LLR magnitudes (infinity disables that exit). When
    A is omitted, use the nominal posterior target at the start of each run.
    ESS scaling is a design effect, not an exact dependent joint likelihood.
    """
    def __init__(self, calibration, *, A=None, B=1., error=.05, rho=None):
        if (not 0 < error < 1 or not B > 0 or (A is not None and not A > 0)
                or (rho is not None and not 0 <= rho <= 1)):
            raise ValueError("invalid threshold, risk or correlation")
        self.calibration, self.A, self.B = calibration, A, B
        self.error, self.rho = error, rho

    def run(self, candidates, budget):
        if type(budget) is not int or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        model = self.calibration
        rho = model.rho if self.rho is None else self.rho
        A = max(0., -_logit(self.error)-_logit(model.q)) if self.A is None else self.A
        checks = best_depth = 0
        best_index, best = None, None
        if budget:
            for i, sequence in enumerate(candidates):
                total = 0.
                k = 0
                for s in sequence:
                    total += model.llr(s, k)
                    k += 1
                    checks += 1
                    evidence = total * (effective_sample_size(k, rho)/k)
                    if evidence >= A:
                        return ContinuousResult(i, "accepted", checks, evidence, k)
                    if evidence <= -self.B or checks == budget:
                        break
                if k and (best is None or evidence > best):
                    best_index, best, best_depth = i, evidence, k
                if checks == budget:
                    break
        return ContinuousResult(best_index, "fallback" if best_index is not None else "abstain",
                                checks, best, best_depth)
