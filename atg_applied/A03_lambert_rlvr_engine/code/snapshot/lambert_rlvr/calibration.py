"""Audited empirical Bayes: independently labeled proposals, never winner labels."""
from collections import defaultdict
from math import isfinite
from threading import RLock

import numpy as np

from .bellman_sprt import Rates


class EmpiricalBayes:
    """Beta shrinkage across cohorts with a leave-one-cohort-out hypermean.

    Supply one RANDOM proposal and its FIRST check per audit. 'valid' must
    come from an independent trusted outcome. A single unlabelled bit does
    not identify three parameters. Decay acts per audit within each cohort.
    """

    def __init__(self, prior=Rates(), strength=12., decay=1.):
        if not isfinite(strength) or strength <= 0 or not 0 < decay <= 1:
            raise ValueError("invalid prior strength or decay")
        self.prior, self.strength, self.decay = prior, strength, decay
        self._data = defaultdict(lambda: np.zeros((3, 2)))
        self._total = np.zeros((3, 2))
        self._lock = RLock()

    def observe(self, valid: bool, passed: bool, group="default"):
        if not all(isinstance(x, (bool, np.bool_)) for x in (valid, passed)):
            raise TypeError("audit labels must be booleans")
        with self._lock:
            local = self._data[group]
            self._total -= local
            local *= self.decay
            local[0 if valid else 1, :] += (passed, 1)
            local[2, :] += (valid, 1)
            self._total += local

    def estimate(self, group="default") -> Rates:
        """Fail closed when labeled observations no longer support separation."""
        with self._lock:
            local = self._data.get(group, np.zeros((3, 2)))
            rest = self._total-local
            base = np.array([self.prior.p, self.prior.e, self.prior.q])
            s = self.strength
            hyper = (s*base + rest[:, 0])/(s+rest[:, 1])
            values = (s*hyper + local[:, 0])/(s+local[:, 1])
            return Rates(*map(float, values))

    def effective_samples(self, group="default"):
        with self._lock:
            return tuple(map(float, self._data.get(group, np.zeros((3, 2)))[:, 1]))
