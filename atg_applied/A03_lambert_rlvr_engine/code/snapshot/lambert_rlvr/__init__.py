"""Hard-budget one-winner search and independent calibrated monitoring."""
__version__ = "0.3.0"

from .continuous_sprt import (
    ContinuousCalibration, ContinuousLLRScheduler, ContinuousResult,
    LogisticLLR, effective_sample_size,
)
from .collapse_monitor import TwoStageProbe
from .bellman_sprt import (
    Rates, bellman, discrete_rate, exact_thresholds, lambert, log_failure_bound, solve,
)
from .calibration import EmpiricalBayes
from .collapse_monitor import CollapseMonitor, LongitudinalProbe, SpectralEnvelope, gap_lead
from .scheduler import LambertBellmanScheduler, Result, VerifyScheduler

__all__ = [
    "ContinuousCalibration", "ContinuousLLRScheduler", "ContinuousResult",
    "LogisticLLR", "effective_sample_size", "TwoStageProbe",
    "Rates", "bellman", "discrete_rate", "exact_thresholds", "lambert",
    "log_failure_bound", "solve", "EmpiricalBayes", "CollapseMonitor",
    "LongitudinalProbe", "SpectralEnvelope", "gap_lead", "LambertBellmanScheduler", "Result",
    "VerifyScheduler",
]
