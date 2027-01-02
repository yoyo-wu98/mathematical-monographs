"""Spectral gates and CPU optimizers."""
from .spectral_gate import (stable_rank, effective_rank, lower_rank, gain_ceiling,
                            gain_interval, audit, power_iteration, SpectralGate, peak)
from .optimizers import (AdamWBaseline, PurePolarMuon, StreamingDampedBW, FrozenBW,
                         ReffRoutedOptimizer, BWState, NormalizedGD, model_step, polar_ns)

__version__ = "0.2.11"
