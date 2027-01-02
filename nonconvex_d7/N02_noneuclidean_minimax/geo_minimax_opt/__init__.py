"""Geometry-aware reference optimizers. One optimizer instance per tensor."""
from .optimizers import (EuclideanGD, AdamWRef, PolarMuon, BWPrecondGD,
                         LowPrecisionAdapter, polar)
from .diagnostics import effective_rank, condition_number, audit, stall_threshold

__version__ = "0.2.14"
__all__ = ["EuclideanGD", "AdamWRef", "PolarMuon", "BWPrecondGD",
           "LowPrecisionAdapter", "polar", "effective_rank", "condition_number",
           "audit", "stall_threshold"]
