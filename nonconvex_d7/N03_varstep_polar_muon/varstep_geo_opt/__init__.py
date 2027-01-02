"""Epoch-frozen metrics for real matrix objectives."""
from .metrics import IdentityMetric, KroneckerMetric, DampedPolarMetric, polar
from .optimizers import (EuclideanGD, HeJiangGD, NACCGD, PolarMuon,
                         NaivePolarVarStep, EpochSpectralHJ, EpochSpectralNACC, Result)
from .schedules import he_jiang, nacc, inspect_table

__version__ = "0.2.17"
