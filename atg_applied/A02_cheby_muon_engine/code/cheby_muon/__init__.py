"""Spectral updates for real, dense PyTorch CPU tensors."""
from .diagnostics import LayerStats
from .optimizer import ChebySoftPolarMuon
from .spectral_filter import FilterResult, chebyshev_mp, noise_estimator, polar_ns

__all__ = ["ChebySoftPolarMuon", "LayerStats", "FilterResult", "chebyshev_mp", "polar_ns", "noise_estimator"]

__version__ = "0.4.0"
