"""Discrete-lattice optimization, CPU reference."""
from .formats import (BF16, FP8_E4M3FN, MXFP4, NVFP4, quantize, encode, decode,
                      hadamard, crest_factor, spacing, stall_threshold)
from .optimizers import LatticeSGD, LatticeAdamW, LatticePolarMuon, polar
__version__ = "0.2.9"
