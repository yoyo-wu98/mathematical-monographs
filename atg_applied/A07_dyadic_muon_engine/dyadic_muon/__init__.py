"""dyadic_muon: CPU reference simulations."""
from .formats import quantize, mx_exponents, packed_bytes, BF16, FP16, E4M3, E5M2, E2M1
from .polar_lowprec import polar, separate
from .optimizer import (DyadicMuon, RawFP8Muon, RawBF16Muon, SRBF16Muon,
                        SRFP8Muon, BF16AdamW, FP32ReferenceMuon)

__version__ = "0.3.0"
