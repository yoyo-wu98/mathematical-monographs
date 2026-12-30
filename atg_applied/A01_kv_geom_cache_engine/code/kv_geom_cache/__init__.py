"""Geometry-aware, CPU-only KV cache for inference."""
from .calibration import fold_qwen2_
from .gauge import Gauge, fit_phase, pair_lift, transport
from .hf_cache import KVGeomCache
from .quant import Codec, allocate_bits, sensitivities

__all__ = ["fold_qwen2_", "KVGeomCache", "Gauge", "Codec", "allocate_bits", "sensitivities",
           "fit_phase", "pair_lift", "transport"]

__version__ = "0.4.0"
