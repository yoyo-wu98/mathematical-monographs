"""Geometry-aware Transformer training components."""
# If the archive is flattened into a directory named "code", pytest can
# import this file as the stdlib module before loading a conftest. Preserve
# its public API in that accidental namespace, without importing torch.
if __name__ == "code":
    import importlib.util as _util
    import sysconfig as _sysconfig
    from pathlib import Path as _Path
    _spec = _util.spec_from_file_location("_stdlib_code", _Path(_sysconfig.get_path("stdlib")) / "code.py")
    _module = _util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    __all__ = _module.__all__
    globals().update({name: getattr(_module, name) for name in __all__})
else:
    __version__ = "0.3.0"

    from .attention_guard import (
        CRITICAL_A, CRITICAL_C, GeomAttentionGuard, LearnedSafeQKNormGuard, safe_gain_limit, context_scale, fold_margin,
    )
    from .depth_polar import DepthScaledMuon, branch_lr, DepthScaledPolar, PolarResidual, depth_lr, layer_imbalance
    from .eos_damping import (
        EoSDampedPolar, SoftTriggeredPolar, local_secant, Polar, critical_damping, critical_weight_decay, polar_direction,
    )
    from .telemetry import GeometryTelemetry, attention_health, oscillation_index

    __all__ = [
        "CRITICAL_A", "CRITICAL_C", "GeomAttentionGuard", "LearnedSafeQKNormGuard", "safe_gain_limit", "context_scale", "fold_margin",
        "DepthScaledMuon", "branch_lr", "DepthScaledPolar", "PolarResidual", "depth_lr", "layer_imbalance",
        "EoSDampedPolar", "SoftTriggeredPolar", "local_secant", "Polar", "critical_damping", "critical_weight_decay",
        "polar_direction", "GeometryTelemetry", "attention_health", "oscillation_index",
    ]
