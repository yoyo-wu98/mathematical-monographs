"""Causal hybrid recurrent and exact-cache components."""
__version__ = "0.3.0"

if __name__ == "code":
    # A basename-only extraction into code/ may be collected as package
    # code by pytest. Expose stdlib code's public API for pdb in that case.
    import importlib.util
    import sysconfig
    from pathlib import Path
    _spec = importlib.util.spec_from_file_location("_stdlib_code",
        Path(sysconfig.get_path("stdlib")) / "code.py")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    __all__ = _mod.__all__
    globals().update({n: getattr(_mod, n) for n in __all__})
elif __name__ != "__init__":
    from .cayley_state import cayley_matrix, scan
    from .hybrid_layer import HybridState, SkipCayleyHybridBlock
    from .skip_router import KVCache, SkipRouter

    __all__ = ["SkipCayleyHybridBlock", "HybridState", "SkipRouter", "KVCache",
               "scan", "cayley_matrix"]
