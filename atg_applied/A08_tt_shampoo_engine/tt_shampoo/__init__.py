"""Two-site TT preconditioning. Importing numerical kernels needs only NumPy."""
from .tt_precond import solve, apply, pack, unpack
from .diagnostics import Window, diagnose, inflation, factor_ratio

__version__ = "0.3.3"
__all__ = ["TTShampoo", "solve", "apply", "pack", "unpack", "Window",
           "diagnose", "inflation", "factor_ratio"]


def __getattr__(name):
    if name == "TTShampoo":
        from .optimizer import TTShampoo
        return TTShampoo
    raise AttributeError(name)
