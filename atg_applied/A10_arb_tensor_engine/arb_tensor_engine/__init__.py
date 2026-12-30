"""Paper-only finite-state and exchange-clock models. No network adapters."""
__version__ = "0.3.0"
if __package__:
    from .polytope_arb import solve, placed, Leg
    from .l2_execution import Book, Clock, optimal_size
    from .placement import menu, minimax
