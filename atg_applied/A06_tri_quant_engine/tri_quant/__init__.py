"""CPU reference implementation; the NumPy core can be imported alone."""
# A basename-only test root can also be collected as a loose module.
if __package__:
    from .gauge_3way import balance, balance_qkv, risk, hadamard, rotate, canonical_chain, value_basis
    from .dyadic_align import align, encode_decode, decode

    __version__ = "0.2.1"
    __all__ = ["balance", "balance_qkv", "risk", "hadamard", "rotate",
               "align", "encode_decode", "decode", "canonical_chain", "value_basis"]
