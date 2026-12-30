"""Static prefix estimation and hierarchical routing."""
__version__ = "0.4.0"

# A completely flattened distribution is not itself the importable package.
if __name__ == "ultrametric_router":
    from .moe_router import UltrametricMoERouter, guarded_gain
    from .prefix_attention import UltrametricPrefixAttention, StratifiedAttention
