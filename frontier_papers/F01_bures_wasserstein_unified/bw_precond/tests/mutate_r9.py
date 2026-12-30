"""R9: one injected change, one named assertion failure in a fresh process."""
from pathlib import Path

import mutate_r3 as runner

N, S, L, P, Q = "_numerics", "solvers", "layers", "predictor", "quant"
MUTATIONS = {
    "erase_fisher": (N, "if v == 0. and value != 0:", "if False:", "fisher_endpoint"),
    "allow_signed_zero": (N, "if v == 0. and value != 0:", "if False:", "scalar_domains"),
    "round_unit": (N, "if v == 1. and value != 1:", "if False:", "scalar_domains"),
    "swap_mask": (S, "values = numeric.sequence(values)", "values = tuple(values)", "ordered_coefficients"),
    "iterate_keys": (N, "if not isinstance(values, ndarray) or values.ndim != 1:",
                     "if False:", "positional_parsers"),
    "nested_codes": (Q, "not numeric.dense_cpu(code)", "not isinstance(code, torch.Tensor)", "tensor_layouts"),
    "quantized_vector": (S, "if not numeric.real_tensor(values, 1):",
                         "if values.ndim != 1:", "tensor_layouts"),
    "quantized_element": (S, "if not numeric.real_tensor(v, 0):",
                          "if v.ndim or v.layout != torch.strided:", "tensor_layouts"),
    "sparse_element": (S, "if not numeric.real_tensor(v, 0):",
                       "if v.ndim or v.is_quantized:", "tensor_layouts"),
    "skew_gram": (N, "midpoint((z.T @ z)/m)", "(z.T @ z)/m", "diagnostic_midpoint"),
    "source_units": (N, "h, s = _scaled_gram(a)", "h, s = a, 1.", "wide_units"),
    "fp32_margin": (N, "test = h.to(torch.float64, copy=True)", "test = h.clone()", "wide_units"),
    "drop_entry": (N, "if not torch.equal((h*s)*s, a):", "if False:", "wide_units"),
    "drop_factor": (N, "or (s != 1. and not torch.equal(out/s, l))", "or False", "wide_units"),
    "ignore_schur": (N, "if len(ids) > 128:\n        raise ValueError(\"unresolved PSD rank: dense exact check too large\")",
                     "if len(ids) > 128: return torch.eye(len(a), dtype=a.dtype)", "star_rejection"),
    "singular_spd": (N, "or (not psd and singular)", "or False", "star_rank"),
    "attained_by_fidelity": (S, "return Shared(None, ratio, agg, weights, x.new_tensor(value), True)",
                             "return Shared(None, ratio, agg, weights, x.new_tensor(value), False)", "star_rank"),
    "trace_times_zero": (S, "return self.y_blocks.new_zeros(())\n        return self.trace_x",
                         "pass\n        return self.trace_x", "zero_products"),
    "block_times_zero": (S, "return self.y_blocks.new_zeros(())\n        return numeric.grouped_dot",
                         "pass\n        return numeric.grouped_dot", "zero_products"),
    "overflow_distance": (S, "float(_trace_root(x))", "float(lx.norm())", "zero_products"),
    "precast_only": (P, "if not torch.isfinite(sample).all():", "if False:", "sample_cast"),
    "negative_diag": (L, "elif (src <= 0).any():", "elif (src == 0).any():", "scale_invariants"),
    "arbitrary_walsh": (L, "if (src.abs() != 1).any():", "if (src == 0).any():", "scale_invariants"),
    "overclaim": (S, "Nested truncation in", "Nested trace-optimal truncation in", "greedy_subset"),
}

if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r9_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
