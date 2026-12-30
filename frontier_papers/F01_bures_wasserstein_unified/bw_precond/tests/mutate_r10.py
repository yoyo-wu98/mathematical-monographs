"""R10: a directed, single-edit regression per child, never a native crash kill."""
from pathlib import Path
import mutate_r3 as runner

N,S,L,P = "_numerics","solvers","layers","predictor"
MUTATIONS = {
    # The view spy stops even the mutant before an unsafe byte reinterpretation.
    "unsafe_qtensor": (N, "and not t.is_nested and not t.is_quantized",
                       "and not t.is_nested", "byte_view_gate"),
    "nested_capture": (N, "and not t.is_nested and not t.is_quantized",
                       "and not t.is_quantized", "byte_view_gate"),
    "opaque_mapping": (P, "elif isinstance(v, Mapping):",
                       "elif isinstance(v, dict):", "byte_view_gate"),
    "pair_sizes_first": (S, "dt = _precision(x, w, dtype)\n    if x.shape",
                         "dt = dtype\n    if x.shape", "public_domains"),
    "unchecked_head": (P, "if any(_dimension(h) != n for h in heads):",
                       "if False:", "before_capture"),
    "unchecked_solution": (L, "if not all(floating(t) for t in tensors):",
                           "if False:", "solution_layouts"),
    "load_sizes_first": (L, "if isinstance(src, torch.Tensor) and not dense_cpu(src):",
                         "if False:", "checkpoint_layouts"),
    "unscaled_shift": (N, "4*(len(test)+1)*eps*test.trace()",
                       "8*eps*test.diagonal().max()", "sketch_margin"),
    "sketch_fp32": (S, "numeric._scaled_gram(h.double())",
                    "numeric._scaled_gram(h.float().double())", "sketch_margin"),
    "repair_indefinite": (S, "factors = numeric._shifted_factor(h)",
                         "factors = numeric._shifted_factor(h+torch.eye(len(h))*1e-4)", "wide_inertia"),
    "trust_cast": (S, "_sketch_root(source)", "_sketch_root(source.to(dt))", "narrow_source"),
    "zero_distances": (S, "metric_distance=distance, stored_distance=distance,",
                       "metric_distance=0., stored_distance=0.,", "zero_diagnostics"),
    "zero_loewner": (S, "loewner_residual=1.,", "loewner_residual=0.,", "zero_diagnostics"),
    "ignore_mx_sample": (P, "if scale_sample is not None and g != 16:",
                         "if False:", "nv_only"),
    "full_mp": (N, "if len(ids) == len(a):\n        return _mp_block",
                "if True:\n        return _mp_block", "deflation"),
    "local_shift": (N, "c.fsum(b.diagonal().tolist())",
                    "c.fsum(b.diagonal()[:3].tolist())", "deflation"),
    "lossy_noise_id": (P, "rms_c, tensor_gain, fisher_normalization, noise,",
                       "rms_c, tensor_gain, fisher_normalization, repr(fisher_noise),",
                       "fisher_decisions"),
    "read_twice": (P, "ax, aw, base, error = noise",
                   "ax, aw, base, error = _noise_snapshot(fisher_noise)", "fisher_snapshot"),
    "omit_envelope": (P, "rms_c, tensor_gain, fisher_normalization, noise,",
                      "rms_c, tensor_gain, fisher_normalization, noise[:2],", "fisher_snapshot"),
    "drop_proxy_id": (P, 'entry.get("calibration_id") != op.calibration_id',
                      "False", "fisher_snapshot"),
    "omit_weights": (P, "_fingerprint((source, weights, contract,",
                     "_fingerprint((source, None, contract,", "fisher_heads"),
    "unbound_checkpoint": (P, "self.calibration_id if self.fisher_score is not None else None",
                           "None", "fisher_load"),
    "unbound_immediate": (L, "if snapshot is None and calibration is None:",
                          "if snapshot is None:", "fisher_load"),
    "singular_dlr": (L, 'buffers["coef"] <= -1', 'buffers["coef"] < -1', "impossible_factors"),
    "broken_post": (L, 'for name in ("post", "U"):', 'for name in ("U",):', "impossible_factors"),
    "broken_basis": (L, 'for name in ("post", "U"):', 'for name in ("post",):', "impossible_factors"),
    "dependent_factor": (L, "if torch.linalg.matrix_rank(a) != len(a):",
                         "if False:", "impossible_factors"),
    "broken_kron": (L, 'for name in ("matrix", "left", "right"):',
                    'for name in ("matrix",):', "impossible_factors"),
    "premature_exp": (P, "interval = _ppl_interval(baseline, score, error)",
                      "interval = tuple(baseline*math.exp(score+e) for e in (-error,error))", "ppl_range"),
}


if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r10_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
