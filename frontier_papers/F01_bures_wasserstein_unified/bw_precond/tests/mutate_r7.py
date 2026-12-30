"""Round 7. One edit per fresh process; only a failure at its own oracle counts."""
from pathlib import Path

import mutate_r3 as runner

N, S, L, P, Q = "_numerics", "solvers", "layers", "predictor", "quant"
MUTATIONS = {
    # Codex #2 C1; AG m2. Cross the solve and read contexts independently.
    "ambient_ball": (S, "@_fixed_precision\ndef solve_bw_minimax_ball(",
                     "def solve_bw_minimax_ball(", "ball_witness"),
    "widen_after_bf16": (S, "delivered = tw @ tw.T",
                         "delivered = (tw.bfloat16() @ tw.bfloat16().T).to(out)",
                         "ball_witness"),
    "ambient_metric": (S, "    @_fixed_precision\n    def M(self):",
                       "    def M(self):", "ball_witness"),
    "ambient_dlr": (S, "    @_fixed_precision\n    def _dense(",
                    "    def _dense(", "lazy_duals"),
    "ambient_full": (S, "@_fixed_precision\ndef solve_bw_full(", "def solve_bw_full(",
                     "direct_precision"),
    "ambient_path": (S, "@_fixed_precision\ndef _dlr_family(", "def _dlr_family(",
                     "direct_precision"),
    # Codex #2 C2; Codex #1 M1. Publish too early, trust metadata, or
    # lose the snapshot needed to recover a write that raised after copying.
    "premature_parent": (L, 'state_dict[prefix+"input._pending"] = _Pending(',
                         'next(self.buffers()).copy_(next(iter(buffers.values())))\n        state_dict[prefix+"input._pending"] = _Pending(',
                         "child_metadata"),
    "ignore_child": (L, "_metadata(local_metadata)\n        pending.owner._commit(pending)",
                     "pending.owner._commit(pending)", "child_metadata"),
    "allow_inference": (L, "if not torch.is_inference_mode_enabled() and any(",
                        "if False and any(", "inference_destination"),
    "retain_inference": (L, "with torch.inference_mode(False):", "if True:", "inference_assignment"),
    "drop_rollback": (L, "reversed(writes[:applied])", "()", "rollback_after_late_copy"),
    # Codex #1 M2 and Codex #2 M1: distinct numerator and mass faults.
    "integer_sign": (S, "value = int(v)", "value = float(v)", "fisher_sign"),
    "round_mass": (S, "mass = Fraction(sum(coeff), uf)",
                   "mass = Fraction(float(Fraction(sum(coeff), uf)))", "integer_fisher"),
    # Codex #2 M2.
    "narrow_source": (S, "_root_psd(x)  # validate before narrowing",
                      "_root_psd(x.to(dtype))", "shrink_source"),
    "early_multiplier": (N, "Fraction(float(1-lam)) == 1-lam", "True", "shrink_midpoints"),
    "lost_trace": (N, "if mean > 0 and not out.diagonal().any():", "if False:", "shrink_midpoints"),
    "double_fp32": (N, "return float(round(v/step)*step)",
                    "return float(v)", "shrink_midpoints"),
    # Codex #1 m1/m2/m3 and Codex #2 M3.
    "first_tie": (P, "best = lower\n                break",
                  "best = candidate(tail+squares[0])\n                break", "first_prefix"),
    "rounded_headroom": (P, "return _gaussian_total(level + remaining)",
                         "return _gaussian_total(float(level + remaining))", "l_headroom"),
    "lost_asymmetry": (P, "f = u+v-u*v", "f = u", "bound_asymmetric"),
    "drop_product": (P, "f = u+v-u*v", "f = u+v", "bound_product"),
    "drop_denominator": (P, "return scale*f/(1+(n-1)*f)", "return scale*f", "bound_product"),
    # AG m1/m3.
    "peak_rank": (N, "c.eigsy(corr, eigvals_only=True)", "c.eigsy(h, eigvals_only=True)",
                  "root_congruence"),
    "late_lambda": (S, "lam_x = numeric.scalar(lam_x)", "pass", "scalar_contract"),
    "bool_sequence": (S, "if isinstance(v, bool) or not isinstance(v, Real):",
                      "if isinstance(v, bool): v = int(v)\n        if not isinstance(v, Real):", "scalar_contract"),
    # Codex #2 m1/m2.
    "fake_residual": ("r7_evidence", 'unit=unit, count=0', 'unit=unit, count=0, max_error=0.',
                      "predicate_records"),
    "strict_misses_overflow": (Q, "for k in self.names[1:]", 'for k in self.names[1:] if k != "overflow"',
                               "audit_matrix"),
    "strict_misses_underflow": (Q, "for k in self.names[1:]", 'for k in self.names[1:] if k != "underflow"',
                                "audit_matrix"),
}


if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r7_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
