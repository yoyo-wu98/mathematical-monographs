"""Single-edit R4 regressions, using the R3 isolated assertion-only runner."""
from pathlib import Path

import mutate_r3 as runner

MUTATIONS = {
    "rounded_spd": ("solvers", "numeric.check_spd_sum(agg, inputs)", "pass", "rounded_rank"),
    "fractional_q": ("solvers", "(d*c < numeric.TINY)", "(d*c == 0)", "weighted_underflow[1]"),
    "early_squares": ("_numerics", "if not small.any():", "if True:", "reciprocal_planning[0]"),
    "early_dot": ("_numerics", "if abs(float(value)) < len(x)*TINY:", "if False:", "dot_last_rounding"),
    "ignore_roundtrip": ("_numerics", "error <= 1e-12*lifted", "error >= 0", "lossy_block_refusal"),
    "borrowed_assign": ("layers", "src.detach().clone()", "src", "owned_assignment[True]"),
    "unverified_forward": ("layers", "self._check_weights()\n        return F.linear",
                           "return F.linear", "stale_binding[False]"),
    "unchecked_export": ("layers", "self._check_weights()\n        return dict(self.input.contract",
                         "return dict(self.input.contract", "stale_binding[True]"),
    "nv_byte_only": ("quant", "(step <= 0)", "(code == 0)", "nv_effective_step"),
    "nv_div_zero": ("quant", "torch.where(usable, step, 1.)",
                    "torch.where(k == 0, 1., step)", "nv_effective_step"),
    # The corrected sparse-q RMS rounds to q, not zero. Test that a
    # representable target below E8M0 range is still audited; R5 tests loss.
    "mx_lost_rms": ("quant", "lost | (raw < -127)", "lost", "mx_final_scale[rms]"),
    "mx_raw_only": ("quant", "(e == -127) & (peak > 0)", "(raw == -127) & (peak > 0)",
                    "mx_final_scale[opt_e8m0]"),
    "overflow_wins": ("predictor", "except ValueError:\n            return math.inf",
                      "except ValueError:\n            return 0.", "discarded_prefix"),
    "accept_tiny_score": ("solvers", "floor >= len(xb)*numeric.TINY", "floor > 0", "floor_band"),
    "resolve_tiny_floor": ("predictor", "gl >= numeric.TINY", "gl > 0", "floor_band"),
    "unscaled_root": ("_numerics", "if a.abs().amax() < torch.finfo(a.dtype).tiny:",
                      "if False:", "subnormal_dense_root"),
    "boolean_K": ("predictor", 'type(row.get("K")) is not int', 'not isinstance(row.get("K"), int)',
                  "menu_k"),
    "wrong_length": ("predictor", 'row["K"] != len(op.x_blocks)\n                    or row["K"] != len(op.y_blocks)',
                     "False", "menu_k"),
    "ldl_sign": ("_numerics", "-magnitude if row[i] < 0 else magnitude", "magnitude", "ldl_ratio"),
    "infinite_rd": ("predictor", 'raise ValueError("Gaussian total exceeds FP64") from exc\n\n\ndef gaussian_rate_distortion',
                    "return math.inf\n\n\ndef gaussian_rate_distortion", "rd_range"),
}


if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r4_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
