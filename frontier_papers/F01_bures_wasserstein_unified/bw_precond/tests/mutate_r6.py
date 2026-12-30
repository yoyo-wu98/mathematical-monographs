"""R6 single-fault CPU checks. Use the R3 assertion-only isolation harness."""
from pathlib import Path

import mutate_r3 as runner

N, S, Q, P, L = "_numerics", "solvers", "quant", "predictor", "layers"
MUTATIONS = {
    "round_before_mass": (S, "Fraction(dot, uf*uw**2)",
                          "Fraction(float(Fraction(dot, uf*uw**2)))","fisher_units"),
    "raw_is_normalized": (S, "raw_exact=tuple(map(tuple,raw))",
                          "raw_exact=tuple(map(tuple,h.tolist()))","fisher_units"),
    "skip_trace": (S, "if not 0 < h.trace() < math.inf:", "if False:", "fisher_delivered_trace"),
    "silent_raw_overflow": (S, 'raise ValueError("raw Fisher evidence exceeds output range")',
                            "return None", "fisher_range"),
    "unverified_ceiling": (S, "_root_psd(result)  # entrywise", "pass  # entrywise","shrunk_psd"),
    "unbound_menu": (P, 'if op.calibration_id != row.get("calibration_id"):',
                     "if False:", "foreign_calibration"),
    "aggregate_only": (P, "source = _fingerprint((Hx, Hw))",
                       "source = _fingerprint((Hx, sum(Hw) if isinstance(Hw,list) else Hw))",
                       "foreign_calibration"),
    "late_layout": (P, "op._check_layout(modules[key], **kwargs)", "pass","plan_layout_preflight"),
    "late_extras": (L, "if extras:", "if False:", "load_atomic"),
    "ambient_build": (L, "@_fixed_precision\ndef _prepare(", "def _prepare(", "precision_contract"),
    "ambient_projection": (N, 'with torch.autocast("cpu", enabled=False):',
                           'if True:', "precision_contract"),
    "writable_policy": (L, 'mode = property(lambda self: self._contract["mode"])',
                        'mode = "ocp"', "dispatch_frozen"),
    "round_rate": (P, "and (2*rate).is_integer():", ":", "one_sided_rate"),
    "erase_tail": (P, "level + remaining", "level + float(remaining)", "one_sided_tail"),
    "double_round": (P, "round(scaled) if isinstance(scaled,Fraction)", "round(float(scaled)) if isinstance(scaled,Fraction)", "one_sided_tail"),
    "stop_bisection": (P, "return _midpoint_prefix(v,k,total)", "return loss", "unequal_midpoints"),
    "leak_total_overflow": (P, 'raise ValueError("Gaussian total exceeds FP64")\n    squares =',
                            'raise OverflowError("Gaussian total exceeds FP64")\n    squares =',
                            "gaussian_overflow"),
    "leak_exp": (P, 'raise ValueError("PPL interval exceeds FP64") from exc',
                 "raise", "proxy_overflow"),
    "mse_first": (P, "if peak > 2.**490 or peak < 2.**-490:",
                  "if peak > 2.**490: return float(diff.square().mean())\n    if peak < 2.**-490:",
                  "scaled_mse"),
    "trace_first": (S, "root_w = _trace_root(w)", "root_w = w.trace().sqrt()", "reciprocal_trace"),
    "borrow_eps": (S, "reg_eps = numeric.scalar(reg_eps)", "pass", "frozen_regularization"),
    "boolean_radius": (S, "rho = numeric.scalar(rho)", "pass", "radius_scalar"),
    "wide_trust": (N, "return gram, False", "return gram, True", "large_implicit"),
    "raw_chol_audit": (N, "_mp_chol(c, p)", "c.cholesky(p)", "cholesky_scale"),
    "raw_chol_transport": (N, "la, lb = _mp_chol(c, x), _mp_chol(c, w)",
                           "la, lb = c.cholesky(x), c.cholesky(w)", "cholesky_scale"),
    "raw_chol_floor": (N, "_mp_chol(c, c.matrix(z.tolist()))", "c.cholesky(c.matrix(z.tolist()))",
                       "cholesky_scale"),
    "raw_chol_blocks": (N, "_mp_chol(c, c.matrix(a.tolist()))", "c.cholesky(c.matrix(a.tolist()))",
                        "mp_blocks"),
    "rounded_gain": (Q, "Fraction(float(target[i,0]))*Fraction(tensor_gain) > 2688",
                     "raw[i,0] > 448", "fixed_range"),
    "rms_midpoints_only": (Q, "ties |= (raw-448).abs() <= 5e-15*448", "pass", "rms_range"),
    "last_byte": (Q, "min(choices, key=lambda j:", "min(reversed(choices), key=lambda j:",
                  "nv_exact_ties"),
    "rounded_sse": (Q, "(near.sum(1) > 1)", "(near.sum(1) > 127)", "nv_overlap"),
}


if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r6_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
