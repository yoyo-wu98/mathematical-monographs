"""R5: one fault per isolated interpreter, targeted assertion failures only."""
from pathlib import Path

import mutate_r3 as runner

N, S, Q, P, L = "_numerics", "solvers", "quant", "predictor", "layers"
MUTATIONS = {
    "split_gram": (N, 'y = binary64(Fraction(num,den), "implicit Gram")',
                   'y = float(Fraction(main*dot,den)) + (float(Fraction(ridge,den)) if i==j else 0.)',
                   "implicit_weight[32]"),
    "trust_rounded": (S, "if resolved:\n        return solution", "if True:\n        return solution",
                      "implicit_refusal"),
    "premature_square": (N, "magnitude = sqrt_fraction(square)\n            if square and not magnitude:",
                         "magnitude = math.sqrt(float(square))\n            if False:",
                         "ldl_subnormal_squares"),
    "cancel_in_svd": (N, "f = _exact_fidelity(x, w)\n    else:",
                      "f = Fraction(float(torch.linalg.svdvals(lw.T @ lx).sum()))\n    else:",
                      "cancelling_fidelity"),
    "unweighted_round": (N, "return Fraction(coefficient)*f*f",
                         "return Fraction(coefficient)*Fraction(float(f*f))","sharing_units"),
    "impossible_penalty": (S, "r < 1-2e-11", "False","penalty_guard"),
    "halve_first": (S, "return numeric.midpoint(a)", "return a*.5 + a.T*.5","midpoint"),
    "weak_spectrum": (P, "if eig[0] <= 64*n*torch.finfo(t.dtype).eps*eig[-1]/1e-6:",
                      "if False:", "orthogonal_abstention"),
    "early_trace": (P, "inv = product/k","inv = float(x.trace()*w.trace())/k","trace_range"),
    "shrink_split": (N, "float((1-lam)*v+lam*mean)", "float((1-lam)*v)+float(lam*mean)",
                     "shrink_range"),
    "cs_ratio": (S, "return torch.ldexp(frac.sqrt().sqrt(), e//4)",
                 "return (a.sqrt()/b.sqrt()).sqrt()", "cs_range"),
    "rms_round": (Q, "return y\n\n\ndef _mx_search",
                  "return unit.square().mean(-1, keepdim=True).sqrt()*peak*c\n\n\ndef _mx_search",
                  "rms_lifts"),
    "mx_upper": (Q, "if narrow:", "if False:", "mx_ceiling"),
    "mx_tie": (Q, "for i in ambiguous.flatten().nonzero().flatten().tolist():",
               "for i in ():", "mx_search"),
    "lost_target": (Q, "lost | (raw < -127)", "(raw < -127)", "lost_target"),
    # Reintroduce the original batch-wide decision (including premature
    # FP64 squaring) in place of the R6 local, overlap-aware selector.
    "batch_peak": (Q, "_choose_nv(block, codes, y, steps)",
                   "codes.gather(1, ((y.double()-block)/ref).square().sum(-1).argmin(1, True))",
                   "nv_block_local"),
    "nv_clamp": (Q, "if dynamic and ref > 0 and scale < TINY:",
                 "if False:", "dynamic_coverage[max]"),
    "nv_rms_clamp": (Q, "if dynamic and ref > 0 and scale < TINY:",
                     "if False:", "dynamic_coverage[rms]"),
    "counter_before_mask": (Q, "(code > 0) & (code < 8) & ~low & ~high",
                            "(center > 0) & (center < 8)", "nv_counters"),
    "alias_gain": (L,"tensor_gain = scalar(tensor_gain, positive=True)", "pass", "scalar_policies"),
    "dp_prefix": (P,"frontier = {0: (Fraction(), None)}", "frontier = {0: (0., None)}", "dp_64"),
    "cs_sum": (P, 'cs = sum(scores["cs_diag"] for _, _, scores in items)',
               'cs = sum((scores["cs_diag"] for _, _, scores in items),0.)', "dp_64"),
    "fisher_product": (P,"E*norm*(a+b+a*b)/(2*group_size)",
                       "Fraction(float(E*norm))*(a+b+a*b)/(2*group_size)",
                       "fisher_walsh"),
    "bool_floor": (P,'type(row.get("gl_floor")) not in (float,int)',
                   'not isinstance(row.get("gl_floor"),(float,int))', "menu_validation"),
    "alias_menu": (P,"deepcopy(menu[assignment[name]])","menu[assignment[name]]","snapshot"),
    "stale_plan": (P,'getattr(self,"_seal",None) != _fingerprint(self)', "False","replay_binding"),
    "unbound_solution": (P,"self._binding != self.binding()", "False","substitution_preflight"),
    "copy_order": (L,"src.detach().clone()","src","overlapping_load"),
    "infinite_inverse": (L,"t.dtype != dt or not t.isfinite().all()", "t.dtype != dt",
                         "cast_before_quantizing"),
    "dtype_drift": (L,'probe.dtype != self.dtype or probe.device.type != "cpu"', "False","frozen_dtype"),
    "premature_commit": (L,"op._pending_audit = audit",
                         "op._pending_audit = audit\n        audit.groups += op.audit.groups","external_commit"),
    "round_squares": (P,'return _gaussian_total(sum(squares))',
                      'return sum(s*s for s in v)',"gaussian_lower"),
    "drop_u2": (P,"return count*square*u*(2-u)", "return count*square*u*2","gaussian_lower"),
    "round_tail": (P,"tail = sum(squares[1:])", "tail = sum(Fraction(2.**math.log2(s)) for s in squares[1:])",
                   "gaussian_upper"),
}


if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r5_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
