"""R11: isolated single defects, only directed assertion failures count."""
from pathlib import Path
import mutate_r3 as runner

N,S,L,P,Q = "_numerics","solvers","layers","predictor","quant"
MUTATIONS = {
    "meta_accumulator": (Q,'if dev.type != "cpu":','if False:',"audit_atomic"),
    "phantom_group": (Q,"masks = zero, low, high, bad, subnormal",
                      "self.groups += 1\n        masks = zero, low, high, bad, subnormal","audit_atomic"),
    "untyped_mask": (Q,"t.dtype != torch.bool or t.shape","t.shape","audit_domains"),
    "mask_broadcast": (Q," or t.shape != zero.shape","","audit_domains"),
    "untyped_peak": (Q,"not floating(peak)","not numeric.dense_cpu(peak)","audit_domains"),
    "exponent_broadcast": (Q," or peak.shape != e.shape","","audit_domains"),
    "float_exponent": (Q,"e.dtype not in (torch.int8,", "e.dtype not in (torch.float32, torch.int8,","audit_domains"),
    "signed_peak": (Q,"((peak < 0) & peak.isfinite()).any()","False","audit_domains"),
    "late_add": (Q,"current.copy_(before)","pass","audit_domains"),
    "counter_wrap": (Q,"or self.groups + groups > torch.iinfo(torch.long).max","or False","audit_domains"),
    "code_gate": (Q,"not numeric.dense_cpu(code)","not isinstance(code, torch.Tensor)","layout_routes"),
    "payload_gate": (Q,"not all(numeric.dense_cpu(t) for t in wire)","False","layout_routes"),
    "spectrum_gate": (P,"not numeric.dense_cpu(sigma) or sigma.ndim","sigma.ndim","layout_routes"),
    "output_gate": (P,"not all(numeric.dense_cpu(t) for t in pairs)","False","layout_routes"),
    "passive_score": (S,"if (not numeric.floating(self.x_blocks)","if False and (not numeric.floating(self.x_blocks)",
                      "result_records"),
    "passive_factors": (S,"or any(not numeric.floating(t) for t in vars(self).values()",
                        "or False and any(not numeric.floating(t) for t in vars(self).values()","result_records"),
    "nominal_core": (L,'_positive_core(buffers["U"], buffers["coef"], error)',"pass","load_core"),
    "diagonal_core": (L,"core = (r*c) @ r.T","core = torch.diag(((r*c) @ r.T).diagonal())","core_margin"),
    "no_slack": (L,"core.diagonal().sub_(margin)","pass","core_margin"),
    "premature_cast": (L,"fit_dtype = target","fit_dtype = target\n                Hw = Hw.to(target)","source_gate"),
    "skip_sum": (L,"_sum_rank(Hw, weights, grams, strict=True)","pass","source_gate"),
    "weak_strict": (S,"if strict:\n            raise ValueError(\"strict fit",
                    "if False:\n            raise ValueError(\"strict fit","source_cast"),
    "rounded_source": (S,"numeric.check_spd_sum(agg, inputs)","pass","source_gate"),
    "fit_drift": (L,"fit_dtype = target","fit_dtype = torch.float64","source_gate"),
    "unchecked_tw": (L,"_check_factors(dict(matrix=tw), ValueError, solver)","pass","weight_rank"),
    "unchecked_awl": (L,"left=solution.AwL.to(dt), right=solution.AwR.to(dt)",
                      "left=op.left, right=solution.AwR.to(dt)","weight_rank"),
    "unchecked_awr": (L,"left=solution.AwL.to(dt), right=solution.AwR.to(dt)",
                      "left=solution.AwL.to(dt), right=op.right","weight_rank"),
    "ignore_claim": (L,"not torch.equal(solution.Tx, solution.base_tx @ solution.balancer)","False","balanced_tx"),
    "unchecked_weight_core": (L,"_check_factors(dict(U=op.U, coef=cw), ValueError, solver)","pass","core_margin"),
    "precast_multiplier": (L,"if not (1 + cw > 0).all():",
                           "if not (1 + solution.alpha_w > 0).all():","weight_collapse"),
    "ignore_duality": (L,"dual(tx @ tw.T)","pass","pair_residual"),
    "wide_trust": (L,"if not (residual.abs() <= tol).all():\n                    raise ValueError",
                   "if False:\n                    raise ValueError","wide_pair"),
    "wrong_dense_norm": (S,"entrywise max norm for d <= 2048","Frobenius norm for d <= 2048","norm_and_mp"),
    "wrong_wide_norm": (S,"Frobenius norm of the formal factor residual","entrywise max norm","norm_and_mp"),
    "wrong_mp": (N,"multiprecision direct-sum block separation","spectral edge filtering","norm_and_mp"),
}

if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r11_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
