"""One isolated R8 mutation per child. Require the declared assertion to fail."""
from pathlib import Path

import mutate_r3 as runner

N,S,L,P,Q,B = "_numerics","solvers","layers","predictor","quant","bench_solver_speed"
MUTATIONS = {
    "average_first": (S,"not torch.equal(a[skew], -a.T[skew])","False","inertia_before_rounding"),
    "lose_quantum": (S,"not torch.equal(a[skew], -a.T[skew])",
                     "a[skew].abs().max() > 1e-300","nonrepresentable_center"),
    "clamp_aux": (S,"_root_psd(a)\n    return torch.linalg.eigh","pass\n    return torch.linalg.eigh","auxiliary_inertia"),
    "normalize_first": (S,"_root_psd(a)\n    return torch.linalg.eigh","_root_psd(a/scale)\n    return torch.linalg.eigh","auxiliary_inertia"),
    "skip_wall_inertia": (P,"_psd(t, scale)[0]","torch.linalg.eigvalsh(t/scale)","auxiliary_inertia"),
    "zero_chol": (N,"if not a.any() or not b.any():","if False:","zero_shared"),
    "unchecked_zero": (S,"duality_residual=z.duality_residual)","duality_residual=math.inf)","zero_shared"),
    "certify_zero": (S,"None, zero, None, certified=False","None, zero, None, certified=True","zero_shared"),
    "fixed_floor": (N,"c = _matrix_context(a, b)\n        x, w =","c = _mp()\n        x, w =","spread_precision"),
    "fixed_blocks": (N,"c = _matrix_context(a)\n        try:","c = _mp()\n        try:","spread_precision"),
    "ordinary_transport": (S,"if numeric.weak(a) or numeric.weak(b):","if False:","mixed_projection"),
    "trust_rotation": (S,"if mix and score.duality_residual >","if False and score.duality_residual >","mixed_projection"),
    "numpy_coercion": (N,"or not isinstance(value, Real):","or isinstance(value, (str, bytes)):","bind_scalars"),
    "raw_tol": (S,"tol = numeric.scalar(tol)","pass","bind_scalars"),
    "raw_spectrum": (P,"numeric.scalar(s) for s in numeric.sequence(sigma)","float(s) for s in numeric.sequence(sigma)","spectrum"),
    "raw_alpha": (L,"alpha = scalar(alpha)\n    if (not floating(x_peak)","pass\n    if (not floating(x_peak)","smoothing"),
    "cast_peaks": (P,"not numeric.floating(w_peak) or x_peak.shape","False or x_peak.shape","smoothing"),
    "raw_proxy": (P,"Fraction(numeric.scalar(v)) for v in","Fraction(float(v)) for v in","proxy_scalars"),
    "raw_error": (P,"error = numeric.scalar(error_bound)","error = float(error_bound)","proxy_scalars"),
    "dedup_first": (P,"ranks = numeric.sequence(ranks)","ranks = set(ranks)","planning_scalars"),
    "raw_budget": (P,"max_flops_overhead = numeric.scalar(max_flops_overhead)","pass","planning_scalars"),
    "len_dlr": (S,"min(64, _dimension(Hx))","min(64, len(Hx))","dimensions"),
    "len_lowrank": (S,"n = _dimension(Hx)\n    if not numeric.floating(W)","n = len(Hx)\n    if not numeric.floating(W)","dimensions"),
    "len_predict": (P,"n = _dimension(Hx)","n = len(Hx)","dimensions"),
    "round_funded": (P,"if v[0] == v[k-1] and (2*total/k).denominator == 1:","if False:","gaussian_ceiling"),
    "float_tail": (P,"total, k) + tail","total, k) + float(tail)","gaussian_ceiling"),
    "int_as_double": (P,"if not all(t.is_floating_point() for t in pairs):","if False:","measured_integer"),
    "rounded_delta": (P,"(Fraction(x)-Fraction(y))**2 for x,y in zip(a,b)","Fraction(x-y)**2 for x,y in zip(a,b)","measured_rounding"),
    "broadcast": (Q,"or codes.shape != (*b.shape[:-1], b.size(-1)//8)","or False","wire"),
    "signed_gain": (Q,"not 0 < float(scale) < math.inf","not abs(float(scale)) < math.inf","wire"),
    "wire_bytes": (Q,"or b.dtype != torch.uint8 or codes.dtype != torch.uint8","or False","wire"),
    "nonfinite_step": (Q,"if not step.isfinite().all():","if False:","wire"),
    "stop_restore": (L,"continue  # verify actual postcondition below","break","write_faults"),
    "reuse_after_damage": (L,"if not intact:","if False:","damaged_rollback"),
    "stale_recursive": (L,'meta.pop("assign_to_params_buffers", False)','meta.get("assign_to_params_buffers", False)',"reused_assignment"),
    "trust_mapping": (L,"_metadata(local)\n            private","pass\n            private","reused_assignment"),
    "tagged_tensor": (L,"type(src) not in (torch.Tensor, nn.Parameter)","not isinstance(src, torch.Tensor)","tagged_source"),
    "strided_weights": (L,"op.quantize(t).contiguous()","op.quantize(t)","layout"),
    "hide_slow": (B,"if factor <= 20.:","if factor <= 10.:","speed_policy"),
    "ignore_load": (B,".90 <= cpu/wall <= 1.10","True","speed_policy"),
    "best_sample": (B,"statistics.median(dense[0]/fast[0]","max(dense[0]/fast[0]","speed_policy"),
}

if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r8_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
