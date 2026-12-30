"""One injected edit per child, one named assertion or missed exception."""
from pathlib import Path
import mutate_r3 as runner

S, P, L, Q = "solvers", "predictor", "layers", "quant"
gate = "_preflight(kind, solution, n, dt, seed, balance)"
price = "_factored_score(sol, *source_roots, g)"
MUTATIONS = {
    "ratio_standard": (P, gate, "if noise is not None or rank != 1: "+gate, "ratio_standard"),
    "ratio_fisher": (P, gate, "if noise is None or rank != 2: "+gate, "ratio_fisher"),
    "reciprocal_standard": (L, "tx, tw = op.transform(eye), transform(eye)",
                            "tx, tw = solution.Tx, solution.Tw", "reciprocal_standard"),
    "reciprocal_fisher": (P, gate, "if noise is None: "+gate, "reciprocal_fisher"),
    "drop_reason": (P, '"delivery preflight: "+str(exc)', '"unavailable"', "ratio_fisher"),
    "exclude_good_rank": (P, gate, 'if rank: raise ValueError("all ranks")', "ratio_standard"),
    "cached_bypass": (P, "                op._preflight()", "                pass", "cached_menu"),
    "diagnostic_bypass": (P, "                op._preflight()",
                          "                if not allow_uncertified: op._preflight()", "cached_menu"),
    "unchecked_option": (P, "        self._preflight()", "        pass", "cached_menu"),
    "unchecked_activation": (L, "_check_factors(buffers, ValueError, str(solver_dtype))",
                             "pass", "core_preflight"),
    "unchecked_weight": (L, "_check_factors(dict(U=op.U, coef=cw), ValueError, solver)",
                         "pass", "core_preflight"),
    "first_tile_only": (L, "range(0, d, 256)", "range(0, 256, 256)", "wide_preflight"),
    "source_fit_swap": (S, "_project(x, w, max(ranks), fit_roots,",
                        "_project(x, w, max(ranks), source_roots if wide else fit_roots,", "distinct_roots"),
    "no_remainder": (S, "d = rest.double()*scale.double().square()",
                     "d = torch.zeros_like(rest)", "narrow_activation"),
    "fit_remainder": (S, price, "_factored_score(sol, (source_roots[0][0], _sketch_root(x)[1]),"
                      " source_roots[1], g)", "narrow_activation"),
    "bound_claim": (S, "not an upper bound", "an upper bound", "formal_residual"),
    "unlabeled_zero": (S, "standalone wide sketch: formal factor residual;",
                       "standalone wide sketch: delivered residual;", "formal_residual"),
    "overwrite_path": ("test_audit_r10_regressions", "PYTHONPATH=path", "PYTHONPATH=str(root)",
                       "subprocess_path"),
    "passive_shared": (S, "if (not numeric.floating(self.aggregate)",
                       "if False and (not numeric.floating(self.aggregate)", "shared_layout"),
    "masked_doc": (Q, "raw, unmasked exponent predicates", "disjoint exponent predicates", "raw_exponents"),
    "mask_zero": (Q, ", e == -127)", ", (e == -127) & (peak != 0))", "raw_exponents"),
}
for rank in (0, 1):
    for side, args in (("activation", "_sketch_root(x), source_roots[1]"),
                       ("weight", "source_roots[0], _sketch_root(w)")):
        wrong = f"_factored_score(sol, {args}, g) if r == {rank} else {price}"
        MUTATIONS[f"cast_{side}_{rank}"] = (S, price, wrong, "narrow_"+side)

if __name__ == "__main__":
    runner.HERE = Path(__file__).resolve()
    runner.SUITE = "tests/test_audit_r12_regressions.py"
    runner.MUTATIONS = MUTATIONS
    raise SystemExit(runner.main())
