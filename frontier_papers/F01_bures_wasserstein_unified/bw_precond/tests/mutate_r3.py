"""Kill one source regression at a time, in fresh CPU interpreters, without disk edits."""
from importlib.machinery import SourceFileLoader
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve()
ENGINE = HERE.parents[1]
SUITE = "tests/test_audit_r3_regressions.py"
# id: module, unique source anchor, replacement, regression node
MUTATIONS = {
    "rounded_distance": ("_numerics", "dm = distance(t*t*w for t,w in zip(mv,bv))",
                         "dm = float((m.diagonal()*db.sqrt()-da.sqrt()).norm())",
                         "diagonal_distance"),
    "ignore_metric": ("solvers", "and abs(dm-radius) <= gap and abs(ds-radius) <= gap",
                      "and abs(ds-radius) <= gap", "center_metric_and_stored_separate"),
    "ignore_resolution": ("_numerics", "and uncertainty + max(abs(dm-radius), abs(ds-radius)) < gap)",
                          "and True)", "resolution_budget"),
    "trust_wide": ("_numerics", "if diagonal(a) or weak(a):",
                   "if len(a) > 128 or diagonal(a) or weak(a):", "no_inverted_plan"),
    "rounded_inputs": ("solvers", "original = x, w",
                       "original = x.to(dt).double(), w.to(dt).double()", "original_grams"),
    # R5 also binds the residual into the option bytes. Mutate the
    # independent row-level resolution predicate, not a redundant guard.
    "accept_false_menu": ("predictor", 'row.get("gl_floor_resolved") is not True',
                          "False", "menu_mutations"),
    "erase_ridge": ("_numerics", "if sum(c*Fraction(v[j]) for c,v in pieces) != Fraction(row[j]):",
                    "if False:", "lost_ridge"),
    "clamp_negative": ("_numerics", "if pivot < 0 or (not pivot and any(row[j+1:])):",
                       "pivot = max(0, pivot)\n        if not pivot and any(row[j+1:]):",
                       "rank_disposition[130]"),
    "retain_constructor": ("layers", "counts.add_(counts.new_tensor(snapshot[1:])-counts.new_tensor(old[1:]))",
                           "pass", "weight_verdict"),
    "unbound_weights": ("layers", "if digest != self._weight_digest(snapshot, buffers):",
                        "if False:", "checkpoint_mutations"),
    "mx_mask": ("quant", "invalid | (raw > 127) | overflow", "(raw > 127) | overflow",
                "rms_target[False]"),
    "nv_mask": ("quant", "overflow = invalid | ~torch.isfinite(result).all(1, True)",
                "overflow = ~torch.isfinite(result).all(1, True)", "rms_target[True]"),
    "early_rounding": ("predictor", "return math.ldexp(math.fsum(c*2.**(v-shift) for v,c in terms), shift)",
                       "return math.fsum(c*2.**v for v,c in terms)", "subnormal_totals"),
}


def run_mutant(name):
    import pytest
    module, old, new, node = MUTATIONS[name]
    support = module in ("r7_evidence", "test_audit_r10_regressions")
    path = ENGINE/("tests" if support else "bw_precond")/(module+".py")
    if module == "bench_solver_speed":
        path = ENGINE/(module+".py")
    target = module if support or module == "bench_solver_speed" else "bw_precond."+module
    src = path.read_text()
    if src.count(old) != 1:
        raise RuntimeError("stale mutation anchor: "+name)
    code = compile(src.replace(old,new),str(path),"exec")
    original = SourceFileLoader.get_code
    hits = []
    def inject(loader, fullname):
        if fullname == target:
            hits.append(fullname)
            return code
        return original(loader,fullname)
    sys.path.insert(0,str(ENGINE))
    SourceFileLoader.get_code = inject
    try:
        # Load a mutated test helper before pytest can bypass the loader
        # through assertion rewriting. Keep the one-hit check below.
        if support and module.startswith("test_"):
            __import__(target)
        result = pytest.main(["-q","-p","no:cacheprovider","--tb=short","-x",
                              SUITE+"::test_"+node])
    finally:
        SourceFileLoader.get_code = original
    if len(hits) != 1:
        raise RuntimeError("mutation was not loaded exactly once")
    return result


def main():
    if len(sys.argv)>1:
        return run_mutant(sys.argv[1])
    env = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    killed = 0
    for name in MUTATIONS:
        cmd = [sys.executable, "-B", str(HERE), name]
        p = subprocess.run(cmd,cwd=ENGINE,env=env,capture_output=True,text=True)
        print(cmd,"exit",p.returncode,"stdout:",p.stdout,"stderr:",p.stderr,flush=True)
        # A collection failure, import error or crash is not a killed mutant.
        killed += (p.returncode == 1 and "1 failed" in p.stdout and
                   "FAILED "+SUITE+"::test_"+MUTATIONS[name][3] in p.stdout and
                   any(reason in p.stdout for reason in
                       ("E   assert","E   AssertionError: assert","Failed: DID NOT RAISE")))
    print("killed",killed,"of",len(MUTATIONS))
    return int(killed != len(MUTATIONS))


if __name__ == "__main__":
    sys.exit(main())
