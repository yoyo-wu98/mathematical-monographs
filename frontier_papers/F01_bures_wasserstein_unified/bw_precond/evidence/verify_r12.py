#!/usr/bin/env python3
"""CPU-only v3.10.0 replay; do not run the historical paper/benchmark entry point."""
import os
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")

import argparse
import runpy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tomllib
from zipfile import ZipFile

if not __debug__:
    raise RuntimeError("verification requires assertions")
sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
root = here.parent
engine = root/"track_c_engine"
archive = engine/"bw_precond-3.10.0.zip"
wheel = engine/"bw_precond-3.10.0-py3-none-any.whl"
target = here/"engine_certificate_r12.json"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def range_checks(check):
    """Independent dyadic controls; check counts are actual calls, not historical counts."""
    import math
    import torch
    import bw_precond as bw
    from fractions import Fraction as F
    D = torch.float64
    q = math.ulp(0.)
    eye = torch.eye(32,dtype=D)
    h = torch.ones(1,1,dtype=D)
    while len(h)<32:
        h = torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)))
    for shift in (0,1,30,60):
        x = eye*2.**(900-2*shift)
        w = h*(3*2.**(-537+shift))
        expected = 9*32**2*2.**-174
        for lam in (.125,.25,.5,.75,1.):
            for key,sol in (("full",bw.solve_bw_full_lowrank_w(x,w,lam)),
                            ("dlr",bw.solve_bw_dlr(x,W=w,rank=0,lam_w=lam))):
                check("Engine R5 implicit "+key,sol.certified and
                      math.isclose(float(sol.J),expected,rel_tol=2e-12))
    for e in (0,16,64,128):
        a,b,c = eye*2.**-600,eye*(.75*2.**(-474+e)/32**2),2.**(600-e)
        sol = bw.solve_bw_shared(a,[b,b],[c,c])
        check("Engine R5 duplicate",sol.certified and 1<=float(sol.penalty_ratio)<=1+2e-12)
        check("Engine R5 weighted floor",math.isclose(float(sol.gl_bound),1.5*2.**-474,rel_tol=2e-12))
    for b in range(0,721,8):
        proxy = bw.fisher_loss_proxy(147968*2.**-1000,32,2.**b,0,normalization=2.**-b)
        check("Engine R5 Fisher units",proxy["conditional_quadratic"]==2312*2.**-1000)
    for n in (1,3,8,16,32):
        for j in range(1064,1085):
            u = F(2)**-j
            check("Engine R5 Gaussian L",bw.gaussian_rate_distortion([1.]*n,j/2)==float(n*u))
            check("Engine R5 Gaussian D",bw.gaussian_bilinear_converse([1.]*n,j/2)==float(n*u*(2-u)))
    for mode,c in (("max",1.),("rms",bw.NV_RMS_C)):
        for m in (1345,1537,1538,1539,2688,2689,3000,4000,4031,4032,5376,6719,6720):
            x = torch.full((1,16),m*q,dtype=D)
            a = bw.ScaleAudit()
            wire = bw.pack_nvfp4(x,mode,audit=a)
            check("Engine R5 NV "+mode, 2688*int(float(wire.global_scale)/q)>=max(m,round(m*c)))
            check("Engine R5 audit "+mode, a.finish()["groups"]==1 and
                  torch.equal(bw.unpack_nvfp4(wire,D),bw.quantize_nvfp4(x,mode)))
    for b in (0,100):
        a = torch.diag(torch.tensor([16]*32+[1]*32,dtype=D))*2.**-500
        row = bw.predict_layer(a,a,ranks=(),iters=0,fisher_normalization=2.**-b,
                               fisher_noise=dict(alpha_x=2.**b,alpha_w=0.))
        p = bw.design_optimal_plan(dict(A=row),.07,objective="fisher")
        check("Engine R5 plan",p["assignment"]["A"]=="quarot" and p["spent"]==512 and
              p["distortion"]==2312*2.**-1000 and not p["uncertified_selected"])
        p.replay({"A":torch.eye(64,dtype=D)})
    return {"implicit_shifts":[0,1,30,60],"gaussian_twice_rate":[1064,1084],
            "fisher_unit_shifts":[0,720,8],"nv_plateaus_per_mode":13}


def current_release():
    """Only current-release inputs. No archived verifier, reports or live paper."""
    files = [*engine.glob("bw_precond/*.py"), *engine.glob("tests/*.py"),
             engine/"bench_solver_speed.py", engine/"pyproject.toml", engine/"SUMMARY_C_V3.md"]
    assert len(files) == 35 and all(not p.is_symlink() and p.resolve()==p for p in files)
    assert tomllib.loads((engine/"pyproject.toml").read_text())["project"]["version"] == "3.10.0"
    paths = [*files, Path(__file__).resolve()]
    with ZipFile(archive) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert names == sorted(names)
        assert all(v.date_time == (1980,1,1,0,0,0) and v.external_attr >> 16 == 0o100644
                   for v in z.infolist())
        assert len(set(n.casefold() for n in names)) == len(files)
        assert sorted(names) == sorted(str(p.relative_to(engine)) for p in files)
        for p in files:
            assert z.read(str(p.relative_to(engine))) == p.read_bytes()
    paths.append(archive)
    import base64, csv
    with ZipFile(wheel) as z:
        assert len(z.namelist()) == 10
        assert z.testzip() is None and z.namelist() == sorted(set(z.namelist()))
        assert all(v.date_time == (1980,1,1,0,0,0) and v.external_attr >> 16 == 0o100644
                   for v in z.infolist())
        pkg = {str(p.relative_to(engine)):p.read_bytes() for p in engine.glob("bw_precond/*.py")}
        assert {k:z.read(k) for k in z.namelist() if k.startswith("bw_precond/")} == pkg
        meta = "bw_precond-3.10.0.dist-info/"
        assert set(z.namelist()) == set(pkg) | {meta+k for k in ("METADATA","WHEEL","top_level.txt","RECORD")}
        assert "Version: 3.10.0" in z.read(meta+"METADATA").decode().splitlines()
        record = meta+"RECORD"
        rows = list(csv.reader(z.read(record).decode().splitlines()))
        assert sorted(r[0] for r in rows) == z.namelist()
        for name, signature, length in rows:
            if name == record:
                assert not signature and not length
                continue
            data = z.read(name)
            token = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            assert signature == "sha256="+token and len(data) == int(length)
    paths.append(wheel)
    sys.path[:0] = [str(engine), str(engine/"tests")]
    import torch
    import bw_precond as bw
    assert torch.get_num_threads() == 1 and torch.get_default_device().type == "cpu"
    assert bw.__version__ == "3.10.0" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    for p in engine.glob("bw_precond/*.py"):
        key = "bw_precond" if p.stem == "__init__" else "bw_precond."+p.stem
        assert Path(sys.modules[key].__file__).resolve() == p
    print("CPU",sys.executable,torch.__version__,"threads",torch.get_num_threads(),
          "import",bw.__file__,"members",len(files),"ZIP",archive in paths,"wheel",wheel in paths,flush=True)
    return paths


def hashes(paths):
    return {str(p.relative_to(root)):digest(p) for p in paths}


def current_checks():
    import r7_evidence
    assert Path(r7_evidence.__file__).resolve() == engine/"tests"/"r7_evidence.py"
    tests = {}
    def yes(label, cond):
        r7_evidence.record(tests, label, cond, unit="call")
    sweeps = range_checks(yes)
    assert sum(r["count"] for r in tests.values()) == 403
    for rnd, n in (("R6", 28), ("R7", 19), ("R8", 22), ("R9", 13), ("R10", 18), ("R11", 15), ("R12", 15)):
        path = engine/"tests"/f"test_audit_{rnd.lower()}_regressions.py"
        suite = runpy.run_path(str(path))
        assert Path(suite["bw"].__file__).resolve() == engine/"bw_precond"/"__init__.py"
        names = sorted(k for k in suite if k.startswith("test_"))
        assert len(names) == n
        for name in names:
            suite[name]()
            r7_evidence.record(tests, "Engine "+rnd+" "+name[5:], True, unit="function")
    counts = {r:sum(v["count"] for k,v in tests.items() if k.startswith("Engine "+r+" "))
              for r in ("R5","R6","R7","R8","R9","R10","R11","R12")}
    assert all(set(row) == {"kind", "count", "unit"} and row["kind"] == "predicate"
               and row["count"] > 0 for row in tests.values())
    print("current predicates",counts,"groups",len(tests),flush=True)
    return dict(tests=tests,counts=counts,r5_sweeps=sweeps)


def scoped(write):
    paths = current_release()
    bound = hashes(paths)
    if not write:
        expected = json.loads(target.read_bytes())
        pins = expected["sources"].copy()
        assert pins == bound, "source manifest mismatch"
    current = current_checks()
    assert hashes(paths) == bound
    result = dict(status="PASS", version="3.10.0", current=current, sources=bound,
                  scope="CPU engine only. No historical, Arb, full pytest or mutation credit.")
    if write:
        data = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
        if target.is_symlink():
            raise ValueError("refuse symlink")
        target.write_bytes(data)
        assert target.read_bytes() == data
        print(target, target.open().readline().strip(), len(data), digest(target))
    else:
        assert result == expected
    print("PASS", "--write" if write else "--engine-only",
          sum(current["counts"].values()),"checks;",len(bound),"current digests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true",help="issue only the CPU engine certificate; ZIP and wheel required")
    group.add_argument("--engine-only",action="store_true",help="read-only scoped replay (default)")
    scoped(parser.parse_args().write)
