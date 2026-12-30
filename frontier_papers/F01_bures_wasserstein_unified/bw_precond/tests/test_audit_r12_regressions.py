"""Round 12: score eligibility, delivered maps and uncast sketch energies."""
from dataclasses import replace
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import bw_precond as bw
from bw_precond import layers, predictor as pred, solvers
import test_audit_r10_regressions as r10

S, D = torch.float32, torch.float64


def _case(R, n):
    a, b = torch.eye(n, dtype=S), torch.eye(n, dtype=S)
    if R:
        a[0, 0], b[0, 0] = R**2, R**-2
        a[0, 1] = a[1, 0] = 7/8*R
        b[0, 1] = b[1, 0] = -7/8/R
        w = torch.linalg.cholesky(b.double()).T.float().contiguous()
    else:
        a[0, 0], b[0, 0] = 2.**-20, 2.**20
        a[0, 1] = a[1, 0] = .75/1024
        b[0, 1] = b[1, 0] = -512.
        w = torch.linalg.cholesky(b).T.contiguous()
        assert torch.equal(w.T @ w, b)
    return a, b, w


def _decision(R, n, rank, fisher):
    a, b, w = _case(R, n)
    noise = dict(alpha_x=1/16, alpha_w=1/32) if R else dict(alpha_x=.01, alpha_w=.025)
    row = bw.predict_layer(a, b, ranks=(rank,), iters=0, fisher_noise=noise if fisher else None)
    label = f"bw_dlr({rank})"
    control = R == 64 or n == 64
    budget = .2 if R else .1 if n == 32 else .05
    if control:
        assert label in row["options"] and label not in row["rejected"]
    else:
        assert label not in row["options"] and label not in row["ranking"]
        assert not fisher or label not in row["fisher_proxy"]
        reason = row["rejected"][label]
        assert "paired duality failed at compute precision" in reason["certification_note"]
        assert not reason["certified"] and reason["duality_residual"] <= 2e-5
        # Independently reproduce the operation order, not a dense score GEMM.
        z = bw.solve_bw_dlr(a, b, rank)
        eye = torch.eye(n, dtype=S)
        def rows(scale, c):
            t = eye*scale
            return t + ((t @ z.U)*c) @ z.U.T
        residual = (rows(z.D.reciprocal(), z.alpha_x) @ rows(z.D, z.alpha_w).T-eye).abs().max()
        assert z.certified and z.duality_residual <= 2e-5 < residual
        with pytest.raises(ValueError, match="paired duality"):
            bw.BWLinear(w, kind="bw_dlr", solution=z)
    for diagnostic in (False, True):
        plan = bw.design_optimal_plan({"L": row}, budget, allow_uncertified=diagnostic,
                                      objective="fisher" if fisher else "E_block")
        assert plan["assignment"]["L"] == (label if control else "cs_diag")
        assert not plan["uncertified_selected"] and plan["spent"] <= plan["budget"]
        assert plan["rejected"]["L"] == row["rejected"]
        layer = plan.replay({"L": w})["L"]
        assert layer.input.kind == ("bw_dlr" if control else "cs_diag")
        assert layer.weight.isfinite().all() and layer.input.dtype == S
        if not control:
            assert plan["spent"] == n and plan["distortion"] == plan["cs_distortion"]


def test_ratio_standard():
    for r in (1, 2):
        _decision(4096, 32, r, False)
        _decision(64, 32, r, False)


def test_ratio_fisher():
    for r in (1, 2):
        _decision(4096, 32, r, True)
        _decision(64, 32, r, True)


def test_reciprocal_standard():
    for n in (32, 64):
        _decision(None, n, 1, False)


def test_reciprocal_fisher():
    for n in (32, 64):
        _decision(None, n, 1, True)


def test_cached_menu():
    # Simulate a bound menu from before the preflight, without editing a score.
    a, b, w = _case(4096, 32)
    with patch.object(pred, "_preflight", return_value=None):
        row = bw.predict_layer(a, b, ranks=(1,), iters=0,
                               fisher_noise=dict(alpha_x=1/16, alpha_w=1/32))
    key = "bw_dlr(1)"
    op = row["options"][key]
    assert op.certified
    with pytest.raises(ValueError, match="paired duality"):
        op.validate()
    for objective in ("E_block", "fisher"):
        for allow in (False, True):
            p = bw.design_optimal_plan({"L": row}, .2, objective=objective, allow_uncertified=allow)
            assert p["assignment"]["L"] == "cs_diag"
            assert "paired duality" in p["rejected"]["L"][key]["certification_note"]
            assert p.replay({"L": w})["L"].input.kind == "cs_diag"
    assert row["options"][key] is op and not row["rejected"]


def test_core_preflight():
    i = torch.eye(32, dtype=S)
    sol = bw.solve_bw_dlr(i, i, 1)
    for exponent in (-36, 36):
        bad = replace(sol, U=i[:, :1], eigenvalues=sol.eigenvalues*2.**exponent)
        with pytest.raises(ValueError) as err:
            layers._preflight("bw_dlr", bad, 32, S, 0, False)
        assert "positive DLR core" in str(err.value)


def test_wide_preflight():
    i = torch.eye(2112, dtype=S)
    z = bw.solve_bw_dlr(i, i, 1)
    u = i[:, -1:].clone()
    u[-2, 0] = 2.**-9
    bad = replace(z, U=u, eigenvalues=z.eigenvalues*1e4)
    with pytest.raises(ValueError) as err:
        pred._preflight("bw_dlr", bad, len(i), S, 0, False)
    assert "wide paired duality" in str(err.value)
    op, partner = pred._preflight("bw_dlr", z, len(i), S, 0, False)
    assert torch.equal(op.transform(i[-1:]), i[-1:]) and torch.equal(partner(i[-1:]), i[-1:])


def _price(z, a, b):
    # Contract the original scalar Grams with the public maps. No absolute
    # tolerance: an atol near machine epsilon would accept a zero answer.
    def blocks(t, scalar):
        return (scalar*t.double().square().sum(0)).reshape(-1, 32).sum(1)
    x, y = blocks(z.Tx, a), blocks(z.Tw, b)
    for actual, expected in ((z.x_blocks, x), (z.y_blocks, y), (z.J, x.sum()*y.sum()),
                             (z.E_block, x @ y)):
        assert actual.dtype == D and actual.shape == expected.shape
        assert torch.allclose(actual, expected, rtol=3e-13, atol=0)
    assert z.D.dtype == S and z.randomized
    if len(z.D) > 2048:
        assert not z.certified


def _narrow(weight):
    small = 11*2.**-152
    assert float(torch.tensor(small, dtype=S))/small == 8/11
    i = torch.eye(2112, dtype=D)
    for other in (2.**120, 1.):
        a, b = (other, small) if weight else (small, other)
        x, y = i*a, i*b
        path = bw.solve_bw_dlr_path(x, y, (0, 1), randomized=True, dtype=S, steps=0)
        for r in (0, 1):
            _price(path[r], a, b)
            z = bw.solve_bw_dlr(x, y, rank=r, randomized=True, dtype=S)
            _price(z, a, b)
            assert z.rank == path[r].rank == r


def test_narrow_activation():
    _narrow(False)


def test_narrow_weight():
    _narrow(True)


def test_dense_boundary():
    i = torch.eye(2048, dtype=D)
    a, b = 11*2.**-152, 2.**120
    for z in bw.solve_bw_dlr_path(i*a, i*b, [0, 1], randomized=True, dtype=S, steps=0).values():
        _price(z, a, b)


def test_distinct_roots():
    # Both sides change on narrowing, in opposite relative directions.
    i = torch.eye(2112, dtype=D)
    x, y = (11*2.**-152)*i, (13*2.**-152)*i
    with patch.object(solvers, "_project", wraps=solvers._project) as project, \
         patch.object(solvers, "_factored_score", wraps=solvers._factored_score) as score:
        path = bw.solve_bw_dlr_path(x, y, (0, 1), randomized=True, dtype=S, steps=0)
    for z in path.values():
        _price(z, float(x[0, 0]), float(y[0, 0]))
    assert project.call_count == 1 and score.call_count == 2
    for j, source in enumerate((x, y)):
        fit = project.call_args.args[3][j]
        for call in score.call_args_list:
            original = call.args[j+1]
            for (root, rest), h in ((fit, source.float().double()), (original, source)):
                assert (rest > 0).all() and root.dtype == rest.dtype == D
                assert torch.allclose(root.diagonal().square()+rest, h.diagonal(), rtol=5e-16, atol=0)


def test_formal_residual():
    assert "formal factor residual" in bw.DLR.__doc__
    assert "not an upper bound" in bw.DLR.__doc__
    assert "formal factor residual" in solvers._factored_score.__doc__
    i = torch.eye(2112, dtype=S)
    for a, b in ((i, 3*i), (3*i, i)):
        for z in bw.solve_bw_dlr_path(a, b, (0, 1), randomized=True).values():
            assert not z.certified and z.duality_residual == 0 and (z.D != 1).all()
            assert "formal factor residual" in z.certification_note
            tx, tw = z.Tx[:4], z.Tw[:4]
            assert (tx.double() @ tw.double().T-i[:4, :4]).abs().max() > 0
            assert (tx @ tw.T-i[:4, :4]).abs().max() > 0
    a, b, _ = _case(4096, 2112)
    z = bw.solve_bw_dlr_path(a, b, (1, 2), randomized=True, seed=0)[2]
    observed = (z.Tx[:2].double() @ z.Tw[:2].double().T-i[:2, :2]).abs().max()
    assert 0 < z.duality_residual < observed


def test_subprocess_path():
    root = str(Path(r10.__file__).resolve().parents[1])
    inherited = os.pathsep.join(("wheel target", "dependencies"))
    for old in (inherited, ""):
        with patch.dict(os.environ, PYTHONPATH=old):
            env = r10._quantized_env(Path(root))
            assert env["PYTHONPATH"] == (root+os.pathsep+old if old else root)


def test_shared_layout():
    i = torch.eye(32, dtype=D)
    shared = bw.solve_bw_shared(i, [i])
    assert replace(shared).certified
    assert bw.solve_bw_shared(i, [i*0]).penalty_ratio is None
    for t in r10.invalid():
        for key in ("aggregate", "penalty_ratio", "gl_bound", "solution", "weights"):
            with pytest.raises(ValueError, match="layout"):
                replace(shared, **{key: t})


def test_raw_exponents():
    doc = bw.ScaleAudit.update.__doc__
    assert "unmasked" in doc and "e == -127" in doc and "e < -127" in doc
    audit = bw.ScaleAudit()
    audit.update(torch.tensor([0., 0., float("inf"), float("nan")]),
                 torch.tensor([-127, -128, -127, -128]))
    assert audit.finish(strict=False) == dict(groups=4, zero=2, nonfinite=2, underflow=2,
                                              overflow=0, subnormal_scale=2)
