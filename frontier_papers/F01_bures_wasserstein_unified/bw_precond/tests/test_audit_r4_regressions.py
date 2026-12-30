"""Round 4: independent binary witnesses. No device discovery or external data."""
from fractions import Fraction as F
import io
import math

import pytest
import torch

import bw_precond as bw
from bw_precond import _numerics

D = torch.float64
Q = 2.**-1074


def eye(n):
    return torch.eye(n, dtype=D, device="cpu")


def tensor(rows):
    return torch.tensor(rows, dtype=D, device="cpu")


def test_rounded_rank():
    for v, c in ((5, .1), (3, .3), (7, .7)):
        h = tensor([[1, v], [v, v*v]])
        a = c*h
        assert F(float(a[0,0]))*F(float(a[1,1])) > F(float(a[0,1]))**2
        assert not (h @ tensor([v, -1])).any()
        for x in (a, eye(2)):
            with pytest.raises(ValueError, match="aggregate"):
                bw.solve_bw_shared(x, [h], [c])
        # Same nullspace with two outputs; no single-output shortcut.
        with pytest.raises(ValueError, match="aggregate"):
            bw.solve_bw_shared(a, [h, h], [c/2, c/2])
    assert bw.solve_bw_shared(eye(2), [h], [.5]).infimum_only
    assert bw.solve_bw_shared(eye(2), [h, eye(2)], [.1, 1.]).certified


@pytest.mark.parametrize("n", [1, 33, 160])
def test_weighted_underflow(n):
    a, h = eye(n)*2.**900, eye(n)*2.**-600
    for coeff in (.625, .75, 1.5):
        c = coeff*2.**-474
        assert F(c)*F(2.**-600) == F(coeff)*F(Q)
        for count in (2, 1):
            with pytest.raises(ValueError, match="underflow"):
                bw.solve_bw_shared(a, [h]*count, [c]*count)
    # Same physical objective after an exact change of units.
    sol = bw.solve_bw_shared(a*2.**-64, [h*2.**64], [.75*2.**-474])
    assert sol.certified and float(sol.penalty_ratio) == pytest.approx(1.)
    assert float(sol.gl_bound)/(.75*n*n*2.**-174) == pytest.approx(1., rel=2e-12)


@pytest.mark.parametrize("iters", [0, 5])
def test_reciprocal_planning(iters):
    unit = 2.**-861
    for shift in (0, 64):
        u, v = Q*2.**shift, 2.**(200-shift)
        a = torch.diag(tensor([240*u]*128+[368*u]*128))
        b = torch.diag(tensor([4*v]*128+[v]*128))
        row = bw.predict_layer(a, b, ranks=(), iters=iters, seed=47)
        plan = bw.design_optimal_plan({"r": row}, .02)
        assert row["gl_floor_resolved"] and not plan["uncertified_selected"]
        assert plan["assignment"]["r"] == "identity"
        assert plan["distortion"]/unit == 664 and plan["budget"] == 2621
        rot, ident = (row["options"][k] for k in ("quarot", "identity"))
        r = rot.replay(eye(256)).input.transform(eye(256))
        assert (r.abs() == 1/16).all() and torch.equal(r @ r.T, eye(256))
        for op, x, y, cost in ((ident, [240*32]*4+[368*32]*4, [128]*4+[32]*4, 664),
                               (rot, [304*32]*8, [80]*8, 760)):
            assert op.certified
            assert torch.allclose(op.x_blocks/u, tensor(x), atol=0., rtol=1e-13)
            assert torch.allclose(op.y_blocks/v, tensor(y), atol=0., rtol=1e-13)
            assert op.E_block/unit == pytest.approx(cost, rel=1e-13)
            assert op.J/unit == pytest.approx(760*8, rel=1e-13)


def test_dot_last_rounding():
    a = eye(512)*(3*2.**-544)
    assert F(float(a[0,0]))**2*512*32 == 9*F(Q)
    for p in (bw.solve_bw_full(a, a), bw.solve_bw_minimax_ball(a, a, 0.)):
        assert torch.equal(p.Tx, eye(512)) and torch.equal(p.Tw, eye(512))
        assert float(p.E_block) == 9*Q and float(p.J) == 144*Q
        assert not p.certified


def test_lossy_block_refusal():
    # A normal final product cannot rescue a lossy subnormal block trace.
    t = eye(2)*.75
    e, ok = _numerics.positive_blocks(eye(2)*Q, eye(2)*math.sqrt(Q), t, 1)
    assert e.tolist() == [Q, Q] and not ok


def layer(group, failed=False):
    w = tensor([[2688.]*16, [1e-6]*16]) if failed else torch.ones(2, 16, dtype=D)
    kw = dict(quantizer="nvfp4", audit_policy="deferred")
    if not group:
        return bw.BWLinear(w, **kw)
    heads = [torch.nn.Linear(16, 2, bias=False, dtype=D) for _ in range(2)]
    with torch.no_grad():
        heads[0].weight.fill_(1.)
        heads[1].weight.copy_(w)
    return bw.BWSharedInputGroup(heads, **kw)


def saved(mod):
    stream = io.BytesIO()
    torch.save(mod.state_dict(), stream)
    stream.seek(0)
    return torch.load(stream, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("group", [False, True])
def test_owned_assignment(group):
    key = "weight_1" if group else "weight"
    clean, failed = saved(layer(group)), saved(layer(group, True))
    a, b, c = (layer(group) for _ in range(3))
    a.load_state_dict(clean, assign=True)
    b.load_state_dict(clean, assign=True, strict=False)
    assert len({w.data_ptr() for w in (getattr(a, key), getattr(b, key), clean[key])}) == 3
    a.load_state_dict(failed)
    for m in (a, b):
        m(torch.ones(1, 16, dtype=D))
    with pytest.raises(ArithmeticError):
        a.input.audit.finish()
    assert torch.equal(getattr(b, key), clean[key])
    b.input.audit.finish()
    c.load_state_dict(saved(b))
    assert torch.equal(getattr(c, key), clean[key])
    c.input.audit.finish()
    c.load_state_dict(saved(a))
    assert torch.equal(getattr(c, key), failed[key])
    with pytest.raises(ArithmeticError):
        c.input.audit.finish()


@pytest.mark.parametrize("group", [False, True])
def test_stale_binding(group):
    a = layer(group)
    w = getattr(a, "weight_1" if group else "weight")
    w[0,0] += 1.
    with pytest.raises(RuntimeError, match="changed"):
        a(torch.ones(1, 16, dtype=D))
    with pytest.raises(RuntimeError, match="changed"):
        saved(a)


def check_audits(audits, key):
    reports = [a.finish(strict=False) for a in audits]
    assert all(r == reports[0] for r in reports)
    assert reports[0][key] == 1 and reports[0]["zero"] == 0
    for a in audits:
        with pytest.raises(ArithmeticError):
            a.finish()


def test_nv_effective_step(monkeypatch):
    from bw_precond import quant
    lanes = quant._lanes
    def checked(x, step):
        assert (step > 0).all() and step.isfinite().all()
        return lanes(x, step)
    monkeypatch.setattr(quant, "_lanes", checked)
    for n in (1, 2, 3, 4):
        x = tensor([[2688*Q]*16, [n*Q]*16])
        a, b = bw.ScaleAudit(), bw.ScaleAudit()
        wire = bw.pack_nvfp4(x, audit=a)
        y = bw.quantize_nvfp4(x, audit=b)
        assert wire.scales[1] > 0 and float(wire.global_scale) == Q
        assert torch.equal(bw.unpack_nvfp4(wire, D), y)
        m = bw.BWLinear(x, quantizer="nvfp4", audit_policy="deferred")
        assert torch.equal(y, m.weight)
        if n < 4:
            assert not y[1].any()
            check_audits((a, b, m.input.audit), "underflow")
        else:
            assert torch.equal(y, x)
            for audit in (a, b, m.input.audit):
                audit.finish()


@pytest.mark.parametrize("mode", ["rms", "opt_e8m0"])
def test_mx_final_scale(mode):
    if mode == "rms":
        x = torch.zeros(1, 32, dtype=D)
        x[0,0] = Q
        key = "underflow"
    else:
        x = torch.full((1, 32), .25*2.**-126, dtype=torch.float32)
        x[0,0] = 4*2.**-126
        key = "subnormal_scale"
    a, b = bw.ScaleAudit(), bw.ScaleAudit()
    p = bw.pack_mxfp4_with_scale(x, mode, audit=a)
    y = bw.quantize_mxfp4(x, mode, audit=b)
    m = bw.BWLinear(x, mode=mode, audit_policy="deferred")
    assert int(p[0,0,0]) == 0 and torch.equal(y, m.weight)
    check_audits((a, b, m.input.audit), key)


def test_discarded_prefix():
    for values in ([1e154, 1e154, 9.9e153], [2.**511]*8+[2.**510]):
        ref = 256*bw.gaussian_bilinear_converse([s/16 for s in values], 4.)
        result = bw.gaussian_bilinear_converse(values, 4.)
        assert math.isfinite(result) and result > 0
        assert abs(result/ref-1) < 1e-12
        u = F(1, 256)
        assert F(result) < sum(F(s)**2 for s in values)*u*(2-u)
    with pytest.raises(ValueError):
        bw.gaussian_bilinear_converse([1e154]*3, 0.)


def test_floor_band():
    a = eye(2)*1e-162
    for z in (bw.solve_bw_full(a, a), bw.solve_bw_minimax_ball(a, a, 0)):
        assert z.gl_floor == Q and not z.certified
    a, b = [1.56e-162*tensor([[1, t], [t, 1]]) for t in (.5, -.5)]
    for z in (bw.solve_bw_dlr(a, b, 2), bw.solve_bw_dkron(a, b, 1, 2, mix=False)):
        assert not z.certified
    for n, fmt in ((16, "nvfp4"), (64, "mxfp4")):
        a, b = [1.65e-162*torch.kron(eye(n//2), tensor([[1,t],[t,1]])) for t in (.06,-.06)]
        row = bw.predict_layer(a, b, quantizer=fmt, ranks=())
        assert not row["gl_floor_resolved"]
        assert not any(op.certified for op in row["options"].values())
        with pytest.raises(ValueError):
            bw.design_optimal_plan({"x": row}, 4.)
    assert bw.solve_bw_full(eye(2)*1e-153, eye(2)*1e-153).certified


def test_subnormal_dense_root():
    a = 1e-318*tensor([[1, .5], [.5, 1]])
    b = 1e307*tensor([[1, -.5], [-.5, 1]])
    root = _numerics.root(a)*2.**511
    assert torch.allclose(root @ root.T, a*2.**1022, rtol=1e-13, atol=0.)
    ref = bw.solve_bw_dlr(a*2.**64, b*2.**-64, 2)
    z = bw.solve_bw_dlr(a, b, 2)
    assert abs(float(z.J/ref.J)-1) < 2e-10


def test_menu_k():
    for n in (64, 32):
        row = bw.predict_layer(eye(n), eye(n), ranks=())
        # A smaller K weakens the floor test; a larger K might fail it
        # by coincidence even if the length check were entirely absent.
        for k in (3-n//32, 0, True, math.nan, 1., 3, -1, None):
            with pytest.raises(ValueError):
                bw.design_optimal_plan({"x": dict(row, K=k)}, 4.)
        with pytest.raises(ValueError):
            bw.design_optimal_plan({"x": dict(row, gl_floor=Q)}, 4.)
        assert not bw.design_optimal_plan({"x": row}, 4.)["uncertified_selected"]


def test_ldl_ratio():
    for sign in (-1, 1):
        off = sign*2.**-25
        h = tensor([[2.**-1070, off], [off, 2.**1020]])
        root = _numerics._singular_root(h)
        assert torch.equal(root, tensor([[2.**-535, 0], [sign*2.**510, 0]]))
        assert torch.equal(root @ root.T, h)


def test_rd_range():
    with pytest.raises(ValueError, match="FP64"):
        bw.gaussian_rate_distortion([1e200], 0.)
    assert bw.gaussian_rate_distortion([2.**700], 600.) == 2.**200
