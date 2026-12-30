"""Round 7. CPU-only black-box witnesses, exact boundary oracles and controls."""
import copy
from fractions import Fraction as F
from itertools import product
import math
import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond import _numerics as num
from r7_evidence import record

D, S = torch.float64, torch.float32
Q = math.ulp(0.)
FLAGS = (False, True)


def ac(enabled, dtype=torch.bfloat16):
    return torch.autocast("cpu", enabled=enabled, dtype=dtype)


def test_ball_witness():
    for rho, build, read in product((0., 1.), FLAGS, FLAGS):
        center = 2**21-int(rho)
        a = torch.tensor([[center**2]], dtype=D if rho else S)
        w = torch.tensor([[2**40]], dtype=a.dtype)
        with ac(build):
            try:
                p = bw.solve_bw_minimax_ball(a, w, rho, dtype=S)
            except ArithmeticError:
                p = None
        assert p is not None
        with ac(read):
            m, tx, tw, stored = p.M, p.Tx, p.Tw, p.adverse_covariance
        assert m.dtype == tx.dtype == tw.dtype == S
        assert torch.equal(m, tw @ tw.T)
        # Scalar BW distance: both square roots here are exact dyadics.
        dm = abs(F(float(m))*2**20-center)
        root = math.sqrt(float(stored))
        assert F(root)**2 == F(float(stored))
        ds = abs(F(root)-center)
        assert dm == p.metric_distance == (.875 if rho else .125)
        assert ds == p.stored_distance == (.875 if rho else 0.)
        assert abs(F(float(tx))*F(float(tw))-1) == p.duality_residual
        assert abs(dm-rho) > 2e-5*(1+rho) and not p.certified
        with ac(build):
            good = bw.solve_bw_minimax_ball(w, w, rho, dtype=D)
        with ac(read):
            gm = float(good.M)
        assert good.certified and good.metric_distance == good.stored_distance == rho
        assert abs(gm*2**20-2**20) == rho


def grams():
    g = torch.Generator(device="cpu").manual_seed(911)
    def gram():
        a = torch.randn(32, 32, generator=g, dtype=S)
        return torch.eye(32, dtype=S)+a@a.T/32
    return gram(), gram()


def test_lazy_duals():
    x, w = grams()
    ref = bw.solve_bw_dlr(x, w, rank=8)
    for build, read in product(FLAGS, repeat=2):
        with ac(build):
            p = bw.solve_bw_dlr(x, w, rank=8)
        with ac(read):
            tx, tw = p.Tx, p.Tw
        assert torch.equal(tx, ref.Tx) and torch.equal(tw, ref.Tw)
        dual = (tx.double()@tw.double().T-torch.eye(32, dtype=D)).abs().max()
        assert p.certified and float(dual) == p.duality_residual < 2e-5


def test_direct_precision():
    x, w = grams()
    for solve in (lambda: bw.solve_bw_full(x, w),
                  lambda: bw.solve_bw_full(x, w, balance_blocks=True),
                  lambda: bw.solve_bw_shared(x, [w, x]).solution,
                  lambda: bw.solve_bw_full_lowrank_w(x, w),
                  lambda: bw.solve_bw_dlr_path(x, w, [2, 8], randomized=True)[8],
                  lambda: bw.solve_bw_dkron(x, w, 4, 8, iters=1)):
        ref = solve()
        for dtype in (torch.bfloat16, torch.float16):
            with ac(True, dtype):
                try:
                    p = solve()
                except (RuntimeError, ArithmeticError, ValueError):
                    p = None
                assert p is not None
                for key in ("Tx", "Tw", "M", "M_L", "M_R", "x_blocks", "y_blocks"):
                    if hasattr(ref, key):
                        with ac(False):
                            expected = getattr(ref, key)
                        assert torch.equal(getattr(p, key), expected)
                assert p.certified == ref.certified and p.duality_residual == ref.duality_residual
                if isinstance(p, bw.BWFull):
                    assert p.diagnostics == ref.diagnostics


def layer(many, nested, src=False, *, mx=False, audit=None):
    d = 32 if mx else 16
    dt = S if mx else D
    weight = torch.full((2,d), (4. if mx else 1.) if src else 1., dtype=dt)
    if not src and not mx:
        weight[0].fill_(2688.)
        weight[1].fill_(1e-6)
    kw = dict(kind="cs_diag", solution=torch.full((d,), 2. if src else 1., dtype=dt),
              quantizer="mxfp4" if mx else "nvfp4", audit_policy="deferred", audit=audit)
    if many:
        heads = [nn.Linear(d, 2, bias=False, dtype=dt) for _ in range(2)]
        with torch.no_grad():
            for h in heads:
                h.weight.copy_(weight)
        m = bw.BWSharedInputGroup(heads, **kw)
    else:
        m = bw.BWLinear(weight, **kw)
    return (nn.Sequential(m) if nested else m), m


@torch.inference_mode()
def probe(m):
    y = m(torch.ones(1, m.input.contract["d"], dtype=m.input.dtype))
    return torch.cat(y, 0) if isinstance(y, tuple) else y


def reject(dst, m, src, many, nested, assign, strict, *, bad=None, mx=False):
    x = probe(m)
    state = copy.deepcopy(dst.state_dict())
    sd = src.state_dict()
    if bad is not None:
        sd._metadata["0.input" if nested else "input"] = bad[0]
    def identities():
        return [(id(t), t.data_ptr()) for t in (*dst.buffers(), m.input.audit.counts)]
    ids = identities()
    history = m.input.audit.finish(strict=False)
    with pytest.raises((TypeError, RuntimeError, AttributeError)):
        dst.load_state_dict(sd, strict=strict, assign=assign)
    assert history == m.input.audit.finish(strict=False)
    assert identities() == ids
    assert all(torch.equal(t, state[name]) for name,t in dst.named_buffers())
    exported = dst.state_dict()
    assert exported.keys() == state.keys() and exported._metadata == state._metadata
    for key, old in state.items():
        if isinstance(old, dict):
            assert exported[key] == old
        else:
            assert torch.equal(exported[key].contiguous().view(torch.uint8),
                               old.contiguous().view(torch.uint8))
    restored, fresh = layer(many, nested, mx=mx)
    restored.load_state_dict(exported)
    assert torch.equal(x, probe(m)) and torch.equal(x, probe(fresh))
    if mx:
        assert torch.all(x == 32)


def test_child_metadata():
    for many, nested, assign, strict in product(FLAGS, repeat=4):
        dst, m = layer(many, nested, mx=True)
        src, other = layer(many, nested, True, mx=True)
        assert torch.all(probe(other) == 128)
        for bad in (None, {"version": False}, {"version": "bad"}):
            reject(dst, m, src, many, nested, assign, strict, bad=(bad,), mx=True)


def test_inference_destination():
    for many, nested, assign, strict in product(FLAGS, repeat=4):
        with torch.inference_mode():
            dst, m = layer(many, nested)
        src, _ = layer(many, nested, True)
        reject(dst, m, src, many, nested, assign, strict)
        assert m.input.audit.finish(strict=False)["underflow"] == 1+int(many)
        # Isolate the shared counter destination from ordinary buffers.
        dst, m = layer(many, nested)
        with torch.inference_mode():
            m.input.audit.counts = m.input.audit.counts.clone()
        reject(dst, m, src, many, nested, assign, strict)


def test_inference_assignment():
    for many, nested in product(FLAGS, repeat=2):
        audit = bw.ScaleAudit()
        _, sibling = layer(False, False, audit=audit)
        dst, m = layer(many, nested, audit=audit)
        same, _ = layer(many, nested)
        src, other = layer(many, nested, True)
        with torch.inference_mode():
            dst.load_state_dict(same.state_dict(), assign=True)
        assert all(not torch.is_inference(t) for t in m.buffers())
        assert torch.equal(probe(m)[0], torch.tensor([43008., 0.], dtype=D))
        assert audit.finish(strict=False)["underflow"] == 2+int(many)
        ids = [id(t) for t in dst.buffers()]
        groups = audit.groups
        for _ in range(2):
            dst.load_state_dict(src.state_dict(), strict=True, assign=False)
            assert [id(t) for t in dst.buffers()] == ids
            assert audit.groups == groups and audit.finish(strict=False)["underflow"] == 1
        assert torch.equal(probe(m), probe(other)) and sibling.input.audit is audit


def test_rollback_after_late_copy():
    # Synthetic write failure AFTER the counter copy, not just before entry.
    for assign in FLAGS:
        dst, m = layer(True, True)
        src, _ = layer(True, True, True)
        real = torch.Tensor.copy_
        hit = []
        def fail(t, value, *args, **kw):
            ret = real(t, value, *args, **kw)
            if t is m.input.audit.counts and not hit:
                hit.append(True)
                raise RuntimeError("late write")
            return ret
        with patch.object(torch.Tensor, "copy_", fail):
            reject(dst, m, src, True, True, assign, True)
        assert hit == [True]


def test_integer_fisher():
    for n, dtype, tensor, norm in product((2**53-1, 2**53, 2**60), (D,S), FLAGS, FLAGS):
        for a, b in ((n+1,n), (n,n+1)):
            rows = [[1.,1.], [1.,-1.]]
            f = [a,b]
            for lam in (0., .125):
                coeff = torch.tensor(f, dtype=torch.int64) if tensor else f
                w = torch.tensor(rows, dtype=dtype)
                h, info = bw.compute_fisher_weight_gram(w, coeff, lam, normalize=norm, return_info=True)
                mass = sum(f) if norm else 1
                assert info["normalization_exact"] == mass
                assert info["normalization"] == float(mass)
                assert info["raw_exact"] == ((a+b,a-b),(a-b,a+b))
                assert info["ridge_bias_exact"][0][1] == -F(lam)*(a-b)
                value = (1-F(lam))*(a-b)/mass
                assert h[0,1].item() == torch.tensor(float(value),dtype=dtype).item()


def test_fisher_sign():
    for dt, norm, tensor in product((D,S), FLAGS, FLAGS):
        w = torch.tensor([[1.,1.],[1.,-1.],[1.,-.5]],dtype=dt)
        f = [2**53+1,2**53,1]
        h, meta = bw.compute_fisher_weight_gram(w, torch.tensor(f) if tensor else f,
                                               0., normalize=norm, return_info=True)
        assert meta["raw_exact"][0][1] == F(1,2)
        assert h[0,1].item() == torch.tensor(float(F(1,2)/((2**54+2) if norm else 1)),dtype=dt).item()


def test_shrink_source():
    h = torch.tensor([[1.,1.],[1.,1.-2.**-30]], dtype=D)
    for lam, dt in product((0.,.05,1.), (D,S)):
        with pytest.raises(ValueError):
            bw.solve_bw_minimax_shrink(h, lam, dtype=dt)


def test_shrink_midpoints():
    for dt, q in ((D,Q), (S,2.**-149)):
        x = torch.tensor([[2.,1.],[1.,2.]],dtype=dt)*q
        for lam in (math.nextafter(.5,0.),.5,math.nextafter(.5,1.)):
            y = bw.solve_bw_minimax_shrink(x, lam)
            assert y[0,1].item() == y[1,0].item() == round(1-F(lam))*q
            assert torch.equal(y.diagonal(), x.diagonal())
        with pytest.raises(ValueError):
            bw.solve_bw_minimax_shrink(torch.diag(torch.tensor([q,0.],dtype=dt)), 1.)
    # A real FP32 midpoint plus a positive term smaller than a binary64 ulp.
    x = torch.diag(torch.tensor([1.,1.+2.**-22+2.**-51],dtype=D))
    assert bw.solve_bw_minimax_shrink(x,.5,dtype=S)[0,0] == 1.+2.**-23
    assert not bw.solve_bw_minimax_shrink(torch.zeros_like(x),1.).any()


def test_root_congruence():
    for rows in ([[1e-35,.5],[.5,1e35]], [[1e-100,1e-100],[1e-100,1.]],
                 [[2.**-500,.5],[.5,2.**500]], [[2.**-900,.5],[.5,2.**900]]):
        x = torch.tensor(rows, dtype=D)
        for psd in FLAGS:
            try:
                l = num.root(x, psd=psd)
            except ValueError:
                l = None
            assert l is not None and torch.all(l.diagonal() > 0)
            assert ((l@l.T-x).abs() <= x.abs()*1e-14).all()
            with pytest.raises(ValueError):
                num.root(torch.tensor([[rows[0][0],2.],[2.,rows[1][1]]],dtype=D),psd=psd)
    w = torch.tensor([[2.**100,2.**-100],[0.,2.**-100]],dtype=D)
    assert torch.equal(bw.compute_fisher_weight_gram(w,[1,1],0.), w.T@w/2)


def test_scalar_contract():
    x = torch.eye(2, dtype=D)
    for bad in (torch.tensor([.1,.2]), "0.2", True):
        try:
            bw.solve_bw_minimax_shrink(x, bad)
        except (ValueError, RuntimeError, TypeError) as exc:
            assert isinstance(exc, ValueError)
        else:
            assert False
    for weights in ([True,True], [False,1.], torch.tensor([True,True]), [1,torch.tensor(True)]):
        with pytest.raises(ValueError):
            bw.compute_fisher_weight_gram(x, weights)
        with pytest.raises(ValueError):
            bw.solve_bw_shared(x, [x,x], weights)


def test_first_prefix():
    for a in (1,3,5,7,9):
        v = [a*2.**-537,2.**-538,2.**-538]
        assert bw.gaussian_bilinear_converse(v,0.) == (a*a+1)*Q
        for j in (40,100,146,160,180,200,240,400,1022,1074):
            r = 2.**-j
            # Exactly one funded lane. Positive gain breaks the upper tie;
            # u >= 1-6r keeps us strictly above the preceding midpoint.
            assert (a*a+F(1,2))*(1-6*F(r)) > a*a-F(1,2)
            assert bw.gaussian_bilinear_converse(v,r) == a*a*Q


def test_l_headroom():
    for d in (0.,Q,1.,2.**300,2.**400,2.**490):
        v = [2.**512,2.**511]+[a*2.**485 for a in (67108863,11584,165,38)]+[d,0.]
        assert F(2)**1023+sum(F(y)**2 for y in v[1:]) == F(sys.float_info.max)+F(d)**2
        if d:
            with pytest.raises(ValueError):
                bw.gaussian_rate_distortion(v,1/16)
        else:
            assert bw.gaussian_rate_distortion(v,1/16) == sys.float_info.max
    value = F(94906267)**2/2 + F(2)**-1200
    assert bw.gaussian_rate_distortion([94906267.,2.**-600],.25) == float(value)


def test_bound_product():
    for a, b in ((537.,537.5),(537.5,537.),(537.5,720.),(720.,537.5)):
        u, v = F(2)**(-int(2*a)), F(2)**(-int(2*b))
        assert bw.gaussian_spectrum_free_bound([1.],a,b) == float(u+v-u*v) == Q
    # The second control requires the multi-lane denominator.
    u = F(2)**-1075
    f = u+u-u*u
    assert bw.gaussian_spectrum_free_bound([1.,2.],268.75) == float(9*f/(1+f))
    assert bw.gaussian_spectrum_free_bound([1.,1.],.5) == float(F(28,23))


def test_bound_asymmetric():
    for m, r in product((1,3,5,7,9,31,101),(538.,600.,680.,702.,705.,800.,1000.,2048.)):
        u, v = F(2)**-1075, F(2)**(-int(2*r))
        for a, b in ((537.5,r),(r,537.5)):
            assert bw.gaussian_spectrum_free_bound([m],a,b) == float(m*m*(u+v-u*v))
    for r in (705.25, 5000.125, 1e300):
        assert bw.gaussian_spectrum_free_bound([3.],537.5,r) == 5*Q


def test_predicate_records():
    groups = {}
    for _ in range(2):
        record(groups,"check",True,unit="function")
    with pytest.raises(AssertionError):
        record(groups,"check",False,unit="function")
    assert groups == {"check":{"kind":"predicate","unit":"function","count":2}}


def test_audit_matrix():
    opts = dict(quantizer="nvfp4",mode="max",tensor_gain=1.)
    for value, delivered, event in ((2689.,2688.,"overflow"),(1e-20,0.,"underflow"),
                                    (6/512,6/512,"subnormal_scale"),(0.,0.,None)):
        w = torch.full((1,16),value,dtype=D)
        immediate = bw.BWLinear(w, audit_policy="raise", **opts)
        deferred = bw.BWLinear(w, audit_policy="deferred", **opts)
        assert immediate.input.audit is None and torch.all(immediate.weight == delivered)
        assert torch.equal(deferred.weight, immediate.weight)
        audit = deferred.input.audit
        if event:
            assert audit.finish(strict=False)[event] == 1
            with pytest.raises(ArithmeticError):
                audit.finish()
        else:
            assert audit.finish()["zero"] == 1
    bad = torch.full((1,16),math.nan,dtype=D)
    with pytest.raises(ValueError):
        immediate.input.quantize(bad)
    assert not deferred.input.quantize(bad).any()
    assert deferred.input.audit.finish(strict=False)["nonfinite"] == 1
