"""Round 9: source-domain, exact rank, wire metadata and frozen state."""
from collections import UserDict
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations, product
import math
from types import MappingProxyType
from unittest.mock import patch
import warnings

import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond import _numerics as num

D = torch.float64
Q = math.ulp(0.)


def eye(n):
    return torch.eye(n, dtype=D)


def refused(call):
    # An ATen backend crash is not a validation success.
    try:
        call()
    except Exception as exc:
        assert isinstance(exc, ValueError), type(exc)
    else:
        assert False, "invalid input accepted"


def test_fisher_endpoint():
    h = torch.diag(torch.tensor([16]*32+[1]*32, dtype=D))*2.**500
    def predict(k):
        return bw.predict_layer(h, h, ranks=(), iters=0, fisher_normalization=2.**k,
                                fisher_noise=dict(alpha_x=F(1, 2**(1000+k)), alpha_w=0.))
    for k in (0, 74):
        row = predict(k)
        p = bw.design_optimal_plan({"m":row}, .07, objective="fisher")
        assert row["options"]["identity"].fisher_score == 4112.
        assert p["assignment"]["m"] == "quarot" and p["spent"] == 512
        assert p["distortion"] == 2312. and not p["uncertified_selected"]
    for k in (75, 100):
        refused(lambda: predict(k))
    for ab in ((F(1, 2**1076), 0), (0, F(1, 2**1076))):
        refused(lambda: bw.fisher_loss_proxy(2.**1023, 1, *ab))


def test_scalar_domains():
    i = eye(32)
    for v in (F(1, 2**1075), F(1, 2**1100)):
        for signed in (v, -v):
            refused(lambda: bw.solve_bw_minimax_ball(i, i, signed))
        refused(lambda: bw.gaussian_rate_distortion([1], -v))
    assert bw.solve_bw_minimax_ball(i, i, F(0)).certified
    assert num.scalar(F(1, 2**1074)) == Q
    over = 1+F(1, 2**60)
    refused(lambda: bw.solve_bw_minimax_shrink(i, over))
    refused(lambda: bw.solve_bw_full_lowrank_w(i, i, over))
    refused(lambda: bw.compute_fisher_weight_gram(i, [1]*32, over))
    refused(lambda: bw.predict_layer(i, i, alpha=over, ranks=(), iters=0))
    assert torch.equal(bw.solve_bw_minimax_shrink(i, 1), i)


def containers():
    c = {0:1., 1:0.}
    return (c, UserDict(c), MappingProxyType({0:math.nan, 1:-1.}), {0,1},
            frozenset((0,1)), b"01", bytearray((0,1)), memoryview(b"01"),
            "01", iter([0,1]), (v for v in (0,1)))


def test_ordered_coefficients():
    i = eye(32)
    mods = [nn.Linear(32, 1, bias=False) for _ in range(2)]
    for call in (lambda c: bw.solve_bw_shared(i, [-i,i], c),
                 lambda c: bw.compute_fisher_weight_gram(eye(2), c, 0.),
                 lambda c: bw.BWSharedInputGroup(mods, kind="identity", weights=c),
                 lambda c: bw.design_optimal_plan({"m":dict(Hx=i, Hw=[-i,i],
                       weights=c, ranks=(), iters=0)}, 0.)):
        for c in containers():
            refused(lambda: call(c))
    refused(lambda: bw.solve_bw_shared(i, [-i,i], [1.,0.]))
    for c in ([0,1], (0,1), range(2), torch.tensor([0,1]), [0,torch.tensor(1)]):
        s = bw.solve_bw_shared(i, [-i,i], c)
        assert s.certified and s.weights == (0.,1.)
    assert torch.equal(bw.compute_fisher_weight_gram(eye(2), [1,1], 0.), eye(2)/2)


def test_positional_parsers():
    i = eye(32)
    for call in (lambda c: bw.gaussian_rate_distortion(c, 1),
                 lambda c: bw.solve_bw_dlr_path(i, i, c),
                 lambda c: bw.predict_layer(i, i, ranks=c, iters=0)):
        for c in containers():
            refused(lambda: call(c))
    refused(lambda: bw.solve_bw_shared(i, {i:1.}))
    refused(lambda: bw.predict_layer(i, i, out_features=iter([32])))
    refused(lambda: bw.predict_layer(i, i, has_bias=iter([False])))
    refused(lambda: bw.BWSharedInputGroup(iter([nn.Linear(32, 1)]), kind="identity"))


def test_tensor_layouts():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = torch.quantize_per_tensor(torch.ones(2), .5, 0, torch.quint8)
        nested = torch.nested.nested_tensor([torch.ones(4, dtype=torch.uint8)])
    refused(lambda: bw.decode_e4m3(nested))
    assert bw.decode_e4m3(torch.tensor([0,126])).tolist() == [0.,448.]
    sparse = torch.tensor(1.).to_sparse()
    for v in (q, [q[0],1.], [sparse,1.], torch.ones(2).to_sparse(), nested):
        refused(lambda: bw.compute_fisher_weight_gram(eye(2), v, 0.))
        refused(lambda: bw.solve_bw_shared(eye(2), [eye(2)]*2, v))


def test_diagnostic_midpoint():
    # Inject the one-sided ULP that a tiled GEMM is allowed to produce.
    w = torch.ones(1024, 64, dtype=D)
    original = torch.Tensor.__matmul__
    def skew(x, y):
        a = original(x, y)
        a[0,1] = math.nextafter(float(a[0,1]), math.inf)
        return a
    with patch.object(torch.Tensor, "__matmul__", skew):
        h, ok = num.weight_gram(w, .25)
    assert not ok and torch.equal(h, h.T)
    assert h[0,1] == .75 and h[0,0] == 1.


def star(n, k):
    h = eye(n)*2.**-1022
    h[-1,:k] = h[:k,-1] = 2.**-1049
    h[-1,-1] = 2.**-1070
    return h


def test_wide_units():
    for e in (-1022, 0, 1022):
        a = eye(129)
        a[0,1] = a[1,0] = .25
        with patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as spy:
            l = num.root(a*2.**e)
        assert len(spy.call_args_list) == 2
        assert all(.5 < float(c.args[0].abs().max()) < 4. for c in spy.call_args_list)
        z = l/2.**(e//2)
        torch.testing.assert_close(z@z.T, a, rtol=1e-14, atol=0.)
    # Dense FP32 projection: the shifted gate must use its own FP64
    # epsilon, not a width*trace margin in the fitting precision.
    with patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as spy:
        l = num.root(eye(160).float()+2.**-12)
    assert spy.call_args_list[0].args[0].dtype == D and l.dtype == torch.float32
    p = eye(160).float()
    p[-1,-1] = 2.**-10
    p += 2.**-12
    l = num.root(p)
    torch.testing.assert_close(l@l.T, p, rtol=1e-5, atol=1e-7)
    a = eye(129)*2.**1022
    a[0,1] = a[1,0] = Q
    refused(lambda: num.root(a))
    l = eye(129)
    l[1,0] = Q
    refused(lambda: num._restore_factor(l, 2.**-511))


def test_star_rejection():
    # In units q=2^-1074 the exact final pivot is 16-k/4.
    for n in (160, 129, 128):
        k = 65 if n == 128 else n-1
        assert 16-F(k,4) < 0
        for e in (0,1022):
            h = star(n,k)*2.**e
            refused(lambda: bw.compute_block_balancer(h, 1))
            if n != 160:
                continue
            i = eye(n)
            for fn in (lambda: bw.orthogonal_wall(h, i, 32), lambda: bw.cs_diagonal(h, i),
                       lambda: bw.solve_bw_minimax_shrink(h), lambda: bw.solve_bw_full(h, i),
                       lambda: bw.solve_bw_shared(h, [i*0]), lambda: bw.solve_bw_shared(i, [h])):
                refused(fn)
            for opt in (False, True):
                with pytest.raises(ValueError, match="Gram|rank|SPD"):
                    bw.design_optimal_plan({"m":dict(Hx=h, Hw=i, ranks=(), iters=0)},
                                           1., allow_uncertified=opt)
    refused(lambda: num.root(star(160,65), psd=True))
    # The adjacent strictly positive Schur pivot is q/4, not zero.
    assert (num.root(star(160,63)).diagonal() > 0).all()


def test_star_rank():
    for n in (160,129,128):
        x = eye(n)*2.**500
        x[-1,-1] = 2.**490
        h = star(n,64)
        if n > 128:
            refused(lambda: num.root(h))
        # In sqrt(X) W sqrt(X), scaled by 2^522, the coupled block
        # has eigenvalues 1 (63 copies), 0 and 1+2^-58.
        expected = (n-2+math.sqrt(1+2.**-58))**2*2.**-522
        for e in (0,1022):
            p = bw.solve_bw_shared(x*2.**-e, [h*2.**e])
            assert p.infimum_only and not p.attained and not p.certified
            assert p.solution is None and float(p.penalty_ratio) == 1.
            assert math.isclose(float(p.gl_floor), expected, rel_tol=2e-13)
            refused(lambda: p.Tx)


def test_zero_products():
    for n, peak in ((2,2.**1023), (32,1e308)):
        x = eye(n)*peak
        for g, balance in product((1,n), (False,True)):
            p = bw.solve_bw_shared(x, [x*0, x], [1,0], group_size=g, balance_blocks=balance)
            s = p.solution
            assert p.attained and not p.certified and p.penalty_ratio is None
            assert s.J == s.objective == s.E_block == s.gl_floor == p.gl_bound == 0.
            assert s.duality_residual == s.inverse_residual == 0.
            assert s.trace_x == math.inf and s.log_J == -math.inf
            assert torch.equal(s.Tx, eye(n)) and torch.equal(s.Tw, eye(n))
            assert math.isclose(s.bw_distance_to_original, math.sqrt(peak)*math.sqrt(n))
            if g == 1:
                assert torch.equal(s.x_blocks, x.diagonal())


def test_sample_cast():
    i = eye(32).float()
    def row(value, policy):
        return bw.predict_layer(i, i, quantizer="nvfp4", ranks=(), iters=0,
            audit_policy=policy, scale_sample=torch.full((1,32), value, dtype=D))
    for policy in ("raise", "deferred"):
        refused(lambda: row(2.**200, policy))
        ok = row(1., policy)
        assert ok["global_scale_bits"] == 32 and ok["wire_fp32_representable"]
        assert ok["scale_sample_audit"]["groups"] == 2
        tiny = row(1e-40, policy)
        assert not tiny["wire_fp32_representable"] and tiny["scale_sample_audit"]["underflow"] == 2


def test_scale_invariants():
    for kind, many, assign, policy in product(("cs_diag","sq_h32","quarot"),
                                             (False,True), (False,True), ("raise","deferred")):
        kw = dict(kind=kind, audit_policy=policy)
        if kind != "quarot":
            kw["solution"] = torch.ones(32, dtype=D)
        def layer(a):
            if not many:
                return bw.BWLinear(eye(32)*a, **kw)
            mods = [nn.Linear(32, 2, bias=False, dtype=D) for _ in range(2)]
            with torch.no_grad():
                for m in mods:
                    m.weight.fill_(a)
            return nn.Sequential(bw.BWSharedInputGroup(mods, **kw))
        dst, src = layer(1.), layer(2.)
        sd = deepcopy(src.state_dict())
        key = ("0." if many else "")+"input.scale"
        if kind == "quarot":
            assert (sd[key] == -1).any() and (sd[key] == 1).any()
            sd[key][0] = 2.
        else:
            sd[key][0] = -1.
        before = {k:(v, v.clone()) for k,v in dst.named_buffers()}
        audit = (dst[0] if many else dst).input.audit
        counts = audit.finish(strict=False) if audit else None
        with pytest.raises(RuntimeError):
            dst.load_state_dict(sd, strict=False, assign=assign)
        assert all(v is before[k][0] and torch.equal(v,before[k][1])
                   for k,v in dst.named_buffers())
        assert not audit or counts == audit.finish(strict=False)
        dst.load_state_dict(src.state_dict(), assign=assign)
        assert torch.equal(dst.state_dict()[key], src.state_dict()[key])


def test_greedy_subset():
    h = bw.rotate_butterfly(eye(4))
    a,b = (256,2,256,2), (4,256,256,512)
    x,w = (h@torch.diag(torch.tensor(v,dtype=D))@h.T for v in (a,b))
    p = bw.solve_bw_dlr(x, w, 2, mode_order="gain")
    keep = (h.T@p.U).abs().argmax(0).tolist()
    assert keep == [3,1]
    def value(s):
        tail = set(range(4))-set(s)
        return (sum(math.sqrt(a[i]*b[i]) for i in s)
                +math.sqrt(sum(a[i] for i in tail)*sum(b[i] for i in tail)))**2
    best = min(combinations(range(4),2), key=value)
    assert best == (0,2) and float(p.J) > 1.49*value(best)
    assert math.isclose(float(p.J), value(keep), rel_tol=1e-12)
    doc = " ".join(bw.solve_bw_dlr.__doc__.lower().split())
    assert "greedy" in doc and "conditional on the selected modes" in doc
    assert "trace-optimal truncation" not in doc
