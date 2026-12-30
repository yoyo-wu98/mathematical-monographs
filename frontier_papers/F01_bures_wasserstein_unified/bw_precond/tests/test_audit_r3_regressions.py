"""R3 hostile CPU probes. Oracles use input entries, never solver roots."""
from dataclasses import replace
from fractions import Fraction as F
from io import BytesIO
import math

import mpmath as mp
import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond import _numerics

D = torch.float64


def eye(n):
    return torch.eye(n, dtype=D, device="cpu")


def tensor(x):
    return torch.tensor(x, dtype=D, device="cpu")


@pytest.mark.parametrize("d", (1, 4, 16, 33))
@pytest.mark.parametrize("k", (0, 32, 50))
def test_diagonal_distance(d, k):
    r = math.sqrt(d)*2.**(k-50)
    a, b = eye(d)*2.**(2*k), eye(d)*math.nextafter(1., math.inf)
    p = bw.solve_bw_minimax_ball(a, b, r)
    m, c = (float(x[0,0]) for x in (p.M, p.adverse_covariance))
    gap = min(2e-10*(1+r), 1e-5*r)
    with mp.workdps(90):
        dm = mp.sqrt(d)*abs(mp.mpf(m)*mp.sqrt(float(b[0,0]))-2**k)
        ds = mp.sqrt(d)*abs(mp.sqrt(c)-2**k)
        assert min(dm, ds) > r+gap
        assert p.metric_distance == pytest.approx(float(dm), rel=1e-14, abs=0.)
        assert p.stored_distance == pytest.approx(float(ds), rel=1e-14, abs=0.)
    assert not p.certified
    if d <= 16:
        upper = (2**k+(F(r)+F(gap))/F(math.sqrt(d)))**2
        assert min(F(m)**2*F(float(b[0,0])), F(c)) > upper


@pytest.mark.parametrize("k", (32, 50, 70))
@pytest.mark.parametrize("perturb_a", (True, False))
def test_center_metric_and_stored_separate(k, perturb_a):
    u = 1+2.**-52
    a = eye(1)*2.**(2*k)*(u if perturb_a else 1.)
    b = eye(1)*(1. if perturb_a else u)
    for r in (0., 1.):
        p = bw.solve_bw_minimax_ball(a,b,r)
        with mp.workdps(90):
            dm = abs(mp.mpf(float(p.M))*mp.sqrt(float(b))-mp.sqrt(float(a)))
            ds = abs(mp.sqrt(float(p.adverse_covariance))-mp.sqrt(float(a)))
            assert abs(dm-r) > 2e-10*(1+r)
            assert not p.certified
            assert p.metric_distance == pytest.approx(float(dm), rel=1e-14, abs=0.)
            assert p.stored_distance == pytest.approx(float(ds), rel=1e-14, abs=0.)
        if not r:
            assert torch.equal(a,p.adverse_covariance) and a.data_ptr()!=p.adverse_covariance.data_ptr()


@pytest.mark.parametrize("n,e,scale,r", [(32,1e-9,1.,1e-10), (33,1e-9,1.,1e-10),
                                         (64,1e-9,1.,1e-10), (33,.5,1e6,1e-8),
                                         (33,.5,1e14,0.), (129,.5,1e6,1e-8)])
def test_resolution_budget(n,e,scale,r):
    rot = tensor([[.8,-.6],[.6,.8]])
    a,b = eye(n),eye(n)
    b[-1,-1] = e
    a[-2:,-2:] = rot@b[-2:,-2:]@rot.T
    a,b = scale*a,scale*b
    p = bw.solve_bw_minimax_ball(a,b,r)
    assert not p.certified
    if n > 32:
        # Isolate this guard: conditioning of the score or an independently
        # failed distance comparison must not hide a missing uncertainty test.
        gap = min(2e-10*(1+r),1e-5*r) if r else 2e-10
        *_,resolved = _numerics.audit(a,b,p.M,r,p.adverse_covariance,gap)
        assert not resolved
    if not r:
        assert torch.equal(a,p.adverse_covariance) and a.data_ptr()!=p.adverse_covariance.data_ptr()


def test_wide_resolved_control():
    a = eye(160)
    a[0,1] = a[1,0] = .125
    for r in (0.,.1):
        assert bw.solve_bw_minimax_ball(a,eye(160),r).certified
    assert bw.solve_bw_dlr(a,eye(160),2).certified


def sign_pair(n, pairs):
    a,b = eye(n),eye(n)
    for i,h in pairs:
        for t,s in ((a,1),(b,-1)):
            t[i:i+2,i:i+2] = tensor([[h,s*(h-1)],[s*(h-1),h]])
    return a,b


def exact_blocks(t, pairs, sign, group):
    # Exact contraction in the analytic +/- eigenbasis. Zero entries are
    # skipped so that the wide sparse controls remain cheap.
    rows = t.tolist()
    skip = {j for i,_ in pairs for j in (i,i+1)}
    result = []
    for j in range(0,len(rows),group):
        total = sum(F(x)**2 for i,row in enumerate(rows) if i not in skip
                    for x in row[j:j+group] if x)
        for i,h in pairs:
            for k in range(j,j+group):
                u,v = F(rows[i][k]),sign*F(rows[i+1][k])
                total += ((2*h-1)*(u+v)**2+(u-v)**2)/2
        result.append(total)
    return result


def check_scores(p, x, y, rel):
    for v, expected in ((p.x_blocks,x),(p.y_blocks,y)):
        assert v.tolist() == pytest.approx(list(map(float,expected)),rel=rel,abs=0.)
    j, e = sum(x)*sum(y), sum(a*b for a,b in zip(x,y))
    assert float(p.J) == pytest.approx(float(j),rel=rel,abs=0.)
    assert float(p.E_block) == pytest.approx(float(e),rel=rel,abs=0.)
    residual = float((p.Tx.double()@p.Tw.double().T-eye(len(p.Tx))).abs().max())
    assert p.duality_residual == pytest.approx(residual, abs=1e-15)
    return float(e)


@pytest.mark.parametrize("n,h", [(128,10**12+19), (129,10**12+19),
                                 *((n,h) for n in (160,256) for h in
                                   (10**9,10**10+19,10**11+19,10**12+19,
                                    10**13+19,10**14+19,10**14,8*10**12))])
def test_factor_boundary(n,h):
    pairs = [(n-2,h)]
    a,b = sign_pair(n,pairs)
    p = bw.solve_bw_dlr(a,b,2)
    if n > 128:
        assert not p.certified and "conditioning" in p.certification_note
    else:
        group = n//len(p.x_blocks)
        check_scores(p,exact_blocks(p.Tx,pairs,1,group),exact_blocks(p.Tw,pairs,-1,group),2e-10)
    if p.certified:
        assert float(p.J) >= (1-2e-10)*(n-2+2*math.sqrt(2*h-1))**2


@pytest.mark.parametrize("pairs,ranks", [
    ([(158,8*10**12)], (2,)),
    ([(32*j+30,2*10**12) for j in range(5)], (2,4,8,10)),
    ([(158,8*10**12)]+[(j*32,792000) for j in range(4)], (2,)),
    ([(158,10**12+19)], (2,))])
def test_no_inverted_plan(pairs,ranks):
    a,b = sign_pair(160,pairs)
    row = bw.predict_layer(a,b,ranks=ranks,quantizer="mxfp4")
    assert row["gl_floor_resolved"] is False
    assert not any(op.certified for op in row["options"].values())
    assert {"bw_dkron","bw_dlr(2)"} <= row["rejected"].keys() | row["options"].keys()
    with pytest.raises(ValueError):
        bw.design_optimal_plan({"r":row},4)
    assert bw.design_optimal_plan({"r":row},4,allow_uncertified=True)["uncertified_selected"]


@pytest.mark.parametrize("exponent", (9,12,14,16,18,20,22))
def test_original_grams(exponent):
    delta = F(1,2**exponent)+F(1,2**25)
    a,b = [torch.kron(eye(16),tensor([[1,s*float(1-delta)],[s*float(1-delta),1]]))
           for s in (1,-1)]
    floor = float(1024*delta*(2-delta))
    def cost(z,s):
        rows = z.tolist()
        return sum(((2-delta)*(F(u)+s*F(v))**2+delta*(F(u)-s*F(v))**2)/2
                   for r,t in zip(rows[::2],rows[1::2]) for u,v in zip(r,t))
    row = bw.predict_layer(a,b,ranks=(32,),compute_dtype=torch.float32)
    assert row["gl_floor"] == pytest.approx(floor,rel=2e-8)
    plan = bw.design_optimal_plan({"r":row},4)
    costs = {}
    for k,op in row["options"].items():
        if k in ("identity","quarot"):
            continue
        p = op.score
        assert p.Tx.dtype == p.Tw.dtype == torch.float32
        value = check_scores(p,[cost(p.Tx,1)],[cost(p.Tw,-1)],2e-8)
        if op.certified:
            assert value >= (1-2e-5)*floor and p.duality_residual <= 2e-5
            costs[k] = value
    assert not plan["uncertified_selected"]
    assert costs[plan["assignment"]["r"]] <= min(costs.values())*(1+2e-8)
    if exponent in (16,18,22):
        assert plan["assignment"]["r"] == "bw_dkron"
    p = bw.solve_bw_dlr(a,b,32,dtype=torch.float32)
    check_scores(p,[cost(p.Tx,1)],[cost(p.Tw,-1)],2e-8)


def test_menu_mutations():
    row = bw.predict_layer(eye(32),eye(32),ranks=())
    op = row["options"]["identity"]
    broken = replace(op.score, x_blocks=op.score.x_blocks*.75)
    for bad in (replace(op,distortion=0.), replace(op,score=broken,distortion=float(broken.E_block)),
                replace(op,score=replace(op.score,duality_residual=math.nan))):
        mutated = dict(row,options=dict(row["options"],identity=bad))
        with pytest.raises(ValueError):
            bw.design_optimal_plan({"x":mutated},4)
    for bad in (dict(row,gl_floor_resolved=False),dict(row,gl_floor=math.nan)):
        with pytest.raises(ValueError):
            bw.design_optimal_plan({"x":bad},4)


@pytest.mark.parametrize("n", (2,32,128,129,130,160))
def test_rank_disposition(n):
    i = eye(n)
    w = i.clone()
    w[-1,-1] = 2.**-52
    p = bw.solve_bw_shared(i,[w])
    assert p.attained and not p.infimum_only and p.solution is not None
    assert float(p.M[-1,-1]) == pytest.approx(2.**26)
    assert float(p.gl_floor) == pytest.approx((n-1+2.**-26)**2)
    h = i.clone()
    h[-2:,-2:] = 2.
    p = bw.solve_bw_shared(i,[h])
    assert p.infimum_only and not p.attained and p.solution is None
    assert float(p.gl_floor) == pytest.approx(float(n**2))
    assert float(p.penalty_ratio) == 1.
    for u in (2.,math.nextafter(2.,0.)):
        h[-1,-1] = u
        for fn in (bw.solve_bw_full,bw.solve_bw_minimax_ball,bw.solve_bw_dlr,
                   bw.solve_bw_dkron,bw.cs_diagonal):
            with pytest.raises(ValueError):
                fn(h,h)
    with pytest.raises(ValueError):
        bw.solve_bw_shared(i,[h])
    h[-1,-1] = math.nextafter(2.,math.inf)
    try:
        p = bw.solve_bw_shared(i,[h])
    except ValueError as exc:
        assert n > 128 and "unresolved" in str(exc)
    else:
        assert p.attained


def test_lost_ridge():
    i,h = eye(2),tensor([[2.,2.],[2.,2.]])
    assert bw.solve_bw_shared(i,[h,i],[1.,2.**-48]).attained
    with pytest.raises(ValueError,match="aggregate"):
        bw.solve_bw_shared(i,[h,i],[1.,2.**-60])
    with pytest.raises(ValueError,match="underflow"):
        bw.solve_bw_shared(i,[i*2.**-600],[2.**-600])


def layer(fmt, shared, failed):
    nv = fmt == "nvfp4"
    d = 16 if nv else 32
    w = torch.ones(2,d)
    if failed:
        w[0] = 2688. if nv else torch.finfo(torch.float32).max
        w[1] = 1e-6 if nv else 1.
    kw = dict(quantizer=fmt,mode="max" if nv else "rms",audit_policy="deferred")
    if not shared:
        return bw.BWLinear(w,**kw)
    heads = [nn.Linear(d,2,bias=False) for _ in range(2)]
    with torch.no_grad():
        heads[0].weight.fill_(1.)
        heads[1].weight.copy_(w)
    return bw.BWSharedInputGroup(heads,**kw)


@pytest.mark.parametrize("fmt", ("nvfp4","mxfp4"))
@pytest.mark.parametrize("shared", (False,True))
@pytest.mark.parametrize("strict", (False,True))
@pytest.mark.parametrize("failed", (False,True))
def test_weight_verdict(fmt, shared, strict, failed):
    src,dst = layer(fmt,shared,failed),layer(fmt,shared,not failed)
    saved = BytesIO()
    torch.save(src.state_dict(),saved)
    saved.seek(0)
    state = torch.load(saved,weights_only=True)
    for _ in range(2):
        dst.load_state_dict(state,strict=strict)
        assert dst.input.audit.finish(strict=False) == src.input.audit.finish(strict=False)
    dst(torch.full((1,16 if fmt=="nvfp4" else 32),2.**-10))
    if failed:
        with pytest.raises(ArithmeticError):
            dst.input.audit.finish()
        key = "underflow" if fmt=="nvfp4" else "overflow"
        assert dst.input.audit.finish(strict=False)[key] == 1
    else:
        assert dst.input.audit.finish()["groups"] == (5 if shared else 3)


@pytest.mark.parametrize("shared", (False,True))
def test_checkpoint_mutations(shared):
    src,dst = layer("nvfp4",shared,True),layer("nvfp4",shared,False)
    name = "weight_1" if shared else "weight"
    before = getattr(dst,name).clone()
    for kind in ("missing","forged","swapped","buffer","partial"):
        state = src.state_dict()
        meta = state["_extra_state"]
        if kind == "missing":
            del meta["weight_audit"]
        elif kind == "forged":
            meta["weight_audit"] = (meta["weight_audit"][0],0,0,0,0,0)
        elif kind == "swapped":
            state["_extra_state"] = dst.get_extra_state()
        elif kind == "buffer":
            state[name] = torch.zeros_like(before)
        else:
            del state[name]
        with pytest.raises(RuntimeError):
            dst.load_state_dict(state,strict=False)
        assert torch.equal(before,getattr(dst,name))
        dst.input.audit.finish()


def test_activation_history_is_local():
    src,dst = layer("nvfp4",False,False),layer("nvfp4",False,True)
    dst(torch.full((1,16),math.nan))
    src(torch.full((2,16),math.nan))
    dst.load_state_dict(src.state_dict())
    info = dst.input.audit.finish(strict=False)
    assert info["nonfinite"] == 1 and info["underflow"] == 0 and info["groups"] == 3


@pytest.mark.parametrize("nv", (False,True))
def test_rms_target(nv):
    d = 16 if nv else 32
    q,pack = ((bw.quantize_nvfp4,bw.pack_nvfp4) if nv else
              (bw.quantize_mxfp4,bw.pack_mxfp4_with_scale))
    z = tensor([[1e308]*d,[1.]*d])
    for fn in (q,pack):
        with pytest.raises(ArithmeticError):
            fn(z,"rms")
        audit = bw.ScaleAudit()
        result = fn(z,"rms",audit=audit)
        report = audit.finish(strict=False)
        assert report == dict(zero=0,underflow=0,overflow=1,nonfinite=0,subnormal_scale=0,groups=2)
        with pytest.raises(ArithmeticError):
            audit.finish()
        if fn is q:
            expected = result
            assert not result[0].any() and torch.equal(result[1:],q(z[1:],"rms"))
        elif nv:
            assert torch.equal(expected,bw.unpack_nvfp4(result,D))
        else:
            assert not result[0].any()


def test_subnormal_totals():
    for n,rate in ((32,538.5),(1,537.5),(8,538.5),(16,539.),(32,540.)):
        u = F(1,2**int(2*rate))
        assert bw.gaussian_rate_distortion([1.]*n,rate) == float(n*u)
        assert bw.gaussian_bilinear_converse([1.]*n,rate) == float(n*u*(2-u))
    assert bw.gaussian_bilinear_converse([1.,2.],538.) > 0
