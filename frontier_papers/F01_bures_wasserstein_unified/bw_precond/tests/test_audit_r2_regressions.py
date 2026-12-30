"""R2 dual-review regressions. Independent roots, rank and packed decisions."""
from dataclasses import replace
import math

import mpmath as mp
import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond import solvers

D = torch.float64


def eye(n):
    return torch.eye(n, dtype=D)


def rotated(e):
    r = torch.tensor([[.8, -.6], [.6, .8]], dtype=D)
    b = torch.diag(torch.tensor([1., e], dtype=D))
    return r @ b @ r.T, b


def distances(a, b, p):
    with mp.workdps(80):
        a,b,m,c = (mp.matrix(t.tolist()) for t in (a,b,p.M,p.adverse_covariance))
        def trace(z):
            return z[0,0]+z[1,1]
        def bw2(z):
            assert mp.det(z) > 0 and z[0,0] > 0
            f = mp.sqrt(trace(a*z)+2*mp.sqrt(mp.det(a)*mp.det(z)))
            return float(mp.sqrt(max(0, trace(a+z)-2*f)))
        return bw2(m*b*m), bw2(c)


@pytest.mark.parametrize("e", [1e-14, 1e-15])
@pytest.mark.parametrize("rho", [0., .1])
def test_k1_cast_witness(e, rho):
    a,b = rotated(e)
    p = bw.solve_bw_minimax_ball(a,b,rho)
    assert p.certified and 0 <= p.loewner_residual < 1
    assert max(abs(d-rho) for d in distances(a,b,p)) < 1e-10
    if not rho:
        assert torch.equal(p.adverse_covariance,a) and a.data_ptr()!=p.adverse_covariance.data_ptr()
        assert p.bw_distance_to_original == 0 and torch.equal(p.M,bw.solve_bw_full(a,b).M)


def test_k1_indeterminate_and_equal():
    a,b = rotated(1e-17)
    p = bw.solve_bw_minimax_ball(a,b,1e-10)
    if p.certified:
        assert max(abs(d-1e-10) for d in distances(a,b,p)) < 1e-14
    else:
        assert p.certification_note
    a = torch.tensor([[5.,5.],[5.,math.nextafter(5.,math.inf)]],dtype=D)
    p = bw.solve_bw_minimax_ball(a,a,0)
    assert torch.equal(p.adverse_covariance,a) and p.stored_distance == 0


def test_k1_scaled_and_nonfinite(monkeypatch):
    a,b = (torch.diag(torch.tensor([1.,v],dtype=D))*s for v,s in [(2,1e180),(3,1e-180)])
    p = bw.solve_bw_minimax_ball(a,b,.1)
    assert math.isfinite(p.riccati_residual) and p.riccati_residual < 1e-10
    assert not p.certified or max(p.metric_distance,p.stored_distance) < .1000000002
    p = bw.solve_bw_full(eye(2)*1e-200,eye(2)*1e-200)
    assert not p.certified and math.isfinite(p.riccati_residual)
    assert abs(p.log_J-2*math.log(2e-200)) < 1e-12
    monkeypatch.setattr(solvers.numeric,"audit",lambda *args:(math.nan,0.,0.,0.,True))
    assert not bw.solve_bw_minimax_ball(eye(2),eye(2),0).certified


@pytest.mark.parametrize("u",[2.,math.nextafter(2.,0.)])
@pytest.mark.parametrize("n",[2,32])
def test_m1_rank(u,n):
    h = eye(n)
    h[-2:,-2:] = torch.tensor([[2.,2.],[2.,u]],dtype=D)
    for fn in (bw.solve_bw_full,bw.solve_bw_minimax_ball,bw.solve_bw_dlr,bw.solve_bw_dkron,bw.cs_diagonal):
        with pytest.raises(ValueError):
            fn(h,h)
    if u < 2:
        with pytest.raises(ValueError):
            bw.solve_bw_shared(eye(n),[h])
    elif n == 2:
        s = bw.solve_bw_shared(eye(2),[h])
        assert not s.attained and s.infimum_only and s.solution is None
        assert float(s.gl_floor) == 4. and float(s.penalty_ratio) == 1.


def sign_pair(n,h):
    a,b = eye(n),eye(n)
    for z,s in [(a,1),(b,-1)]:
        z[-2:,-2:] = torch.tensor([[h,s*(h-1)],[s*(h-1),h]],dtype=D)
    return a,b,(n-2+2*math.sqrt(2*h-1))**2


def sign_cost(t,h,s):
    u,v = t[-2:]
    return float(t[:-2].square().sum()+((2*h-1)*(u+s*v).square().sum()+(u-s*v).square().sum())/2)


@pytest.mark.parametrize("n,h",[(2,1e15),(32,1e14),(32,1e15)])
def test_k2_positive_sum_and_plan(n,h):
    a,b,f = sign_pair(n,h)
    for p in (bw.solve_bw_dlr(a,b,1),bw.solve_bw_dlr(a,b,2),bw.solve_bw_dkron(a,b),bw.solve_bw_full(a,b)):
        actual = sign_cost(p.Tx,h,1)*sign_cost(p.Tw,h,-1)
        assert float(p.J) == pytest.approx(actual,rel=2e-12)
        assert isinstance(p.certified,bool) and p.certification_note
        assert not p.certified or (p.duality_residual < 2e-10 and p.J >= f*(1-2e-10))
    if n == 32:
        row = bw.predict_layer(a,b,ranks=(1,2,31,32))
        assert set(row["rejected"]) | set(row["options"]) >= {"bw_dlr(2)","bw_dkron","bw_full"}
        assert all(op.J >= f and op.certification_note for op in row["options"].values())
        plan = bw.design_optimal_plan({"r":row},4)
        assert plan["assignment"]["r"] == "bw_full" and not plan["uncertified_selected"]
        assert f <= plan["distortion"] <= f*(1+1e-10)


def test_k2_opt_in_only():
    row = bw.predict_layer(eye(32),eye(32),ranks=())
    row["options"] = {k: replace(op,certified=False,certification_note="deliberate control")
                      for k,op in row["options"].items()}
    with pytest.raises(ValueError):
        bw.design_optimal_plan({"r":row},4)
    assert bw.design_optimal_plan({"r":row},4,allow_uncertified=True)["uncertified_selected"]


@pytest.mark.parametrize("mode",["max","rms","opt_e4m3"])
def test_ag_m1_dynamic_outliers(mode):
    x = torch.randn(512,16,generator=torch.Generator().manual_seed(35))*1e-4
    x[0,0] = 100
    for z in (x,torch.tensor([[2688.]*16,[.006]+[0.]*15])):
        y = bw.quantize_nvfp4(z,mode)
        assert y.isfinite().all() and torch.equal(bw.unpack_nvfp4(bw.pack_nvfp4(z,mode)),y)
        op = bw.BWLinear(z,quantizer="nvfp4",mode=mode)
        assert op(z).isfinite().all()
    a = bw.ScaleAudit()
    y = torch.cat([x[:1],torch.full((1,16),1e-12)])
    bw.quantize_nvfp4(y,mode,audit=a)
    assert a.finish(strict=False)["underflow"] == 1
    with pytest.raises(ArithmeticError):
        a.finish(strict=True)
    with pytest.raises(ArithmeticError):
        bw.quantize_nvfp4(torch.full((1,16),1e-40),mode)


@pytest.mark.parametrize("fn,x,kwargs",[
    (bw.quantize_mxfp4,torch.full((1,32),torch.finfo(torch.float32).max),{"mode":"rms"}),
    (bw.quantize_nvfp4,torch.full((1,16),65504.,dtype=torch.float16),{"tensor_gain":.04})])
def test_ag_m6_overflow(fn,x,kwargs):
    with pytest.raises(ArithmeticError):
        fn(x,**kwargs)
    a = bw.ScaleAudit()
    assert not fn(x,audit=a,**kwargs).any()
    assert a.finish(strict=False)["overflow"] == 1
    with pytest.raises(ArithmeticError):
        a.finish()


def test_m4_fixed_and_dynamic():
    for v,k in [(math.nextafter(800.,math.inf),125),(800.,124),(math.nextafter(800.,0.),124)]:
        x = torch.full((1,16),v,dtype=D)
        wire = bw.pack_nvfp4(x,tensor_gain=3)
        y = bw.quantize_nvfp4(x,tensor_gain=3)
        assert wire.scales.item() == k and y[0,0] == (832 if k==125 else 768)
        assert torch.equal(y,bw.unpack_nvfp4(wire,D))
    x = torch.tensor([2.75,8.25,13.75,19.25,27.5,38.5,55.,66.]*2)
    assert bw.quantize_nvfp4(x)[[1,3,5]].tolist() == [11.,22.,44.]
    for mode in ("reference","fp32_fast"):
        for z in (x,x*0+11):
            wire = bw.pack_nvfp4(z,arithmetic_mode=mode)
            assert torch.equal(bw.unpack_nvfp4(wire),bw.quantize_nvfp4(z,arithmetic_mode=mode))
    with pytest.raises(ValueError):
        bw.pack_nvfp4(x,arithmetic_mode="unknown")


@pytest.mark.parametrize("dt,mode,value,bits",[(D,"max",1,64),(D,"rms",1,64),
    (torch.float32,"max",1,32),(torch.float32,"max",0,64),
    (torch.float32,"max",1e-40,64),(torch.float32,"rms",1,64)])
def test_m5_ag_m3_wire(dt,mode,value,bits):
    i = eye(16).to(dt)
    z = torch.full((1,16),value,dtype=dt)
    row = bw.predict_layer(i,i,quantizer="nvfp4",mode=mode,scale_sample=z)
    wire = bw.pack_nvfp4(z,mode,audit=bw.ScaleAudit())
    assert row["dynamic_scale_bits_per_tensor"] == row["global_scale_bits"] == bits
    assert bits == 8*wire.global_scale.element_size()
    assert row["wire_scale_bits_fp32_policy"] == 32
    assert row["wire_fp32_representable"] == (value != 1e-40)


@pytest.mark.parametrize("dt",[D,torch.float32])
def test_m3_precision_schema_and_bias(dt):
    i = eye(32)
    row = bw.predict_layer(i,i,quantizer="nvfp4",tensor_gain=1.,compute_dtype=dt,
                           x_peak=i.diag(),w_peak=i.diag())
    x = i[0].clone()
    x[:2] = torch.tensor([.25+1e-9,6.],dtype=D)
    for k in ("identity","quarot","sq_h32","cs_diag"):
        op = row["options"][k]
        a,b = (op.replay(w) for w in (i,i.float()))
        assert torch.equal(a(x),b(x)) and a(x).dtype == dt
        if k == "identity":
            assert a(x)[0] == (.515625 if dt == D else 0.)
        for field in ("version","schema_version"):
            stale = replace(op,**{field:1})
            with pytest.raises(ValueError):
                stale.replay(i)
            with pytest.raises(ValueError):
                bw.design_optimal_plan({"x":dict(row,**{field:1})})
            with pytest.raises(ValueError):
                bw.design_optimal_plan({"x":dict(row,options=dict(row["options"],bad=stale))})
        with pytest.raises(ValueError):
            op.replay(nn.Linear(32,32,dtype=D))
    plan = bw.design_optimal_plan({"x":row},0)
    assert plan.replay({"x":i})["x"].input.dtype == dt
    plan["version"] = 1
    with pytest.raises(ValueError):
        plan.replay({"x":i})


def test_m3_pre_copy_and_shared():
    i = eye(32)
    for src,dst in [(bw.BWLinear(i,bias=i[0]),bw.BWLinear(i*2)),
                    (bw.BWLinear(i,audit=bw.ScaleAudit()),bw.BWLinear(i*2)),
                    (bw.BWSharedInputGroup([nn.Linear(32,7)]),
                     bw.BWSharedInputGroup([nn.Linear(32,7,bias=False)]))]:
        before = [w.clone() for w in dst.buffers()]
        with pytest.raises(RuntimeError):
            dst.load_state_dict(src.state_dict(),strict=False)
        assert all(torch.equal(u,v) for u,v in zip(before,dst.buffers()))
    row = bw.predict_layer(i,[i,i],out_features=(7,9),has_bias=(True,False),audit_policy="deferred")
    op = row["options"]["identity"]
    mods = [nn.Linear(32,7),nn.Linear(32,9,bias=False)]
    layer = op.replay(mods)
    assert layer.get_extra_state()["bias_shape"] == ((7,),None)
    assert layer.input.audit is not None
    with pytest.raises(ValueError):
        op.replay(mods[::-1])


def test_minor_m2_and_ag_m4():
    l = bw.gaussian_rate_distortion([1e150],600)
    d = bw.gaussian_bilinear_converse([1e150],600)
    assert 0 < l < d and abs(d/l-2) < 1e-12
    row = bw.gaussian_codec_moments()["nvfp4"]["rms2"]
    assert row["rms_c"] == bw.NV_RMS_C_FIRST_CELL
    assert abs(row["D"]-.012132331282257574442) < 1e-15


@pytest.mark.parametrize("n",[16,32])
def test_minor_m3_ranks(n):
    kw = dict(quantizer="nvfp4")
    assert f"bw_dlr({n})" in bw.predict_layer(eye(n),eye(n),**kw)["options"]
    with pytest.raises(ValueError):
        bw.predict_layer(eye(n),eye(n),ranks=(n+1,),**kw)


def test_ag_m5_krylov_width(monkeypatch):
    sizes = []
    orig = solvers._qr
    def log_qr(a):
        sizes.append(a.shape[1])
        return orig(a)
    monkeypatch.setattr(solvers,"_qr",log_qr)
    bw.solve_bw_dlr(eye(128),eye(128),rank=4,randomized=True,steps=2)
    assert sizes == [16,48,112]
