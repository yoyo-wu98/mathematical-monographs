"""R6 numerical, calibration, codec and transactional counterexamples (CPU)."""
import copy
from dataclasses import replace
from fractions import Fraction as F
import itertools
import math
import sys

import numpy as np
import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond import _numerics as num
from bw_precond.quant import _exact_rms

D, S, Q = torch.float64, torch.float32, math.ulp(0.)


def t(values, dt=D):
    return torch.tensor(values, dtype=dt)


def eye(n, dt=D):
    return torch.eye(n, dtype=dt)


def diag(values, dt=D):
    return torch.diag(t(values,dt))


def row(x,w,**kw):
    return bw.predict_layer(x,w,ranks=(),iters=0,**kw)


def test_fisher_units():
    for dt,j,k in [(D,1022,26),(S,125,12)]:
        w = diag([1.]*16+[.5]*16,dt)*2.**-k
        unit = 2.**(-2*k-5)
        x = diag([1021/1024]*16+[259/1024]*16)
        for shift in (0,2,22):
            f = 2.**(-j+shift)
            h,info = bw.compute_fisher_weight_gram(w,[f]*32,1/128,return_info=True)
            assert torch.equal(h.double()/unit,x)
            assert info["normalization"] == 32*f
            for i in range(32):
                raw = F(f)*F(w[i,i].item())**2
                assert info["raw_exact"][i][i] == raw
                assert info["ridge_bias_exact"][i][i] == F(h[i,i].item())*F(32*f)-raw
            assert (info["raw"] is None) == (shift == 0)
            r = row(x,h,fisher_normalization=info["normalization"],
                    fisher_noise=dict(alpha_x=1/f,alpha_w=0.))
            p = bw.design_optimal_plan({"L":r},1/64,objective="fisher")
            op = p["selected"]["L"]
            assert r["certified"] and op.certified and not p["uncertified_selected"]
            assert (op.kind,p["spent"],p["budget"],p["distortion"]/unit) == ("identity",0,32,200)
            # Direct conditional loss from W and f, never from returned H.
            original = [F(f)*F(a)**2 for a in w.diagonal().tolist()]
            actual = sum(map(F,x.diagonal().tolist()))*sum(original)/F(f)/64
            assert actual/F(unit) == 200
            assert p.replay({"L":w})["L"].input.kind == "identity"


def test_fisher_default_units():
    w = diag([1]*16+[2]*16)*2.**-60
    x = diag([1.03]*16+[3.97]*16)
    for exponent in (0,-954,-956):
        h = bw.compute_fisher_weight_gram(w,[2.**exponent]*32)*2.**125
        assert torch.equal(h,x)
        p = bw.design_optimal_plan({"x":row(x,h)},1/64)
        assert p["assignment"] == {"x":"identity"} and not p["uncertified_selected"]
        assert p["distortion"] == pytest.approx(6400.)
        assert p.replay({"x":eye(32)})["x"].input.kind == "identity"
        assert float(x.trace()**2) == pytest.approx(6400.)


def test_fisher_range():
    for dt,a,b in ((D,520,-520),(S,80,-80),(D,600,-400)):
        with pytest.raises(ValueError):
            bw.compute_fisher_weight_gram(eye(1,dt)*2.**a,[2.**b],0.)
    with pytest.raises(ValueError):
        bw.compute_fisher_weight_gram(eye(2)*2.**-537,[1.,1.],.02,return_info=True)
    for dt,q in ((D,Q),(S,2.**-149)):
        w = t([[1.125,1.5]],dt)
        for lam in (0.,.02):
            h,info = bw.compute_fisher_weight_gram(w,[q],lam,return_info=True)
            original = w.T@w
            torch.testing.assert_close(h,original*(1-lam)+eye(2,dt)*original.trace()*(lam/2))
            assert h[0,0]*h[1,1] >= h[0,1]**2
            assert info["raw"] is None
            assert info["raw_exact"][0][1] == F(1.125)*F(1.5)*F(q)
    # Raw overflow need not poison a representable normalized contraction.
    w = eye(1)*2.**400
    assert bw.compute_fisher_weight_gram(w,[2.**500]).item() == 2.**800
    with pytest.raises(ValueError,match="raw"):
        bw.compute_fisher_weight_gram(w,[2.**500],return_info=True)


def test_shrunk_psd():
    for dt,q in ((D,Q),(S,2.**-149)):
        for n,x,y,j in [(3,1,4,11),(4,1,5,11),(8,1,10,5),(16,2,3,71),(32,2,4,71)]:
            v = t([x,y]+[0.]*(n-2),dt)
            h = torch.outer(v,v)
            assert torch.linalg.eigvalsh(bw.solve_bw_minimax_shrink(h,j/128).double())[0] > 0
            with pytest.raises(ValueError):
                bw.solve_bw_minimax_shrink(h*q,j/128)


def test_foreign_calibration():
    x,y = diag([1,16]*16),diag([16,1]*16)
    a = diag([1]*16+[256]*16)
    for src,donor in [(row(x,y),row(y,x)), (row(a,eye(32)),row(a.flip((0,1)),eye(32))),
                      (row(x,[x,y]),row(x,[y,x])),
                      (row(x,y,fisher_noise=dict(alpha_x=1.,alpha_w=0.)),
                       row(x,y,fisher_noise=dict(alpha_x=0.,alpha_w=1.)))]:
        assert src["gl_floor"] == donor["gl_floor"]
        own = src["options"]["cs_diag"]
        assert own.calibration_id == src["calibration_id"] != donor["calibration_id"]
        trimmed = dict(src,options={"cs_diag":replace(own,certified=False)})
        plan = bw.design_optimal_plan({"X":trimmed},1/64,allow_uncertified=True)
        assert plan["uncertified_selected"]
        src["options"]["cs_diag"] = donor["options"]["cs_diag"]
        with pytest.raises(ValueError, match="foreign"):
            bw.design_optimal_plan({"X":src},1/64)


def test_plan_layout_preflight():
    r = row(eye(32),eye(32),audit_policy="deferred")
    p = bw.design_optimal_plan({"a":r,"b":r},0.)
    audit = bw.ScaleAudit()
    with pytest.raises(ValueError):
        p.replay({"a":eye(32),"b":eye(16)},audit=audit)
    assert audit.groups == 0


def make_layer(weight, many, nested, scale=1., **extra):
    kw = dict(kind="cs_diag",solution=t([scale]*16,weight.dtype),quantizer="nvfp4",
              audit_policy="deferred",**extra)
    if many:
        heads = [nn.Linear(16,len(weight),bias=False,dtype=weight.dtype) for _ in range(2)]
        with torch.no_grad():
            for h in heads:
                h.weight.copy_(weight)
        m = bw.BWSharedInputGroup(heads,**kw)
    else:
        m = bw.BWLinear(weight,**kw)
    return (nn.Sequential(m) if nested else m),m


def test_load_atomic():
    clean = torch.ones(2,16,dtype=D)
    bad = lambda v: t([[2688.]*16,[v]*16])
    for many,nested,assign in itertools.product((False,True),repeat=3):
        for old,new,scale in [(bad(1e-6),clean,1.),(clean,bad(1e-8),1.),(clean,clean*2,2.)]:
            dst,m = make_layer(old,many,nested)
            src,_ = make_layer(new,many,nested,scale)
            before = copy.deepcopy(dst.state_dict())
            probe = t([[2688.]*16,[1e-8]*16])
            result = dst(probe)
            prefix = "0." if nested else ""
            for key,strict in (("extra",True),("input.extra",True),("input.extra",False),
                               ("input.deep.extra",True),(None,True)):
                data = src.state_dict()
                if key:
                    data[prefix+key] = t([0.])
                else:
                    del data[prefix+("weight_1" if many else "weight")]
                history = m.input.audit.finish(strict=False)
                with pytest.raises(RuntimeError):
                    dst.load_state_dict(data,assign=assign,strict=strict)
                assert history == m.input.audit.finish(strict=False)
                for k,v in dst.state_dict().items():
                    assert (v == before[k] if isinstance(v,dict) else torch.equal(v,before[k]))
                torch.testing.assert_close(dst(probe),result,rtol=0,atol=0)
            dst.load_state_dict(src.state_dict(),assign=assign,strict=False)
            assert m.input.weight_audit[2] == (1+int(many) if new[1,0]<1e-7 else 0)
            assert torch.equal(m.input.scale,t([1/scale]*16))


def test_precision_contract():
    e = eye(16,S)
    sample = e.clone()
    sample[0,0] = 1.003
    for many in (False,True):
        r = row(e,[e,e] if many else e,quantizer="nvfp4",compute_dtype=S,
                audit_policy="deferred",out_features=(16,16) if many else (16,))
        for kind in ("identity","shared_bw_full" if many else "bw_full"):
            op = r["options"][kind]
            assert op.certified
            obj = e
            if many:
                obj = [nn.Linear(16,16,bias=False,dtype=S) for _ in range(2)]
                with torch.no_grad():
                    for h in obj:
                        h.weight.copy_(e)
            expected = op.replay(obj)(sample)
            for build,forward in itertools.product((False,True),repeat=2):
                with torch.autocast("cpu",dtype=torch.bfloat16,enabled=build):
                    try:
                        layer = op.replay(obj)
                    except ValueError:
                        layer = None
                    assert layer is not None
                assert layer.get_extra_state()["compute_dtype"] == "torch.float32"
                assert all(buf.dtype == S for buf in layer.buffers())
                with torch.autocast("cpu",dtype=torch.bfloat16,enabled=forward):
                    assert layer.input.transform(sample).dtype == S
                    out = layer(sample)
                first = out[0] if many else out
                assert first.dtype == S and first[0,0] == sample[0,0]
                torch.testing.assert_close(out,expected,rtol=0,atol=0)
                restored = op.replay(obj)
                restored.load_state_dict(layer.state_dict())
                torch.testing.assert_close(restored(sample),expected,rtol=0,atol=0)


def test_dispatch_frozen():
    e = eye(32)
    layer = bw.BWLinear(e,audit_policy="deferred")
    probe = t([[6.,1.7]+[0.]*30])
    for key,value in (("mode","rms"),("kind","quarot"),("quantizer","nvfp4"),("dtype",S)):
        with pytest.raises(AttributeError):
            setattr(layer.input,key,value)
    fresh = bw.BWLinear(e,audit_policy="deferred")
    fresh.load_state_dict(layer.state_dict())
    assert torch.equal(fresh(probe),layer(probe))
    assert layer(probe)[0,:2].tolist() == [6.,1.5]


def test_one_sided_rate():
    fn = bw.gaussian_rate_distortion
    assert fn([2.**-537],math.nextafter(.5,0.)) == Q
    assert fn([2.**512],2.**-52).hex() == "0x1.ffffffffffffdp+1023"
    assert fn([2.**-537],.5) == 0.


def test_one_sided_tail():
    fn = bw.gaussian_rate_distortion
    for e in (-580,-700,-900,-1000,-1074):
        assert fn([2.**-537,2.**e],.25) == Q
    assert fn([2.**-537,0.],.25) == 0.


def test_unequal_midpoints():
    u = F(2)**-1077
    for m in range(1,64,2):
        low = (2-4*m*u)*2*m*u
        high = 4*m*u-(1+m*m)*u*u
        assert float(low) == float(high) == (m//2)*Q
        for s in (range(-3,4) if m == 3 else (0,)):
            assert bw.gaussian_bilinear_converse([m*2.**s,2.**s],538.5+s) == float(low)


def test_gaussian_overflow():
    with pytest.raises((ValueError,OverflowError)) as err:
        bw.gaussian_bilinear_converse([2.**505]*2_500_000+[2.**504],4.)
    assert isinstance(err.value,ValueError) and "FP64" in str(err.value)


def test_proxy_overflow():
    for score,base in ((1000.,10.),(2.,1e308)):
        try:
            bw.fisher_loss_proxy(score,1,1.,1.,ppl0=base,error_bound=.1)
        except (ValueError,OverflowError) as exc:
            assert isinstance(exc,ValueError)
        else:
            assert False, "PPL overflow was not refused"


def test_scaled_mse():
    x = t([2.**512,0.,0.,0.])
    try:
        actual = bw.measured_qdq_loss(x,x*0)
    except ValueError:
        actual = None
    assert actual == 2.**1022
    with pytest.raises(ValueError):
        bw.measured_qdq_loss(x[:1],x[1:2])
    with pytest.raises(ValueError):
        bw.measured_qdq_loss(t([math.nan]),t([0.]))


def test_reciprocal_trace():
    for e in (1020,1021,1022,1023):
        x,w = eye(4)*2.**-e,eye(4)*2.**e
        for sol in (bw.solve_bw_full(x,w),bw.solve_bw_minimax_ball(x,w,0.)):
            assert sol.certified and sol.gl_bound == sol.gl_floor
            assert float(sol.J) == pytest.approx(16.)
        radius = 2.**-512
        try:
            ball = bw.solve_bw_minimax_ball(x,w,radius)
        except ArithmeticError:
            ball = None
        assert ball is not None
        assert float(ball.gl_bound) == pytest.approx((4+2*radius*math.sqrt(2.**e))**2)


def test_frozen_regularization():
    for name in ("eps","reg_eps"):
        reg = t(.01)
        z = bw.solve_bw_full(eye(2),eye(2),**{name:reg})
        reg.fill_(.2)
        assert type(z.reg_eps) is float and z.reg_eps == .01 and not z.certified


def test_radius_scalar():
    for rho in (True,False,torch.tensor(True)):
        with pytest.raises(ValueError):
            bw.solve_bw_minimax_ball(eye(2),eye(2),rho)


def test_large_implicit():
    w = eye(128).repeat(2,1)*16
    for m in (245,256):
        z = bw.solve_bw_full_lowrank_w(eye(128),w[:m])
        assert not z.certified and "original-W" in z.certification_note
        if m == 256:
            assert float(z.J) == pytest.approx(32768.)


def test_cholesky_scale():
    for n in range(2,7):
        a = 2*eye(n)+.5
        z = bw.solve_bw_full(a*1e-100,a*1e100)
        assert z.certified and z.loewner_residual < 1e-12
    weak = t([[1,1-1e-6],[1-1e-6,1]])
    for x,w in [(diag([2.**500,2.**-500]),weak),(weak*1e-100,(2*eye(2)+.5)*1e100)]:
        for solve in (lambda: bw.solve_bw_full(x,w),lambda: bw.solve_bw_shared(x,[w]),
                      lambda: bw.solve_bw_dlr(x,w,rank=0)):
            try:
                z = solve()
            except ValueError:
                z = None
            assert z is not None and z.certified


def test_mp_blocks():
    u,v = t([1.,1.]),t([1.,-1.])
    x = (torch.outer(u,u)+2.**-51*torch.outer(v,v))*1e-100
    truth = 2*(F(x[0,0].item())-F(x[0,1].item()))
    block,ok = num.positive_blocks(x,num.root(x),v[:,None],1)
    assert ok and float(block[0]) == float(truth)


def test_fixed_range():
    x = float.fromhex("0x1.0cccccccccccdp+9")
    assert F(x)*5-2688 == F(2)**-43
    for peak in (math.nextafter(x,0.),x,math.nextafter(x,math.inf)):
        for mode in ("max","opt_e4m3","opt_e4m3_local"):
            audit = bw.ScaleAudit()
            bw.pack_nvfp4(t([[peak]*16]),mode,audit=audit,tensor_gain=5.)
            assert audit.finish(strict=False)["overflow"] == int(F(peak)*5 > 2688)


def test_rms_range():
    gen = torch.Generator().manual_seed(23)
    counts = [0,0]
    for _ in range(500):
        x = torch.randn(1,16,generator=gen,dtype=D)
        target = _exact_rms(x[0].tolist(),bw.NV_RMS_C)
        gain = 2688./target
        flag = int(F(target)*F(gain) > 2688)
        counts[flag] += 1
        audit = bw.ScaleAudit()
        wire = bw.pack_nvfp4(x,"rms",audit=audit,tensor_gain=gain)
        assert wire.scales.item() == 126
        assert audit.finish(strict=False)["overflow"] == flag
    assert min(counts) > 0


def nv_errors():
    # All bytes in units of 1/512, all E2M1 magnitudes doubled.
    scale = np.array([k if k<8 else (8+k%8)*2**(k//8-1) for k in range(127)],dtype=np.int64)
    levels = scale[:,None]*np.array([0,1,2,3,4,6,8,12])
    return ((np.arange(201)[:,None,None]-levels)**2).min(2)


def test_nv_exact_ties():
    e = nv_errors()
    err = e[67]+15*e[85]
    assert err.min() == 136 and np.flatnonzero(err==136).tolist() == [7,11,14,19,22]
    for values,den,k,expected in (([67]+[85]*15,1024,7,[56]+[84]*15),
                                   ([65,55]+[0]*14,32,42,[60,60]+[0]*14),
                                   ([65,55]+[0]*14,1024,5,[60,60]+[0]*14)):
        x = t([values])/den
        audit = bw.ScaleAudit()
        wire = bw.pack_nvfp4(x,"opt_e4m3",tensor_gain=1.,audit=audit)
        assert wire.scales.item() == k
        out = bw.unpack_nvfp4(wire,D)
        assert torch.equal(out,t([expected])/den)
        assert torch.equal(out,bw.quantize_nvfp4(x,"opt_e4m3",tensor_gain=1.))
        kw = dict(quantizer="nvfp4",mode="opt_e4m3",tensor_gain=1.,audit_policy="deferred")
        z = bw.BWLinear(x,**kw)
        for assign in (False,True):
            dst = bw.BWLinear(torch.ones_like(x),**kw)
            dst.load_state_dict(z.state_dict(),assign=assign)
            assert torch.equal(dst.weight,out)
            assert audit.finish(strict=False) == dst.input.audit.finish(strict=False)
            assert audit.finish(strict=False)["subnormal_scale"] == int(k<8)
            if k < 8:
                with pytest.raises(ArithmeticError):
                    dst.input.audit.finish()
            else:
                dst.input.audit.finish()


def test_nv_tie_sweep():
    e = nv_errors()
    for lo,hi,count in ((1,96,684),(97,200,807)):
        a,c = np.triu_indices(hi-lo+1,1)
        a,c = a+lo,c+lo
        rows,expected = [],[]
        for n in range(1,16):
            sums = n*e[a]+(16-n)*e[c]
            low = sums.argmin(1)
            same = sums == sums.min(1,keepdims=True)
            mask = (sums.min(1)>0) & np.any(same & (e[a]!=e[a,low,None]),1)
            rows.extend([[i]*n+[j]*(16-n) for i,j in zip(a[mask],c[mask])])
            expected.extend(low[mask].tolist())
        assert len(rows) == count
        got = bw.pack_nvfp4(t(rows)/1024,"opt_e4m3",tensor_gain=1.)
        assert got.scales.flatten().tolist() == expected


def test_nv_two_magnitudes():
    # Additional independent two-magnitude grid, including zero padding.
    e = nv_errors()
    a,c = np.unravel_index(np.arange(33540),(172,195))
    rows = torch.zeros(len(a),16,dtype=D)
    rows[:,0],rows[:,1] = t(a+1),t(c+1)
    expected = (e[a+1]+e[c+1]).argmin(1)
    got = bw.pack_nvfp4(rows/1024,"opt_e4m3",tensor_gain=1.)
    assert got.scales.flatten().tolist() == expected.tolist()


def test_nv_overlap():
    # Byte 3 and 5 have SSE 16 in grid units. Moving a lane below
    # 2 favors the reconstruction 0 over 3, by less than a sum ulp.
    a = math.nextafter(2.,0.)
    values = [a]+[2.]*3+[10.]*12
    def loss(k):
        step = k if k<8 else (8+k%8)*2**(k//8-1)
        return sum(min((F(x)-step*m)**2 for m in (0,1,2,3,4,6,8,12)) for x in values)
    assert min(range(127),key=loss) == 5
    assert bw.pack_nvfp4(t([values])/1024,"opt_e4m3",tensor_gain=1.).scales.item() == 5
    for direction,winner in ((0.,7),(math.inf,11)):
        x = t([[67]+[85]*15])/1024
        x[0,1] = math.nextafter(85/1024,direction)
        wire = bw.pack_nvfp4(x,"opt_e4m3",tensor_gain=1.)
        assert wire.scales.item() == winner


def test_fisher_delivered_trace():
    # Each entry fits; the delivered dtype's trace does not.
    for dt,e in ((D,511),(S,63)):
        with pytest.raises(ValueError,match="trace"):
            bw.compute_fisher_weight_gram(eye(4,dt)*2.**e,[1]*4,normalize=False)
