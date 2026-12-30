"""Round 5 hostile witnesses: original binary inputs, independent oracles, CPU only."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
import io
import itertools
import math
import sys

import mpmath
import pytest
import torch

import bw_precond as bw
from bw_precond import _numerics as num
from bw_precond.solvers import _sym

D = torch.float64
Q = 2.**-1074


def t(data):
    return torch.tensor(data, dtype=D, device="cpu")


def eye(n):
    return torch.eye(n, dtype=D, device="cpu")


def diag(x):
    return torch.diag(t(x))


def near(a, b):
    return math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=0.)


@pytest.mark.parametrize("n", [1,32])
def test_implicit_weight(n):
    h = eye(1)
    while len(h) < n:
        h = torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)))
    ref = 9*n*n*2.**-174
    for e in (0,60):
        x,w = eye(n)*2.**(900-2*e), h*(3*2.**(-537+e))
        explicit = bw.solve_bw_full(x,w.T@w/n)
        assert explicit.certified and near(explicit.J,ref)
        for lam in (.5,1.):
            full = bw.solve_bw_full_lowrank_w(x,w,lam)
            dlr = bw.solve_bw_dlr(x,W=w,rank=0,lam_w=lam)
            assert full.certified and dlr.certified
            assert near(full.gl_floor,ref) and near(full.J,ref) and near(dlr.J,ref)
            assert near(full.Tw[0,0],explicit.Tw[0,0])


def test_implicit_refusal():
    # 2.25q cannot be converted at the requested relative precision.
    x,w = eye(1)*2.**900, eye(1)*(1.5*2.**-537)
    for s in (bw.solve_bw_full_lowrank_w(x,w,.5),
              bw.solve_bw_dlr(x,W=w,rank=0,lam_w=.5)):
        assert not s.certified and "original-W" in s.certification_note


@pytest.mark.parametrize("n",[3,32])
def test_complementary_ldl(n):
    for e in (0,1):
        x = eye(n)*2.**(-175-e)
        x[2,2] = 2.**(900-e)
        h = 2*eye(n)
        h[2,:2] = h[:2,2] = 2.**-537
        h[2,2] = Q
        h *= 2**e
        k = h.clone()
        k[2,:2] *= -1
        k[:2,2] *= -1
        single,pair = bw.solve_bw_shared(x,[h]), bw.solve_bw_shared(x,[h,k])
        exact = (n-2+math.sqrt(2))**2
        assert single.infimum_only and near(single.gl_bound,exact*2.**-174)
        assert pair.certified and near(pair.gl_bound,2*n*n*2.**-174)
        assert near(pair.penalty_ratio,n*n/exact)
        if n == 32:
            row = bw.predict_layer(x,[h,k],ranks=(),iters=0)
            assert row["certified"] and near(row["sharing_penalty"],n*n/exact)


@pytest.mark.parametrize("n",[1,32])
def test_fractional_weighted_value(n):
    for e,count in itertools.product((0,64),(1,2)):
        c = 2.**(600-e)
        x,h = eye(n)*2.**-600, eye(n)*(.75*2.**(-474+e)/n**2)
        sol = bw.solve_bw_shared(x,[h]*count,[c]*count)
        assert sol.certified and near(sol.gl_bound,count*.75*2.**-474)
        assert sol.penalty_ratio >= 1 and near(sol.penalty_ratio,1.)
        if n == 32:
            row = bw.predict_layer(x,[h]*count,weights=[c]*count,ranks=(),iters=0)
            assert row["certified"] and near(row["sharing_penalty"],1)


@pytest.mark.parametrize("n,a,b,d,c,f",[
    (n,1e-100,1e-230,1.,c,1.) for n in (2,32) for c in (1e230,999e230)
]+[(2,1e-100,1e-224,1.,1e224,1.),(32,6.25e-164,6.25e-164,6.25e-164,1.6e163,1.6e163),
   (2,1e100,1e230,1.,1e-230,1.),(32,2.**-550,2.**-550,2.**-450,2.**200,1.)])
def test_sharing_units(n,a,b,d,c,f):
    x = eye(n)*a
    ref = n*n*F(a)*(F(c)*F(b)+F(f)*F(d))
    for hs,cs in (([eye(n)*b,eye(n)*d],[c,f]),([eye(n)*(b*c),eye(n)*(d*f)],None)):
        sol = bw.solve_bw_shared(x,hs,cs)
        assert sol.certified and near(sol.gl_bound,ref)
        assert sol.penalty_ratio >= 1 and near(sol.penalty_ratio,1.)
        if n == 32:
            r = bw.predict_layer(x,hs,weights=cs,ranks=(),iters=0)
            assert r["certified"] and r["gl_floor_resolved"] and near(r["sharing_penalty"],1)


def test_cancelling_fidelity():
    for vectors,z,step in (([[3,1,0,0],[0,1,3,0],[0,0,3,1]],[1,-3,1,-3],44),
                           ([[11,1,0],[0,1,11]],[1,-11,1],45)):
        x = sum(torch.outer(u,u)*2.**(1-step*i) for i,u in enumerate(t(vectors)))
        x[-1,-1] += 2.**(-step*len(vectors))
        ref = sum(F(v)*a*b for row,a in zip(x.tolist(),z) for v,b in zip(row,z))
        sol = bw.solve_bw_shared(x,[torch.outer(t(z),t(z))],[1.])
        assert ref == z[-1]**2*F(2)**(-step*len(vectors))
        assert sol.infimum_only and near(sol.gl_bound,ref) and sol.penalty_ratio == 1


def test_ldl_subnormal_squares():
    for p,v in ((3,[1,1,1]),(25,[3,4])):
        h = eye(len(v)+1)*(p*2.**100)
        h[-1,:-1] = h[:-1,-1] = t(v)*2.**-487
        h[-1,-1] = Q
        root = num._singular_root(h)
        assert torch.allclose(root[-1,:-1]*2.**537,t(v)/math.sqrt(p),rtol=1e-14,atol=0.)
        x = diag([2.**-1000]*len(v)+[2.**1000])
        sol = bw.solve_bw_shared(x,[h])
        assert sol.infimum_only and near(sol.gl_bound,2.**-74)


def test_midpoint():
    a = t([[2.**-1020,Q],[-Q,3*Q]])
    b = diag([1,2.**1020])
    assert torch.equal(_sym(a),diag([2.**-1020,3*Q]))
    for x in (a,diag([2.**-1020,3*Q])):
        sol = bw.solve_bw_full(x,b)
        assert sol.certified and near(sol.gl_floor,3*2.**-54)
    m = sys.float_info.max
    z = t([[-0.,m,5*Q],[m/2,3*Q,3*Q],[5*Q,Q,Q]])
    r = _sym(z)
    assert torch.signbit(r[0,0]) and r[0,1] == .75*m and r[1,2] == 2*Q
    assert r[0,2] == 5*Q and torch.equal(r,r.T)
    gram,info = bw.compute_fisher_weight_gram(diag([2.**-537,1]),[1,1],0,
                                              normalize=False,return_info=True)
    assert gram[0,0] == info["raw"][0,0] == Q


def test_odd_kron():
    a,b = diag([Q]+[2*Q]*31),eye(32)*2.**200
    ref = (1+31*math.sqrt(2))**2*2.**-874
    assert near(bw.solve_bw_full(a,b).gl_floor,ref)
    assert near(bw.solve_bw_dkron(a,b).J,ref)
    assert near(bw.predict_layer(a,b,ranks=())["gl_floor"],ref)


def test_orthogonal_abstention():
    h = 2.**52
    a,b = [torch.kron(eye(16),t([[h,s*(h-1)],[s*(h-1),h]])) for s in (1,-1)]
    r = bw.predict_layer(a,b,quantizer="nvfp4",ranks=(),iters=0)["orthogonal"]
    assert r["schur_horn"] is None
    feasible = 2*16**2*(2*int(h)-1)
    for k in ("lower_bound","schur_horn"):
        assert r[k] is None or r[k] <= feasible


def test_trace_range():
    a = eye(2)*2.**511
    try:
        r = bw.orthogonal_wall(a,a,1)
    except ValueError:
        r = None
    assert r is not None
    assert all(r[k] == 2.**1023 for k in ("haar","trace_invariant","schur_horn"))


def test_shrink_range():
    for v,lam in itertools.product((2.**1023,Q,3*Q),(0.,.5,1.)):
        a = eye(2)*v
        # This isotropic input must succeed. A split rounding can also
        # trigger the R7 lost-trace gate: that refusal violates the oracle
        # just as much as a silently wrong tensor.
        try:
            result = bw.solve_bw_minimax_shrink(a,lam)
        except ValueError:
            result = None
        assert result is not None and torch.equal(result,a)
    assert torch.equal(bw.solve_bw_minimax_shrink(diag([Q,5*Q]),.5),diag([2*Q,4*Q]))


def test_cs_range():
    assert near(bw.cs_diagonal(t([[2.**1020]]),t([[Q]])).item(),2.**523.5)
    assert near(bw.cs_diagonal(t([[Q]]),t([[2.**1020]])).item(),2.**-523.5)


def test_rms_lifts():
    z = torch.zeros(2,16,dtype=D)
    z[:,0] = t([2688*Q,23*Q])
    a = bw.ScaleAudit()
    wire = bw.pack_nvfp4(z,"rms",audit=a)
    assert wire.global_scale == Q and wire.scales[1,0] == 66
    y = bw.quantize_nvfp4(z,"rms")
    assert y[1,0] == 12*Q and torch.equal(y,bw.unpack_nvfp4(wire,D))
    assert a.finish()["groups"] == 2
    x = t([[5*Q]+[0.]*31])
    assert bw.pack_mxfp4_with_scale(x,"rms",rms_c=2.**1023)[0,0,0] == 73


@pytest.mark.parametrize("dt",[torch.float32,torch.bfloat16])
def test_mx_ceiling(dt):
    for peak in (7.5*2.**125,torch.finfo(dt).max):
        x = torch.full((1,32),peak,dtype=dt)
        a = bw.ScaleAudit()
        y = bw.quantize_mxfp4(x,"opt_e8m0",audit=a)
        assert torch.equal(y,bw.quantize_mxfp4(x,"ocp"))
        assert a.finish()["overflow"] == 0
        assert torch.equal(y,bw.quantize_mxfp4(x,"opt_e8m0"))


def test_mx_search():
    for v,expected in ((.25,126),(math.nextafter(.25,0),127)):
        x = t([[4.,v]+[.25]*15+[0.]*15])
        assert bw.pack_mxfp4_with_scale(x,"opt_e8m0")[0,0,0] == expected


def test_nv_block_local():
    z = t([[6*2.**-540]*16])
    for x in (z,torch.cat((z,torch.ones_like(z)))):
        wire = bw.pack_nvfp4(x,"opt_e4m3",tensor_gain=2.**540)
        assert wire.scales[0,0] == 56
        assert torch.equal(bw.unpack_nvfp4(wire,D)[:1],z)


def test_nv_counters():
    for x,g,k in ((torch.full((1,16),65504.,dtype=torch.float16),1e-6,"overflow"),
                  (t([[268800*Q]*16,[Q]*16]),None,"underflow")):
        a = bw.ScaleAudit()
        wire = bw.pack_nvfp4(x,tensor_gain=g,audit=a)
        r = a.finish(strict=False)
        assert r[k] == 1 and r["subnormal_scale"] == 0
        if g:
            assert not wire.scales.any()


@pytest.mark.parametrize("mode",["max","rms"])
def test_dynamic_coverage(mode):
    c = 1. if mode == "max" else bw.NV_RMS_C
    for m in (1345,1537,1538,1539,2688,2689,3000,4000,4031,4032,5376,6719,6720):
        x = t([[m*Q]*16])
        a,b = bw.ScaleAudit(),bw.ScaleAudit()
        wire = bw.pack_nvfp4(x,mode,audit=a)
        assert max(m,round(m*c)) <= 2688*int(float(wire.global_scale)/Q)
        y = bw.quantize_nvfp4(x,mode,audit=b)
        assert torch.equal(y,bw.unpack_nvfp4(wire,D)) and a.finish() == b.finish()
        if m in (4031,4032,1538,1539):
            kw = dict(quantizer="nvfp4",mode=mode,audit_policy="deferred")
            layer = bw.BWLinear(x,**kw)
            other = bw.BWLinear(torch.ones_like(x),**kw)
            other.load_state_dict(layer.state_dict(),assign=True)
            assert torch.equal(y,layer.weight) and torch.equal(y,other.weight)
            assert a.finish() == layer.input.audit.finish() == other.input.audit.finish()
    z = torch.full((1,16),.3)
    bw.pack_nvfp4(z,mode,audit=(a:=bw.ScaleAudit()))
    assert a.finish()["overflow"] == 0


def test_scalar_policies():
    x = t([[math.nextafter(800.,math.inf)]*16])
    for g in (3.,torch.tensor(3.)):
        assert bw.pack_nvfp4(x,tensor_gain=g).scales.item() == 125
    gain = t(1.)
    kw = dict(quantizer="nvfp4",audit_policy="deferred")
    a = bw.BWLinear(eye(16),tensor_gain=gain,**kw)
    op = bw.predict_layer(eye(16),eye(16),tensor_gain=gain,ranks=(),**kw)["options"]["identity"]
    saved = a.get_extra_state()
    ones = t([[1.]*16])
    before = a(ones)
    gain.fill_(3.)
    assert torch.equal(a(ones),before) and op.tensor_gain == 1.
    assert type(saved["tensor_gain"]) is float and saved["tensor_gain"] == 1.
    stream = io.BytesIO()
    torch.save(a.state_dict(),stream)
    stream.seek(0)
    payload = torch.load(stream,weights_only=True,map_location="cpu")
    b = bw.BWLinear(eye(16),tensor_gain=3.,**kw)
    with pytest.raises(RuntimeError):
        b.load_state_dict(payload)
    a.input.audit.finish()


def menu(normalization=1., scale=1., **kw):
    return bw.predict_layer(diag([1]*16+[256]*16)*scale,eye(32),ranks=(),iters=0,
                            fisher_normalization=normalization,**kw)


def test_dp_64():
    s,b = diag([14]*32+[1]*32),eye(64)*2.**30
    rows = {k:bw.predict_layer(g,g,ranks=(),iters=0) for k,g in (("B",b),("s",s),("t",s))}
    for order in itertools.permutations(rows):
        p = bw.design_optimal_plan({k:rows[k] for k in order},.042)
        feasible = [(sum(F(o.E_block) for o in z),sum(o.flops.extra for o in z))
                    for z in itertools.product(*(rows[k]["options"].values() for k in order))
                    if all(o.certified for o in z) and sum(o.flops.extra for o in z) <= 1032]
        assert len(feasible) == 23 and min(feasible) == (2**71+230400,1024)
        assert p["assignment"]["s"] == p["assignment"]["t"] == "quarot"
        assert p["spent"] == 1024 and p["budget"] == 1032
        assert p["distortion"] == float(2**71+230400)
        assert p["cs_distortion"] == float(2**71+403456)


def test_dp_32():
    a = bw.predict_layer(eye(32),eye(32),ranks=(),iters=0,fisher_normalization=2.**61)
    rows = dict(A=a,B=menu(),C=menu())
    for order in itertools.permutations(rows):
        p = bw.design_optimal_plan({k:rows[k] for k in order},1/128)
        assert p["budget"] == 48 and p["spent"] == 32
        assert p["distortion"] == float(2**71+205568)
        assert p["cs_distortion"] == float(2**71+2*73984)
        assert sorted(p["assignment"].values()) == ["cs_diag","identity","identity"]
    huge = bw.predict_layer(eye(32),eye(32),ranks=(),iters=0,fisher_normalization=2.**1013)
    with pytest.raises(ValueError,match="FP64"):
        bw.design_optimal_plan(dict(a=huge,b=huge),0.)


def test_fisher_walsh():
    a = diag([16]*32+[1]*32)*2.**-500
    for b in (0,100):
        r = bw.predict_layer(a,a,ranks=(),iters=0,fisher_normalization=2.**-b,
                             fisher_noise=dict(alpha_x=2.**b,alpha_w=0.))
        for key,v in (("identity",4112),("cs_diag",4112),("quarot",2312)):
            assert r["options"][key].certified
            assert r["fisher_proxy"][key]["conditional_quadratic"] == v*2.**-1000
        p = bw.design_optimal_plan({"x":r},.07,objective="fisher")
        assert not p["uncertified_selected"] and p["budget"] == 573
        assert p["assignment"]["x"] == "quarot" and p["spent"] == 512


def test_fisher_range():
    r = menu(2.**-400,2.**-750,fisher_noise=dict(alpha_x=2.**750,alpha_w=0.))
    p = bw.design_optimal_plan({"B":r},1/64,objective="fisher")
    assert near(r["fisher_proxy"]["identity"]["conditional_quadratic"],7.962048976930198e-118)
    assert near(p["distortion"],4.476716253565812e-118) and p["assignment"]["B"] == "cs_diag"
    proxy = bw.fisher_loss_proxy
    assert proxy(2.**970,1,2.**-100,0,normalization=2.**100)["conditional_quadratic"] == 2.**969
    assert proxy(Q,32,0,0)["conditional_quadratic"] == 0.
    with pytest.raises(ValueError):
        proxy(Q,32,Q,0)


def test_menu_validation():
    row = menu()
    with pytest.raises(ValueError):
        bw.design_optimal_plan({"a":dict(row,gl_floor=True)})
    op = replace(row["options"]["identity"],fisher_normalization=0.)
    with pytest.raises(ValueError):
        op.validate()
    with pytest.raises(ValueError):
        bw.design_optimal_plan({"a":dict(row,options=dict(row["options"],identity=op))})
    row = menu(fisher_noise=dict(alpha_x=1.,alpha_w=1.))
    row["fisher_proxy"]["identity"]["conditional_quadratic"] = 0.
    with pytest.raises(ValueError):
        bw.design_optimal_plan({"a":row},objective="fisher")


def test_snapshot():
    row = menu()
    p = bw.design_optimal_plan({"B":row},1/64)
    assert p["spent"] == 32 and near(p["distortion"],73984)
    op = row["options"]["cs_diag"]
    assert p["selected"]["B"].solution.data_ptr() != op.solution.data_ptr()
    op.solution.fill_(1.)
    layer = p.replay({"B":eye(32)})["B"]
    assert layer.input.scale[-1] == .25
    with pytest.raises(ValueError):
        bw.design_optimal_plan({"B":row},1/64)


def test_replay_binding():
    row = menu()
    p = bw.design_optimal_plan({"B":row},1/64)
    assert row["options"]["bw_full"].flops.extra == 2048
    for key,value in (("spent",0),("budget",0),("budget",33),("cs_distortion",0.),("distortion",131584),
                      ("assignment",dict(B="bw_full")),("uncertified_selected",True),
                      ("selected",dict(B=row["options"]["bw_full"]))):
        q = deepcopy(p)
        q[key] = value
        with pytest.raises(ValueError):
            q.replay({"B":eye(32)})
    for name in ("solution","x_blocks"):
        q = deepcopy(p)
        getattr(q["selected"]["B"],name).mul_(2)
        with pytest.raises(ValueError):
            q.replay({"B":eye(32)})


def test_overlapping_load():
    def group(values):
        heads = []
        for v in values:
            head = torch.nn.Linear(32,1,bias=False,dtype=D)
            with torch.no_grad():
                head.weight.fill_(v)
            heads.append(head)
        return bw.BWSharedInputGroup(heads,audit_policy="deferred")
    a,b = group([1.,2.]),group([2.,1.])
    payload = b.state_dict()
    payload["weight_0"],payload["weight_1"] = a.weight_1,a.weight_0
    try:
        a.load_state_dict(payload)
    except RuntimeError:
        assert a.weight_0[0,0] == 1 and a.weight_1[0,0] == 2
    else:
        assert torch.equal(a.weight_0,b.weight_0) and torch.equal(a.weight_1,b.weight_1)
    a(eye(32))
    a.input.audit.finish()


def test_cast_before_quantizing():
    audit = bw.ScaleAudit()
    with pytest.raises(ValueError):
        bw.BWLinear(eye(32),kind="cs_diag",solution=t([2.**-130]*32),
                    compute_dtype=torch.float32,audit=audit)
    assert audit.groups == 0


def test_frozen_dtype():
    a = bw.BWLinear(eye(32))
    for fn in (a.float,lambda:a.to(torch.float32)):
        with pytest.raises(RuntimeError):
            fn()
        assert a.weight.dtype == a.input.dtype == a(eye(32)).dtype == D
        assert a.get_extra_state()["compute_dtype"] == str(D)


def test_external_commit():
    audit = bw.ScaleAudit()
    old = audit.finish()
    with pytest.raises(ValueError):
        bw.BWLinear(t([[1e76]*32]),bias=t([1,2]),audit=audit)
    assert audit.finish(strict=False) == old


def test_gaussian_upper():
    v = [2.**511]*4+[i*2.**484 for i in (67108426,242460,566,32)]
    exact = sum(F(s)**2 for s in v)-F(v[0])**2/4
    assert exact == F(sys.float_info.max)-4*2**971
    try:
        result = bw.gaussian_bilinear_converse(v,1/16)
    except ValueError:
        result = None
    assert result is not None and F(result) == exact
    for n,r in ((12,1.2230605754934667),(16,1.4499843134764976)):
        c = mpmath.mp.clone()
        c.dps = 100
        u = c.power(2,-2*c.mpf(r))
        oracle = n*u*(2-u)*2**1022
        assert 1-u+2*u*c.log(u)>0
        if oracle > sys.float_info.max:
            with pytest.raises(ValueError):
                bw.gaussian_bilinear_converse([2.**511]*n,r)
        else:
            assert bw.gaussian_bilinear_converse([2.**511]*n,r) == float(oracle)
    with pytest.raises(ValueError):
        bw.gaussian_spectrum_free_bound([1e308,1e308],0.)
    s = math.sqrt(sys.float_info.max)
    assert bw.gaussian_rate_distortion([s],0.) == s*s


def test_gaussian_lower():
    u = F(2)**-1076
    assert bw.gaussian_bilinear_converse([1.]*3,538.) == float(3*u*(2-u)) == Q
    s = 1.2*2.**-537
    for fn in (bw.gaussian_bilinear_converse,bw.gaussian_rate_distortion):
        assert fn([s]*32,0.) == float(32*F(s)**2) == 46*Q

def test_lost_target():
    a = bw.ScaleAudit()
    bw.pack_mxfp4_with_scale(t([[Q]+[0.]*31]),"rms",rms_c=1.,audit=a)
    assert a.finish(strict=False)["underflow"] == 1


def test_penalty_guard(monkeypatch):
    original = num.psd_value
    def wrong(x,w,lx,lw,coefficient=1.):
        v = original(x,w,lx,lw,coefficient)
        return v*2 if w[0,0] == 1 else v
    monkeypatch.setattr(num,"psd_value",wrong)
    with pytest.raises(ValueError,match="comparison"):
        bw.solve_bw_shared(eye(2),[eye(2),eye(2)])


def test_substitution_preflight():
    op = menu()["options"]["cs_diag"]
    forged = replace(op,solution=torch.ones_like(op.solution))
    with pytest.raises(ValueError):
        forged.replay(eye(32))
    forged = replace(op,score=replace(op.score,duality_residual=math.nan))
    with pytest.raises(ValueError):
        forged.validate()


def test_gaussian_prefix_controls():
    for k in (8,16,32):
        v = [2.**511]*k+[2.**510]
        got = bw.gaussian_bilinear_converse(v,4.)
        assert near(got,256*bw.gaussian_bilinear_converse([s/16 for s in v],4.))
        assert got >= bw.gaussian_rate_distortion(v,4.)
    for v in ([1e154]*3,[1e154,1e154,9.9e153]):
        assert bw.gaussian_bilinear_converse(v,.8) >= bw.gaussian_rate_distortion(v,.8)
    for r in (1e-308,5e307,1e308):
        assert bw.gaussian_bilinear_converse([1.,2.],r) >= bw.gaussian_rate_distortion([1.,2.],r)


@pytest.mark.parametrize("dtype",[D,torch.float32])
def test_mx_byte_count(dtype):
    x = torch.full((1025,32),.25*2.**-126,dtype=dtype)
    x[:,0] = torch.linspace(4.,7.999,1025,dtype=dtype)*2.**-126
    a = bw.ScaleAudit()
    z = bw.pack_mxfp4_with_scale(x,"opt_e8m0",audit=a)
    assert a.finish(strict=False)["subnormal_scale"] == int((z[:,0,0]==0).sum()) == 121


def test_bures_distance_control():
    c = mpmath.mp.clone()
    c.dps = 100
    a,b = t([[3,1],[1,2]]),t([[1.5,-.2],[-.2,4]])
    x,w = c.matrix(a.tolist()),c.matrix(b.tolist())
    def tr(z):
        return z[0,0]+z[1,1]
    for r in (0.,.1,1e-9,5.):
        p = bw.solve_bw_minimax_ball(a,b,r)
        m = c.matrix(p.M.tolist())
        for y,z in ((m*w*m,p.metric_distance),(c.matrix(p.adverse_covariance.tolist()),p.stored_distance)):
            f = c.sqrt(tr(x*y)+2*c.sqrt(c.det(x)*c.det(y)))
            assert abs(float(c.sqrt(max(0,tr(x+y)-2*f)))-z) < 1e-14
