"""Round 8: source inertia, projection, input boundaries, wire and local state."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import math
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond import _numerics as num
from bw_precond.layers import smooth_diagonal

D = torch.float64
Q = math.ulp(0.)
EPS = 2.**-52
FLAGS = (False, True)


def eye(n):
    return torch.eye(n, dtype=D)


def t(a):
    return torch.tensor(a, dtype=D)


def refused(fn):
    try:
        fn()
    except ValueError:
        return
    except Exception as exc:
        assert False, f"wrong boundary exception: {exc!r}"
    assert False, "invalid input silently accepted"


def test_inertia_before_rounding():
    a = t([[1-EPS/2, 1.], [1+EPS, 1+EPS]])
    b = a.clone()
    b[1,0] = 1.
    assert F(float(a[0,0]))-1 == -F(EPS)/2
    assert bw.solve_bw_full(b,b).certified
    for x,w in ((a,b), (Q*t([[2,2],[3,3]]), Q*t([[2,2],[2,3]]))):
        for f in (bw.solve_bw_full, bw.cs_diagonal, bw.solve_bw_minimax_ball,
                  lambda h,j: bw.solve_bw_full(h,j,reg_eps=.1),
                  lambda h,j: bw.solve_bw_dlr(h,j,0),
                  lambda h,j: bw.solve_bw_dkron(h,j,iters=0,mix=False),
                  lambda h,j: bw.solve_bw_shared(h,[j]),
                  lambda h,j: bw.solve_bw_shared(j,[j,h]),
                  lambda h,j: bw.solve_bw_minimax_shrink(h,0.)):
            refused(lambda: f(x,w))
        X, W = [torch.block_diag(h,eye(30)) for h in (x,w)]
        for heads in (W,[W,W]):
            refused(lambda: bw.design_optimal_plan({"x":dict(Hx=X,Hw=heads,ranks=(),iters=0)},0))
        refused(lambda: bw.predict_layer(W,[W,X],ranks=(),iters=0))
    # A narrower cast must not erase the source skew.
    h = eye(2)
    h[0,1],h[1,0] = .5, math.nextafter(.5,1.)
    refused(lambda: bw.solve_bw_dlr(h,eye(2),1,dtype=torch.float32))


def test_nonrepresentable_center():
    a = torch.diag(t([Q,Q,1.]))
    a[0,1] = Q
    b = torch.diag(t([2.**1022]*2+[2.**-120]))
    for scale in (1.,2.):
        refused(lambda: bw.solve_bw_full(a*scale,b/scale))
        refused(lambda: bw.solve_bw_shared(a*scale,[b/scale]))
    h = t([[2.**-1020,Q],[-Q,3*Q]])
    assert bw.solve_bw_full(h, torch.diag(t([1.,2.**1020]))).certified


def test_auxiliary_inertia():
    for z in ([[1,1],[1,1-EPS]], [[4,0],[0,-Q]], [[1,1e-8],[1e-8,0]],
              [[1,1e-8],[1e-8,1e-17]], [[1e-40,1e10],[1e10,1e40]]):
        a = t(z)
        refused(lambda: bw.compute_block_balancer(a,1))
        refused(lambda: bw.orthogonal_wall(a,eye(2),1))
        refused(lambda: bw.orthogonal_wall(eye(2),a,2))
    h = t([[1,1],[1,1]])
    q = bw.compute_block_balancer(h,1)
    torch.testing.assert_close(q.T@q,eye(2))
    assert bw.orthogonal_wall(h,h,1)["schur_horn"] is None


def test_zero_shared():
    z = eye(2)*0
    for a in (eye(2), t([[1,.9999],[.9999,1]]), t([[1,1-EPS],[1-EPS,1]])):
        try:
            res = bw.solve_bw_shared(a,[z,z])
            floor = num.floor(a,z,num.root(a),z)
        except Exception as exc:
            assert False, repr(exc)
        s = res.solution
        assert res.attained and not res.certified and res.penalty_ratio is None
        assert s.duality_residual == s.inverse_residual == 0.
        assert "zero aggregate" in res.certification_note
        assert s.gl_floor == floor == s.J == s.E_block == 0.
        assert torch.equal(s.Tx,eye(2)) and torch.equal(s.Tw,eye(2))
    singular = bw.solve_bw_shared(eye(2),[t([[1,1],[1,1]])])
    assert singular.infimum_only and singular.solution is None


def test_spread_precision():
    a = t([[2.**-400,.5],[.5,2.**400]])
    l = num.root(a)
    orig = num._mp_chol
    with patch.object(num, "_mp_chol", wraps=orig) as chol:
        f = num.floor(a,eye(2),l,eye(2))
        b, good = num.positive_blocks(a,l,2*eye(2),1)
    assert good and f == 2.**400 and torch.equal(b,4*a.diagonal())
    assert len(chol.call_args_list) == 3
    assert all(c.args[0].prec >= 1056 for c in chol.call_args_list)


def test_mixed_projection():
    for e in (35,80):
        a = t([[10.**-e,.5],[.5,10.**e]])
        x = torch.block_diag(*([a]*4))
        try:
            dlr = bw.solve_bw_dlr(a,eye(2),rank=1)
            kron = bw.solve_bw_dkron(x,eye(8))
        except Exception as exc:
            assert False, repr(exc)
        for s,scale in ((dlr,1),(kron,16)):
            assert s.certified and s.duality_residual < 2e-10
            assert math.isclose(float(s.J),scale*10.**e,rel_tol=2e-10)
            assert (s.Tx@s.Tw.T-eye(len(s.Tx))).abs().max() < 2e-10


def bad_scalars():
    return (True,False,torch.tensor(True),t([1.,2.]),"0.1",math.nan,math.inf,np.bool_(True),np.complex128(.5+3j))


def test_bind_scalars():
    a,w = eye(4),eye(32)
    for z in bad_scalars():
        for fn in (lambda: bw.solve_bw_minimax_ball(a,a,z),
                   lambda: bw.solve_bw_dkron(a,a,2,2,tol=z),
                   lambda: bw.solve_bw_full_lowrank_w(a,a,z),
                   lambda: bw.compute_fisher_weight_gram(a,[1]*4,z),
                   lambda: bw.quantize_mxfp4(w,rms_c=z),
                   lambda: bw.quantize_nvfp4(w,tensor_gain=z),
                   lambda: bw.gaussian_rate_distortion([1],z)):
            refused(fn)
    assert bw.solve_bw_dkron(a,a,2,2,tol=t(.01)).certified
    assert bw.solve_bw_minimax_ball(a,a,np.float64(.5)).certified


def test_spectrum():
    for fn in (bw.gaussian_rate_distortion, bw.gaussian_bilinear_converse, bw.gaussian_spectrum_free_bound):
        for bad in ([True,False],torch.tensor([True]),["1","2"],[1,np.bool_(True)],
                    t([[1],[2]]),t(1.),[math.inf],[math.nan],[t([1.])],"12"):
            refused(lambda: fn(bad,1.))
        assert fn(t([1.,2.]),t(.5)) == fn([1,2],.5)


def test_smoothing():
    a,p = eye(32),torch.ones(32,dtype=D)
    for z in bad_scalars():
        refused(lambda: smooth_diagonal(p,p,z))
        refused(lambda: bw.BWLinear(a,kind="sq_h32",x_peak=p,alpha=z))
    for z in (p.bool(),p.long(),p[:1],p*math.nan,p*0):
        refused(lambda: smooth_diagonal(z,p))
        refused(lambda: bw.predict_layer(a,a,ranks=(),iters=0,x_peak=p,w_peak=z))
    assert torch.equal(smooth_diagonal(p,p,t(.5)),p)


def test_proxy_scalars():
    kw = dict(E_block=1., group_size=32, alpha_x=.1, alpha_w=.2, normalization=1.,ppl0=2.,error_bound=.1)
    for z in bad_scalars():
        for key in kw:
            refused(lambda: bw.fisher_loss_proxy(**{**kw,key:z}))
    assert bw.fisher_loss_proxy(**kw) == bw.fisher_loss_proxy(**{**kw,"ppl0":t(2.)})


def test_planning_scalars():
    a = eye(32)
    row = bw.predict_layer(a,a,ranks=(),iters=0)
    for z in bad_scalars():
        refused(lambda: bw.design_optimal_plan({"A":row},z))
    for z in ((1,True),(0,False),(True,1),(0,np.bool_(False)),(1,1.)):
        refused(lambda: bw.predict_layer(a,a,ranks=z,iters=0))
    try:
        p = bw.design_optimal_plan({"A":row},torch.tensor(.05))
    except Exception as exc:
        assert False, repr(exc)
    assert p["budget"] == 102 and not p["uncertified_selected"]
    refused(lambda: bw.design_optimal_plan({"A":row},0.,allow_uncertified=1))


def test_dimensions():
    for a in (t(1.),t([1.]),t([[1.,2.]]),eye(32).bool(),None):
        for f in (lambda: bw.solve_bw_dlr(a,eye(32)),lambda: bw.solve_bw_dlr_path(a,eye(32),[0]),
                  lambda: bw.solve_bw_full_lowrank_w(a,eye(32)),lambda: bw.predict_layer(a,eye(32))):
            refused(f)


def test_gaussian_ceiling():
    for coeff,n in (([64977878]*3+[31387298,2564,57,3,2],16),([47453132,8779,70,9],8)):
        u = F(1,4**(n//8))
        total = 2*(1<<1024)*u*(2-u)+(1<<970)*sum(c*c for c in coeff)
        assert total == sys.float_info.max
        v = [2.**512]*2+[c*2.**485 for c in coeff]
        v += [0.]*(n-len(v))
        try:
            got = bw.gaussian_bilinear_converse(v,.25)
        except Exception as exc:
            assert False, repr(exc)
        assert got == sys.float_info.max
        for extra in (Q,1.,2.**300,2.**490):
            refused(lambda: bw.gaussian_bilinear_converse(v[:-1]+[extra],.25))
        v[2] = math.nextafter(v[2],0.)
        assert bw.gaussian_bilinear_converse(v,.25) <= sys.float_info.max


def test_measured_integer():
    a = torch.tensor([2**53,2**53+1,-2**60])
    b = torch.tensor([2**53+1,2**53,-2**60+8])
    assert bw.measured_qdq_loss(a,b) == 22
    row = bw.predict_layer(eye(32),eye(32),ranks=(),iters=0,measured_outputs={"identity":(a,b)})
    assert row["measured_qdq"]["identity"] == 22
    assert bw.measured_qdq_loss(torch.tensor([2**62]),torch.tensor([2**62+1])) == 1
    refused(lambda: bw.measured_qdq_loss(a.bool(),b.bool()))
    refused(lambda: bw.measured_qdq_loss(t([math.inf]),t([0.])))


def test_measured_rounding():
    for y,expected in ((-2.**-600,Q),(-Q,Q),(0.,0.),(Q,0.)):
        assert bw.measured_qdq_loss(t([2.**-537,0.]),t([y,0.])) == expected


def test_wire():
    x = torch.cat((torch.ones(16),torch.full((16,),2.))).reshape(1,32)
    wire = bw.pack_nvfp4(x)
    b,c,s = wire
    for key,bad in (("data",(b.int(),b[:,:9],b.ravel(),b[:,:0])),
                    ("scales",(c[:,:1],c.repeat(1,2),c.int(),c.T,c.flatten(),c*0+127)),
                    ("global_scale",(-s,s*0,s*math.inf,s*math.nan,s.half(),s.view(1),s.repeat(2),1.))):
        for value in bad:
            refused(lambda: bw.unpack_nvfp4(wire._replace(**{key:value})))
    refused(lambda: bw.unpack_nvfp4(wire,torch.int32))
    huge = wire._replace(data=b*0, global_scale=t(sys.float_info.max))
    with pytest.raises(ValueError) as exc:
        bw.unpack_nvfp4(huge,D)
    assert "decoder step" in str(exc.value)  # before multiplying any lane
    for dt in (D,torch.float32,torch.float16,torch.bfloat16):
        for z in (x,x.ravel(),x.view(1,1,32),x[:0]):
            z = z.to(dt)
            assert torch.equal(bw.unpack_nvfp4(bw.pack_nvfp4(z),dt),bw.quantize_nvfp4(z))


def unit(many,nested,deferred,src=False,strided=False):
    w = torch.arange(64,dtype=D).reshape(32,2).T if strided else torch.full((2,32),4. if src else 1.,dtype=D)
    b = torch.full((4,),2. if src else 1.,dtype=D)[::2]
    kw = {"audit_policy":"deferred" if deferred else "raise"}
    if not strided:
        kw.update(kind="cs_diag",solution=torch.full((32,),2. if src else 1.,dtype=D))
    if many:
        heads = [nn.Linear(32,2,dtype=D) for _ in range(2)]
        for h in heads:
            h.weight,h.bias = nn.Parameter(w),nn.Parameter(b)
        layer = bw.BWSharedInputGroup(heads,**kw)
    else:
        layer = bw.BWLinear(w,b,**kw)
    return (nn.Sequential(layer) if nested else layer),layer


def refs(op):
    return tuple((id(b),b.data_ptr()) for b in op.buffers())


def test_reused_assignment():
    for many,nested,fail,deferred in product(FLAGS,repeat=4):
        src,_ = unit(many,nested,deferred,True)
        target,_ = unit(many,nested,deferred)
        sd = deepcopy(src.state_dict())
        key = "0.input" if nested else "input"
        if fail:
            for path in (key, "0" if nested else ""):
                sd._metadata[path]["version"] = 0
                with pytest.raises(RuntimeError):
                    target.load_state_dict(sd,assign=True)
                sd._metadata[path]["version"] = 1
                assert "assign_to_params_buffers" not in sd._metadata[path]
            sd[key+".scale"][0] = 0.
            with pytest.raises(RuntimeError):
                target.load_state_dict(sd,assign=True)
            sd[key+".scale"][0] = .5
        else:
            held = tuple(target.buffers())
            target.load_state_dict(sd,assign=True)
            assert all(a is not b for a,b in zip(held,target.buffers()))
        dst,_ = unit(many,nested,deferred)
        before = refs(dst)
        dst.load_state_dict(sd,assign=False)
        assert refs(dst) == before
        assert all(torch.equal(a,b) for a,b in zip(dst.buffers(),src.buffers()))
    src,_ = unit(False,False,False,True)
    sd = src.state_dict()
    sd._metadata[""]["assign_to_params_buffers"] = True
    dst,_ = unit(False,False,False)
    before = refs(dst)
    dst.load_state_dict(sd,assign=False)
    assert refs(dst) == before


def test_layout():
    for many,nested,deferred,assign in product(FLAGS,repeat=4):
        dst,_ = unit(many,nested,deferred,strided=True)
        assert all(b.is_contiguous() for b in dst.buffers())
        sd = dst.state_dict()
        before = refs(dst)
        dst.load_state_dict(sd,assign=assign)
        assert assign or refs(dst) == before
        assert all(torch.equal(v,sd[k]) for k,v in dst.named_buffers())


def test_tagged_source():
    class Tagged(torch.Tensor):
        pass
    for many,nested in product(FLAGS,repeat=2):
        dst,_ = unit(many,nested,False)
        src,_ = unit(many,nested,False,True)
        sd = src.state_dict()
        key = ("0." if nested else "")+"input.scale"
        sd[key] = sd[key].as_subclass(Tagged)
        before = refs(dst)
        with pytest.raises(RuntimeError):
            dst.load_state_dict(sd,assign=True)
        assert refs(dst) == before
        sd[key] = nn.Parameter(sd[key].as_subclass(torch.Tensor))
        dst.load_state_dict(sd,assign=True)
        assert all(type(b) is torch.Tensor for b in dst.buffers())
        dst(torch.ones(1,32,dtype=D))
        dst.load_state_dict(src.state_dict(),assign=False)


def test_write_faults():
    real = torch.Tensor.copy_
    for many,nested,deferred,after,persistent,assign in product(FLAGS,repeat=6):
        if assign and not deferred:
            continue  # swaps alone do not call copy_
        src,_ = unit(many,nested,deferred,True)
        dst,m = unit(many,nested,deferred)
        audit = m.input.audit
        target = audit.counts if deferred else m.input.scale
        if deferred:
            # Distinct valid old audit delta: count one zero weight group.
            zero = t([[0.]*32,[1.]*32])
            if not many:
                m = dst = bw.BWLinear(zero,torch.ones(2,dtype=D),kind="cs_diag",
                                       solution=torch.ones(32,dtype=D),audit_policy="deferred")
                if nested:
                    dst = nn.Sequential(m)
                audit = m.input.audit
                target = audit.counts
        x = torch.ones(1,32,dtype=D)
        old_output = dst(x)
        ids = refs(dst)
        old = deepcopy(dst.state_dict())
        counters = None if audit is None else audit.finish(strict=False)
        hits = []
        def copy(tensor, value, *args, **kwargs):
            if tensor is target and (persistent or not hits):
                hits.append(1)
                if after:
                    real(tensor,value,*args,**kwargs)
                raise RuntimeError("injected write failure")
            return real(tensor,value,*args,**kwargs)
        with patch.object(torch.Tensor,"copy_",copy), pytest.raises(RuntimeError):
            dst.load_state_dict(src.state_dict(),assign=assign)
        assert hits and ids == refs(dst)
        assert all(torch.equal(v.view(torch.uint8),old[k].view(torch.uint8)) for k,v in dst.named_buffers())
        assert m.get_extra_state() == old[("0." if nested else "")+"_extra_state"]
        if audit is not None:
            assert target is audit.counts and audit.finish(strict=False) == counters
        torch.testing.assert_close(dst(x),old_output,rtol=0,atol=0)


def test_damaged_rollback():
    dst,m = unit(False,False,False)
    src,_ = unit(False,False,False,True)
    real = torch.Tensor.copy_
    hits = []
    def fail(tensor,value,*args,**kw):
        if tensor is m.input.scale:
            if not hits:
                real(tensor,value,*args,**kw)
            hits.append(1)
            raise RuntimeError("loss of write access")
        return real(tensor,value,*args,**kw)
    with patch.object(torch.Tensor,"copy_",fail), pytest.raises(RuntimeError):
        dst.load_state_dict(src.state_dict())
    assert hits and torch.all(dst.weight == 1)
    with pytest.raises(RuntimeError):
        dst(torch.ones(1,32,dtype=D))
    with pytest.raises(RuntimeError):
        dst.state_dict()
    with pytest.raises(RuntimeError):
        dst.load_state_dict(src.state_dict())


def test_speed_policy():
    from bench_solver_speed import performance_gate
    def pair(factor):
        return ((1.,1.),(factor,factor))
    assert performance_gate([pair(1),pair(24),pair(23)]) == 23
    with pytest.raises(AssertionError):
        performance_gate([pair(20),pair(19),pair(99)])
    for invalid in ([pair(24)], [pair(24)]*2+[((10.,1.),(400.,400.))]):
        with pytest.raises(RuntimeError):
            performance_gate(invalid)
