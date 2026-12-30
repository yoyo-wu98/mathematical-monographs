"""R11 public evidence, rounded head sums and delivered paired factors."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from unittest.mock import patch
import warnings

import torch
from torch import nn

import bw_precond as bw
from bw_precond import _numerics as num, layers, predictor, solvers

S, D = torch.float32, torch.float64
FLAGS = (False, True)


def reject(call, message="", error=ValueError):
    try:
        call()
    except Exception as exc:
        assert isinstance(exc, error) and message in str(exc), (type(exc), str(exc)[:160])
    else:
        assert False, "invalid input accepted"


def exotic():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = torch.ones(2, 2)
        return (z.to("meta"), z.to_sparse(), z.to_sparse_csr(),
                torch.nested.nested_tensor([z[0], z[1,:1]]),
                torch.quantize_per_tensor(z, .25, 0, torch.qint8))


def unchanged(a, call):
    state = a.finish(strict=False)
    counts, raw = a.counts, a.counts.clone()
    reject(call)
    assert a.counts is counts and torch.equal(raw, counts)
    assert a.finish(strict=False) == state
    if any(state[k] for k in a.names[1:]):
        reject(a.finish, error=ArithmeticError)
    else:
        assert a.finish() == state


def test_audit_atomic():
    for device in ("meta", "not-a-device", torch.device("meta"), None, 1, True):
        reject(lambda: bw.ScaleAudit(device))
    p = torch.ones(2, 2)
    m = p.bool()
    for dirty in FLAGS:
        a = bw.ScaleAudit()
        a.update(p, torch.full_like(p, -128 if dirty else 0, dtype=torch.int32))
        unchanged(a, lambda: a.update(torch.ones(2), torch.ones(2, device="meta")))
        unchanged(a, lambda: a.update(torch.ones(1, device="meta"),
                                      torch.zeros(1, dtype=torch.int32, device="meta")))
        for z in exotic():
            unchanged(a, lambda: a.update(z, p.int()))
            unchanged(a, lambda: a.update(p, z))
            for j in range(5):
                masks = [m]*5
                masks[j] = z
                unchanged(a, lambda: a.record(*masks))


def test_audit_domains():
    a = bw.ScaleAudit()
    m = torch.tensor([False, True])
    p, e = m.float(), m.long()
    for bad in (torch.tensor([0,-1]), m.long(), p, m[:1], m[:,None], False):
        for j in range(5):
            masks = [m]*5
            masks[j] = bad
            unchanged(a, lambda: a.record(*masks))
    for x, y in ((-p,e), (p,e[:1]), (p,e[:,None]), (m,e), (e,e), (p,m), (p,p),
                 (p,p+.5), (p,p*float("inf")), (p,e.byte()), (p,p.cfloat()), (None,e), (p,2)):
        unchanged(a, lambda: a.update(x,y))
    reject(lambda: a.update(p,e[:1]),"signed exponents")
    counts = a.counts
    a.update(torch.tensor([0.,1.,1.,1.,float("nan")]), torch.tensor([0,-128,128,-127,0]))
    assert a.counts is counts and a.groups == 5 and counts.tolist() == [1,1,1,1,1]
    a.record(m, ~m, m, m, ~m)
    assert a.groups == 7 and counts.tolist() == [1,2,2,2,2]
    reject(a.finish, error=ArithmeticError)
    with torch.inference_mode():
        b = bw.ScaleAudit()
    b.update(torch.tensor(1.),torch.tensor(0))
    assert b.finish()["groups"] == 1
    orig = torch.Tensor.add_
    def late(t, other):
        orig(t,other)
        raise RuntimeError("after add")
    with patch.object(torch.Tensor,"add_",late):
        unchanged(b, lambda: b.record(m,m,m,m,m))
    b.groups = torch.iinfo(torch.long).max
    unchanged(b, lambda: b.record(m,m,m,m,m))


def test_layout_routes():
    wire = bw.pack_nvfp4(torch.ones(1,16))
    v = torch.arange(1,4)
    for t in exotic():
        for call in (lambda: bw.decode_e4m3(t), lambda: predictor._spectrum(t,1.),
                     lambda: bw.measured_qdq_loss(v,t), lambda: bw.measured_qdq_loss(t,v)):
            reject(call)
        for k in wire._fields:
            reject(lambda: bw.unpack_nvfp4(wire._replace(**{k:t})))
    # Force the common guard to veto otherwise supported storage.
    for t,call,message in ((v, lambda: bw.decode_e4m3(v),"integer scale"),
                           (v, lambda: predictor._spectrum(v,1.),"spectrum vector"),
                           (v, lambda: bw.measured_qdq_loss(v,v),"paired finite"),
                           *((t,lambda: bw.unpack_nvfp4(wire),"byte payloads") for t in wire)):
        dense = num.dense_cpu
        with patch.object(num,"dense_cpu",lambda a: a is not t and dense(a)):
            reject(call,message)
    assert predictor._spectrum(v,1.) == [1.,2.,3.]
    assert bw.measured_qdq_loss(v,v+1) == 1.
    assert torch.equal(bw.unpack_nvfp4(wire), bw.quantize_nvfp4(torch.ones(1,16)))


def test_result_records():
    i = torch.eye(32, dtype=D)
    x = bw.solve_bw_dlr(i,i,1)
    f = bw.solve_bw_full(i,i,balance_blocks=True)
    k = bw.solve_bw_dkron(i,i,4,8,iters=0)
    assert x.rank == 1 and f.M.shape == i.shape and k.M_L.shape == (4,4)
    for z in exotic():
        reject(lambda: bw.BlockScore(z,z).J, "layout")
        reject(lambda: replace(x,U=z).rank, "layout")
        reject(lambda: replace(f,Tw=z).M, "layout")
        reject(lambda: replace(k,AwL=z).M_L, "layout")
        reject(lambda: replace(k,AwR=z).M_R, "layout")
        for result in (x,f,k):
            for key, value in vars(result).items():
                if isinstance(value, torch.Tensor):
                    reject(lambda: replace(result, **{key:z}), "layout")


def heads(d,dt,n=2):
    return [nn.Linear(d,1,bias=False,dtype=dt) for _ in range(n)]


def test_load_core():
    modes = ((D,20,41), (S,10,21), (D,26,52))
    for (dt,b,c),deferred,many in product(modes,FLAGS,FLAGS):
        i = torch.eye(32,dtype=dt)
        opt = dict(kind="bw_dlr",Hx=i,Hw=i,rank=1,
                   audit_policy="deferred" if deferred else "raise")
        unit = bw.BWSharedInputGroup(heads(32,dt),**opt) if many else bw.BWLinear(i,**opt)
        unit(i)
        for parent,assign,strict in product(FLAGS,repeat=3):
            dst = nn.Sequential(unit) if parent else unit
            prefix = "0." if parent else ""
            sd = deepcopy(dst.state_dict())
            u = sd[prefix+"input.U"].zero_()
            u[0,0],u[1,0] = 1.,2.**-b
            sd[prefix+"input.coef"].fill_(-1.+2.**-c)
            sd[prefix+("weight_0" if many else "weight")].add_(1)
            saved = {k:(v,v.clone()) for k,v in dst.named_buffers()}
            extra = unit.get_extra_state()
            a = unit.input.audit
            if deferred:
                counts, report = a.counts,a.finish(strict=False)
            reject(lambda: dst.load_state_dict(sd,assign=assign,strict=strict),
                   "positive DLR core",RuntimeError)
            for k,v in dst.named_buffers():
                before,data = saved[k]
                assert v is before and torch.equal(v.view(torch.uint8),data.view(torch.uint8))
            assert extra == unit.get_extra_state() and a is unit.input.audit
            if deferred:
                assert a.counts is counts and a.finish(strict=False) == report
            dst.load_state_dict(deepcopy(dst.state_dict()), assign=assign, strict=strict)


def test_core_margin():
    i = torch.eye(32,dtype=D)
    z = bw.solve_bw_dlr(i,i,1)
    # A positive but unresolved eigenvalue even with an exactly unit frame.
    for b,c in ((20,41),(26,52),(60,52)):
        u = i[:,:1].clone()
        u[1,0] = 2.**-b
        bad = replace(z,U=u,eigenvalues=torch.tensor([2.**(2*c)],dtype=D))
        assert bad.alpha_x.item() > -1
        reject(lambda: bw.BWLinear(i,kind="bw_dlr",solution=bad),"positive DLR core")
    # Off-diagonal coupling: the two separate one-column tests would pass.
    u = i[:,:2].clone()
    u[0,1] = 2.**-34
    kw = dict(U=u,coef=torch.full((2,),-1.+2.**-35,dtype=D))
    reject(lambda: layers._check_factors(kw,ValueError,str(D)),"positive DLR core")
    kw["coef"].fill_(-.75)
    layers._check_factors(kw,ValueError,str(D))
    # Weight-only negative core; the activation multiplier is positive.
    u[0,1] = 2.**-20
    bad = replace(z,U=u[:,1:],eigenvalues=torch.tensor([2.**-82],dtype=D))
    reject(lambda: bw.BWLinear(i,kind="bw_dlr",solution=bad),"positive DLR core")


def det(h):
    return F(h[0,0].item())*F(h[1,1].item())-F(h[0,1].item())**2


def block(i,q):
    b = i.clone()
    b[0,1] = b[1,0] = q
    b[1,1] = q*q
    return b


def test_source_cast():
    for d in (32,2112):
        x = torch.eye(d,dtype=S)
        b = block(x,1.25)
        grams = [b,b*2.**-22]
        exact = b.double()*(1+2.**-22)
        assert det(exact) == 0 and det(exact.float()) == F(4718593,35184372088832)
        if d == 32:
            assert bw.solve_bw_shared(x,grams).infimum_only
        else:
            reject(lambda: bw.solve_bw_shared(x,grams),"exact check too large")
        mods = heads(d,S)
        kinds = [dict(kind="bw_dlr",rank=r) for r in (0,1,4)]
        kinds += [dict(kind="cs_diag"),dict(kind="bw_dkron",iters=0)]
        for opts in kinds:
            reject(lambda: bw.BWSharedInputGroup(mods,Hx=x,Hw=grams,**opts),"SPD aggregate")
        flipped = block(x,-1.25)
        for opts in kinds if d == 32 else (kinds[2],kinds[3]):
            ok = bw.BWSharedInputGroup(mods,Hx=x,Hw=[b,flipped],**opts)
            assert ok.input.dtype == S and ok.input.contract["solver_dtype"] == str(S)


def test_source_single():
    for d in (32,2112):
        x = torch.eye(d,dtype=D)
        b = block(x,1+5/16384)
        assert det(b) == 0 and det(b.float()) == F(7,268435456)
        for down in FLAGS:
            if down:
                b[1,1] = torch.nextafter(b[1,1],b.new_tensor(0.))
                assert det(b) < 0
            for hw in (b,[b]):
                for kind in ("bw_dlr","cs_diag","bw_dkron"):
                    reject(lambda: bw.BWLinear(x[:1],Hx=x,Hw=hw,kind=kind,
                                                rank=0,iters=0,dtype=S))


def test_source_gate():
    x = torch.eye(32,dtype=S)
    b = block(x,5.)
    assert det(.1*b.double()) > 0
    for kind,solver in (("cs_diag","cs_diagonal"),("bw_dlr","solve_bw_dlr"),
                        ("bw_dkron","solve_bw_dkron")):
        reject(lambda: bw.BWLinear(x,Hx=x,Hw=[b],weights=[.1],kind=kind,
                                    rank=0,iters=0),"rounded weighted sum")
        # A healthy but non-representable FP32 sum must reach the solver intact.
        with patch.object(layers,solver,wraps=getattr(layers,solver)) as spy:
            bw.BWLinear(x,Hx=x,Hw=[x],weights=[.1],kind=kind,rank=0,iters=0)
        gram = spy.call_args.args[1]
        assert gram.dtype == D and gram[0,0].item() == .1
        assert spy.call_args.kwargs["dtype"] == S
        reject(lambda: bw.BWLinear(x,Hx=x,Hw=[x*0],kind=kind,rank=0,iters=0))


def builders(dt):
    i = torch.eye(32,dtype=dt)
    modules = heads(32,dt)
    for kind in ("raise","deferred"):
        yield lambda **kw: bw.BWLinear(i, audit_policy=kind, **kw)
        yield lambda **kw: bw.BWSharedInputGroup(modules, audit_policy=kind, **kw)


def test_weight_rank():
    for dt in (D,S):
        i = torch.eye(32,dtype=dt)
        f = bw.solve_bw_full(i,i)
        k = bw.solve_bw_dkron(i,i,4,8,iters=0)
        for build in builders(dt):
            for kind,z,keys in (("bw_full",f,("Tw","Tx")),
                                ("bw_dkron",k,("AwL","AwR","AxL","AxR"))):
                build(kind=kind,solution=z)
                for key in keys:
                    a = getattr(z,key)
                    duplicate = a + .125
                    duplicate[0] = duplicate[1]
                    for t,msg in ((a*0,"zero row"),(duplicate,"singular")):
                        reject(lambda: build(kind=kind,solution=replace(z,**{key:t})),msg)


def test_pair_residual():
    for dt in (D,S):
        i = torch.eye(32,dtype=dt)
        f = bw.solve_bw_full(i,i)
        k = bw.solve_bw_dkron(i,i,4,8,iters=0)
        z = bw.solve_bw_dlr(i,i,1)
        u = i[:,:1].clone()
        u[1,0] = 2.**(-19 if dt == D else -9)
        bad = replace(z,U=u,eigenvalues=z.eigenvalues*1e4)
        for build in builders(dt):
            for kind,sol in (("bw_full",replace(f,Tw=f.Tw*1.001)),
                             ("bw_dkron",replace(k,AwR=k.AwR*2)),
                             ("bw_dlr",bad)):
                reject(lambda: build(kind=kind,solution=sol),"duality")
        # Check both sides of the stipulated compute-precision tolerance.
        eps = 2e-10 if dt == D else 2e-5
        reject(lambda: bw.BWLinear(i,kind="bw_full",solution=replace(f,Tw=i*(1+2*eps))),"duality")
        bw.BWLinear(i,kind="bw_full",solution=replace(f,Tw=i*(1+eps/2)))


def test_balanced_tx():
    for dt in (D,S):
        i = torch.eye(32,dtype=dt)
        z = bw.solve_bw_full(i,i,balance_blocks=True)
        for build in builders(dt):
            build(kind="bw_full",solution=z)
            one_ulp = z.Tx.clone()
            one_ulp[0,0] = torch.nextafter(one_ulp[0,0], i.new_tensor(2.))
            for claimed in (i*0, -z.Tx, z.Tx.roll(1,0), one_ulp):
                reject(lambda: build(kind="bw_full",solution=replace(z,Tx=claimed)),"balanced Tx")
            reject(lambda: build(kind="bw_full",solution=replace(z,Tw=-z.Tw)),"duality")


def test_weight_collapse():
    i = torch.eye(32,dtype=D)
    l = i.clone()
    l[1,0] = l[2,1] = 1.
    l[1,1] = l[2,2] = 2.**-25
    z = bw.solve_bw_dlr(l@l.T,i,32)
    assert not z.certified and (1+z.alpha_w).min() > 0 and (1+z.alpha_w.float()).min() == 0
    for build in builders(D):
        reject(lambda: build(kind="bw_dlr",solution=z,compute_dtype=S),"converted DLR weight")
        reject(lambda: build(kind="bw_dlr",solution=replace(z,eigenvalues=z.eigenvalues.reciprocal()),
                             compute_dtype=S),"nonpositive DLR multiplier")


def test_wide_pair():
    i = torch.eye(2112,dtype=S)
    z = bw.solve_bw_dlr(i,i,1)
    u = i[:,:1].clone()
    u[-1,0] = 2.**-9
    bad = replace(z,U=u,eigenvalues=z.eigenvalues*1e4)
    reject(lambda: bw.BWLinear(i[:1],kind="bw_dlr",solution=bad),"wide paired duality")


def test_norm_and_mp():
    doc = bw.DLR.__doc__
    assert "entrywise max norm for d <= 2048" in doc
    assert "d > 2048" in doc and "Frobenius norm of the formal factor residual" in doc
    assert "multiprecision direct-sum block separation" in num.mp_transport.__doc__
    i = torch.eye(32,dtype=S)
    z = bw.solve_bw_dlr(i, i+torch.ones_like(i)/32,1)
    dense = (z.Tx.double()@z.Tw.double().T-i).abs().max()
    assert z.duality_residual == float(dense)
    # Exercise the wide scoring formula on a tractable nonorthogonal pair.
    u = i[:,:2].clone()
    u[2,0] = u[3,1] = .125
    v = replace(z,U=u,eigenvalues=torch.tensor([4.,4.],dtype=D),D=z.D.double())
    v = replace(v,U=v.U.double())
    root = (i.double(),torch.zeros(32,dtype=D))
    score = solvers._factored_score(v,root,root,32)
    delta = v.Tx@v.Tw.T-i
    assert score.duality_residual > float(delta.abs().max())
    assert abs(score.duality_residual-float(delta.norm())) < 1e-14
