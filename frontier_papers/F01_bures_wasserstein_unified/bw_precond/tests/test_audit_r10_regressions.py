"""R10 independent domain, decision, inertia, factor and range regressions."""
from collections import ChainMap, UserDict, UserList
from copy import copy, deepcopy
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import math
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from unittest.mock import patch
import warnings

import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond import _numerics as num, predictor as pred, solvers

D, S = torch.float64, torch.float32
FLAGS = (False, True)


def eye(n=32):
    return torch.eye(n, dtype=D)


def reject(call, cls=ValueError, message=""):
    try:
        call()
    except Exception as exc:
        assert isinstance(exc, cls) and message in str(exc), (type(exc), str(exc)[:150])
    else:
        assert False, "accepted invalid input"


def invalid():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = eye()
        return (torch.nested.nested_tensor([h[0], h[1,:3]]), h.to_sparse(), h.to_sparse_csr(),
                h.to("meta"), torch.quantize_per_tensor(h.float(), .125, 0, torch.qint8))


def _quantized_probe():
    # Deliberately unpatched. A native signal must fail the parent test.
    h = eye().float()
    op = bw.predict_layer(h,h,ranks=(),iters=0)["options"]["cs_diag"]
    for dt, channel in product((torch.quint8, torch.qint8, torch.qint32), FLAGS):
        def quant(z):
            if channel:
                return torch.quantize_per_channel(z, torch.full((len(z),), .125),
                                                  torch.zeros(len(z),dtype=torch.long), 0, dt)
            return torch.quantize_per_tensor(z, .125, 0, dt)
        q, v = quant(h), quant(h[0])
        kw = dict(Hx=h, Hw=q, ranks=(), iters=0)
        audit = bw.ScaleAudit()
        mask = torch.zeros_like(h, dtype=torch.bool)
        counts = audit.counts
        for position in range(5):
            masks = [mask]*5
            masks[position] = q
            reject(lambda: audit.record(*masks))
        reject(lambda: audit.update(q, mask.int()))
        reject(lambda: audit.update(h, q))
        assert audit.finish()["groups"] == 0 and audit.counts is counts and not counts.any()
        for call in (lambda: pred._fingerprint(q), lambda: bw.predict_layer(**kw),
                     lambda: bw.predict_layer(q,h), lambda: bw.predict_layer(h,[q]),
                     lambda: bw.predict_layer(h,h,x_peak=v,w_peak=h[0]),
                     lambda: bw.predict_layer(h,h,x_peak=h[0],w_peak=v),
                     lambda: bw.predict_model({"x":kw}),
                     lambda: bw.design_optimal_plan({"x":kw},.1),
                     lambda: replace(op,solution=v).validate(),
                     lambda: bw.predict_layer(h,h,fisher_noise=dict(alpha_x=v,alpha_w=0))):
            reject(call)
        print(dt, "channel" if channel else "tensor", "ValueError", flush=True)


def _quantized_env(root):
    inherited = os.environ.get("PYTHONPATH")
    path = str(root) + (os.pathsep + inherited if inherited else "")
    return dict(os.environ, PYTHONPATH=path, CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1", PYTORCH_ENABLE_MPS_FALLBACK="0")


def test_quantized_subprocess():
    root = Path(__file__).resolve().parents[1]
    env = _quantized_env(root)
    cmd = [sys.executable,"-B",str(Path(__file__).resolve())]
    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=120)
    print(cmd, "exit", proc.returncode, "stdout:", proc.stdout, "stderr:", proc.stderr)
    assert proc.returncode == 0, (proc.returncode,proc.stdout,proc.stderr)
    assert proc.stdout.splitlines() == [f"torch.{name} {mode} ValueError"
        for name in ("quint8","qint8","qint32") for mode in ("tensor","channel")]


def test_byte_view_gate():
    real = torch.Tensor.view
    def safe(t,*args):
        assert not t.is_quantized and not t.is_nested, "unsafe dtype view"
        return real(t,*args)
    with patch.object(torch.Tensor, "view", safe):
        for t in reversed(invalid()):
            reject(lambda: pred._fingerprint(UserDict(tensor=UserList([t]))))
    assert pred._fingerprint(torch.ones(2)) == pred._fingerprint(torch.ones(2))


def test_before_capture():
    h, p = eye(), torch.ones(32,dtype=D)
    def premature(*args):
        assert False, "unvalidated calibration reached fingerprint"
    for t in invalid():
        with patch.object(pred,"_fingerprint",premature):
            for kw in (dict(Hw=t),dict(Hw=[h,t],weights=(1.,0.)),dict(Hw=h,x_peak=p,w_peak=t),
                       dict(Hw=h,x_peak=t,w_peak=p),dict(Hw=h,fisher_noise=UserDict(alpha_x=t,alpha_w=0.))):
                reject(lambda: bw.predict_layer(h,**kw))


def test_public_domains():
    h = eye()
    for t in invalid():
        for a,b in ((h,t),(t,h)):
            for fn in (bw.solve_bw_full, bw.solve_bw_minimax_ball, bw.cs_diagonal,
                       bw.solve_bw_dkron, bw.orthogonal_wall, bw.solve_bw_dlr, bw.predict_layer):
                reject(lambda: fn(a,b))
            row = UserDict(x=MappingProxyType(dict(Hx=a,Hw=b)))
            reject(lambda: bw.predict_model(row))
            reject(lambda: bw.design_optimal_plan(row))
        reject(lambda: bw.solve_bw_shared(h, [h,t], [1.,0.]))
        reject(lambda: bw.predict_layer(h,h,fisher_noise=dict(alpha_x=t,alpha_w=0.)))


def test_solution_layouts():
    h = eye()
    mods = [nn.Linear(32,2,bias=False,dtype=D)]
    fixtures = (("cs_diag",None,("",)), ("sq_h32",None,("",)),
                ("bw_dlr",bw.solve_bw_dlr(h,h,1),("D","U","eigenvalues","tail_scale")),
                ("bw_dkron",bw.solve_bw_dkron(h,h,4,8,iters=0),("D","AxL","AxR","AwL","AwR")),
                ("bw_full",bw.solve_bw_full(h,h,balance_blocks=True),("Tx","Tw","base_tx","balancer")))
    for t in invalid():
        for kind,sol,names in fixtures:
            for field in names:
                # R11 now stops replace at construction. Exercise the
                # layer's independent guard even on a bypassed record.
                bad = copy(sol) if field else t
                if field:
                    object.__setattr__(bad, field, t)
                reject(lambda: bw.BWLinear(h,kind=kind,solution=bad),message="layout")
                reject(lambda: bw.BWSharedInputGroup(mods,kind=kind,solution=bad),message="layout")
    op = bw.predict_layer(h,h,ranks=(),iters=0)["options"]["identity"]
    for t in invalid():
        reject(lambda: op.replay(t))


def _head_group(n=2):
    return nn.ModuleList(nn.Linear(32,16,bias=False,dtype=D) for _ in range(n))


def _unchanged(dst, unit, sd, assign, strict, cls, message):
    saved = {k:(v, v.clone()) for k,v in dst.named_buffers()}
    extra = unit.get_extra_state()
    audit = unit.input.audit
    if audit is not None:
        counts, report = audit.counts, audit.finish(strict=False)
    reject(lambda: dst.load_state_dict(sd,assign=assign,strict=strict),cls,message)
    for key,t in dst.named_buffers():
        old, data = saved[key]
        assert t is old and torch.equal(t.view(torch.uint8),data.view(torch.uint8))
    assert extra == unit.get_extra_state()
    if audit is not None:
        assert counts is audit.counts and report == audit.finish(strict=False)


def test_checkpoint_layouts():
    for many,assign in product(FLAGS,repeat=2):
        unit = (bw.BWSharedInputGroup(_head_group(),kind="quarot",audit_policy="deferred")
                if many else bw.BWLinear(eye(),kind="quarot",audit_policy="deferred"))
        dst = nn.Sequential(unit)
        for t,key in product(invalid(), ("0.input.scale","0.weight_0" if many else "0.weight")):
            sd = dst.state_dict()
            sd[key] = t
            _unchanged(dst,unit,sd,assign,False,ValueError,"missing or incompatible buffer")


def test_wide_inertia():
    n,k = 2080,2049
    for dt,alpha in ((S,1.e-7),(D,5.e-16)):
        u = torch.ones(k,dtype=dt)/math.sqrt(k)
        h = torch.eye(n,dtype=dt)
        h[:k,:k] -= (1+alpha)*torch.outer(u,u)
        w = torch.diag(torch.linspace(1,2,n,dtype=dt))
        # Exact quotient on the constant vector of the leading block.
        assert Fraction(h[0,0].item())+(k-1)*Fraction(h[0,1].item()) < 0
        reject(lambda: bw.solve_bw_dlr(h,w,64),message="SPD")
        reject(lambda: bw.solve_bw_dlr_path(w,h,[0,4],randomized=True),message="SPD")
        reject(lambda: bw.BWLinear(w[:1],kind="bw_dlr",Hx=h,Hw=w,rank=64),message="SPD")
        ok = bw.solve_bw_dlr(w,w,0)
        assert ok.randomized and not ok.certified and ok.D.dtype == dt and ok.J > 0


def test_narrow_source():
    # Negative determinant in binary64; strictly positive after narrowing.
    h = eye(2080)
    h[0,1] = h[1,0] = .7
    h[1,1] = .49-1e-11
    def det(a):
        return Fraction(a[1,1].item())-Fraction(a[1,0].item())**2
    assert det(h) < 0 < det(h.float())
    reject(lambda: bw.solve_bw_dlr(h,eye(2080),0,dtype=S),message="SPD")


def test_sketch_margin():
    for dt in (S,D):
        a = eye(160).to(dt)
        a[0,1] = a[1,0] = .1250000001
        with patch.object(torch.linalg,"cholesky_ex",wraps=torch.linalg.cholesky_ex) as spy:
            l,rest = solvers._sketch_root(a)
        z = spy.call_args.args[0]
        assert z.dtype == D and len(spy.call_args_list) == 1
        assert (rest >= 2*(len(a)+1)*torch.finfo(D).eps*len(a)).all()
        assert torch.allclose(l@l.T+torch.diag(rest),a.double(),rtol=2e-14,atol=1e-15)


def test_zero_diagnostics():
    for g,peak in product((1,32),(1.,2.**1023)):
        x = eye()*peak
        z = bw.solve_bw_shared(x,[x*0],group_size=g).solution
        assert z.riccati_residual == z.loewner_residual == 1.
        assert z.metric_distance == z.stored_distance == z.bw_distance_to_original
        assert math.isclose(z.metric_distance,math.sqrt(peak)*math.sqrt(32),rel_tol=2e-15)
        assert z.J == 0 and not z.certified


def test_nv_only():
    h = eye()
    for sample in (math.nan, "not a tensor", h):
        reject(lambda: bw.predict_layer(h,h,ranks=(),iters=0,scale_sample=sample))
    row = bw.predict_layer(h,h,ranks=(),iters=0,quantizer="nvfp4",scale_sample=h[:1])
    assert row["scale_sample_audit"]["groups"] == 2


def test_deflation():
    n = 128
    x,w = eye(n)*4,eye(n)
    x[2,101] = x[101,2] = .125
    w[101,119] = w[119,101] = -.25
    real = num._mp_chol
    def bounded(c,a):
        assert a.rows == 3
        return real(c,a)
    with patch.object(num,"_mp_chol",side_effect=bounded) as spy:
        tx,tw,s = num.mp_transport(x,w,3.)
    assert [c.args[1].rows for c in spy.call_args_list] == [3,3]
    m = tw@tw.T-eye(n)*(3/math.sqrt(n))
    assert torch.allclose(m@w@m,x,rtol=1e-14,atol=2e-14)
    torch.testing.assert_close(tx@tw.T,eye(n),rtol=1e-14,atol=1e-14)
    truth = torch.linalg.svdvals(torch.linalg.cholesky(w).T@torch.linalg.cholesky(x))
    torch.testing.assert_close(s,truth,rtol=2e-14,atol=1e-14)
    tx,tw,s = num.mp_transport(eye()*4,eye(),0.)
    assert (s == 2).all() and torch.allclose(tx@tw.T,eye())


def _plan(row):
    return bw.design_optimal_plan(UserDict(L=row),.07,objective="fisher")


def _mix(row,other,keys=("options","fisher_proxy")):
    result = dict(row)
    for key in keys:
        result[key] = MappingProxyType(dict(row[key],quarot=other[key]["quarot"]))
    return UserDict(result)


def test_fisher_decisions():
    for hi,lo,a,b,score in ((257/256,255/256,.5,.50004,16.),(2.,1.,.000105,.000145,72*.000105)):
        h = torch.diag(torch.tensor([hi]*32+[lo]*32,dtype=D))
        def predict(wrap,v):
            return bw.predict_layer(h,h,ranks=(),iters=0,
                fisher_noise=wrap(dict(alpha_x=torch.tensor(v,dtype=D), alpha_w=0.)))
        ref = predict(dict,a)
        for wrap in (dict,UserDict,MappingProxyType,ChainMap):
            r,t = predict(wrap,a),predict(wrap,b)
            assert ref["calibration_id"] == r["calibration_id"] != t["calibration_id"]
            for row,v in ((r,a),(t,b)):
                p = _plan(row)
                assert p["assignment"] == {"L":"quarot"} and not p["uncertified_selected"]
                assert p["spent"] == 512 and p["budget"] == 573
                assert math.isclose(p["distortion"],score*(v/a),rel_tol=2e-13)
                p.replay({"L":eye(64)})
            assert _plan(dict(r,options={k:r["options"][k] for k in ("cs_diag","quarot")}))["spent"] == 512
            for allow in FLAGS:
                reject(lambda: bw.design_optimal_plan({"L":_mix(r,t)},.07,objective="fisher",
                            allow_uncertified=allow),message="foreign")
            reject(lambda: _plan(_mix(r,t,("options",))),message="foreign")
            reject(lambda: _plan(_mix(r,t,("fisher_proxy",))),message="foreign")


def test_fisher_snapshot():
    class Once(UserDict):
        def __getitem__(self,k):
            reads.append(k)
            assert reads.count(k) == 1
            return super().__getitem__(k)
    reads = []
    h = eye()
    ax = torch.tensor(.50004,dtype=D)
    def predict(noise):
        return bw.predict_model(UserDict(L=UserDict(Hx=h,Hw=h,ranks=(),iters=0,
                                                     fisher_noise=noise)))["L"]
    row = predict(Once(alpha_w=0.,alpha_x=ax))
    assert reads == ["alpha_x","alpha_w"]
    ax.fill_(100.)
    assert row["options"]["identity"].fisher_score == 16*.50004
    for precision in (1,12):
        with torch._tensor_str.printoptions(precision=precision):
            other = predict(MappingProxyType(dict(error_bound=None,ppl0=None,
                                                   alpha_x=.50004,alpha_w=-0.)))
            assert other["calibration_id"] == row["calibration_id"]
            assert _plan(_mix(row,other))["distortion"] == _plan(row)["distortion"]
    for field in ("alpha_x","alpha_w","ppl0","error_bound"):
        cfg = dict(alpha_x=.5,alpha_w=.125,ppl0=1.,error_bound=.1)
        r = predict(cfg)
        cfg[field] = math.nextafter(cfg[field], math.inf)
        t = predict(UserDict(cfg))
        assert r["calibration_id"] != t["calibration_id"]
        reject(lambda: _plan(_mix(r,t)),message="foreign")
        reject(lambda: _plan(_mix(r,t,("fisher_proxy",))),message="foreign")
    for cfg in (dict(alpha_x=.1),dict(alpha_x=.5,alpha_w=.1,error_bound=.01),
                dict(alpha_x=.1,alpha_w=1.,extra=1),[.1,.2]):
        reject(lambda: predict(cfg))


def test_fisher_heads():
    h = eye()
    def predict(heads,weights,a=.25):
        return bw.predict_layer(h,heads,weights=weights,ranks=(),iters=0,
                                fisher_noise=UserDict(alpha_x=a,alpha_w=0.))
    r = predict([h,2*h],[1,1])
    t = predict(UserList([2*h,h]),torch.ones(2))
    assert r["calibration_id"] == predict((h,2*h),UserList([1.,1.]))["calibration_id"]
    for foreign in (t,predict([h,2*h],[1,1],.25001),predict([h,2*h],[2,.5])):
        reject(lambda: _plan(_mix(r,foreign)),message="foreign")
    p = _plan(r)
    assert p.replay({"L":_head_group()})["L"].count == 2


def test_fisher_load():
    h = eye()
    for many,policy in product(FLAGS,("raise","deferred")):
        module = _head_group() if many else h
        def build(a):
            r = bw.predict_layer(h,[h,h] if many else h,ranks=(),iters=0,
                    audit_policy=policy,fisher_noise=MappingProxyType(dict(alpha_x=a,alpha_w=0.)))
            return _plan(r).replay({"L":module})["L"]
        unit, donor, twin = build(.5), build(.50004), build(.5)
        for recursive,assign,strict in product(FLAGS,repeat=3):
            wrap = nn.Sequential if recursive else lambda x:x
            dst = wrap(unit)
            _unchanged(dst,unit,wrap(donor).state_dict(),assign,strict,RuntimeError,"contract")
            dst.load_state_dict(wrap(twin).state_dict(),strict=strict,assign=assign)
        sd = deepcopy(twin.state_dict())
        sd["weight_0" if many else "weight"][0,0] += 1
        _unchanged(unit,unit,sd,True,False,RuntimeError,"checkpoint")


def test_impossible_factors():
    h = eye()
    for kind,kw,keys in (("bw_full",dict(balance_blocks=True),("post","matrix")),
                          ("bw_dlr",dict(rank=1),("coef","U")),
                          ("bw_dkron",dict(d1=4,d2=8,iters=0),("left","right"))):
        for policy,many in product(("raise","deferred"),FLAGS):
            def build(v):
                opt = dict(kind=kind,Hx=h,Hw=h,audit_policy=policy,**kw)
                if not many:
                    return bw.BWLinear(h*v,**opt)
                mods = _head_group()
                with torch.no_grad():
                    for head in mods:
                        head.weight.fill_(v)
                return bw.BWSharedInputGroup(mods,**opt)
            unit,src = build(1.),build(2.)
            unit(h)
            for key,recursive,assign in product(keys,FLAGS,FLAGS):
                wrap = nn.Sequential if recursive else lambda x:x
                dst = wrap(unit)
                for damage in ((-4.,-1.) if key=="coef" else (0.,1.)):
                    sd = deepcopy(wrap(src).state_dict())
                    t = sd[("0." if recursive else "")+"input."+key]
                    if key=="coef" or damage==0.:
                        t.fill_(damage)
                    elif key in ("post","U"):
                        t.mul_(2.)
                    else:
                        t[0] = t[1]
                    for strict in FLAGS:
                        _unchanged(dst,unit,sd,assign,strict,RuntimeError,
                                   "nonpositive DLR multiplier" if key=="coef" else key)
                dst.load_state_dict(wrap(src).state_dict(),assign=assign)
                assert torch.equal(dst.state_dict()[("0." if recursive else "")+"input."+key],
                                   src.state_dict()["input."+key])
    sol = bw.solve_bw_full(h,h)
    reject(lambda: bw.BWLinear(h,kind="bw_full",solution=replace(sol,Tx=h*0)))


def test_ppl_range():
    with localcontext() as ctx:
        ctx.prec = 100
        for base,score,error in ((1e-300,750.,0.),(math.ulp(0.),1430.,2.),(1e-300,730.,10.)):
            try:
                z = bw.fisher_loss_proxy(2*score,1,1,0,ppl0=base,error_bound=error)
            except ValueError as exc:
                assert False, f"finite PPL rejected: {exc}"
            truth = tuple(float(Decimal(base)*Decimal(score+e).exp()) for e in (-error,error))
            assert z["conditional_ppl_interval"] == truth
        reject(lambda: bw.fisher_loss_proxy(3000,1,1,0,ppl0=math.ulp(0.),error_bound=0))
        reject(lambda: bw.fisher_loss_proxy(2,1,1,0,ppl0=sys.float_info.max,error_bound=0))
        assert bw.fisher_loss_proxy(0,1,1,0,ppl0=sys.float_info.max,error_bound=0)[
            "conditional_ppl_interval"] == (sys.float_info.max,)*2


if __name__ == "__main__":
    _quantized_probe()
