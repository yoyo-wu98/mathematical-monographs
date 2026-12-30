"""Stored-entry scalar oracles, whole-step rejection, and comparator conventions."""
import copy
from decimal import Decimal as D, localcontext
import math
import pytest
import torch
from torch import nn
from cheby_muon import ChebySoftPolarMuon, chebyshev_mp, noise_estimator, polar_ns
from cheby_muon.spectral_filter import _mp
from benchmarks.controls import bulkboost, optimizer


def blocks(family, value):
    x = torch.zeros(32, 2048, dtype=torch.float32)
    if family == "pairs":
        for j in range(16):
            t = value if not j else 1.
            x[2*j,j], x[2*j,16+j] = 7*t/16, 3*t/16
            x[2*j+1] = 3*x[2*j]
        return x, 1.5
    x[0,0] = value
    for j in range(2,32,2):
        x[j:j+2,j:j+2] = torch.tensor([[1.,3.],[3.,9.]])
    return x, 10.


def scalar(x, nu, smooth):
    # Each row pair is rank one and column-disjoint. Use its exact stored
    # entries, not the rounded quotient, an SVD or a Gram recurrence.
    with localcontext() as ctx:
        ctx.prec = 70
        scale = D(nu)
        modes = [sum(D(v)**2 for v in x[j:j+2,:32].flatten().tolist()).sqrt()/scale
                 for j in range(0,32,2)]
        threshold = D(32).sqrt()*D(32).ln()
        acc, rem, hit = [D(0)]*16, D(1), False
        for k in range(14):
            coeff = []
            for s in modes:
                u = 8*(s*s-D(65)/64)
                coeff.append(s*sum((-1)**i * math.comb(k-i,i) * u**(k-2*i)
                                   for i in range(k//2+1)))
            size = sum(c*c for c in coeff).sqrt()
            hit |= size >= threshold
            t = min(D(1), max(D(0), (5*size/threshold-4)/2)) if smooth else D(int(hit))
            mass = rem*t*t*(3-2*t)
            if mass:
                z = sum((s*c)**2 for s,c in zip(modes,coeff))/size**2
                if z > D(81)/64:
                    amp = scale*((z-D(81)/64)*(z-D(49)/64)/z).sqrt()
                    acc = [a + mass*amp*c/size for a,c in zip(acc,coeff)]
                rem -= mass
                if t == 1:
                    break
        signal = x.double().clone()
        for i,(a,s) in enumerate(zip(acc,modes)):
            signal[2*i:2*i+2] *= float(a/(scale*s))
        return k, hit, signal, float(sum(a*a for a in acc).sqrt())


CASES = [("pairs",1.),("pairs",4603/4096),("pairs",4602/4096),
         ("blocks",10.),("blocks",11.28)]


@pytest.mark.parametrize("factor",[2.**-10,1.,2.**10])
@pytest.mark.parametrize("tall",[False,True])
def test_nonunit_mixed(factor,tall):
    xs,ns = zip(*(blocks(*c) for c in CASES))
    batch = torch.stack(xs)*factor
    nu = torch.tensor(ns,dtype=torch.double)*factor
    orient = lambda x: x.mT if tall else x
    hard = chebyshev_mp(orient(batch),nu)
    # Exact parity with the unrounded FP64-input path, after destination cast.
    wide = chebyshev_mp(orient(batch.double()),nu)
    for result,reference in zip(hard,wide):
        assert torch.equal(result,reference.to(result.dtype))
    soft = _mp(batch.double()/nu[:,None,None],nu,None,smooth=True)
    for i,(x,n) in enumerate(zip(batch,nu.tolist())):
        for smooth,r in ((False,hard),(True,soft)):
            k,hit,signal,amp = scalar(x,n,smooth)
            assert (int(r.degree[i]),bool(r.crossed[i])) == (k,hit)
            assert r.amplitude[i].item() == pytest.approx(amp,rel=1e-7,abs=0.)
            if not smooth:
                assert r.signal.dtype == r.amplitude.dtype == r.y_hat.dtype == x.dtype
                # Decimal polynomial vs binary64 recurrence: at most one FP32 ULP.
                rounded = orient(signal.float())
                assert (r.signal[i].view(torch.int32)-rounded.view(torch.int32)).abs().max() <= 1
                assert float(r.amplitude[i]) == torch.tensor(amp,dtype=x.dtype).item()
                single = chebyshev_mp(orient(x), n)
                assert torch.equal(single.signal,r.signal[i])
                continue
            assert (r.signal[i]-signal).norm() <= 2e-8*n
            e = torch.zeros_like(x)
            e[:,1024:] = n/32
            p = nn.Parameter(orient(torch.zeros_like(x)))
            p.grad = orient(x)
            opt = ChebySoftPolarMuon([p],lr=1.,momentum=0.,weight_decay=0.)
            opt.step(split_grads=(orient(x+e),orient(x-e)))
            q = nn.Parameter(torch.zeros_like(p,dtype=torch.double))
            q.grad = p.grad.double()
            baseline = ChebySoftPolarMuon([q],lr=1.,momentum=0.,weight_decay=0.)
            baseline.step(split_grads=(orient(x+e).double(),orient(x-e).double()))
            assert torch.equal(p,q.float())
            assert opt.diagnostics == baseline.diagnostics
            v = opt.diagnostics["0:0"]
            assert (v.nu,v.mp_weight,v.degree,v.crossed)==(n,1.,k,hit)
            assert v.amplitude == pytest.approx(amp,rel=1e-8,abs=0.)
            rms = x.double().norm()/math.sqrt(32)
            rem = x.double()-signal
            update = .25*rem/torch.hypot(rem.norm(),rms) + signal/torch.hypot(signal.norm(),rms)
            ref = orient(update)*(8 if tall else 1)
            assert (-p.double()-ref).norm()/ref.norm() < 7e-8
            torch.testing.assert_close(-p,ref.float(),atol=0.,rtol=2e-7)


def test_scale_precision_and_checked_cast():
    x = torch.zeros(4,4)
    x[0,0] = 2.
    # This scale rounds to one in FP32, placing the projection on the edge.
    r = chebyshev_mp(x,1.-2.**-27)
    assert r.amplitude > 0 and r.amplitude == chebyshev_mp(x.double(),1.-2.**-27).amplitude.float()
    with pytest.raises(FloatingPointError):
        chebyshev_mp(x,1e-40)  # y_hat does not fit the public dtype


@pytest.mark.parametrize("scale",[1e-25,1e-23,1e-12,1.,1e12,1e19,1e20])
def test_extreme(scale):
    eye = torch.eye(8)
    x = scale*eye
    variance = float(x[0,0])**2/8
    assert noise_estimator(x,(x,-x)) == variance
    assert noise_estimator(x)==0.
    for damping in (0.,1.):
        assert torch.equal(polar_ns(x,damping),polar_ns(eye,damping))
    for mode in ("raw","soft","auto","mp"):
        for split in (False,True):
            p = nn.Parameter(torch.zeros_like(x))
            p.grad = x
            opt = ChebySoftPolarMuon([p],mode=mode)
            pair = (2*x,torch.zeros_like(x)) if split and mode in ("auto","mp") else None
            opt.step(split_grads=pair)
            assert torch.isfinite(p).all() and p.norm()>0
            if pair:
                assert opt.diagnostics["0:0"].entry_variance==variance
            if mode=="auto" and not split:
                torch.testing.assert_close(-p,.02*polar_ns(eye,0),rtol=2e-6,atol=0.)


def test_mixed_zero_and_extreme():
    x = torch.eye(8)
    batch = torch.stack([x*1e-25,0*x,x*1e20])
    for damping in (0.,1.):
        a,b,c = polar_ns(batch,damping)
        assert not b.any() and torch.equal(a,c) and a.norm()>0
    assert noise_estimator(x,(x,x))==0.
    huge = torch.full((8,8),torch.finfo(torch.float32).max)
    assert noise_estimator(x,(huge,-huge))==float(huge[0,0])**2


def test_growth_guard_retry():
    def setup(cap):
        a,b = [nn.Parameter(torch.zeros(*s)) for s in ((3,3),(32,4096))]
        a.grad = torch.eye(3)
        b.grad = torch.eye(32,4096)
        o = ChebySoftPolarMuon([a,b],lr=1.,weight_decay=0.,matrix_batch=1,max_degree=cap)
        for h in (b.grad+1/64,b.grad-1/64):
            o.record_microbatch_grad(b,h)
        return a,b,o
    a,b,o = setup(None)
    with pytest.raises(FloatingPointError,match="null growth"):
        o.step()
    assert not a.any() and not b.any() and not o.state and not o.diagnostics
    o.param_groups[0]["max_degree"]=11
    o.step()
    c,d,ref = setup(11)
    ref.step()
    assert torch.equal(a,c) and torch.equal(b,d) and o.diagnostics==ref.diagnostics
    assert o.state_dict()["param_groups"]==ref.state_dict()["param_groups"]
    torch.testing.assert_close(o.state_dict()["state"],ref.state_dict()["state"],atol=0.,rtol=0.)


@pytest.mark.parametrize("failure",["parameter","moment","direction"])
def test_warm_transaction(failure):
    a,b,c = [nn.Parameter(torch.ones(*s)) for s in ((3,3),(4,),(4,4))]
    opt = ChebySoftPolarMuon([{"params":[a,b]},{"params":[c]}],matrix_batch=1)
    for p in (a,b,c):
        p.grad = torch.ones_like(p)
    opt.step()
    if failure=="moment":
        b.grad.fill_(1e30)  # finite AdamW update, unrepresentable second moment
    elif failure=="parameter":
        opt.param_groups[-1].update(lr=2e38,weight_decay=4.)
    else:
        opt._direction = lambda x,u: u if x.size(-1)==3 else u*math.nan
    before = [p.detach().clone() for p in (a,b,c)]
    old,diag = copy.deepcopy(opt.state_dict()),opt.diagnostics.copy()
    with pytest.raises(FloatingPointError):
        opt.step()
    assert all(torch.equal(p,q) for p,q in zip((a,b,c),before))
    assert opt.state_dict()["param_groups"]==old["param_groups"]
    torch.testing.assert_close(opt.state_dict()["state"],old["state"],atol=0.,rtol=0.)
    assert opt.diagnostics==diag


def test_small_shift_guidance():
    assert "steps=10" in polar_ns.__doc__ and "increase steps" in polar_ns.__doc__
    s = torch.logspace(0,-4,128,dtype=torch.double)
    ref = torch.diag(s/torch.hypot(s,.05*s.norm()/math.sqrt(128)))
    x = s.diag()
    assert (polar_ns(x,.05)-ref).norm() > .01
    assert (polar_ns(x,.05,30)-ref).norm() < 1e-10


def test_clean_screen_and_completion():
    model = nn.Linear(64,64,bias=False)
    o = optimizer(model,"BulkBoost",.01,True)
    p = model.weight
    p.grad = torch.eye(64)
    p.grad[32:] = 0
    o.step()
    assert o.state[p]["sample_var"] == pytest.approx(1/128)
    assert o.state[p]["ema"] == pytest.approx(1/128)
    u = bulkboost(torch.diag(torch.tensor([3.,0.,0.])),1.,1,0.)
    # Do not assume a particular completion of either null basis.
    torch.testing.assert_close(u@u.T,torch.eye(3))
