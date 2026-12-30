"""Precision, API, scale and algorithmic controls for v0.3."""
import copy
import math
import pytest
import torch
from torch import nn
from cheby_muon import chebyshev_mp, polar_ns, ChebySoftPolarMuon, noise_estimator
from cheby_muon.spectral_filter import _mp
from benchmarks.controls import bulkboost, Matched
from benchmarks.round2 import search, GRID


def example(n, top, rotated):
    # Disjoint row pairs, including rotated tiny orthogonal singular modes.
    y = torch.zeros(32,n)
    for j in range(16):
        s = top if j == 0 else 1.
        a, b = ((.6,.8) if rotated else (1/math.sqrt(2),)*2)
        y[2*j,j], y[2*j+1,j] = s*a, s*b
        if rotated:
            y[2*j,16+j], y[2*j+1,16+j] = -b*2**-28,a*2**-28
    return y


def oracle(y, smooth):
    # Small independent SVD of stored entries; no Gram propagation.
    m,n = y.shape
    u,s,v = torch.linalg.svd(y[:,:32].double(), full_matrices=False)
    root = math.sqrt(m/n)
    threshold = math.sqrt(m)*math.log(m)
    prev, cur = torch.zeros_like(s),s
    acc = torch.zeros_like(s)
    remain, crossed = 1., False
    for k in range(math.ceil(math.log(m)**2)+1):
        size = math.hypot(*cur.tolist())
        crossed |= size >= threshold
        t = max(0.,min(1.,(size/threshold-.8)/.4)) if smooth else float(crossed)
        mass = t*t*(3-2*t)
        if mass:
            ray = cur/size
            z = float((ray*s).square().sum())
            if z > (1+root)**2:
                acc += remain*mass*math.sqrt((z-(1+root)**2)*(z-(1-root)**2)/z)*ray
            remain *= 1-mass
            if not remain:
                break
        prev,cur = cur,(s*s-1-root**2)/root*cur-prev
    out = torch.zeros_like(y,dtype=torch.double)
    out[:,:32] = (u*acc)@v
    return k,crossed,out


@pytest.mark.parametrize("n", [128,512,2048])
@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("smooth", [False, True])
def test_passage_fp32(n, rotated, smooth):
    ys = torch.stack([example(n,x,rotated) for x in (1.,1.127,4.)])
    r = _mp(ys, torch.ones(3), None, smooth=True) if smooth else chebyshev_mp(ys,1.)
    assert r.signal.dtype == torch.float32
    for i,y in enumerate(ys):
        k, hit, signal = oracle(y,smooth)
        assert (int(r.degree[i]),bool(r.crossed[i])) == (k,hit)
        assert float(r.amplitude[i]) == pytest.approx(float(signal.norm()),abs=3e-6)
        torch.testing.assert_close(r.signal[i].double(),signal,atol=3e-6,rtol=3e-5)
        if n==2048 and not rotated and not smooth and i<2:
            assert (k,hit)==[(13,False),(10,True)][i]
            if i:
                assert float(r.amplitude[i]) == pytest.approx(.00752655,abs=2e-7)
        if smooth:
            p = nn.Parameter(torch.zeros_like(y))
            p.grad = y
            d = torch.zeros_like(y)
            d[:,n//2:] = math.sqrt(2/n)
            opt = ChebySoftPolarMuon([p],lr=1.,momentum=0.,weight_decay=0.)
            opt.step(split_grads=(y+d,y-d))
            info = opt.diagnostics["0:0"]
            assert info.mp_weight==1 and info.degree==k and info.crossed==hit
            assert info.amplitude==pytest.approx(float(signal.norm()),abs=3e-6)
            a = y.double().norm()/math.sqrt(32)
            rem = y.double()-signal
            expected = .25*rem/torch.hypot(rem.norm(),a)+signal/torch.hypot(signal.norm(),a)
            torch.testing.assert_close(-p.double(),expected,atol=4e-6,rtol=4e-5)


def test_reject_unsupported_late_growth():
    with pytest.raises(FloatingPointError,match="null growth"):
        chebyshev_mp(example(4096,1.,False),1.)
    assert not chebyshev_mp(example(4096,1.,False),1.,max_degree=3).crossed


@pytest.mark.parametrize("mode",["auto","mp","raw","soft"])
def test_nan_is_atomic(mode):
    a,b = [nn.Parameter(torch.ones(4,4)) for _ in range(2)]
    o = ChebySoftPolarMuon([a,b],mode=mode)
    a.grad = torch.ones_like(a)
    b.grad = torch.full_like(b,math.nan)
    with pytest.raises(FloatingPointError,match="nonfinite gradient"):
        o.step()
    assert not o.state and a.eq(1).all() and b.eq(1).all()


def test_empty_no_split():
    p = nn.Parameter(torch.zeros(0,4))
    p.grad = torch.zeros_like(p)
    opt = ChebySoftPolarMuon([p],noise_estimator="split")
    opt.step()
    assert not opt.state


def test_boolean_and_dead_options():
    p = nn.Parameter(torch.eye(8))
    for key in ("matrix_batch","max_degree","refresh"):
        with pytest.raises(ValueError):
            ChebySoftPolarMuon([p],**{key:True})
    for key in ("lora","batch_size"):
        with pytest.raises(TypeError):
            ChebySoftPolarMuon([p],**{key:False})
    with pytest.raises(ValueError):
        polar_ns(p,steps=True)
    with pytest.raises(ValueError):
        chebyshev_mp(p,1.,True)


def test_ten_steps_shifted():
    x = torch.randn(256,256,generator=torch.Generator().manual_seed(31),dtype=torch.double)
    u,s,v = torch.linalg.svd(x)
    ref = (u*(s/torch.hypot(s,x.norm()/16)))@v
    assert (polar_ns(x)-ref).norm() < (polar_ns(x,1.,5)-ref).norm()*1e-6
    torch.testing.assert_close(polar_ns(x)-ref,torch.zeros_like(ref),rtol=0,atol=1e-10)


def test_trace_rank_cutoff_and_neighbor():
    x = torch.eye(63)
    x[21:] = 0
    assert noise_estimator(x.double()) == pytest.approx(0,abs=1e-16)
    x[21,21] = 1
    assert noise_estimator(x)>0
    x[8:]=0
    assert noise_estimator(x)==0 and noise_estimator(x,(x+1,x-1))==1.


def test_lazy_resume_missing_refresh():
    p = nn.Parameter(torch.zeros(8,8))
    p.grad = torch.eye(8)
    opt = ChebySoftPolarMuon([p],refresh=3,noise_estimator="split")
    opt.step(split_grads=(p.grad+1,p.grad-1))
    opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    for i in range(2):
        opt.step()
        assert opt.diagnostics["0:0"].source=="cached"
    with pytest.raises(ValueError):
        opt.step()
    opt.step(split_grads=(p.grad,p.grad))
    assert opt.diagnostics["0:0"].entry_variance==0


@pytest.mark.parametrize("m",[16,64,128])
def test_balanced_and_matched(m):
    x = torch.eye(m)[None]
    rms = torch.ones(1,1,1)
    p = nn.Parameter(x[0])
    opt = ChebySoftPolarMuon([p],max_degree=0)
    u,_ = opt._filtered(x,torch.ones(1),rms,opt.param_groups[0])
    assert float(u.norm())==pytest.approx(.25*math.sqrt(m/(m+1)),rel=1e-5)
    v = Matched([p])._direction(x,u.flip(-1))
    assert float(v.norm())==pytest.approx(float(u.norm()),rel=1e-5)


def test_bulkboost_two_bands():
    x = torch.diag(torch.tensor([5.,.3,.1]))
    u = bulkboost(x,1.,1,0.)
    assert u.norm().item()==pytest.approx(math.sqrt(3))
    assert float(u[1,1]/u[0,0])==pytest.approx(4)
    assert not bulkboost(x*0,0.,1,.9).any()


def test_extend_and_refine():
    for optimum in (GRID[0]/3,GRID[-1]*2,.035):
        r = search(lambda x: (math.log(x/optimum))**2)
        assert not r["boundary"] and r["lr"] in r["tried"]
        assert len(r["tried"])>=len(GRID)+2
