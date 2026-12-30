"""Finite CPU fixtures, byte-level oracles, algebraic and deployment checks."""
import itertools
import math
from types import SimpleNamespace
import ocp_oracle

import numpy as np
import pytest
import torch
from torch import nn

import bw_precond as bw

D = torch.float64
C = 2.8371223993264


@pytest.fixture(scope="module")
def reference():
    return SimpleNamespace(codec=ocp_oracle, scales=ocp_oracle)


def random(*shape, seed=5, dtype=D):
    return torch.randn(*shape, dtype=dtype, generator=torch.Generator(device="cpu").manual_seed(seed))


def grams(n=32, seed=11):
    def make(i):
        a = random(n+5, n, seed=i)
        return a.T @ a/n + .35*torch.eye(n, dtype=D)
    return make(seed), make(seed+1)


def j(x, w, result):
    a, b = result.Tx, result.Tw
    return (a.T @ x @ a).trace() * (b.T @ w @ b).trace()


def inverse(result):
    a, b = result.Tx, result.Tw
    assert (a @ b.T - torch.eye(len(a), dtype=a.dtype)).abs().max() < 1e-11


def same_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, D, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["ocp", "rms", "opt_e8m0"])
def test_mx_reference(reference, dtype, mode):
    z = random(10000, 32, dtype=dtype)
    ties = torch.tensor([0., -0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6., 7., 7.5])
    row = torch.cat((ties, -ties, torch.zeros(8))).to(dtype)
    z = torch.cat((z, row[None], torch.zeros_like(row[None]), -row[None]))
    q = bw.quantize_mxfp4(z, mode)
    same_bits(q, reference.scales.quantize_mxfp4(z, mode, C))
    p = bw.pack_mxfp4_with_scale(z, mode)
    same_bits(p, reference.scales.pack_mxfp4_with_scale(z, mode, C))
    if mode == "ocp":
        np.testing.assert_array_equal(p.numpy(), reference.codec.pack(z.double().numpy()))


@pytest.mark.parametrize("mode", ["ocp", "rms", "opt_e8m0"])
def test_mx_exceptional(reference, mode):
    z = torch.tensor([0., 2.**-140, 2.**-125, 2.**-124, 2.**126, 2.**127])
    blocks = z[:, None] * torch.linspace(-1., 1., 32)[None]
    same_bits(bw.quantize_mxfp4(blocks, mode), reference.scales.quantize_mxfp4(blocks, mode, C))
    same_bits(bw.pack_mxfp4_with_scale(blocks, mode),
              reference.scales.pack_mxfp4_with_scale(blocks, mode, C))


@pytest.mark.parametrize("quant", [bw.quantize_nvfp4, bw.quantize_mxfp4])
def test_invalid_and_audit(quant):
    for bad in (torch.zeros(2,33), torch.zeros(32,dtype=torch.long), torch.zeros(0)):
        with pytest.raises(ValueError):
            quant(bad)
    z = torch.zeros(3,32)
    z[1,0], z[2,0] = float("inf"), float("nan")
    with pytest.raises(ValueError):
        quant(z)
    audit = bw.ScaleAudit()
    quant(z, audit=audit)
    assert audit.finish(strict=False)["nonfinite"] == 2
    with pytest.raises(ArithmeticError):
        audit.finish()


def test_mx_range_audit():
    audit = bw.ScaleAudit()
    z = torch.tensor([0., 2.**-140, 2.**-125, 2.**150], dtype=D)
    bw.quantize_mxfp4(z[:, None].expand(-1,32), audit=audit)
    assert audit.finish(strict=False) == dict(groups=4, zero=1, underflow=1,
                                              overflow=1, nonfinite=0, subnormal_scale=1)


def test_e4m3_roundtrip_and_midpoints():
    codes = torch.arange(127, dtype=torch.uint8)
    grid = codes.view(torch.float8_e4m3fn).float()
    same_bits(bw.decode_e4m3(codes), grid)
    same_bits(bw.encode_e4m3(grid), codes)
    mid = (grid[:-1]+grid[1:])*.5
    same_bits(bw.encode_e4m3(mid), mid.to(torch.float8_e4m3fn).view(torch.uint8))
    assert bw.encode_e4m3(torch.tensor([1.e8])).item() == 126
    with pytest.raises(ValueError):
        bw.decode_e4m3(torch.tensor([127]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_nv_independent_qdq(dtype, reference):
    blocks = random(2048, 16, dtype=dtype)
    blocks[0].zero_()
    blocks[1, :2] = torch.tensor([-0., 0.], dtype=dtype)
    z = blocks.float()
    a = z.abs().max()
    scale = a/2688
    raw = z.abs().amax(1, True).double() / (6*scale.double())
    sf = raw.clamp_max(448).to(torch.float8_e4m3fn)
    step = sf.float()*scale
    # Independent midpoint decoder from the permitted NumPy codec.
    lane = z.double()/torch.where(step == 0, 1., step).double()
    q = torch.from_numpy(reference.codec.e2m1(lane.numpy())).float()
    wire = bw.pack_nvfp4(blocks)
    same_bits(wire.scales, sf.view(torch.uint8))
    assert wire.global_scale.dtype == torch.float32 and wire.global_scale == a/2688
    nib = reference.codec._codes(lane.numpy())
    same_bits(wire.data, torch.from_numpy(nib[:,::2] | (nib[:,1::2] << 4)))
    same_bits(bw.quantize_nvfp4(blocks), (q*step).to(dtype))


@pytest.mark.parametrize("mode", ["max", "rms", "opt_e4m3"])
def test_nv_zero_and_dynamic_range(mode):
    z = torch.zeros(2,16)
    assert not bw.quantize_nvfp4(z, mode).any()
    a = bw.ScaleAudit()
    z[0] = 100
    z[1] = 1e-9
    bw.quantize_nvfp4(z, mode, audit=a)
    assert a.finish(strict=False)["underflow"] == 1


def test_nv_neighborhood_optimal(reference):
    z = random(10000,16,dtype=torch.float32)
    base = bw.quantize_nvfp4(z)
    best = bw.quantize_nvfp4(z, "opt_e4m3")
    error = lambda q: (q.double()-z).square().sum(1)
    assert (error(best) <= error(base)).all()
    assert error(best).sum() < error(base).sum()
    center = bw.pack_nvfp4(z).scales.int()
    scale = z.abs().max()/2688
    for delta in range(-4,5):
        sf = (center+delta).clamp(0,126).byte().view(torch.float8_e4m3fn).float()
        step = sf*scale
        v = z.double()/step.double()
        q = torch.from_numpy(reference.codec.e2m1(v.numpy())).float()
        trial = q*step
        assert (error(best) <= error(trial)).all()


@pytest.mark.parametrize("n", [3, 16, 32, 65])
def test_full(n):
    x, w = grams(n)
    solution = bw.solve_bw_full(x, w)
    tw, tx, gl, sigma = solution
    inverse(solution)
    assert (tx.T @ x @ tx - tw.T @ w @ tw).abs().max() < 1e-11
    sv = torch.linalg.svdvals(torch.linalg.cholesky(x).T @ torch.linalg.cholesky(w))
    torch.testing.assert_close(sigma, sv, atol=1e-11, rtol=0.)
    torch.testing.assert_close(gl, j(x,w,solution), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("m,n", [(4,16), (8,64), (20,96), (33,128)])
def test_skinny(m,n):
    x, _ = grams(n)
    raw = random(m,n)
    # Scale after the symmetric product: (.98*raw.T) @ raw has ulp skew.
    w = .98*(raw.T@raw)/m + .02*raw.square().mean()*torch.eye(n,dtype=D)
    fast = bw.solve_bw_full_lowrank_w(x,raw)
    exact = bw.solve_bw_full(x,w)
    inverse(fast)
    for actual, reference in zip(fast, exact):
        assert (actual-reference).abs().max() < 1e-10


def test_fisher():
    w = random(7,19)
    f = torch.arange(7,dtype=D)
    h = w.T @ torch.diag(f) @ w/f.sum()
    torch.testing.assert_close(bw.compute_fisher_weight_gram(w,f),
                               .98*h + .02*h.trace()/19*torch.eye(19,dtype=D))
    for invalid in (f-1, f*0, f[:3]):
        with pytest.raises(ValueError):
            bw.compute_fisher_weight_gram(w,invalid)


@pytest.mark.parametrize("seed", [5,11,19])
def test_dlr_and_kron_monotonicity(seed):
    x,w = grams(64, seed)
    gl = bw.solve_bw_full(x,w).gl_bound
    scores = []
    for r in (0,4,16,32,64):
        p = bw.solve_bw_dlr(x,w,rank=r)
        inverse(p)
        torch.testing.assert_close(j(x,w,p),p.objective,rtol=1e-12,atol=1e-10)
        scores.append(p.objective)
    assert scores[0]/2 <= bw.orthogonal_wall(x,w)["haar"]
    assert all(a >= b-1e-9 for a,b in zip(scores,scores[1:]))
    assert abs(scores[-1]-gl) < 1e-9
    assert gl <= scores[-2]
    kron = bw.solve_bw_dkron(x,w,8,8)
    pure = bw.solve_bw_dkron(x,w,8,8,pure=True)
    assert kron.objective <= min(scores[0],pure.objective)+1e-9
    assert all(a >= b-1e-9 for a,b in zip(kron.history,kron.history[1:]))
    inverse(kron)
    torch.testing.assert_close(kron.objective,j(x,w,kron),atol=1e-9,rtol=0.)


@pytest.mark.parametrize("update", [True, False])
def test_kron_mixing_unchanged(update):
    x,w = grams(48)
    a = bw.solve_bw_dkron(x,w,6,8,update_diag=update)
    b = bw.solve_bw_dkron(x,w,6,8,update_diag=update,mix=False)
    inverse(a)
    torch.testing.assert_close(j(x,w,a),j(x,w,b))
    torch.testing.assert_close(a.objective,j(x,w,a))


@pytest.mark.parametrize("n", [896,2048,3072,4864,8192,11008])
def test_factor_choice(n):
    l,r = bw.choose_kron_factors(n)
    assert l*r == n and r%16 == 0 and r & (r-1) == 0
    assert l+r == min(n//s+s for s in range(16,n+1,16) if n%s == 0 and not s & (s-1))


def test_dlr_implicit_w():
    x,_ = grams(80)
    raw = random(18,80)
    w = bw.compute_fisher_weight_gram(raw, torch.ones(18))
    a = bw.solve_bw_dlr(x,w,8,randomized=True)
    b = bw.solve_bw_dlr(x,None,8,W=raw,randomized=True)
    inverse(b)
    torch.testing.assert_close(a.objective,b.objective)
    torch.testing.assert_close(j(x,w,b),b.objective)
    assert b.randomized


@pytest.mark.parametrize("count", [2,3])
def test_shared(count):
    x,_ = grams()
    ws = [grams(seed=i)[1] for i in range(count)]
    coeff = list(range(1,count+1))
    p = bw.solve_bw_shared(x,ws,coeff)
    inverse(p)
    numerator = sum(c*j(x,w,p) for c,w in zip(coeff,ws))
    denominator = sum(c*bw.solve_bw_full(x,w).gl_bound for c,w in zip(coeff,ws))
    torch.testing.assert_close(p.penalty_ratio,numerator/denominator)
    assert p.penalty_ratio > 1
    assert abs(bw.solve_bw_shared(x,[ws[0]]*count).penalty_ratio-1) < 1e-12


@pytest.mark.parametrize("rho", [0., .01, .2, 3.])
def test_minimax_ball(rho):
    x,w = grams()
    a = bw.solve_bw_full(x,w)
    p = bw.solve_bw_minimax_ball(x,w,rho)
    inverse(p)
    torch.testing.assert_close(p.M,a.M+rho/w.trace().sqrt()*torch.eye(len(x),dtype=D))
    torch.testing.assert_close(p.gl_bound,(a.sigma.sum()+rho*w.trace().sqrt()).square())
    root = a.M @ torch.linalg.cholesky(w)
    worst = p.M @ torch.linalg.cholesky(w)
    assert abs(torch.linalg.norm(worst-root)-rho) < 1e-11
    torch.testing.assert_close(j(worst@worst.T,w,p),p.gl_bound)
    for seed in range(4):
        z = random(*x.shape,seed=seed)
        z = root + rho*z/z.norm()
        assert j(z@z.T,w,p) <= p.gl_bound+1e-9


def test_minimax_shrink():
    x,_ = grams()
    a = bw.solve_bw_minimax_shrink(x,.2)
    torch.testing.assert_close(a,.8*x+.2*x.trace()/len(x)*torch.eye(len(x),dtype=D))
    torch.testing.assert_close(a.trace(),x.trace())


def test_float32_fast_path():
    x,w = grams()
    a = bw.solve_bw_full(x.float(),w.float())
    assert a.Tw.dtype == torch.float32
    b = bw.solve_bw_full(x.float(),w.float(),dtype=D)
    inverse(b)
    torch.testing.assert_close(a.Tw.double(),b.Tw,rtol=1e-4,atol=1e-5)


@pytest.mark.parametrize("quant", ["mxfp4","nvfp4"])
@pytest.mark.parametrize("kind", ["identity","quarot","sq_h32","cs_diag","bw_dlr","bw_dkron","bw_full"])
def test_group_forward_and_cost(kind,quant,monkeypatch):
    x,w = grams()
    modules = [nn.Linear(32,m,bias=i>0,dtype=D) for i,m in enumerate([32,16,16])]
    kw = dict(kind=kind, quantizer=quant, Hx=x, Hw=w, x_peak=x.diagonal().sqrt(),
              w_peak=w.diagonal().sqrt(), rank=4)
    singles = [bw.BWLinear(m,**kw) for m in modules]
    group = bw.BWSharedInputGroup(modules,**kw)
    inp = random(3,5,32)
    expected = [s(inp) for s in singles]
    hits = []
    original = group.input.quantize

    def once(z):
        hits.append(1)
        return original(z)

    monkeypatch.setattr(group.input,"quantize",once)
    outputs = group(inp)
    assert hits == [1]
    for result, ref in zip(outputs,expected):
        same_bits(result,ref)
    assert sum(s.flops.extra for s in singles) == 3*group.flops.extra
    assert sum(s.flops.baseline for s in singles) == group.flops.baseline
    assert sum(t.numel() for t in group.input.buffers()) == group.flops.parameters


@pytest.mark.parametrize("kind", ["bw_dlr","bw_dkron","bw_full"])
def test_factored_forward(kind):
    x,w = grams(64)
    p = {"bw_dlr":lambda: bw.solve_bw_dlr(x,w,7),
         "bw_dkron":lambda: bw.solve_bw_dkron(x,w,8,8),
         "bw_full":lambda: bw.solve_bw_full(x,w)}[kind]()
    layer = bw.BWLinear(random(18,64),kind=kind,solution=p)
    a = random(9,64)
    torch.testing.assert_close(layer.input.transform(a),a@p.Tx)
    same_bits(layer.weight, bw.quantize_mxfp4(random(18,64)@p.Tw))


def test_hadamard():
    z = random(4,96)
    torch.testing.assert_close(bw.rotate_h32(bw.rotate_h32(z)),z)
    torch.testing.assert_close(bw.rotate_butterfly(z),bw.rotate_h32(z))


def test_gate_up():
    x,w = grams()
    group = bw.BWSharedInputGroup([nn.Linear(32,64,dtype=D) for _ in range(2)],
                                  kind="bw_full", Hx=x, Hw=[w, x])
    assert len(group(random(3,32))) == 2
    assert group.flops.extra == 2*32**2
    assert group.flops.overhead == .25


def test_gaussian_rd():
    assert bw.gaussian_rate_distortion([1,1],4.5) == 2*2**-9
    assert bw.gaussian_rate_distortion([2,0],1.) == .25
    assert bw.gaussian_rate_distortion([8,1],.5) == 17
    assert bw.gaussian_rate_distortion([0,0],0) == 0


def test_wall_analytic():
    # In d=2 over random angle theta, sum of products = 8-2*cos(2 theta)^2.
    a,b = torch.diag(torch.tensor([1.,3.],dtype=D)), torch.diag(torch.tensor([3.,1.],dtype=D))
    wall = bw.orthogonal_wall(a,b,1)
    assert wall == dict(schur_horn=6.,haar=7.,trace_invariant=8.)


def test_grouped_haar_not_universal_cs_upper_bound():
    # Equal diagonals and anti-correlated off-diagonals yield negative Haar correction.
    a = torch.tensor([[2.,1.],[1.,2.]],dtype=D)
    b = torch.tensor([[2.,-1.],[-1.,2.]],dtype=D)
    assert bw.orthogonal_wall(a,b,1)["haar"] < 8.


def test_predictor():
    x,w = grams(128)
    row = bw.predict_layer(x,w,m=256,x_peak=x.diagonal(),w_peak=w.diagonal())
    assert row["K"] == 4
    assert row["gaussian_rd"]["nvfp4"] < row["gaussian_rd"]["mxfp4"]
    assert row["options"]["cs_diag"].flops.matmul_percent == 0
    assert row["options"]["cs_diag"].distortion <= row["smoothquant"]+1e-10
    assert row["orthogonal"]["lower_bound"] <= row["orthogonal"]["haar"]
    assert row["options"]["bw_dlr(128)"].balanced_proxy == pytest.approx(row["gl_floor"])
    assert row["options"]["bw_dlr(128)"].E_block >= row["gl_floor"]-1e-9
    assert row["options"]["bw_dlr(32)"].flops.matmul == 4*128*32
    assert row["options"]["bw_dkron"].flops.matmul == 2*128*sum(bw.choose_kron_factors(128))


def test_discrete_plan_against_exhaustion():
    # Concentrating compute on one asymmetric layer beats any affordable uniform method.
    x,w = grams(64)
    eye = torch.eye(64,dtype=D)
    reports = bw.predict_model({
        "a":dict(Hx=x,Hw=w,m=800,ranks=(4,16)),
        "b":dict(Hx=eye,Hw=eye,m=800,ranks=(4,16)),
        "c":dict(Hx=eye,Hw=[eye,eye],m=800,ranks=(4,16))})
    plan = bw.design_optimal_plan(reports,.04)
    assert plan["spent"] <= plan["budget"] and plan["overhead"] <= .04
    assert plan["perplexity_drop"] is None and reports["c"]["sharing_penalty"] == pytest.approx(1.)
    menus = [report["options"] for report in reports.values()]
    feasible = [(sum(op.distortion for op in choice),choice)
                for choice in itertools.product(*(m.values() for m in menus))
                if sum(op.flops.extra for op in choice) <= plan["budget"]]
    assert plan["distortion"] == pytest.approx(min(v for v,_ in feasible))
    uniform = [v for v,choice in feasible if len({(op.kind,op.rank) for op in choice}) == 1]
    assert plan["distortion"] < min(uniform)
    assert bw.design_optimal_plan(reports,0,basis="matmul")["spent"] == 0
    zero = bw.design_optimal_plan(reports,0)
    assert zero["spent"] == 0 and set(zero["assignment"].values()) == {"identity"}
