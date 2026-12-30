"""Round-one attacks. CPU fixtures only; no sibling project or certificate import."""
from dataclasses import replace
from io import BytesIO
import math

import numpy as np
import pytest
import torch
from torch import nn

import bw_precond as bw
from bw_precond.solvers import _normal, _qr
from ocp_oracle import e2m1, LEVELS

D = torch.float64


def eye(n):
    return torch.eye(n, dtype=D)


def diag(values):
    return torch.diag(torch.tensor(values, dtype=D))


def grams(d, seed=345):
    z = torch.randn(2, d, d, dtype=D, generator=torch.Generator().manual_seed(seed))
    return tuple(a @ a.T/d+.01*eye(d) for a in z)


def direct(a, b, tx, tw, g):
    u = (tx.T @ a @ tx).diag().reshape(-1, g).sum(1)
    v = (tw.T @ b @ tw).diag().reshape(-1, g).sum(1)
    return u, v, float(u @ v), float(u.sum()*v.sum())


def check_score(a, b, p, g):
    u, v, e, j = direct(a, b, p.Tx, p.Tw, g)
    torch.testing.assert_close(u, p.x_blocks, rtol=1e-11, atol=0)
    torch.testing.assert_close(v, p.y_blocks, rtol=1e-11, atol=0)
    assert float(p.E_block) == pytest.approx(e, rel=1e-11, abs=0)
    assert float(p.J) == pytest.approx(j, rel=1e-11, abs=0)
    assert float(p.balanced_proxy) == pytest.approx(j/len(u), rel=1e-11, abs=0)
    assert (p.Tx @ p.Tw.T-eye(len(a))).abs().max() < 1e-12


@pytest.mark.parametrize("seed", [None, 3])
def test_c1_block_ranking(seed):
    if seed is None:
        a = b = torch.block_diag(16*eye(32), eye(32))
    else:
        a, b = (torch.kron(torch.from_numpy(z@z.T+.01*np.eye(2)), eye(32))
                for z in np.random.default_rng(seed).normal(size=(2,2,2)))
    for balance in (False, True):
        row = bw.predict_layer(a, b, ranks=(0,1,8,64), balance_blocks=balance)
        full, cs = (row["options"][k] for k in ("bw_full", "cs_diag"))
        for name, op in row["options"].items():
            if hasattr(op.solution, "Tx"):
                check_score(a,b,op.solution,32)
            layer = op.replay(eye(64))
            tx = layer.input.transform(eye(64))
            tw = torch.linalg.inv(tx).T
            u, v, e, j = direct(a,b,tx,tw,32)
            assert e == pytest.approx(op.distortion, rel=1e-11)
            assert j/2 == pytest.approx(op.balanced_proxy, rel=1e-11)
            torch.testing.assert_close(op.x_blocks, u)
            torch.testing.assert_close(op.y_blocks, v)
        assert full.flops.matmul == 2*64**2*(1+balance)
        assert full.flops.parameters == 64**2*(1+balance)
        if balance:
            assert full.E_block == pytest.approx(row["gl_floor"], rel=1e-11)
            assert full.E_block < cs.E_block
        elif seed is None:
            assert full.E_block == 263168 and full.balanced_proxy == 147968
        else:
            assert full.balanced_proxy < cs.balanced_proxy
            assert full.E_block == pytest.approx(5502.075896)
            assert cs.E_block == pytest.approx(5017.850718)
            assert row["ranking"].index("cs_diag") < row["ranking"].index("bw_full")
        print("C1", seed, balance, full.balanced_proxy, full.E_block, cs.E_block)


@pytest.mark.parametrize("scale", [1e-16, 1., 1e16])
def test_a2_scale_free_near_scalar(scale):
    for a in (diag([1,2,3,6]), eye(4), eye(4)+1e-14*diag([1,2,3,6]),
              diag([0,0,0,1]), grams(15)[0]):
        q = bw.compute_block_balancer(a*scale, 1)
        torch.testing.assert_close(q.T@q, eye(len(a)), rtol=0, atol=5e-15)
        assert ((q.T@a@q).diag()/(a.trace()/len(a))-1).abs().max() < 1e-14


@pytest.mark.parametrize("n", [3,32])
@pytest.mark.parametrize("randomized", [False,True])
def test_c2_all_ranks(n, randomized):
    i = eye(n)
    if n == 3:
        # Common eigenvector ones/sqrt(3); nu=(1/4,2,2), b=(6.4,1,1).
        a, b, goal = 4*i-3.6/n, i+5.4/n, 31.36
    else:
        a, b, goal = 4*i+2.2/n, i+98.2/n, 7534.24
    path = bw.solve_bw_dlr_path(a,b,range(n+1),randomized=randomized,group_size=1)
    last = math.inf
    for r, p in path.items():
        check_score(a,b,p,1)
        assert p.J <= last+1e-9
        last = float(p.J)
        if r:
            assert last == pytest.approx(goal, rel=1e-12)
            if r < n:
                assert float(p.c_r) == pytest.approx(2., rel=1e-11)
        else:
            assert p.U.shape == (n,0) and p.U.untyped_storage().nbytes() == 0
    print("C2", n, randomized, max(abs(float(path[r].J)-goal) for r in range(1,n+1)))


def test_gain_order_equilibrated():
    # Reconstruct from rounded audit inputs, rescale all nu to exact equilibrium.
    b = torch.tensor([.99e-6,.99,5.21,5.68], dtype=D)
    v = torch.tensor([100.,3.,.5,.5], dtype=D)
    v *= (b.sum()/(b@v.square())).sqrt()
    h = bw.rotate_butterfly(eye(4))
    x, w = h@torch.diag(b*v*v)@h.T, h@torch.diag(b)@h.T
    full, cs = float((b@v)**2), float(b.sum()**2)
    scores = [float(bw.solve_bw_dlr(x,w,1,mode_order=order).J) for order in ("gain","abs_log")]
    assert (cs-scores[0])/(cs-full) > .997
    assert (cs-scores[1])/(cs-full) < .002


def test_localized_krylov_20_and_explicit_dense():
    a = eye(2064)
    a[-2:,-2:] = torch.tensor([[10000.,9999.],[9999.,10000.]], dtype=D)
    b = a.clone()
    b[-1,-2] = b[-2,-1] = -9999.
    floor = (2062+2*math.sqrt(19999))**2
    assert float(a.trace()**2)/floor == pytest.approx(88.5248, rel=1e-5)
    errors = []
    for seed in range(20):
        p = bw.solve_bw_dlr(a,b,16,seed=seed)
        assert p.randomized and p.steps == 1
        errors.append(abs(float(p.J)/floor-1))
    print("20 Krylov seeds; max relative gap",max(errors))
    assert max(errors) < 1e-8
    q = bw.solve_bw_dlr(a,b,16,randomized=False)
    assert not q.randomized and abs(float(q.J)/floor-1) < 1e-8


@pytest.mark.parametrize("n", [16,32])
def test_small_default_and_api(n):
    i = eye(n)
    assert bw.solve_bw_dlr(i,i).rank == n
    bw.BWLinear(i,kind="bw_dlr",Hx=i,Hw=i,quantizer="nvfp4")
    assert "cs_diag" in bw.predict_layer(i,i,ranks=(0,),quantizer="nvfp4")["options"]
    for kw in (dict(rank=1.5),dict(rank=True),dict(steps=-1),dict(steps=.5),
               dict(W=i),dict(randomized=True,force_dense=True),dict(mode_order="unknown")):
        with pytest.raises(ValueError):
            bw.solve_bw_dlr(i,i,**kw)
    for w, lam in ((i.long(),.1),(i*0,.1),(i,0)):
        with pytest.raises(ValueError):
            bw.solve_bw_full_lowrank_w(i,w,lam)
    raw = i[:3]
    s = bw.solve_bw_full_lowrank_w(i,raw,1e-8)
    gram = (1-1e-8)*(raw.T@raw)/3+1e-8*raw.square().mean()*i
    torch.testing.assert_close(s.sigma, torch.linalg.svdvals(torch.linalg.cholesky(gram)))


def test_strict_inputs_and_regularization():
    i = eye(32)
    x = i.clone()
    x[0,1] = .9
    for a in (x, i*float("nan"), -i, diag([-.01]+[1]*31), diag([-1e-6]+[1]*31).float()):
        for f in (bw.solve_bw_full, bw.solve_bw_dlr, bw.solve_bw_minimax_ball,
                  bw.solve_bw_dkron, bw.orthogonal_wall):
            for aa, bb in ((a,i),(i,a)):
                with pytest.raises(ValueError):
                    f(aa,bb)
    with pytest.raises(ValueError):
        bw.solve_bw_full(diag([-.01,1]),diag([1e-15,1]))
    for eps in (0.,None):
        for x,w in ((diag([0,1]),eye(2)),(eye(2),diag([0,1])),(eye(2),diag([-1e-7,1]).float())):
            with pytest.raises(ValueError):
                bw.solve_bw_full(x,w,eps=eps)
    p = bw.solve_bw_full(diag([0,1]),eye(2),reg_eps=1e-5)
    assert p.clipped_count == 1 and not p.certified and p.gl_floor == 1
    assert p.riccati_residual > 0 and p.bw_distance_to_original > 0
    assert p.inverse_residual < 1e-12 and p.objective_residual > 0
    assert bw.solve_bw_full(i.float(),i).Tx.dtype == D
    a,b = i.float(),i.float()
    a[0,0],b[1,1] = 1e-15,1e-15
    p = bw.solve_bw_full(a,b)
    assert p.certified and p.riccati_residual < 1e-5
    assert bw.orthogonal_wall(i*0,i)["haar"] == 0


def procrustes(a,b,m):
    # R2 K1: rounded Cholesky itself shifts the weak direction by
    # 1.17e-10. Use an independent determinant identity on the cast inputs.
    if len(a) == 2:
        import mpmath as mp
        with mp.workdps(80):
            x,w,t = (mp.matrix(z.tolist()) for z in (a,b,m))
            y = t*w*t
            trace = lambda z: z[0,0]+z[1,1]
            return float(mp.sqrt(max(0,trace(x+y)-2*mp.sqrt(trace(x*y)+2*mp.sqrt(mp.det(x)*mp.det(y))))))
    x = torch.linalg.cholesky(a.double())
    y = m.double() @ torch.linalg.cholesky(b.double())
    u, _, vh = np.linalg.svd((x.T@y).numpy())
    return np.linalg.norm(x.numpy()@(u@vh)-y.numpy())


@pytest.mark.parametrize("dt", [D,torch.float32])
@pytest.mark.parametrize("rho", [0.,.1,10.])
def test_c3_original_radius(dt,rho):
    aligned = diag([1.]+[1e-8]*31)
    rot = torch.tensor([[4.,-3.],[3.,4.]], dtype=D)/5
    cases = [(aligned,aligned), (diag([1.,1e-14]),eye(2))]
    for small in (.1,1e-8,1e-14):
        b = diag([1.,small])
        cases.append((rot@b@rot.T,b))
    tol = 1e-10 if dt==D else 2e-5
    for x,w in cases:
        a,b = x.to(dt),w.to(dt)
        p = bw.solve_bw_minimax_ball(a,b,rho)
        assert p.certified and p.clipped_count == 0
        assert p.gl_floor <= p.J*(1+tol)
        assert p.gl_floor <= a.double().trace()*b.double().trace()*(1+tol)
        assert abs(procrustes(a,b,p.M)-rho) < tol
        assert abs(p.bw_distance_to_original-rho) < tol
        assert abs(float(p.adverse_objective/p.gl_bound)-1) < tol
    if dt == D:
        print("noncommuting e=1e-14, rho, measured",rho,procrustes(a,b,p.M))
    row = bw.predict_layer(aligned.to(dt),aligned.to(dt),ranks=())
    assert row["gl_floor"] <= row["orthogonal"]["haar"]*(1+tol)


def test_wush_and_independent_inner_bisection():
    rng = np.random.default_rng(902)
    for n in (2,8,32):
        h = bw.rotate_butterfly(eye(n)).numpy()
        for cond in (10,1e4,1e8):
            def gram():
                q, _ = np.linalg.qr(rng.normal(size=(n,n)))
                a = (q*np.geomspace(1,1/cond,n))@q.T
                # Materialize the lower-triangle convention of the independent
                # numpy Cholesky explicitly for the strict Gram interface.
                return np.tril(a)+np.tril(a,-1).T
            a,b = gram(),gram()
            x,w = np.linalg.cholesky(a),np.linalg.cholesky(b)
            u,s,v = np.linalg.svd(w.T@x)
            t = h@(v/np.sqrt(s[:,None]))@x.T
            tx = h@(u.T/np.sqrt(s[:,None]))@w.T
            np.testing.assert_allclose(t@tx.T,np.eye(n),atol=2e-11)
            np.testing.assert_allclose(t@b@t.T,tx@a@tx.T,atol=2e-11)
            assert np.ptp(np.diag(t@b@t.T)) < 2e-11
            for rho in (.001,.35,3.):
                p = bw.solve_bw_minimax_ball(torch.from_numpy(a),torch.from_numpy(b),rho)
                m = p.M.numpy()
                np.testing.assert_allclose(m,t.T@t+rho/np.sqrt(np.trace(b))*np.eye(n),
                                           rtol=1e-6,atol=2e-7)
                # Independent inner trust region in the returned metric frame.
                eig, frame = np.linalg.eigh(m)
                z = frame.T@x
                lo, hi = 0., eig[0]
                for _ in range(80):
                    mid = (lo+hi)/2
                    if np.linalg.norm(z*(mid/(eig-mid))[:,None]) > rho:
                        hi = mid
                    else:
                        lo = mid
                y = z*(eig/(eig-lo))[:,None]
                payoff = ((y*y)/eig[:,None]).sum()*np.trace(b@m)
                assert payoff == pytest.approx(float(p.gl_bound),rel=1e-8)
                np.testing.assert_allclose((frame@y)@(frame@y).T,p.adverse_covariance.numpy(),
                                           rtol=1e-6,atol=1e-8)
    assert 3*(.5+4) > (2+math.sqrt(2))**2  # arbitrary metric need not be optimal


def unpack_nv(wire):
    n = wire.data.long()
    lanes = torch.stack((n & 15, n >> 4),dim=-1).reshape(-1,16)
    levels = torch.tensor(LEVELS)
    q = levels[lanes & 7]*torch.where(lanes >= 8,-1,1)
    g = wire.scales.contiguous().view(torch.float8_e4m3fn).double().reshape(-1,1)
    return q*g*wire.global_scale.double()


def test_nv_rms_gain_and_byte8():
    assert bw.NV_RMS_C == 2.6202729976050
    assert bw.NV_RMS_C_FIRST_CELL == 2.613021075233637
    y = torch.tensor([7.5,7.51,8.,8.5],dtype=D)/512
    assert bw.encode_e4m3(y).tolist() == [8]*4
    assert 8/7.51 > 18/17 and 8/7.5 == 16/15
    for samples in (torch.ones(10,16), torch.randn(1,16,generator=torch.Generator().manual_seed(3))):
        audit = bw.ScaleAudit()
        out = bw.quantize_nvfp4(samples,"rms",audit=audit)
        wire = bw.pack_nvfp4(samples,"rms")
        assert audit.finish()["overflow"] == 0
        expected = max(samples.abs().max(),bw.NV_RMS_C*samples.double().square().mean(1).sqrt().max())
        assert float(wire.global_scale)*2688 == pytest.approx(float(expected))
        torch.testing.assert_close(out, unpack_nv(wire).float())
    z = torch.tensor([[.9]*16,[2688.]+[0.]*15],dtype=D)
    for c, code, q in ((2.55,44,.75),(bw.NV_RMS_C,45,.8125)):
        assert int(bw.pack_nvfp4(z,"rms",c).scales[0]) == code
        assert float(bw.quantize_nvfp4(z,"rms",c)[0,0]) == q
    assert bw.pack_nvfp4(z,"rms",tensor_gain=1.).scales[0] == 45
    z[0] = 1.
    assert bw.quantize_nvfp4(z[:1])[0,0] == 1.
    assert bw.quantize_nvfp4(z)[0,0] == 1.03125
    assert bw.quantize_nvfp4(z[:1],tensor_gain=1.)[0,0] == 1.03125
    assert bw.pack_nvfp4(z*0).global_scale == 1.
    with pytest.raises(ValueError):
        bw.pack_nvfp4(z,tensor_gain=0)


@pytest.mark.parametrize("val", [1e-40,1e-38,1e-37,1e-36,7.9e-36,1e-35,1e-30,1e36])
def test_nv_exponent_range_and_wire(val):
    x = torch.full((2,16), val, dtype=torch.float32)
    a = bw.ScaleAudit()
    y = bw.quantize_nvfp4(x,audit=a)
    wire = bw.pack_nvfp4(x,audit=bw.ScaleAudit())
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y,x,rtol=2e-6,atol=0.)
    torch.testing.assert_close(unpack_nv(wire).float(),y,rtol=2e-6,atol=0.)
    if 2688/float(x.max()) > torch.finfo(x.dtype).max:
        assert a.finish(strict=False)["underflow"] == 2
        with pytest.raises(ArithmeticError):
            a.finish()
        with pytest.raises(ArithmeticError):
            bw.quantize_nvfp4(x)
    else:
        assert a.finish()["overflow"] == 0


def test_mx_subnormal_ties_and_zero():
    x = torch.full((1,32),2.8e-23)
    assert bw.pack_mxfp4_with_scale(x,"rms")[0,0,0] == 51
    assert torch.equal(bw.pack_mxfp4_with_scale(x,"rms"),
                       bw.pack_mxfp4_with_scale(x.double(),"rms"))
    x = torch.tensor([4.]+[.25]*16+[0.]*15)
    assert bw.pack_mxfp4_with_scale(x,"opt_e8m0")[0,0] == 126
    assert ((x-bw.quantize_mxfp4(x,"opt_e8m0"))**2).sum() == 1
    for mode in ("ocp","rms","opt_e8m0"):
        assert bw.pack_mxfp4_with_scale(x*0,mode)[0,0] == 0
    edges = torch.ldexp(torch.ones(254,dtype=D),torch.arange(-124,130))
    for z, delta in ((edges,1),(torch.nextafter(edges,torch.zeros_like(edges)),0)):
        p = bw.pack_mxfp4_with_scale(z[:,None].expand(-1,32))
        assert torch.equal(p[:,0,0].long(),torch.arange(254)+delta)


def test_code_domains_and_all_midpoint_neighbors():
    for bad in (torch.tensor([1.9]),torch.tensor([2**32]),torch.tensor([-1])):
        with pytest.raises(ValueError):
            bw.decode_e4m3(bad)
    assert int(bw.encode_e4m3(torch.tensor(1.0625+1e-10,dtype=D))) == 57
    grid = torch.arange(127,dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    mid = (grid[:-1]+grid[1:])/2
    for dest, adjust in ((grid[:-1],0),(grid[1:],1)):
        assert torch.equal(bw.encode_e4m3(torch.nextafter(mid,dest)).int(), torch.arange(126)+adjust)
    for g, quant in ((16,bw.quantize_nvfp4),(32,bw.quantize_mxfp4)):
        for z in (torch.empty(0,g,dtype=D),torch.ones(2,g,dtype=D)):
            assert quant(z).dtype == D and quant(z).shape == z.shape
    # All adjacent E2M1 ties and both immediate neighbours, scale exactly 1.
    for x in (torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.],dtype=D),):
        for z in (x,torch.nextafter(x,x*0),torch.nextafter(x,x*2)):
            block = torch.cat((z,-z,torch.tensor([0.,6.],dtype=D)))
            assert np.array_equal(bw.quantize_nvfp4(block,tensor_gain=1.).numpy(),
                                  e2m1(block.numpy()))


def test_exhaustive_full_alphabets():
    rng = np.random.default_rng(1211)
    for g in (32,16):
        z = rng.standard_normal((2048,g)).astype("f")
        if g == 16:
            z[-1] = 2688.
            scales = [i/512 if i < 8 else (8+i%8)*2.**(i//8-10) for i in range(127)]
            quant = bw.quantize_nvfp4
            mode = "opt_e4m3"
        else:
            scales = 2.**np.arange(-127,128)
            quant = bw.quantize_mxfp4
            mode = "opt_e8m0"
        truth = z.astype(float)
        best = np.full(len(z),np.inf)
        for s in scales:
            trial = s*e2m1(truth/s) if s else 0.
            best = np.minimum(best,((truth-trial)**2).sum(1))
        actual = quant(torch.from_numpy(z),mode).double().numpy()
        regret = ((truth-actual)**2).sum(1)-best
        print("grid",g,"strict regrets",np.sum(regret>1e-12),"max",regret.max())
        assert abs(regret).max() < 1e-12
        if g == 16:
            local = quant(torch.from_numpy(z),"opt_e4m3_local").double().numpy()
            assert np.sum(((truth-local)**2).sum(1)>best+1e-12) == 472
    z = torch.tensor([[6.]+[8.]*15,[2688.]*16])
    assert bw.pack_nvfp4(z,"opt_e4m3").scales[0] == 64
    assert torch.equal(bw.quantize_nvfp4(z,"opt_e4m3"),z)
    assert (z-bw.quantize_nvfp4(z,"opt_e4m3_local")).square().sum() == 1.1875
    orbit = torch.tensor([0,1,2,2,3,3,4,5,5,6,7,8,8,9,14,21],dtype=D)/8
    for mode in ("max","rms","opt_e4m3"):
        assert (orbit-bw.quantize_nvfp4(orbit,mode,tensor_gain=1.)).square().mean() == 51/8192
    for mode in ("ocp","rms","opt_e8m0"):
        assert (orbit.repeat(2)-bw.quantize_mxfp4(orbit.repeat(2),mode)).square().mean() == 5/256


def test_c4_channels_moments_and_conditional_loss():
    i = eye(32)
    noise = dict(alpha_x=.1,alpha_w=.2,ppl0=10,error_bound=.05)
    row = bw.predict_layer(i,i,quantizer="nvfp4",fisher_noise=noise,
                           measured_outputs={"identity":(i,i)})
    assert row["one_sided_rd"]["nvfp4"] == .0625
    assert row["D_star"]["nvfp4"] == .1248779296875
    assert row["D_star"]["mxfp4"] == pytest.approx(32*(2*2**-8.5-2**-17))
    assert row["spectrum_free_bound"]["nvfp4"]/32 == pytest.approx(1.286889397367e-85,abs=1e-96)
    assert row["measured_qdq"]["identity"] == 0
    assert row["dynamic_scale_bits_per_tensor"] == 64
    b4 = row["fisher_proxy"]["identity"]
    assert b4["conditional_quadratic"] == pytest.approx(512*.32/32)
    assert b4["conditional_ppl_interval"] == pytest.approx((10*math.exp(5.07),10*math.exp(5.17)))
    assert bw.design_optimal_plan({"x":row},0,objective="fisher")["distortion"] == pytest.approx(5.12)
    refs = [("mxfp4","std",.013218762253583,.026343313694021),
            ("mxfp4","rms",.012693177699678,.025225984860979),
            ("nvfp4","std",.009045262796680,.018049894308235),
            ("nvfp4","rms",.012132567447936,.024117942625918)]
    for fmt, mode, d, lane in refs:
        table = row["gaussian_moments"][fmt][mode]
        assert abs(table["D"]-d) < 2e-15
        assert abs(table["lane_loss"]-lane) < 2e-15
        assert table["C_q"] != 1. and abs(lane-(2*d+d*d)) > 1e-5
    # Identical marginals need not imply independent errors.
    signs = np.array([-1.,1.])
    assert np.mean((2*signs+1)**2) == 5 != 3
    assert np.mean((signs-signs)**2) == 0


@pytest.mark.parametrize("rate", [.1,.49,.7,1.,2.,4.5])
def test_b1_two_lane_global_grid(rate):
    for s in ([1.,1.],[3.,1.],[100.,.1],[2.,0.]):
        t = np.linspace(0.,2*rate,100001)
        u,v = 2**(-2*t),2**(-2*(2*rate-t))
        brute = min(s[0]**2*(2*u-u*u)+s[1]**2*(2*v-v*v))
        star = bw.gaussian_bilinear_converse(s,rate)
        assert star == pytest.approx(brute,rel=1e-7,abs=1e-9)
        assert bw.gaussian_spectrum_free_bound(s,rate) <= star+1e-10
        assert star >= bw.gaussian_rate_distortion(s,rate)-1e-10


def test_haar_sign_gauge_and_stopping():
    draws = torch.stack([_qr(_normal(eye(4),4,4,j)).diag() for j in range(2000)])
    assert draws.mean(0).abs().max() < .04
    assert .45 < float((draws[:,0]<0).double().mean()) < .55
    assert bw.choose_kron_factors(32) == (1,32)
    a,b = grams(20)
    a,b = a*1e12,b*1e-12
    for kw, variant in (({"pure":True},"pure"),({},"fixed_diagonal"),
                        ({"update_diag":True},"moving_diagonal")):
        p = bw.solve_bw_dkron(a,b,4,5,30,mix=False,tol=1e-9,group_size=5,**kw)
        assert p.variant == variant
        assert abs(float(p.M_L.det())-1) < 1e-10 and abs(float(p.M_R.det())-1) < 1e-10
        assert len(p.half_step_residuals)+1 == len(p.history)
        assert all(len(z)==2 and min(z)>=0 for z in p.half_step_residuals)
        assert p.stopping_reason in ("residual","iteration_limit")
        check_score(a,b,p,5)
    p = bw.solve_bw_dkron(eye(32),eye(32))
    assert p.stopping_reason == "residual" and max(p.half_step_residuals[-1]) < 1e-9


def test_shared_psd_inactive_and_weighted_replay():
    i = eye(32)
    h = diag([1]*16+[0]*16)
    assert bw.solve_bw_shared(i,[h,i-h]).penalty_ratio == pytest.approx(2.)
    assert bw.solve_bw_shared(i,[i,0*i],[1,0]).penalty_ratio == pytest.approx(1.)
    p = bw.solve_bw_shared(i,[h,h])
    assert p.infimum_only and p.solution is None and p.gl_bound == pytest.approx(512.)
    with pytest.raises(ValueError):
        _ = p.Tx
    assert bw.solve_bw_shared(i,[i*0]).penalty_ratio is None
    w = 3*h+i
    row = bw.predict_layer(i,[w,5*i-w],m=64,weights=(9.,1.),seed=8,has_bias=True)
    op = row["options"]["shared_bw_full"]
    assert op.J == pytest.approx(24029.036646124227)
    assert op.J < row["options"]["identity"].J == 25600
    linears = [nn.Linear(32,32,dtype=D) for _ in range(2)]
    group = bw.BWSharedInputGroup(linears,kind="shared_bw_full",Hx=i,Hw=[w,5*i-w],
                                  weights=(9.,1.),seed=8)
    replay = op.replay(linears)
    assert replay.state_dict()["_extra_state"]["weights"] == (9.,1.)
    torch.testing.assert_close(group.input.matrix,op.solution.Tx)
    torch.testing.assert_close(group(i),replay(i))
    replay.load_state_dict(group.state_dict())


def test_fisher_scale_ridge_and_nonuniform_counterexample():
    i = eye(32)
    for scale in (1.,50.):
        h, meta = bw.compute_fisher_weight_gram(i,torch.ones(32)*scale,0,return_info=True)
        assert h.trace() == 1 and meta["normalization"] == 32*scale
        assert meta["raw"].trace() == 32*scale
        assert not meta["ridge_bias"].any()
    with pytest.raises(ValueError):
        bw.compute_fisher_weight_gram(0*i,torch.ones(32))
    w = eye(2).repeat_interleave(2,0)
    b = bw.compute_fisher_weight_gram(w,[1,3,1,3],0,normalize=False)
    torch.testing.assert_close(b,2*(w.T@w))
    h,info = bw.compute_fisher_weight_gram(diag([1,2]),[1,1],.1,return_info=True)
    torch.testing.assert_close(h*info["normalization"]-info["ridge_bias"],info["raw"])


def test_replay_common_frame_and_budget_validation():
    a,b = grams(128)
    r = bw.predict_layer(a,b,ranks=(1,16),randomized=True,m=128,seed=0)
    op = r["options"]["bw_dlr(1)"]
    assert op.solution.frame_rank == 16
    p = bw.solve_bw_dlr(a,b,1,randomized=True)
    assert not torch.allclose(op.solution.Tx,p.Tx)
    layer = op.replay(eye(128))
    torch.testing.assert_close(layer.input.transform(eye(128)),op.solution.Tx)
    check_score(a,b,op.solution,32)
    zero = bw.design_optimal_plan({"a":r},0)
    assert zero["assignment"]["a"] == "identity" and zero["spent"] == 0
    assert zero["selected"]["a"].replay(eye(128)).flops.extra == 0
    for cost in (-1,.1,float("inf")):
        bad = replace(op,flops=replace(op.flops,matmul=cost))
        with pytest.raises(ValueError):
            bw.design_optimal_plan({"a":{"options":dict(r["options"],bad=bad)}})
    with pytest.raises(ValueError):
        bw.compute_layer_flops_overhead(3.5,32,"identity")


def test_serialized_contract_rejects_mismatch():
    i = eye(32)
    ramp = torch.linspace(0,1,32,dtype=D)
    mx = bw.BWLinear(i)
    nv = bw.BWLinear(i,quantizer="nvfp4")
    assert not torch.equal(mx(ramp),nv(ramp))
    before = nv.weight.clone()
    with pytest.raises(RuntimeError):
        nv.load_state_dict(mx.state_dict(),strict=False)
    assert torch.equal(before,nv.weight)
    for kind in ("identity","bw_full","bw_dlr","bw_dkron"):
        kw = dict(kind=kind,quantizer="nvfp4",mode="rms",rms_c=bw.NV_RMS_C_FIRST_CELL,
                  tensor_gain=1.,balance_blocks=kind=="bw_full",Hx=i,Hw=i,seed=27)
        audit = bw.ScaleAudit()
        layer = bw.BWLinear(i,**kw,audit=audit)
        saved = BytesIO()
        torch.save(layer.state_dict(),saved)
        saved.seek(0)
        state = torch.load(saved,weights_only=True)
        meta = state["_extra_state"]
        assert meta["version"] == 3 and meta["kind"] == kind
        assert meta["rms_c"] == bw.NV_RMS_C_FIRST_CELL and meta["tensor_gain"] == 1.
        twin = bw.BWLinear(i,**kw,audit=bw.ScaleAudit())
        twin.load_state_dict(state)
        assert torch.equal(twin(ramp),layer(ramp))
        assert audit.finish(strict=False)["groups"] == 66
        with pytest.raises(RuntimeError):
            bw.BWLinear(i,**dict(kw,mode="max")).load_state_dict(state)
    with pytest.raises(ValueError):
        bw.BWLinear(i,bias=torch.ones(31,dtype=D))
    with pytest.raises(ValueError):
        bw.BWLinear(i,kind="bw_full",solution=bw.solve_bw_full(eye(16),eye(16)))


def test_half_range_and_walsh_negative_control():
    x = torch.full((1,32),3000.,dtype=torch.float16)
    y = bw.rotate_h32(x)
    assert y.isfinite().all() and float(y.abs().max()) == pytest.approx(3000*math.sqrt(32),rel=.001)
    a,b = diag([1e12]+[1]*31),diag([1e-12]+[1]*31)
    for kind in ("cs_diag","bw_dlr"):
        layer = bw.BWLinear(eye(32).half(),kind=kind,Hx=a,Hw=b,rank=1)
        assert layer.weight.isfinite().all() and layer(x).isfinite().all()
    spike = eye(32)[0]
    assert torch.equal(spike,bw.quantize_mxfp4(spike))
    z = bw.rotate_butterfly(spike)
    assert (z-bw.quantize_mxfp4(z)).square().sum() == pytest.approx(.00367966,rel=1e-5)
    assert z.pow(4).mean()/z.square().mean().square() == pytest.approx(1.)


@pytest.mark.parametrize("sketch", [True,False])
def test_nested_noncommuting_dlr_and_fp32_rescore(sketch):
    a,b = grams(48)
    path = bw.solve_bw_dlr_path(a,b,range(49),randomized=sketch,group_size=16)
    for i,p in path.items():
        check_score(a,b,p,16)
        if i:
            assert p.J <= path[i-1].J+1e-9
    z = eye(32).float()
    z[-2:,-2:] = torch.tensor([[10000.,9999.],[9999.,10000.]])
    w = z.clone()
    w[-1,-2] = w[-2,-1] = -9999
    sol = bw.solve_bw_dlr(z,w,2,randomized=sketch)
    _,_,actual,_ = direct(z.double(),w.double(),sol.Tx.double(),sol.Tw.double(),32)
    assert float(sol.J) == pytest.approx(actual,rel=1e-5)


def test_orthogonal_wall_finite_and_one_lane():
    assert bw.orthogonal_wall(eye(1),eye(1),1)["haar"] == 1.
    for g in (16,32):
        x = diag([2.,1.]*(g//2))
        w = diag([1.,3.]*(g//2))
        wall = bw.orthogonal_wall(x,w,g)
        assert wall["schur_horn"] == wall["haar"] == 3*g*g
        assert wall["haar"] > bw.solve_bw_full(x,w).gl_floor
    a = torch.block_diag(16*eye(32),eye(32))
    row = bw.orthogonal_wall(a,a)
    assert row["haar"] == pytest.approx(148023.41125541125)
    assert row["schur_horn"] == 32768.
    with pytest.raises(ValueError):
        bw.orthogonal_wall(a,a,3)


def test_noise_and_training_nonimplications():
    # A5: a trace proxy can improve while deterministic nearest rounding worsens.
    a,b = diag([1.,2.]),eye(2)
    p = bw.solve_bw_full(a.T@a,b)
    assert p.J == pytest.approx(9.) and float((a.T@a).trace()*b.trace()) == 10.
    assert torch.equal(a.round()@b.round().T,a)
    assert ((a@p.Tx).round()@(b@p.Tw).round().T-a).square().sum() == 1
    # Neither a zero product nor a covariance-only upper bound controls bias.
    assert (0.*1.-(0.+1.)*1.)**2 == 1.
    assert 1. > 2*.5/(.1*100)
    # Rademacher sources can transmit signs exactly at one bit per coordinate.
    signs = torch.tensor([-1.,1.])
    assert torch.equal(2*(signs>0).float()-1,signs)
    assert bw.gaussian_bilinear_converse([1.,1.],1.) > 0.
    # Exact Walsh sign enumeration (not an assertion about Gaussianity).
    bits = torch.arange(256)[:,None] >> torch.arange(8)
    y = bw.rotate_butterfly((2*(bits & 1)-1).double())
    assert y[:,0].pow(4).mean() == pytest.approx(2.75)
    assert (y.reshape(-1,4,2).square().sum(-1)/2-1).abs().max() == pytest.approx(3.)

