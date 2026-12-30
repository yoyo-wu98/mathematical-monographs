"""Independent CPU oracles: no factorization of gradients is needed."""
import copy
import math

import pytest
import torch
from torch import nn

from cheby_muon import ChebySoftPolarMuon, chebyshev_mp, noise_estimator, polar_ns
from cheby_muon.diagnostics import noise_stats


@pytest.fixture(autouse=True)
def random_stream():
    torch.random.default_generator.manual_seed(802)


def literal_mp(x, nu, cap):
    """Literal passage with a rectangular state; explicit n x n amplitude."""
    y = (x if x.size(0) <= x.size(1) else x.T) / nu
    m, n = y.shape
    g = m / n
    op = (y @ y.T - (1 + g) * torch.eye(m, dtype=y.dtype)) / math.sqrt(g)
    prev, cur = torch.zeros_like(y), y
    limit = math.ceil(math.log(m)**2)
    for k in range(min(limit, cap if cap is not None else limit) + 1):
        if float(cur.square().sum()) >= m * math.log(m)**2:
            ray = cur / cur.norm()
            yy = float((y.T @ ray).norm())
            amp = nu * math.sqrt(max(0, (yy*yy-1-g)**2 - 4*g)) / yy if yy > 1+math.sqrt(g) else 0
            return (ray if y.shape == x.shape else ray.T) * amp, k, True, yy, amp
        prev, cur = cur, op @ cur - prev
    return torch.zeros_like(x), k, False, 0., 0.


@pytest.mark.parametrize("shape", [(4, 48), (64, 12), (16, 64), (8, 8), (24, 17)])
@pytest.mark.parametrize("cap", [0, 3, None])
def test_passage_heterogeneous_first_hits(shape, cap):
    x = torch.randn(7, *shape, dtype=torch.float64) / math.sqrt(max(shape))
    x[:, 0, 0] += torch.tensor([0., 0.3, 0.9, 1.4, 2.5, 5., 30.])
    scales = torch.linspace(0.1, 3., 7, dtype=x.dtype)
    x *= scales[:, None, None]
    out = chebyshev_mp(x, scales, cap)
    for i in range(len(x)):
        f, k, hit, y, amp = literal_mp(x[i], float(scales[i]), cap)
        assert int(out.degree[i]) == k and bool(out.crossed[i]) == hit
        assert float(out.y_hat[i]) == pytest.approx(y, abs=1e-10)
        assert float(out.amplitude[i]) == pytest.approx(amp, abs=1e-10)
        torch.testing.assert_close(out.signal[i], f, atol=1e-10, rtol=1e-9)


def test_miss_lower_edge_guard_and_scale():
    miss = chebyshev_mp(torch.eye(8), 1.)
    assert not miss.crossed and miss.degree == 5 and not miss.signal.any()
    # m=2 crosses at k=0 but the measured y is inside the MP bulk.
    weak = chebyshev_mp(torch.eye(2), 1.)
    assert weak.crossed and weak.degree == 0 and not weak.signal.any()
    low = chebyshev_mp(torch.tensor([[0.1] + [0.]*99]), 1.)
    assert low.crossed and low.amplitude == 0
    x = torch.randn(5, 33, dtype=torch.double)
    a, b = chebyshev_mp(x, 1.), chebyshev_mp(-x.T * 3, 3.)
    assert a.amplitude > 0
    torch.testing.assert_close(b.signal, -a.signal.T * 3)


@pytest.mark.parametrize("tall", [False, True])
def test_shifted_ns_known_spectrum(tall):
    # Build the ground truth from fixed factors, including a null space.
    s = torch.tensor([0., 1e-7, 0.2, 1., 2., 7.], dtype=torch.double)
    u = torch.linalg.qr(torch.randn(6, 6, dtype=s.dtype)).Q
    v = torch.linalg.qr(torch.randn(12, 6, dtype=s.dtype)).Q
    x = (u * s) @ v.T
    kappa = 0.8
    ref = (u * (s / (s.square() + kappa**2 * s.square().mean()).sqrt())) @ v.T
    if tall:
        x, ref = x.T, ref.T
    torch.testing.assert_close(polar_ns(x, kappa, 13), ref, atol=1e-11, rtol=1e-11)
    assert (polar_ns(x, kappa, 5) - ref).norm() < 0.05
    torch.testing.assert_close(polar_ns(x * 13, kappa), polar_ns(x, kappa))


def test_raw_ns5_quintic_and_zero():
    x = torch.randn(7, 19, dtype=torch.double)
    expected = x / x.norm()
    for _ in range(5):
        a = expected @ expected.T
        expected = 3.4445 * expected + (-4.775*a + 2.0315*a@a) @ expected
    torch.testing.assert_close(polar_ns(x, 0), expected)
    for k in (0., 1.):
        assert not polar_ns(torch.zeros(7, 19), k).any()


def test_no_decomposition_or_solve(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("forbidden decomposition")
    for name in ("svd", "svdvals", "eig", "eigh", "eigvalsh", "inv", "solve", "qr", "cholesky"):
        monkeypatch.setattr(torch.linalg, name, fail)
    monkeypatch.setattr(torch, "svd", fail)
    for mode in ("auto", "raw", "soft", "mp"):
        x = nn.Parameter(torch.randn(5, 50))
        x.grad = torch.randn_like(x)
        ChebySoftPolarMuon([x], mode=mode).step()
        assert torch.isfinite(x).all()


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup = nn.Embedding(9, 4)
        self.output = nn.Linear(4, 9)
        self.output.weight = self.lookup.weight
        self.bag = nn.EmbeddingBag(7, 4)
        self.scalar = nn.Parameter(torch.tensor(1.0))
        self.conv = nn.Conv1d(2, 3, 2)


def test_adamw_bit_exact_tied_embedding_bias_and_nonmatrices():
    model = Tied()
    ref = copy.deepcopy(model)
    opt = ChebySoftPolarMuon(model, lr=0.04, betas=(0.75, 0.95), eps=1e-6,
                             weight_decay=0.03, adam_lr_scale=0.5)
    base = torch.optim.AdamW(ref.parameters(), lr=0.02, betas=(0.75, 0.95), eps=1e-6,
                             weight_decay=0.03, foreach=False)
    for step in range(6):
        for i, (x, y) in enumerate(zip(model.parameters(), ref.parameters())):
            x.grad = y.grad = None if step == i else torch.randn_like(x)
        opt.step()
        base.step()
        for x, y in zip(model.parameters(), ref.parameters()):
            assert torch.equal(x, y)
    assert not opt.diagnostics


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_resume_mixed_state_and_closure(dtype):
    p, q = [nn.Parameter(torch.randn(8, 17, dtype=dtype)) for _ in range(2)]
    opt = ChebySoftPolarMuon([p, q], embeddings=[q])
    def closure():
        assert torch.is_grad_enabled()
        opt.zero_grad()
        loss = (p.float() + q.float()).square().mean()
        loss.backward()
        return loss
    assert opt.step(closure).item() > 0
    assert "exp_avg" in opt.state[q] and "noise_power" in opt.state[p]
    x, y = nn.Parameter(p.detach().clone()), nn.Parameter(q.detach().clone())
    clone = ChebySoftPolarMuon([x, y])
    clone.load_state_dict(copy.deepcopy(opt.state_dict()))
    for _ in range(4):
        p.grad = x.grad = torch.randn_like(p)
        q.grad = y.grad = torch.randn_like(q)
        opt.step()
        clone.step()
        assert torch.equal(p, x) and torch.equal(q, y)
        assert opt.diagnostics == clone.diagnostics


def test_split_exact_formula_and_gaussian_unbiasedness():
    m, n, draws = 32, 64, 320
    sigma = .37
    estimates = []
    for j in range(draws):
        # Independent means of half-batches have twice the mean's variance.
        signal = torch.randn(m, n, dtype=torch.double) * (1 + j % 5)
        a, b = signal + torch.randn(2, m, n, dtype=torch.double) * (math.sqrt(2)*sigma)
        v = noise_estimator((a+b)/2, (a, b))
        # Max-rescaled accumulation has a different reduction order.
        expected = math.fsum(t*t for t in (a-b).flatten().tolist()) / (4*m*n)
        assert math.isclose(v, expected, rel_tol=2e-15, abs_tol=0.)
        assert noise_estimator(a, (a, a)) == 0
        estimates.append(v)
    # chi-square: SD of mean estimate / true variance = sqrt(2/N).
    assert sum(estimates)/draws == pytest.approx(sigma**2, rel=5*math.sqrt(2/(draws*m*n)))


def test_noise_propagation_varying_powers():
    beta, state, powers = .87, {}, []
    for t in range(1, 51):
        power = float(t % 5)
        powers.insert(0, power)
        a, nu, edge, _, threshold, frac = noise_stats(state, power, torch.eye(16), beta, 16, 64, 0.)
        weights = [(1-beta) * beta**i for i in range(1, t+1)]
        weights[0] += 1-beta
        assert nu**2 == pytest.approx(sum(w*w*v for w, v in zip(weights, powers)))
        assert edge == pytest.approx(1.5 * nu) and threshold == pytest.approx(.25**.25)
        assert 0 <= frac <= 1 and a == 1


@pytest.mark.parametrize("rank", [0, 1, 3, 8, 16])
def test_concentrated_rank_drift_is_not_noise(rank):
    p = nn.Parameter(torch.zeros(48, 64))
    opt = ChebySoftPolarMuon([p])
    for step in range(10):
        p.grad = torch.randn(48, rank) @ torch.randn(rank, 64) * (step+1)
        opt.step()
        s = opt.diagnostics["0:0"]
        assert noise_estimator(p.grad.T) == s.entry_variance == s.nu == 0
        assert s.source == "bulk" and s.route == "raw" and not s.mp_weight


def test_dense_deterministic_needs_identifying_information():
    # This same MP-shaped matrix can be deterministic or one white draw.
    p = nn.Parameter(torch.zeros(64, 128))
    opt = ChebySoftPolarMuon([p], noise_estimator="full_batch")
    for _ in range(8):
        p.grad = torch.randn_like(p)
        assert noise_estimator(p.grad) > .8
        assert noise_estimator(p.grad, full_batch=True) == 0
        opt.step()
        s = opt.diagnostics["0:0"]
        assert s.route == "raw" and s.nu == 0 and s.source == "full_batch"


@pytest.mark.parametrize("seed", [61, 62, 63])
def test_clean_full_batch_zero_false_mp_150_steps(seed):
    from benchmarks.workloads import Task
    task = Task("C-clean", False, None, None)
    model, loss, _ = task.instance(seed)
    ref = copy.deepcopy(model)
    opt = ChebySoftPolarMuon(model)
    raw = ChebySoftPolarMuon(ref, mode="raw")
    total = activations = 0
    x, y = task.train
    for i in range(150):
        for optimizer in (opt, raw):
            optimizer.param_groups[0]["lr"] = .05*(.55+.45*math.cos(math.pi*i/149))
            optimizer.zero_grad()
        loss().backward()
        nn.functional.mse_loss(ref(x), y).backward()
        opt.step()
        raw.step()
        for s in opt.diagnostics.values():
            total += 1
            activations += s.mp_weight > 0
            assert s.source == "bulk" and s.nu == 0 and s.route == "raw"
        for a, b in zip(model.parameters(), ref.parameters()):
            assert torch.equal(a, b)
    assert (activations, total) == (0, 450)


@pytest.mark.parametrize("split", [True, False])
def test_near_bbp_activation_degree_and_clean_comparator(split):
    m, n = 64, 128
    p, q = [nn.Parameter(torch.zeros(m, n)) for _ in range(2)]
    opt = ChebySoftPolarMuon([p, q], lr=0, momentum=0.)
    signal = torch.zeros_like(p)
    signal[0, 0] = (m/n)**.25
    high, low, degrees = [], [], []
    for _ in range(48):
        z = torch.randn(2, m, n) * math.sqrt(2/n)
        pairs = {}
        for param, noise in ((p, 1.), (q, .001)):
            a, b = signal + noise*z
            param.grad = (a+b)/2
            pairs[param] = (a, b)
        opt.step(split_grads=pairs if split else None)
        s = opt.diagnostics["0:0"]
        high.append(opt.diagnostics["0:1"].mp_weight)
        low.append(s.mp_weight)
        degrees.append(s.degree)
        assert s.bbp == pytest.approx(float(signal[0, 0]))
        assert s.nu == pytest.approx(1., rel=.07)
        assert 0 < s.degree <= math.ceil(math.log(m)**2)
    assert max(high) == 0 and sum(low)/len(low) > .97
    assert max(degrees) > 4 and len(set(degrees)) > 1


def test_record_accumulation_copy_consumption_and_direct_halves():
    p, q = [nn.Parameter(torch.zeros(17, 8, dtype=torch.double)) for _ in range(2)]
    opt = ChebySoftPolarMuon([p])
    ref = ChebySoftPolarMuon([q])
    batch = torch.randn(6, *p.shape, dtype=p.dtype)
    for grad in batch:
        tmp = grad.clone()
        opt.record_microbatch_grad(p, tmp)
        tmp.zero_()
    p.grad = q.grad = batch.mean(0)
    halves = batch[::2].mean(0), batch[1::2].mean(0)
    opt.step()
    ref.step(split_grads=halves)
    assert torch.equal(p, q)
    assert opt.diagnostics == ref.diagnostics
    s = opt.diagnostics["0:0"]
    assert s.source == "split" and s.entry_variance == noise_estimator(p.grad, halves)
    assert s.nu**2 == pytest.approx(.19**2 * 17 * s.entry_variance)
    opt.step()
    assert opt.diagnostics["0:0"].source == "bulk"


def test_split_validation_before_mutation():
    p = nn.Parameter(torch.ones(8, 8))
    p.grad = torch.ones_like(p)
    opt = ChebySoftPolarMuon([p], noise_estimator="split")
    opt.record_microbatch_grad(p, p.grad)
    with pytest.raises(ValueError, match="even"):
        opt.step()
    with pytest.raises(ValueError, match="missing"):
        opt.step()
    with pytest.raises(ValueError, match="matching"):
        opt.step(split_grads={p: (p.grad, torch.zeros(1))})
    assert torch.all(p == 1) and p not in opt.state
    opt.step(split_grads={p: (p.grad, p.grad)})
    assert opt.diagnostics["0:0"].nu == 0


def test_continuous_routing_and_tikhonov_shift():
    x = torch.randn(16, 32, dtype=torch.double)
    rms = float(x.norm()) / math.sqrt(16)
    def update(f):
        p = nn.Parameter(torch.zeros_like(x))
        p.grad = x
        opt = ChebySoftPolarMuon([p], momentum=0, damping=.7, lr=1., weight_decay=0)
        noise = rms * math.sqrt(f / 32)
        opt.step(split_grads=(x+noise, x-noise))
        s = opt.diagnostics["0:0"]
        assert s.tau == pytest.approx(.7*rms*math.sqrt(f)*(1+math.sqrt(.5)))
        assert 0 <= s.soft_weight + s.mp_weight <= 1
        return -p.detach(), s
    for boundary in (.02, .20, .55, .90):
        a, _ = update(boundary-1e-8)
        b, _ = update(boundary+1e-8)
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    raw, s = update(.01)
    assert s.route == "raw"
    torch.testing.assert_close(raw, polar_ns(x, 0))
    soft, s = update(.35)
    assert s.route == "soft"
    torch.testing.assert_close(soft, polar_ns(x, s.tau/rms))
    assert update(.7)[1].route == "soft_mp"


def test_smoothed_first_crossing_continuity():
    from cheby_muon.spectral_filter import _mp
    for n in (16, 80):
        m = 16
        y = torch.zeros(1, m, n, dtype=torch.double)
        scale = torch.ones(1, dtype=y.dtype)
        for threshold in (.8, 1., 1.2):
            def response(t):
                y[0, 0, 0] = t * math.sqrt(m)*math.log(m)
                return _mp(y, scale, 2, smooth=True).signal
            torch.testing.assert_close(response(threshold-1e-8), response(threshold+1e-8),
                                       atol=1e-6, rtol=1e-6)


def test_decay_skip_add_group_and_sparse_rejection():
    x, y = nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(4, 5))
    opt = ChebySoftPolarMuon([x], lr=.2, weight_decay=.3)
    opt.add_param_group({"params": [y], "lr": .01, "route": "adamw"})
    x.grad = torch.zeros_like(x)
    opt.step()
    assert torch.all(x == .94) and torch.all(y == 1) and y not in opt.state
    y.grad = torch.ones_like(y).to_sparse()
    with pytest.raises(RuntimeError, match="dense"):
        opt.step()
    assert torch.all(x == .94)
    y.grad = torch.ones_like(y)
    opt.step()
    assert "exp_avg" in opt.state[y]


@pytest.mark.parametrize("args", [{"lr": -1}, {"momentum": 1}, {"damping": 0},
                                 {"noise_decay": 1}, {"mode": "bad"}, {"matrix_batch": 0},
                                 {"refresh": -1}, {"eps": 0}, {"max_degree": -1}])
def test_bad_options(args):
    with pytest.raises(ValueError):
        ChebySoftPolarMuon([nn.Parameter(torch.zeros(4, 5))], **args)


@pytest.mark.parametrize("nu", [0., -1., float("inf"), float("nan")])
def test_bad_noise(nu):
    with pytest.raises(ValueError):
        chebyshev_mp(torch.eye(3), nu)


def test_layer_batching_equivalent_and_gradient_untouched():
    ps = [nn.Parameter(torch.randn(7, 32)) for _ in range(5)]
    qs = copy.deepcopy(ps)
    opt1 = ChebySoftPolarMuon(ps, matrix_batch=1)
    opt2 = ChebySoftPolarMuon(qs, matrix_batch=8)
    for _ in range(5):
        for p, q in zip(ps, qs):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        opt1.step()
        opt2.step()
        for p, q in zip(ps, qs):
            torch.testing.assert_close(p, q)
            assert torch.equal(p.grad, q.grad)


def test_causality_and_trainable_adapter_boundary():
    from benchmarks.workloads import LM, CTX
    base = LM()
    model = LM()
    model.adapt(base.state_dict())
    tokens = torch.randint(256, (2, CTX))
    out = model(tokens)
    torch.testing.assert_close(out, base(tokens))
    tokens2 = tokens.clone()
    tokens2[:, 15:] = 0
    torch.testing.assert_close(out[:, :15], model(tokens2)[:, :15])
    snapshot = copy.deepcopy(model.state_dict())
    opt = ChebySoftPolarMuon(model)
    out.square().mean().backward()
    opt.step()
    changed = set()
    for name, p in model.named_parameters():
        assert p.requires_grad == (".down." in name or ".up." in name)
        if not torch.equal(p, snapshot[name]):
            changed.add(name)
            assert p.requires_grad
    assert any(".up." in name for name in changed)


def test_protocol_seed_disjointness_and_censoring():
    from benchmarks.run_benchmarks import PILOT, TEST, INTERVAL, reached
    from benchmarks.workloads import FILES
    names = [s for group in FILES.values() for s in group.split()]
    assert len(set(names)) == len(names) and set(PILOT).isdisjoint(TEST)
    row = dict(failed=None, curve=[3., 2., 1., 2.])
    assert reached(row, 1.) == INTERVAL * 2
    assert reached(row, .9) is None


@pytest.mark.parametrize("shape", [(8, 144), (19, 24)])
def test_mixed_stop_smooth_recurrence_vs_literal(shape):
    # Independent rectangular oracle mixes all k with soft survival weights.
    from cheby_muon.spectral_filter import _mp
    m, n = shape
    gamma = m/n
    root = math.sqrt(gamma)
    h = math.sqrt(m)*math.log(m)
    y = torch.randn(12, m, n, dtype=torch.double) / math.sqrt(n)
    y[:,0,0] += torch.linspace(0., 2.4, len(y))
    result = _mp(y, torch.ones(len(y), dtype=y.dtype), 4, smooth=True)
    for i, x in enumerate(y):
        op = (x @ x.T - (1+gamma)*torch.eye(m,dtype=x.dtype))/root
        prev, cur = torch.zeros_like(x), x
        expected = torch.zeros_like(x)
        remaining = 1.
        for k in range(5):
            norm = float(cur.norm())
            t = max(0., min(1., (norm/h - .8)/.4))
            weight = remaining*t*t*(3-2*t)
            ray = cur/norm
            z = float((x.T @ ray).square().sum())
            if z > (1+root)**2:
                expected += weight*math.sqrt(((z-1-gamma)**2 - 4*gamma)/z)*ray
            if t == 1.:
                break
            remaining -= weight
            prev, cur = cur, op @ cur - prev
        assert result.degree[i] == k
        torch.testing.assert_close(result.signal[i], expected, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(result.amplitude[i], expected.norm(), atol=1e-10, rtol=1e-9)


def test_v01_drift_noise_is_not_imported():
    p = nn.Parameter(torch.zeros(8, 24))
    p.grad = torch.ones_like(p)
    opt = ChebySoftPolarMuon([p])
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    saved["param_groups"][0].pop("noise_estimator")
    saved["param_groups"][0]["noise_decay"] = .9
    saved["state"][0].pop("buffer_variance")
    saved["state"][0]["noise_power"] = 100.
    opt.load_state_dict(saved)
    opt.step()
    assert opt.diagnostics["0:0"].nu == 0
    assert opt.diagnostics["0:0"].route == "raw"
