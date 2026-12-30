"""CPU regression, analytic oracle and integration tests for geom_stabilizer."""
import copy
import math
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from geom_stabilizer import (
    CRITICAL_A, CRITICAL_C, DepthScaledPolar, EoSDampedPolar,
    DepthScaledMuon, LearnedSafeQKNormGuard, SoftTriggeredPolar,
    branch_lr, safe_gain_limit, local_secant,
    GeomAttentionGuard, GeometryTelemetry, Polar, PolarResidual,
    attention_health, context_scale, critical_damping, critical_weight_decay,
    depth_lr, fold_margin, layer_imbalance, oscillation_index, polar_direction,
)


@pytest.fixture(autouse=True)
def fixed_cpu():
    torch.random.default_generator.manual_seed(41)
    assert torch.get_default_device().type == "cpu"


def test_threshold_contact_and_both_sides():
    assert CRITICAL_C == pytest.approx(4.46684612749, abs=1e-10)
    y = 2 * CRITICAL_A / CRITICAL_C
    assert 2*y*math.tanh(y) == pytest.approx(1)
    assert abs(fold_margin(CRITICAL_A, CRITICAL_C)) < 1e-14
    assert fold_margin(CRITICAL_A, CRITICAL_C - .01) > 0
    assert fold_margin(CRITICAL_A, CRITICAL_C + .01) < 0
    assert fold_margin(1.) == 0
    assert fold_margin(.99) > 0 > fold_margin(1.01)
    assert fold_margin(.6, 6) > 0 > fold_margin(2, 6)
    assert fold_margin(5, 6) > 0 and fold_margin(1e10, 6) == 1


@pytest.mark.parametrize("n", [2, 128, 2048, 32768])
def test_exact_context_scale(n):
    gain, cap = context_scale(n, .6, 4.)
    assert gain == pytest.approx(.6 * math.sqrt(2*math.log(n)))
    assert cap == pytest.approx(4 * math.log(n))
    assert context_scale(n, 1.)[1] is None


def test_does_not_accept_reentrant_liquid_as_safe_branch():
    for a in [2., 5.]:
        guard = GeomAttentionGuard(a=a, c=6)
        assert guard.a == .95 and guard.c < CRITICAL_C and guard.margin > 0
        with pytest.raises(ValueError):
            GeomAttentionGuard(a=a, c=6, strict=True)
    assert GeomAttentionGuard(c=None).margin == pytest.approx(.4)


@pytest.mark.parametrize("a,c", [(0., 1), (1., 0), (float("nan"), 1), (1., float("inf"))])
def test_invalid_scales(a, c):
    with pytest.raises(ValueError):
        GeomAttentionGuard(a, c)


@pytest.mark.parametrize("cap", [4., None])
def test_attention_oracle_cache_invariance_and_gradients(cap):
    module = GeomAttentionGuard(c=cap)
    q, k, v = [torch.randn(2, 3, 9, d, dtype=torch.float64, requires_grad=True) for d in [5, 5, 4]]
    y, w = module(q, k, v, is_causal=True, need_weights=True)
    assert not w.triu(1).count_nonzero()
    for i in range(9):
        qi, ki, vi = q[..., i:i+1, :], k[..., :i+1, :], v[..., :i+1, :]
        scale, limit = context_scale(max(i+1, 2), .6, cap)
        z = F.normalize(qi, dim=-1) @ F.normalize(ki, dim=-1).transpose(-1, -2)
        logits = z * math.sqrt(5) * scale
        if limit:
            logits = limit * torch.tanh(logits / limit)
        expected = logits.softmax(-1) @ vi
        torch.testing.assert_close(y[..., i:i+1, :], expected)
        torch.testing.assert_close(module(qi, ki, vi, is_causal=True), expected)
    torch.testing.assert_close(module(q[..., -3:, :], k, v, is_causal=True), y[..., -3:, :])
    y.square().mean().backward()
    for p in (q, k, v):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0


def test_visible_counts_not_padding_or_future():
    q = torch.randn(2, 2, 5, 4, requires_grad=True)
    mask = torch.tensor([False, True, False, True, True])
    module = GeomAttentionGuard()
    y, w = module(q, q, q, mask, is_causal=True, need_weights=True)
    assert not y[:, :, 0].count_nonzero()
    assert not w[..., ~mask].count_nonzero()
    subset = q[..., mask, :]
    torch.testing.assert_close(y[..., mask, :], module(subset, subset, subset, is_causal=True))
    y.sum().backward()
    assert q.grad.isfinite().all()
    with pytest.raises(TypeError):
        module(q, q, q, mask.float())
    with pytest.raises(ValueError):
        module(q, q[..., :2, :], q[..., :2, :], is_causal=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_zero_norm_empty_row_and_dropout(dtype):
    x = torch.zeros(2, 4, 4, dtype=dtype)
    v = torch.ones_like(x)
    guard = GeomAttentionGuard(dropout_p=.5).eval()
    assert guard(x, x, v).dtype == dtype
    torch.testing.assert_close(guard(x, x, v), v)
    assert not guard(x, x, v, torch.zeros(4, 4, dtype=torch.bool)).count_nonzero()


def test_gradient_check():
    q, k, v = [torch.randn(1, 3, 2, dtype=torch.double, requires_grad=True) for _ in range(3)]
    module = GeomAttentionGuard()
    assert torch.autograd.gradcheck(lambda *x: module(*x, is_causal=True), (q, k, v))


@pytest.mark.parametrize("depth", [1, 6, 8, 12, 24, 36, 128])
@pytest.mark.parametrize("alpha", [None, .4])
def test_frontier_in_factor_units(depth, alpha):
    layer = nn.Linear(3, 3, bias=False).double()
    p = layer.weight
    residual = PolarResidual(layer, depth, alpha)
    x = torch.eye(3, dtype=torch.double)
    before = residual(x).detach()
    opt = DepthScaledPolar(layer.parameters(), depth=depth, lr=.4, alpha=alpha)
    p.grad = x.clone()
    opt.step()
    torch.testing.assert_close(before - residual(x), x * (.4 / depth))
    assert depth_lr(.4, depth, alpha) * residual.alpha == pytest.approx(.4 / depth)


def test_partial_polar_and_damping_on_rectangles():
    g = torch.tensor([[3., 0, 0], [0, 0, 0]], dtype=torch.double)
    torch.testing.assert_close(polar_direction(g), g / 3)
    torch.testing.assert_close(polar_direction(g, 4.), g / 5)
    torch.testing.assert_close(polar_direction(g.T, 4.), g.T / 5)
    torch.testing.assert_close(polar_direction(torch.zeros_like(g)), torch.zeros_like(g))
    a = torch.randn(4, 3, dtype=torch.float64)
    a[:, 2] = a[:, 0] + a[:, 1]
    assert torch.linalg.matrix_rank(polar_direction(a)) == 2
    batched = polar_direction(torch.stack([g, g]), torch.tensor([0., 4.]))
    torch.testing.assert_close(batched, torch.stack([g / 3, g / 5]))


def test_gram_orientation_and_units():
    a, b = torch.randn(4, 2), torch.randn(3, 4)
    torch.testing.assert_close(layer_imbalance(a, b), (b.T @ b - a @ a.T).norm())
    assert layer_imbalance(a, a.T) == 0
    with pytest.raises(ValueError):
        layer_imbalance(b, a)


def test_eos_formula_and_decay_direction():
    assert critical_damping(.2, 3.) == pytest.approx(.3)
    tau = critical_damping(.2, 3., .5)
    assert tau > .3
    assert critical_weight_decay(.2, 3., tau) == pytest.approx(.5)
    assert critical_weight_decay(.2, 3., .1) < 0
    assert 1 - .2 * (.5 + 3/tau) == pytest.approx(-1.)
    with pytest.raises(ValueError):
        critical_damping(1., 2., 2.)


def test_theorem20_period_two_and_suppression():
    eta, lam, tau = .2, 4., .2
    y = torch.tensor([[.031]], dtype=torch.double)
    for _ in range(100):
        y -= eta * polar_direction(lam * y, tau)
    amplitude = math.sqrt((eta / 2)**2 - (tau / lam)**2)
    assert y.abs().item() == pytest.approx(amplitude)
    torch.testing.assert_close(y - eta * polar_direction(lam*y, tau), -y)
    p = nn.Parameter(y.clone())
    opt = EoSDampedPolar([p], lr=eta, curvature=lam, safety=1.25, weight_decay=.1)
    for _ in range(50):
        p.grad = lam * p.detach()
        opt.step()
    assert abs(p.item()) < 1e-10


def test_secant_ema_and_exact_restart():
    p = nn.Parameter(torch.tensor([[.1]], dtype=torch.double))
    opt = EoSDampedPolar([p], lr=.02, initial_curvature=1., beta=0.)
    for _ in range(2):
        p.grad = 5 * p.detach()
        opt.step()
    assert opt.state[p]["curvature"] == pytest.approx(5.)
    q = nn.Parameter(p.detach().clone())
    resumed = EoSDampedPolar([q])
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for x, o in [(p, opt), (q, resumed)]:
        x.grad = 4 * x.detach()
        o.step()
    torch.testing.assert_close(p, q, rtol=0., atol=0.)


def test_groups_decay_closure_and_none():
    x, y = [nn.Parameter(torch.eye(2)) for _ in range(2)]
    opt = DepthScaledPolar([{"params": [x]}, {"params": [y], "depth": 4}], depth=1,
                           alpha=1, lr=.4, weight_decay=.1)

    def closure():
        opt.zero_grad()
        cost = x.sum() * 0
        cost.backward()
        return cost

    assert opt.step(closure).item() == 0
    torch.testing.assert_close(x, .96 * torch.eye(2))
    torch.testing.assert_close(y, torch.eye(2))
    y.grad = torch.eye(2)
    opt.param_groups[1]["lr"] *= .5
    opt.step()
    torch.testing.assert_close(y, .945 * torch.eye(2))


def test_invalid_inputs_rejected():
    p = nn.Parameter(torch.ones(2, 2))
    with pytest.raises(ValueError):
        Polar([torch.ones(4)])
    with pytest.raises(ValueError):
        EoSDampedPolar([p], beta=1)
    with pytest.raises(ValueError):
        DepthScaledPolar([p], depth=0)
    with pytest.raises(ValueError):
        polar_direction(p, -1.)
    p.grad = torch.full_like(p, float("nan"))
    with pytest.raises(FloatingPointError):
        Polar([p]).step()


def test_health_and_removable_hooks():
    guard = GeomAttentionGuard()
    x = torch.zeros(2, 4, 3)
    with patch("geom_stabilizer.telemetry.attention_health", side_effect=AssertionError):
        guard(x, x, x)
    with GeometryTelemetry(every=2) as live:
        live.watch_attention("a", guard)
        guard(x, x, x)
        r = live.latest["a"]
        assert r["entropy"] == pytest.approx(math.log(4))
        assert r["entropy_fraction"] == pytest.approx(1.)
        assert r["sink_ratio"] == pytest.approx(1.)
        assert r["sink_mass"] == pytest.approx(.25)
        assert r["fold_margin"] == guard.margin
        live.begin_step(1)
        guard(x, x, x)
        assert live.latest["a"]["step"] == 0
    assert not guard._observers
    p = torch.tensor([[1., 0.], [0., 0.]])
    metrics = attention_health(p, p, p, p.bool())
    assert metrics["sink_fraction"] == 1 and metrics["entropy"] == 0


def test_optimizer_monitor_keeps_no_graph_and_detaches_on_close():
    a, b = nn.Parameter(torch.eye(2)), nn.Parameter(2 * torch.eye(2))
    opt = Polar([a, b])
    with GeometryTelemetry() as live:
        live.watch_optimizer(opt, {"a": a, "b": b})
        for t in range(2):
            live.begin_step(t)
            a.grad, b.grad = torch.eye(2), (-1.)**t * torch.eye(2)
            opt.step()
        row = live.latest["b"]
        assert row["eos_index"] == pytest.approx(1)
        assert row["imbalance_drift"] == pytest.approx(layer_imbalance(a, b).item() - 3*math.sqrt(2), abs=1e-6)
        assert all(not isinstance(x, torch.Tensor) for x in row.values())
    live.begin_step(3)
    opt.step()
    assert live.latest["b"]["step"] == 1
    assert oscillation_index(a, torch.zeros_like(a)) == 0


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("m,n", [(17, 17), (7, 21)])
def test_chunked_eval_equal_to_dense(causal, m, n):
    q = torch.randn(2, 2, m, 8)
    k = torch.randn(2, 2, n, 8)
    v = torch.randn(2, 2, n, 4)
    mask = torch.rand(2, 1, 1, n) > .3
    guard = GeomAttentionGuard()
    with pytest.raises(RuntimeError):
        guard.chunked(q, k, v)
    guard.eval()
    for selection in (mask, None, mask[0, 0, 0]):
        expected = guard(q, k, v, selection, is_causal=causal)
        actual = guard.chunked(q, k, v, selection, is_causal=causal, chunk_size=3)
        torch.testing.assert_close(actual, expected)


def test_reject_bad_later_gradient_before_any_update():
    a, b = nn.Parameter(torch.eye(3)), nn.Parameter(torch.eye(3))
    opt = EoSDampedPolar([a, b])
    a.grad = torch.eye(3)
    b.grad = torch.full_like(b, float("inf"))
    with pytest.raises(FloatingPointError):
        opt.step()
    torch.testing.assert_close(a, torch.eye(3))
    assert not opt.state
    with pytest.raises(TypeError):
        Polar([a], momentum=.95)


def test_thirty_six_block_transformer_backward_and_mask():
    from benchmarks.run_benchmarks import LM, optimizers
    model = LM(36)
    tokens = torch.randint(256, (2, 16))
    y = model(tokens)
    changed = tokens.clone()
    changed[:, 8:] = 0
    torch.testing.assert_close(y[:, :8], model(changed)[:, :8])
    y.square().mean().backward()
    opt, aux = optimizers(model, "depth", .04)
    assert all(p.grad.isfinite().all() for p in model.parameters())
    w = model.blocks[-1].attn.branch.out.weight
    old = w.detach().clone()
    opt.step()
    aux.step()
    assert not torch.equal(old, w)


def test_long_context_guard_and_causal_sdpa_telemetry_parity():
    from benchmarks.run_benchmarks import LM
    with torch.no_grad():
        model = LM(2, "guard")
        out = model(torch.randint(256, (1, 2048)), measure=True)
        assert out.shape == (1, 2048, 256) and out.isfinite().all()
        assert model.blocks[0].attn.branch.metrics["fold_margin"] > 0
        base = LM(2, "vanilla")
        tokens = torch.randint(256, (2, 128))
        torch.testing.assert_close(base(tokens), base(tokens, measure=True), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("c", [4., CRITICAL_C, 4.5, 6., 100.])
def test_low_root_and_learned_envelope(c):
    module = LearnedSafeQKNormGuard(4, c=c).double()
    with torch.no_grad():
        module.gain.copy_(torch.tensor([0., 1., 1e6, -1e6]))
    if c >= CRITICAL_C:
        assert fold_margin(module.a_safe / .95, c) == pytest.approx(0., abs=1e-12)
        assert module.a_safe < CRITICAL_A
    assert module.margin > 0
    assert not module.effective_gain(1).count_nonzero()
    for n in (2, 3, 128, 2048, 4096, 1000000):
        u = math.sqrt(2 * math.log(n))
        eff = module.effective_gain(n)
        assert eff.abs().max() <= u * safe_gain_limit(c) + 1e-12
        assert eff[2] == -eff[3]
        for a in (eff.detach().abs() / u).tolist():
            assert fold_margin(a, c) > 0
    with pytest.raises(ValueError):
        module.effective_gain(0)


def test_learned_guard_identity_ramp_tail_and_per_head_gradients():
    from geom_stabilizer.attention_guard import standardized_cosine
    guard = LearnedSafeQKNormGuard(3).double()
    n = 16
    u = math.sqrt(2 * math.log(n))
    with torch.no_grad():
        guard.gain.copy_(torch.tensor([.5, .91*u, 8.]))
    q, k, v = [torch.randn(2, 3, n, 8, dtype=torch.double) for _ in range(3)]
    out, w = guard(q, k, v, need_weights=True)
    z = standardized_cosine(q, k)
    torch.testing.assert_close(w[:, 0], (.5*z[:, 0]).softmax(-1), rtol=0, atol=0)
    cap = guard.c * math.log(n)
    hi = cap * torch.tanh(z[:, 2] * guard.effective_gain(n)[2] / cap)
    torch.testing.assert_close(w[:, 2], hi.softmax(-1))
    scale, _, gate = guard._scales(torch.tensor(n, dtype=torch.double))
    assert gate[0] == 0 and 0 < gate[1] < 1 and gate[2] == 1
    assert 0 < scale[2] < guard.gain[2]
    out.square().sum().backward()
    assert guard.gain.grad.isfinite().all() and (guard.gain.grad.abs() > 0).all()
    with pytest.raises(ValueError):
        guard(q[:, :2], k[:, :2], v[:, :2])


def test_learned_cache_mask_singleton_and_telemetry():
    guard = LearnedSafeQKNormGuard(2, init_gain=7.).eval()
    q, k, v = [torch.randn(1, 2, n, 6, requires_grad=True) for n in (6, 10, 10)]
    mask = torch.arange(10) >= 5
    with GeometryTelemetry() as live:
        live.watch_attention("learned", guard)
        y, w = guard(q, k, v, mask, is_causal=True, need_weights=True)
        assert live.latest["learned"]["fold_margin"] > 0
    assert not w[..., 0, :].count_nonzero()
    assert (w[..., 1, 5] == 1).all()
    torch.testing.assert_close(y[..., 1:, :], guard(q[..., 1:, :], k[..., 5:, :],
                                                  v[..., 5:, :], is_causal=True))
    torch.testing.assert_close(y, guard.chunked(q, k, v, mask, is_causal=True, chunk_size=2))
    y.sum().backward()
    for x in (q, k, v, guard.gain):
        assert x.grad.isfinite().all()


@pytest.mark.parametrize("depth", [6, 12, 24, 36])
@pytest.mark.parametrize("mode", ["scaled", "unscaled"])
def test_rms_transfer_and_exact_nesterov(depth, mode):
    alpha = 1. if mode == "unscaled" else 1 / math.sqrt(2 * depth)
    eta = branch_lr(.04, depth, residual=mode)
    assert alpha * eta * math.sqrt(2*depth) == pytest.approx(
        .04 * (math.sqrt(12) if mode == "unscaled" else 1))
    p = nn.Parameter(torch.randn(3, 5, dtype=torch.double))
    opt = DepthScaledMuon([p], depth=depth, lr=.04, residual=mode, backend="exact",
                          momentum=.8, weight_decay=.02)
    ref, buf = p.detach().clone(), torch.zeros_like(p)
    for _ in range(4):
        p.grad = torch.randn_like(p)
        buf = .8 * buf + .2 * p.grad
        ref = (1 - eta*.02)*ref - eta*polar_direction(.2*p.grad + .8*buf)
        opt.step()
        torch.testing.assert_close(p, ref)
        torch.testing.assert_close(opt.state[p]["momentum_buffer"], buf)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="requires PyTorch Muon")
@pytest.mark.parametrize("nesterov", [True, False])
def test_newton_schulz_muon_step_and_restart(nesterov):
    ps = [nn.Parameter(torch.randn(*s)) for s in [(3, 7), (7, 3), (5, 5)]]
    qs = [nn.Parameter(p.detach().clone()) for p in ps]
    kw = dict(lr=.04, weight_decay=.01, nesterov=nesterov)
    opt = DepthScaledMuon(ps, depth=36, **kw)
    control = torch.optim.Muon(qs, **kw)
    for i in range(5):
        if i == 3:
            saved = copy.deepcopy(opt.state_dict())
            opt = DepthScaledMuon(ps, 1)
            opt.load_state_dict(saved)
        for p, q in zip(ps, qs):
            p.grad = q.grad = torch.randn_like(p)
        opt.step()
        control.step()
        for p, q in zip(ps, qs):
            assert torch.equal(p, q)
            assert torch.equal(opt.state[p]["momentum_buffer"], control.state[q]["momentum_buffer"])


def test_trigger_zero_tax_contact_and_soft_onset():
    p = nn.Parameter(torch.randn(3, 3, dtype=torch.double))
    q = nn.Parameter(p.detach().clone())
    opt = SoftTriggeredPolar([p], lr=.16, tau0=.04, beta=0., weight_decay=.01,
                             cosine_trigger=False)
    raw = Polar([q], lr=.16, weight_decay=.01)
    for lam in (0., .3, .5, .5001):
        opt.param_groups[0]["curvature"] = lam
        p.grad = q.grad = torch.randn_like(p)
        opt.step()
        raw.step()
        state = opt.state[p]
        if lam <= .5:
            assert state["tau"] == 0 and not state["triggered"] and torch.equal(p, q)
        else:
            assert 0 < state["tau"] < 1e-6 and state["triggered"]
    opt.param_groups[0]["curvature"] = 1.
    opt.step()
    assert opt.state[p]["tau"] == pytest.approx(1.1 * critical_damping(.16, 1., .01))


def test_trigger_secant_first_step_and_negative_cosine():
    p = nn.Parameter(torch.tensor([[1.]], dtype=torch.double))
    opt = SoftTriggeredPolar([p], lr=.2, beta=0., tau0=1.)
    p.grad = torch.ones_like(p)
    opt.step()
    assert opt.state[p]["tau"] == 0 and "curvature" not in opt.state[p]
    p.grad = -p.grad
    opt.step()
    assert opt.state[p]["curvature"] == pytest.approx(10)
    assert opt.state[p]["cosine"] == -1 and opt.state[p]["tau"] > 0
    q = nn.Parameter(torch.eye(2))
    opt = SoftTriggeredPolar([q], lr=.2, tau0=.01)
    for _ in range(2):
        q.grad = 2*q.detach()
        opt.step()
    assert opt.state[q]["cosine"] > 0
    assert opt.state[q]["curvature"] == pytest.approx(2.)
    assert opt.state[q]["triggered"]


def test_local_secant_restores_weights_and_gradients_even_on_error():
    ps = [nn.Parameter(torch.randn(2, 4, dtype=torch.double)) for _ in range(2)]
    def objective():
        return 1.5 * sum(p.square().sum() for p in ps)
    objective().backward()
    saved = [(p.detach().clone(), p.grad.clone()) for p in ps]
    assert local_secant(ps, objective) == pytest.approx(3.)
    with pytest.raises(ZeroDivisionError):
        local_secant(ps, lambda: 1/0)
    for (x, g), p in zip(saved, ps):
        assert torch.equal(p, x) and torch.equal(g, p.grad)


@pytest.mark.parametrize("cls,kwargs", [
    (DepthScaledMuon, dict(depth=6, residual="other")),
    (DepthScaledMuon, dict(depth=6, momentum=1.)),
    (DepthScaledMuon, dict(depth=0)),
    (DepthScaledMuon, dict(depth=6, ns_steps=0)),
    (SoftTriggeredPolar, dict(tau0=0.)),
    (SoftTriggeredPolar, dict(beta=1.)),
])
def test_invalid_controller_options(cls, kwargs):
    with pytest.raises(ValueError):
        cls([nn.Parameter(torch.eye(2))], **kwargs)


def test_fold_control_is_not_a_worst_case_sink_certificate():
    # A distinguished aligned key with all other keys opposed violates the
    # random-background assumptions. A safe nominal margin can still focus.
    q = torch.ones(1, 1, 1, 16)
    k = -torch.ones(1, 1, 4096, 16)
    k[..., 0, :] = 1
    guard = LearnedSafeQKNormGuard(1, init_gain=8.)
    _, w = guard(q, k, k, need_weights=True)
    assert guard.margin > 0 and w[..., 0].item() > .99


def test_trigger_resumes_secant_and_shuts_off():
    p = nn.Parameter(torch.eye(2, dtype=torch.double))
    a = SoftTriggeredPolar([p], lr=.16, beta=0., tau0=.04)
    p.grad = 2 * p.detach()
    a.step()
    saved = copy.deepcopy(a.state_dict())
    q = nn.Parameter(p.detach().clone())
    b = SoftTriggeredPolar([q])
    b.load_state_dict(saved)
    for x, opt in ((p, a), (q, b)):
        x.grad = 2*x.detach()
        opt.step()
        assert opt.state[x]["triggered"]
        opt.step()  # same gradient, nonzero displacement
        assert not opt.state[x]["triggered"] and opt.state[x]["tau"] == 0
    assert torch.equal(p, q)


def test_validation_lock_rejects_contamination_or_dropped_seed(monkeypatch):
    from pathlib import Path
    from benchmarks import run_benchmarks
    base = Path(run_benchmarks.__file__).resolve().parent
    monkeypatch.syspath_prepend(str(base))
    import r2
    assert not set(r2.VALIDATION).intersection(r2.HELDOUT)
    real = r2.read
    for fault in ("heldout", "test", "drop"):
        def changed(path):
            rows = real(path)
            if fault == "drop":
                rows.pop()
            elif fault == "test":
                rows[0]["test"] = 1.
            else:
                rows[0]["seed"] = r2.HELDOUT[0]
            return rows
        monkeypatch.setattr(r2, "read", changed)
        with pytest.raises(ValueError, match="contaminated"):
            r2.select(base / "r2")


@pytest.mark.parametrize("role,expected", [("validation",71), ("heldout",93)])
def test_real_context_role_routing(role, expected, monkeypatch):
    from benchmarks import run_benchmarks as b
    train = [torch.arange(256),torch.arange(256).flip(0)]
    val,test = (torch.full((2,129),i) for i in (71,93))
    seen = []
    def sentinel(model,data,n,measure=False):
        if measure:
            seen.append(data.unique().item())
        return {"loss":1.}
    monkeypatch.setattr(b,"evaluate",sentinel)
    r = b.run_cell((train,val,test,[]),"context",2,"adamw",.004,"vanilla",12,1,[128],role=role)
    assert r["status"]=="ok" and seen==[expected]


def test_majority_is_strict_for_first_and_any_key():
    p = torch.tensor([[.5,.5],[.51,.49],[.49,.51]])
    z = attention_health(p,p,p)
    assert z["peak_fraction"]==pytest.approx(2/3)
    assert z["sink_fraction"]==pytest.approx(1/3)


@pytest.mark.parametrize("sample", [.5,.5000001,.080001/.16])
def test_smooth_tau_has_a_rank_cutoff_jump(sample):
    w = nn.Parameter(torch.zeros(2,2))
    w.grad = torch.diag(torch.tensor([1.,1e-7]))
    opt = SoftTriggeredPolar([w],lr=.16,weight_decay=.01,cosine_trigger=False,curvature=sample)
    opt.step()
    tau = opt.state[w]["tau"]
    if sample==.5:
        assert tau==0 and w[1,1].item()==0
    else:
        assert 0<tau<4e-10
        assert w[1,1].item()==pytest.approx(-.16e-7/math.hypot(1e-7,tau),abs=2e-7)


def test_muon_zero_rate_advances_buffer():
    a,b = (nn.Parameter(torch.ones(2,2)) for _ in range(2))
    opt = DepthScaledMuon([a],depth=6,lr=0.)
    ref = torch.optim.Muon([b],lr=0.,weight_decay=0.)
    for lr,g in [(0.,torch.eye(2)),(.04,torch.diag(torch.tensor([.01,-.01])))]:
        for p,o in ((a,opt),(b,ref)):
            o.param_groups[0]["lr"] = lr
            p.grad = g.clone()
            o.step()
        assert torch.equal(a,b)
        assert torch.equal(opt.state[a]["momentum_buffer"],ref.state[b]["momentum_buffer"])


@pytest.mark.parametrize("c",[1e-50,1e39])
@pytest.mark.parametrize("causal",[True,False])
def test_inactive_guard_rejects_unrepresentable_cap(c,causal):
    q = torch.eye(2)[None,:,:]
    a = LearnedSafeQKNormGuard(1,c=c,init_gain=.5)
    with pytest.raises(ValueError,match="dtype range"):
        a(q,q,q,is_causal=causal)
    _,weights = a.double()(q.double(),q.double(),q.double(),is_causal=causal,need_weights=True)
    assert weights.isfinite().all()


def test_fp32_tail_can_round_flat():
    a = LearnedSafeQKNormGuard(1,init_gain=1e12)
    x = a.effective_gain(128).item()
    a.gain.data.mul_(2)
    assert x==a.effective_gain(128).item()


def test_transport_domain_counterexample():
    p = nn.Parameter(torch.zeros(1,1))
    q = nn.Parameter(torch.zeros(1,1))
    p.grad,q.grad = torch.ones_like(p),torch.zeros_like(q)
    DepthScaledMuon([p,q],2,lr=1.,residual="unscaled",backend="exact").step()
    assert layer_imbalance(p,q).item()==pytest.approx(3.)
    assert 3>2 and 3<=2*branch_lr(1.,2,residual="unscaled")**2


def test_matched_initial_logits_and_gate_controls(monkeypatch):
    from pathlib import Path
    from benchmarks import run_benchmarks
    monkeypatch.syspath_prepend(str(Path(run_benchmarks.__file__).parent))
    import open_fit as f
    z = torch.randn(1,2,512,512)
    mask = torch.ones_like(z,dtype=torch.bool).tril()
    h = LearnedSafeQKNormGuard(2,init_gain=8.)
    raw,y = h._scores(z,mask)
    u,v = f.Intervention("Matched",8.)._scores(z,mask)
    assert torch.equal(raw,u)
    torch.testing.assert_close(v,y,atol=2e-6,rtol=1e-6)
    q,s = f.Intervention("MidHard",2.65)._scores(z,mask)
    a,b = LearnedSafeQKNormGuard(2,init_gain=2.65)._scores(z,mask)
    assert torch.equal(q,a) and not torch.equal(s,b)


def test_open_split_isolation(monkeypatch):
    from pathlib import Path
    from benchmarks import run_benchmarks
    monkeypatch.syspath_prepend(str(Path(run_benchmarks.__file__).parent))
    import open_fit as f
    train,spans = f.inputs(False)
    assert list(spans)==["val"] and train[0].numel()==131072
    _,all_spans = f.inputs(True)
    alice = torch.cat([train[0],spans["val"][0],all_spans["test"][0]])
    assert bytes(alice.tolist())==(f.HERE/"open/alice.bin").read_bytes()
    assert bytes(all_spans["oz"][0].tolist())==(f.HERE/"open/oz.bin").read_bytes()


@pytest.mark.parametrize("n,g,z", [(64,2.480286,3.), (128,2.65,2.5), (128,-2.65,2.5)])
def test_fixed_partial_gate(n,g,z,monkeypatch):
    from pathlib import Path
    from benchmarks import run_benchmarks
    monkeypatch.syspath_prepend(str(Path(run_benchmarks.__file__).parent))
    import open_fit as f
    a = f.Intervention("Fixed",g).double()
    a.gain.data.fill_(g)
    x = torch.full((1,2,1,n),z,dtype=torch.float64)
    raw,y = a._scores(x,torch.ones_like(x,dtype=torch.bool))
    end = .95*math.sqrt(2*math.log(n))
    k = .86*end
    e = abs(g)-k
    h = k+(end-k)*e/math.hypot(e,end-k)
    t = (h-k)/(.13*end)
    b = t*t*(3-2*t)
    cap = 6*math.log(n)
    v = math.copysign(h*z,g)
    want = (1-b)*v+b*cap*math.tanh(v/cap)
    assert 0 < b < .5 and abs(want-v)>.01
    torch.testing.assert_close(y,torch.full_like(y,want),atol=1e-12,rtol=0)
    assert not torch.equal(raw,y)
    assert torch.autograd.grad(y.sum(),a.gain)[0].abs().min()>0


def test_clip_effectively_fixed(monkeypatch):
    from pathlib import Path
    from benchmarks import run_benchmarks
    monkeypatch.syspath_prepend(str(Path(run_benchmarks.__file__).parent))
    import open_fit as f
    monkeypatch.setattr(f.b,"WIDTH",f.b.WIDTH)
    model,_,aux = f.make(("A","Clip",.004,307))
    gains = [bl.attn.branch.guard.gain for bl in model.blocks]
    assert sum(g.numel() for g in gains)==12
    windows = f.b.batches(f.inputs(False)[0],64,1,307)
    f.b.loss(model,windows[0]).backward()
    assert all(g.requires_grad and (g.grad==0).all() for g in gains)
    # No task gradient while outside every clamp. Check the whole decay path.
    ceiling = safe_gain_limit(6.)*math.sqrt(2*math.log(512))
    for _ in range(512):
        aux.step()
    assert all((g>ceiling).all() and g.mean().item()==pytest.approx(7.838,abs=.001) for g in gains)


@pytest.mark.parametrize("bad",[True,False])
def test_reject_boolean_integer_controls(bad):
    x = torch.eye(2)[None]
    with pytest.raises(ValueError,match="chunk_size"):
        LearnedSafeQKNormGuard(1).eval().chunked(x,x,x,chunk_size=bad)
    with pytest.raises(ValueError,match="every"):
        GeometryTelemetry(every=bad)


@pytest.mark.parametrize("value",[1e40,-1e40,float("inf"),float("nan")])
def test_gain_scoring_range(value):
    a = LearnedSafeQKNormGuard(1).double()
    a.gain.data.fill_(value)
    x = torch.eye(2)[None]
    with pytest.raises(ValueError,match="gain"):
        a(x,x,x)
    if math.isfinite(value):
        assert a(x.double(),x.double(),x.double()).isfinite().all()


@pytest.mark.parametrize("y",[0.,1e-6])
def test_forward_promotion_not_leaf_gradient_range(y):
    def run(dtype):
        q = torch.tensor([[[0.,y]]],dtype=dtype,requires_grad=True)
        k = torch.tensor([[[1.,0.],[-1.,0.]]],dtype=dtype)
        v = torch.tensor([[[1.],[0.]]],dtype=dtype)
        out = LearnedSafeQKNormGuard(1)(q,k,v)
        assert out.item()==.5
        out.backward()
        return q.grad.flatten()
    full = run(torch.float32)
    assert full[0].item()==pytest.approx(math.sqrt(.5)/max(y,1e-12),rel=2e-6)
    assert full[0]>torch.finfo(torch.float16).max and full[1]==0
    half = run(torch.float16)
    assert torch.isposinf(half[0]) and half[1]==0


@pytest.mark.parametrize("dtype,large",[(torch.float32,2.5e38),(torch.float64,1.5e308)])
def test_extreme_polar_batched_ratios(dtype,large):
    vals = torch.tensor([large,-large,0.,0.,3.],dtype=dtype)
    tau = torch.tensor([large,large,0.,large,4.],dtype=dtype)
    resp = polar_direction(vals[:,None,None],tau).flatten()
    torch.testing.assert_close(resp,vals.new_tensor([math.sqrt(.5),-math.sqrt(.5),0.,0.,.6]))


def test_extreme_muon_preserves_reference_limitation():
    p,q = (nn.Parameter(torch.zeros(2,2)) for _ in range(2))
    for w,opt in [(p,DepthScaledMuon([p],6,lr=.04)),(q,torch.optim.Muon([q],lr=.04,weight_decay=0.))]:
        w.grad = 1e21*torch.eye(2)
        opt.step()
    assert torch.equal(p,q) and p.count_nonzero()==0


def test_serial_inference_single_rounding():
    from benchmarks import open_plan
    from statistics import fmean
    import json
    fold = [r["cost"] for r in map(json.loads,(open_plan.OPEN/"serial.jsonl").read_text().splitlines())
            if r["spec"][1]=="Fold"]
    assert len(fold)==3
    assert [format(fmean(c[k]*1000 for c in fold),".2f") for k in ("dense","chunk")]==["11.97","10.57"]


def test_budget_coverage_no_imputation():
    from benchmarks import open_plan
    import json
    from collections import defaultdict
    for name,expected in [("test",(32,96,15,20)),("serial",(10,30,0,0))]:
        rows = list(map(json.loads,(open_plan.OPEN/(name+".jsonl")).read_text().splitlines()))
        caps = defaultdict(lambda: math.inf)
        for r in rows:
            k,a,x,s = r["spec"]
            if a!="Ref":
                caps[k,s] = min(caps[k,s],r["cost"]["train"])
        misses = defaultdict(list)
        for r in rows:
            k,a,x,s = r["spec"]
            if a!="Ref":
                misses[k,a,x].append(r["cost"]["cumulative"][0]>caps[k,s])
        assert all(len(v)==3 for v in misses.values())
        assert (len(misses),sum(map(len,misses.values())),sum(map(any,misses.values())),
                sum(map(sum,misses.values())))==expected


@pytest.mark.parametrize("layout",["structured","flat","flat/code"])
def test_driver_layout_from_unrelated_cwd(tmp_path,layout):
    import shutil,subprocess,sys
    from pathlib import Path
    from benchmarks import run_benchmarks
    import geom_stabilizer as gs
    drivers = Path(run_benchmarks.__file__).parent
    package = Path(gs.__file__).parent
    target = tmp_path/layout
    target.mkdir(parents=True)
    for folder,names in [(drivers,["open_plan.py","open_fit.py","replay_open.py","serial_cost.py","run_benchmarks.py"]),
                         (drivers/"open",["dev.jsonl","selection.json","test.jsonl","alice.bin","oz.bin"]),
                         (package,["__init__.py","depth_polar.py","attention_guard.py","eos_damping.py","telemetry.py"])]:
        for name in names:
            dest = target/((folder/name).relative_to(drivers.parent) if layout=="structured" else name)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(folder/name,dest)
    base = target/"benchmarks" if layout=="structured" else target
    # Stub only the expensive training kernel; both drivers must select and
    # compare their own actual first record. Release tests also run real fits.
    probe = """
import sys,json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
base = Path(sys.argv[1])
sys.path.insert(0,str(base))
import replay_open as r, serial_cost as s, open_fit as f, geom_stabilizer as g
assert Path(g.__file__).resolve().is_relative_to(Path(sys.argv[2]))
assert len(f.inputs(True)[1])==3 and f.OPEN==s.OPEN==r.OPEN
first = lambda name: json.loads((f.OPEN/name).read_text().splitlines()[0])
r.one = lambda spec: first("dev.jsonl")
r.run(SimpleNamespace(output=Path("out"),jobs=1,first=True,compare=True,resume=False))
def worker(cmd,**kwargs):
    ref = next(x for x in map(json.loads,(f.OPEN/"test.jsonl").read_text().splitlines())
               if x["spec"]==json.loads(cmd[-1]))
    return SimpleNamespace(stdout=json.dumps(ref),stderr="",returncode=0,check_returncode=lambda:None)
with patch.object(s.subprocess,"run",worker):
    s.main(Path("timed"),first=True)
assert json.loads(Path("timed").read_text())["match"] is True
"""
    subprocess.run([sys.executable,"-I","-B","-c",probe,str(base),str(target)],cwd=tmp_path,check=True)
