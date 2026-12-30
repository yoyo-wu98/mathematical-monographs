"""CPU tests for the transition, causal router, block and benchmark protocol."""
import io
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"

import pytest
import torch
from torch.testing import assert_close

from skip_cayley_ssm import SkipCayleyHybridBlock, SkipRouter, cayley_matrix, scan
from skip_cayley_ssm.cayley_state import unit
from skip_cayley_ssm.diagnostics import adversarial_frame, frame_losses, state_bytes


@pytest.fixture(autouse=True)
def cpu():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(402)
    assert torch.empty(0).device.type == "cpu"


def sample(n=19, d=5, dtype=torch.float64):
    def rand(*tail):
        return torch.randn(2, 2, n, *tail, dtype=dtype)
    return (rand(d), rand(d), rand(3), rand(d), .5 + .5*rand(1).sigmoid(),
            2*rand(1).sigmoid(), rand(1), torch.randn(2, 2, 3, d, dtype=dtype))


def test_cayley_matches_skew_solve_and_contraction():
    _, k, _, u, a, b, w, _ = sample()
    e = unit(k)
    f = unit(u - (u*e).sum(-1, True)*e)
    skew = w.unsqueeze(-1)*(e.unsqueeze(-1)*f.unsqueeze(-2) - f.unsqueeze(-1)*e.unsqueeze(-2))
    eye = torch.eye(5, dtype=k.dtype)
    c = cayley_matrix(k, u, w)
    assert_close(c @ (eye+skew), eye-skew)
    assert_close(c.mT @ c, eye.expand_as(c))
    trans = a.unsqueeze(-1) * (eye - (b*e).unsqueeze(-1)*e.unsqueeze(-2)) @ c
    assert (torch.linalg.matrix_norm(trans, ord=2) <= a.squeeze(-1) + 1e-12).all()


@pytest.mark.parametrize("kind", ["gla", "delta", "cayley"])
def test_dense_oracle_skip_and_gradients(kind):
    items = list(sample())
    if kind == "gla":
        items[4] = .5 + .5 * items[0].sigmoid()
    xs = [x.detach().requires_grad_() for x in items]
    q, k, v, u, a, beta, w, state = xs
    mask = torch.rand(k.shape[:-1]) < .4
    eye = torch.eye(k.size(-1), dtype=q.dtype)
    ys = []
    for i in range(k.size(2)):
        key = unit(k[:, :, i])
        alpha = a[:, :, i, None]
        if kind == "gla":
            m = state * alpha
        else:
            erase = eye - (beta[:, :, i]*key).unsqueeze(-1) * key.unsqueeze(-2)
            rot = cayley_matrix(key, u[:, :, i], w[:, :, i]) if kind == "cayley" else eye
            m = alpha * (state @ rot.mT @ erase)
        m = m + v[:, :, i, :, None]*key.unsqueeze(-2)
        state = torch.where(mask[:, :, i, None, None], state, m)
        ys.append((state @ q[:, :, i, :, None]).squeeze(-1))
    expected = torch.stack(ys, 2)
    y, s = scan(*xs, skip=mask, chunk_size=7, kind=kind)
    assert_close(y, expected)
    assert_close(s, state)
    cot, cot_s = torch.randn_like(y), torch.randn_like(s)
    g1 = torch.autograd.grad((y, s), xs, (cot, cot_s), allow_unused=True)
    g2 = torch.autograd.grad((expected, state), xs, (cot, cot_s), allow_unused=True)
    for actual, ref in zip(g1, g2):
        assert_close(actual, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_edges(dtype):
    q, k, v, u, a, b, w, s = sample(64, dtype=dtype)
    eye = torch.eye(5, dtype=dtype).expand(*k.shape, 5)
    assert_close(cayley_matrix(k, k, w), eye)
    assert_close(cayley_matrix(0*k, u, w), eye)
    assert torch.isfinite(cayley_matrix(k, u, w*1e25)).all()
    mask = torch.ones_like(w[..., 0], dtype=torch.bool)
    y, end = scan(q, k, v, u, a, b, w, s, skip=mask, chunk_size=64)
    assert_close(end, s, rtol=0, atol=0)
    assert_close(y, q @ s.mT)
    _, end = scan(q, k*0, v, u, a*0+1, b, w, s)
    assert_close(end, s)
    for kind in ("cayley", "gla"):
        args = (q, k, v, u, a*0+.5, b, w, s)
        assert_close(scan(*args, kind=kind, chunk_size=64), scan(*args, kind=kind, chunk_size=1),
                     atol=3e-5, rtol=2e-5)


@pytest.mark.parametrize("w,b", [(1., 0.), (10., 2.), (0., 1.)])
def test_repeated_plane(w, b):
    k = torch.tensor([1., 0.]).repeat(1, 1, 64, 1)
    u = k.flip(-1)
    one = torch.ones_like(k[..., :1])
    args = k, k, k, u, one, b*one, w*one
    assert_close(scan(*args, chunk_size=64), scan(*args, chunk_size=1), atol=5e-4, rtol=2e-4)


def test_guards():
    q, k, v, u, a, b, w, s = sample()
    for bad in (a*0+.3, a*0+1.01):
        with pytest.raises(ValueError):
            scan(q, k, v, u, bad, b, w)
    with pytest.raises(ValueError):
        scan(q, k, v, u, a, b*0+2.1, w)
    with pytest.raises(ValueError):
        scan(q, k, v, u, a, b, w, skip=a)
    with pytest.raises(ValueError):
        scan(q, k, v, u, a, b, w, s.mT)
    with pytest.raises(ValueError):
        SkipCayleyHybridBlock(5, 2)
    with pytest.raises(ValueError):
        SkipRouter(2, 3)


def test_known_mask_exact_read_and_overflow():
    q, k, v, *_ = sample(5)
    pin = torch.tensor([[False, True, False, True, False]]*2)
    r = SkipRouter(2, policy="known")
    c, keep, ctx, has = r(k, v, q=q, pin_mask=pin)
    assert torch.equal(keep, pin[:, None].expand_as(keep))
    out, found = c.lookup(k, torch.zeros_like(v))
    assert torch.equal(found, keep)
    assert_close(out, v*keep.unsqueeze(-1), atol=0, rtol=0)
    assert not has[:, :, 0].any()
    assert not ctx[:, :, 0].any()
    assert_close(ctx[:, :, 1], v[:, :, 1])
    with pytest.raises(ValueError):
        r(k, v, c, pin_mask=pin)
    with pytest.raises(ValueError):
        r(k, v)
    with pytest.raises(ValueError):
        r(k, v, pin_mask=pin.float())


def test_local_eviction_and_causal_attention():
    r = SkipRouter(3, 2)
    k = torch.ones(1, 1, 6, 1)
    v = torch.arange(1., 7.).reshape_as(k)
    mask = torch.tensor([[False, True, False, False, False, False]])
    c, keep, ctx, _ = r(k, v, q=k, pin_mask=mask)
    assert keep.all()
    assert_close(c.values.flatten(), torch.tensor([2., 5., 6.]))
    assert_close(ctx.flatten(), torch.tensor([1., 1.5, 2., 3., 11/3, 13/3]))
    block = SkipCayleyHybridBlock(8, 2, cache_size=3, window_size=2)
    _, state = block(torch.randn(1, 6, 8), pin_mask=mask, return_state=True)
    assert not state.memory.any()  # no silent backfill


def test_coherence_selects_only_high_after_anchor():
    k = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [.8, .6], [1., 0.]])[None, None]
    r = SkipRouter(3, anchors=1, threshold=.75)
    c, keep, *_ = r(k, k)
    assert keep.flatten().tolist() == [True, False, True, True, False]
    assert_close(c.keys, k[:, :, [0, 2, 3]])
    old, *_ = r(k[:, :, :1], k[:, :, :1])
    new, *_ = r(k[:, :, 1:], k[:, :, 1:], old)
    assert_close(new.keys, c.keys)


@pytest.mark.parametrize("m,w,policy", [(0, 0, "prefix"), (5, 0, "known"),
                                        (6, 0, "coherence"), (7, 3, "coherence"),
                                        (3, 3, "prefix"), (4, 1, "known")])
def test_stream_equivalence_causality_and_bounded_state(m, w, policy):
    block = SkipCayleyHybridBlock(16, 2, m, window_size=w, chunk_size=7, routing=policy).double()
    x = torch.randn(2, 29, 16, dtype=torch.double)
    pin = None
    if policy == "known":
        pin = torch.zeros(2, 2, 29, dtype=torch.bool)
        pin[:, 0, [3, 7, 18]] = True
        pin[:, 1, [0, 9]] = True
    y, full = block(x, pin_mask=pin, return_state=True)
    alt = x.clone()
    alt[:, 11:] += 2*torch.randn_like(alt[:, 11:])
    assert_close(block(alt, pin_mask=pin)[:, :11], y[:, :11])
    memory, pieces = None, []
    with torch.inference_mode():
        for i in range(29):
            mask = None if pin is None else pin[..., i]
            o, memory = block.step(x[:, i], memory, pin_mask=mask)
            pieces.append(o)
            assert state_bytes(memory) == state_bytes(full)
    assert_close(y, torch.stack(pieces, 1))
    assert_close(memory.memory, full.memory)
    assert_close(memory.cache.keys, full.cache.keys)
    assert_close(memory.cache.values, full.cache.values)
    assert torch.equal(memory.cache.valid, full.cache.valid)
    assert not full.detach().cache.keys.requires_grad
    assert_close(full.reorder(torch.tensor([1, 1, 0])).memory, full.memory[[1, 1, 0]])


def test_chunk_stream_backward_and_checkpoint():
    block = SkipCayleyHybridBlock(12, 3, 5, chunk_size=5).double()
    x = torch.randn(2, 13, 12, dtype=torch.double, requires_grad=True)
    y = block(x)
    s = None
    ys = []
    for xt in x.unbind(1):
        yt, s = block.step(xt, s)
        ys.append(yt)
    inputs = (x, *block.parameters())
    ga = torch.autograd.grad(y.square().sum(), inputs)
    gb = torch.autograd.grad(torch.stack(ys, 1).square().sum(), inputs)
    assert_close(ga, gb)
    buf = io.BytesIO()
    torch.save(block.state_dict(), buf)
    buf.seek(0)
    copy = SkipCayleyHybridBlock(12, 3, 5, chunk_size=5).double()
    copy.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
    assert_close(copy(x), y)


def test_counterexample_and_orthogonal_tie():
    frame = adversarial_frame()
    assert frame["observed"] == pytest.approx([634194/390625, 691776/390625])
    assert frame["all_minus_skip_per_query"] < 0
    hit = torch.tensor([False, True, False])
    assert frame_losses(torch.eye(3), hit) == (0., 0.)
    keys = unit(torch.randn(3, 4, dtype=torch.double))
    all_, skip = frame_losses(keys, hit, beta=0)
    assert all_ - skip == pytest.approx(float(((keys[hit] @ keys[~hit].T)**2).sum()))


def test_lm_shift_and_no_answer_leak():
    from benchmarks.run_benchmarks import text_batch, TinyLM, rng
    x, y, q = text_batch(3, 128, rng(9))
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, q-2], torch.full((3, 8), 2))
    for b in range(3):
        facts = dict(zip(x[b, 1:25:3].tolist(), x[b, 2:25:3].tolist()))
        assert all(facts[int(x[b, i])] == int(y[b, i]) for i in q)
    net = TinyLM("SkipC")
    out = net(x)
    new = x.clone()
    new[:, q[0]+1:] = 0
    assert_close(net(new)[:, :q[0]+1], out[:, :q[0]+1])
    with torch.inference_mode():
        state, prev, out_steps = None, x[:, 0]*0, []
        for token in x.unbind(1):
            result, state = net.step(token, prev, state)
            out_steps.append(result)
            prev = token
        assert_close(out, torch.stack(out_steps, 1), atol=1e-5, rtol=1e-5)
