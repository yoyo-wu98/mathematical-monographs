"""Offline CPU tests. No checkpoints or downloaded fixtures required."""
from pathlib import Path
import sys
import tempfile
import shutil
import subprocess
import itertools
# Standalone pytest, including basename-only extractions.
here=Path(__file__).resolve().parent
if (here/'hf_cache.py').is_file():
    tmp=tempfile.TemporaryDirectory()
    pkg=Path(tmp.name)/'kv_geom_cache'
    pkg.mkdir()
    for name in '__init__ batch build_cpu calibration controls diagnostics eviction gauge hf_cache native packed quant'.split():
        shutil.copyfile(here/(name+'.py'),pkg/(name+'.py'))
    shutil.copyfile(here/'decode.c',pkg/'decode.c')
    sys.path.insert(0,tmp.name)
elif (here.parent/'kv_geom_cache'/'__init__.py').is_file():
    sys.path.insert(0,str(here.parent))
import math

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from kv_geom_cache import (Codec, Gauge, KVGeomCache, allocate_bits, fit_phase,
                           pair_lift, sensitivities, transport)
from kv_geom_cache.diagnostics import compare, tensor_bytes
from kv_geom_cache.eviction import accumulate, cumulative_order, survivors
from kv_geom_cache.quant import Block, pack, quantize, unpack


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(901)


def sample(n=64, d=32, batch=2):
    return tuple(torch.randn(batch, h, n, d) for h in (6, 2, 2))


def tiny():
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=97, hidden_size=64, intermediate_size=88, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        bos_token_id=1, eos_token_id=None, pad_token_id=0, attention_dropout=0.
    )).eval()


@pytest.mark.parametrize("bits", [2, 4])
def test_bit_roundtrip(bits):
    codes = torch.arange(256, dtype=torch.uint8).remainder(1 << bits).view(4, 64)
    packed = pack(codes, bits)
    assert packed.numel() == 256*bits//8
    assert torch.equal(unpack(packed, bits), codes)
    x = torch.arange(256, dtype=torch.uint8).reshape(4, 64)
    assert torch.equal(pack(unpack(x, bits), bits), x)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("channel", [True, False])
def test_grid_against_scalar_reference(bits, channel):
    x = torch.randn(1, 2, 16, 16).transpose(2, 3)
    x[:, 0] = 1.25
    y = quantize(x, bits, 8, channel=channel)
    tiles = x.reshape(1, 2, 2, 8, 16) if channel else x.reshape(1, 2, 16, 2, 8)
    axis = -2 if channel else -1
    low = tiles.amin(axis, keepdim=True).half().float()
    high = tiles.amax(axis, keepdim=True).half().float()
    step = (high-low)/(2**bits-1)
    codes = ((tiles-low)/step.clamp_min(1e-15)).round().clamp(0, 2**bits-1)
    torch.testing.assert_close(y.decode(), (low+step*codes).reshape_as(x))
    improved = quantize(x, bits, 8, channel=channel, refine=True)
    assert (x-improved.decode()).norm() <= (x-y.decode()).norm()+1e-5
    assert tensor_bytes(y) == x.numel()*bits//8+4*x.numel()//8


def test_failure_boundaries():
    x = torch.ones(1, 1, 3, 16)
    with pytest.raises(ValueError):
        quantize(x, 3, 8)
    with pytest.raises(ValueError):
        quantize(x, 4, 8, channel=True)
    with pytest.raises(OverflowError):
        quantize(x*1e8, 4, 8)
    with pytest.raises(ValueError):
        KVGeomCache(group=0)
    with pytest.raises(ValueError):
        KVGeomCache(max_tokens=4)
    with pytest.raises(ValueError, match="rotated queries"):
        KVGeomCache(max_tokens=32).update(x, x, 0)
    with pytest.raises(NotImplementedError):
        c = KVGeomCache()
        c.update(x, x, 0)
        c.crop(1)


def test_bw_transport_pair_optimum():
    x, y = torch.randn(2, 8, 8, dtype=torch.double), torch.randn(2, 8, 8, dtype=torch.double)
    a, b = x.mT@x+torch.eye(8), y.mT@y+torch.eye(8)
    m = transport(a, b)
    torch.testing.assert_close(m@a@m, b)
    t = pair_lift(a, b, torch.rand(2, 4))
    diag = (t.mT @ t).diagonal(dim1=-2, dim2=-1)
    ka, qb = [z.diagonal(dim1=-2, dim2=-1).view(2, 2, 4).sum(1) for z in (a, b)]
    torch.testing.assert_close(diag[:, :4].square()*ka, qb)
    torch.testing.assert_close(diag[:, :4], diag[:, 4:])


@pytest.mark.parametrize('mode', ['balance', 'hadamard', 'identity'])
def test_rotary_commutation_and_value_inverse(mode):
    q, k, v = [x.double() for x in sample()]
    g = Gauge.fit(q, k, v, phase=fit_phase(k), value_mode=mode)
    angles = torch.randn(1, 1, 64, 16).double().repeat(1, 1, 1, 2)
    def rope(x):
        a, b = x.chunk(2, -1)
        return x*angles.cos()+torch.cat((-b, a), -1)*angles.sin()
    y, z, w = g.transform(q, k, v)
    metrics = compare(rope(q), rope(k), v, rope(y), rope(z), w, gauge=g)
    assert metrics['max_logit'] < 1e-11 and metrics['mse'] < 1e-24


@torch.inference_mode()
def test_real_projection_folding_includes_bias_and_gqa():
    m = tiny()
    ids = torch.randint(2, 90, (2, 29))
    ref = m(ids, use_cache=False).logits
    for layer in m.model.layers:
        a = layer.self_attn
        q, k, v = sample(d=16)
        g = Gauge.fit(q[:, :4], k, v, a.o_proj.weight, phase=.41)
        g.fold_(a)
        with pytest.raises(ValueError):
            g.fold_(a)
    torch.testing.assert_close(m(ids, use_cache=False).logits, ref, atol=1e-6, rtol=1e-5)


def test_ineligible_gauge_rejected():
    x = torch.eye(16).repeat(2, 1, 1)
    y = x.clone()
    y[:, 0, 1] = .2
    with pytest.raises(ValueError, match="commute"):
        Gauge(y, x).fold_(tiny().model.layers[0].self_attn)


def test_mixed_assignment_and_storage():
    costs = [9., 3., .1, 5., 1.]
    chosen = allocate_bits(costs, 14)
    def proxy(bits):
        return sum(c*4.**(-b) for c, b in zip(costs, bits))
    assert proxy(chosen) == min(proxy(b) for b in itertools.product([2, 4], repeat=5) if sum(b)<=14)
    q, k, v = sample()
    assert sensitivities(q, k, v).shape == (2,)
    b = Block.encode(k, v, (4, 2), 32)
    assert tensor_bytes(b) == k.numel()*2*(3+1)//8
    for i, bits in enumerate((4, 2)):
        ref = Block.encode(k[:, i:i+1], v[:, i:i+1], bits, 32)
        for t, r in zip(b.decode(), ref.decode()):
            torch.testing.assert_close(t[:, i:i+1], r)


@pytest.mark.parametrize('name', ['hybridH.decoder', 'kivi.rawOwn.decoder'])
def test_fitted_maps_and_cost(name):
    q, k, v = sample(d=64)
    codec = Codec.fit(name, q, k, v, validation=sample(d=64), ridges=(.01, .1))
    cache = KVGeomCache(codecs={0: codec}, residual=0)
    cache.update(k, v, 0)
    a, b = cache.layers[0].read()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    counts = cache.storage()
    if name.startswith('hybrid'):
        assert codec.key.shape == (2, 64, 16)
        assert (counts['metadata']+counts['codes'])*8 == k.numel()//64*176
    else:
        torch.testing.assert_close(codec.key@codec.key_decoder, torch.eye(64).expand(2, -1, -1),
                                   rtol=1e-4, atol=1e-5)
    assert counts['maps'] == tensor_bytes(codec) > 0


def test_exact_cumulative_stepwise_including_saturation():
    z, v = torch.randn(4, 9, dtype=torch.double), torch.randn(9, 3, dtype=torch.double)
    z[0, 0] = 900.
    y = z.softmax(-1)@v
    live = list(range(9))
    order, losses = cumulative_order(z, v, 2)
    for j, loss in zip(order, losses):
        def error(i):
            idx = [k for k in live if k != i]
            return float((z[:, idx].softmax(-1)@v[idx]-y).square().mean())
        assert error(j) == pytest.approx(min(map(error, live)), abs=1e-12)
        assert loss == pytest.approx(error(j), abs=1e-12)
        live.remove(j)


def test_protected_peaks_and_h2o_causal_sum():
    q, k, v = sample()
    score, _ = accumulate(q, k, v, policy='h2o', chunk=13)
    z = q @ k.repeat_interleave(3, 1).mT / math.sqrt(32)
    p = z.masked_fill(torch.ones(64, 64).triu(1).bool(), -torch.inf).softmax(-1)
    torch.testing.assert_close(score, p.view(2, 2, 3, 64, 64).sum((2, 3)))
    score, peaks = accumulate(q, k, v)
    ids = survivors(score, 10, 5, sinks=2, peaks=peaks)
    assert (ids[..., 1:] > ids[..., :-1]).all()
    assert (ids[..., None] == peaks.unsqueeze(-2)).any(-2).all()
    assert (ids[..., -5:] == torch.arange(59, 64)).all()
    assert (ids[..., :2] == torch.arange(2)).all()


@pytest.mark.parametrize('bits', [2, 4, (4, 2)])
def test_incremental_residual_exact_storage_and_beams(bits):
    q, k, v = sample(n=128)
    c = KVGeomCache(group=32, residual=28, sinks=4, bits=bits)
    for l, r in [(0, 2), (2, 10), (10, 98), (98, 128)]:
        c.update(k[..., l:r, :], v[..., l:r, :], 0)
    assert c.get_seq_length() == 128 and len(c.layers[0].blocks)==2
    ref, _ = c.layers[0].read()
    assert torch.equal(ref[:, :, :4], k[:, :, :4].half().float())
    assert torch.equal(ref[:, :, -28:], k[:, :, -28:].half().float())
    assert c.storage()['fp16'] == 2*2*32*32*2*2
    c.batch_repeat_interleave(2)
    c.reorder_cache(torch.tensor([3, 0]))
    torch.testing.assert_close(c.layers[0].read()[0], ref.flip(0))
    c.reset()
    assert c.get_seq_length()==0 and c.storage()['total']==0


def test_sdpa_chunked_and_evicted_mask():
    q, k, v = sample(n=55)
    c = KVGeomCache(group=8, residual=8, max_tokens=24, recent=8, prune=4)
    for start, end in [(0, 32), (32, 40), (40, 41), (41, 55)]:
        a, b, d = (t[..., start:end, :] for t in (q, k, v))
        if start:
            old = c.layers[0].read()
            b0, d0 = (torch.cat(seq, -2) for seq in zip(old, (b, d)))
        else:
            b0, d0 = b, d
        n, off = c.get_mask_sizes(end-start, 0)
        assert n == b0.size(-2) and n+off == end
        mask = torch.ones(end-start, n, dtype=torch.bool).tril(n-end+start)
        ref = F.scaled_dot_product_attention(a, b0, d0, attn_mask=mask, enable_gqa=True)
        torch.testing.assert_close(c.sdpa(a, b, d), ref)
        assert c.get_seq_length()==end and c.layers[0].live<=24
        assert (c.layers[0].positions[..., -1]==end-1).all()


@pytest.mark.parametrize('cap', [None, 24])
@torch.inference_mode()
def test_huggingface_generate(cap):
    model = tiny()
    ids = torch.randint(2, 95, (1, 50))
    cache = KVGeomCache(max_tokens=cap, group=8, residual=8, recent=8)
    with cache.observe(model):
        out = model.generate(ids, attention_mask=torch.ones_like(ids), cache=cache,
                             do_sample=False, max_new_tokens=6)
    assert out.shape==(1, 56) and cache.get_seq_length()==55
    assert cache.storage()['codes'] and not cache._queries
    assert len(cache.layers)==2 and cache.layers[1].live==(cap or 55)
    assert not model.model.layers[0].self_attn.q_proj._forward_hooks


@torch.inference_mode()
def test_eviction_rejects_padding_and_cleans_up():
    model = tiny()
    c = KVGeomCache(max_tokens=32)
    with pytest.raises(ValueError, match='unpadded'), c.observe(model):
        model(torch.tensor([[0, 1]]), attention_mask=torch.tensor([[0, 1]]), cache=c)
    assert not c._observing and not model.model._forward_pre_hooks


def test_frontier_chunking_and_streamed_prefix():
    q, k, v = sample(n=160)
    a, _ = accumulate(q, k, v, frontier=64, chunk=128)
    b, _ = accumulate(q, k, v, frontier=64, chunk=17)
    torch.testing.assert_close(a, b)
    first, _ = accumulate(q[..., :96, :], k[..., :96, :], v[..., :96, :], frontier=64)
    second, _ = accumulate(q[..., 96:100, :], k[..., :100, :], v[..., :100, :], first, frontier=64)
    assert second.isfinite().all() and second.shape == (2, 2, 100)
    assert (second[..., :96] >= first*60/64 - 1e-6).all()


@torch.inference_mode()
def test_hf_offset_masks_against_explicit_compacted_history():
    # A chunk after eviction must attend every old survivor, and no future new row.
    model = tiny()
    ids = torch.randint(2, 94, (1, 52))
    c = KVGeomCache(mode='fp16', max_tokens=24, recent=6, frontier=16)
    with c.observe(model):
        model(ids[:, :48], cache=c)
        old = [a.read() for a in c.layers]
        got = model(ids[:, 48:], cache=c).logits
    compact = KVGeomCache(mode='fp16')
    for i, (k, v) in enumerate(old):
        compact.update(k, v, i)
    expect = model(ids[:, 48:], cache=compact, position_ids=torch.arange(48, 52)[None]).logits
    torch.testing.assert_close(got, expect)


@torch.inference_mode()
def test_calibration_recipe():
    from kv_geom_cache import fold_qwen2_
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=88,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=2048, pad_token_id=0)).eval()
    ids = torch.randint(2, 90, (1, 1024))
    x = ids[:, :24]
    y = model(x, use_cache=False).logits
    assert len(fold_qwen2_(model, ids)) == 1
    torch.testing.assert_close(model(x, use_cache=False).logits, y, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        fold_qwen2_(model, ids)


def test_all_byte_lanes_noncontiguous_and_in_place():
    from kv_geom_cache.quant import unpack4_into
    data = torch.arange(256,dtype=torch.uint8).reshape(8,32).t()
    # Independent scalar reference, including byte 0xff and noninterleaved halves.
    reference = torch.tensor([[b%16 for b in row]+[b//16 for b in row]
                              for row in data.tolist()], dtype=torch.uint8)
    arena = torch.empty(32,32,dtype=torch.uint8)
    target = arena[:,::2]
    assert unpack4_into(data,target).data_ptr()==target.data_ptr()
    assert torch.equal(target,reference)
    assert torch.equal(pack(reference,4),data)
    with pytest.raises(ValueError):
        unpack4_into(data,data)


@pytest.mark.parametrize('dtype', [torch.float32,torch.float16,torch.bfloat16])
def test_preallocation_promotion_and_exact_dense_parity(dtype,monkeypatch):
    import kv_geom_cache.packed as packed
    opts = dict(refine=True, sinks=4, residual=28)
    c = KVGeomCache(**opts, reserve=256)
    old = KVGeomCache(**opts, preallocate=False)
    q,k,v = (x.to(dtype) for x in sample(258,64))
    calls = []
    encode = packed.quantize
    def trace(x,*a,**kw):
        calls.append(x.size(-2))
        return encode(x,*a,**kw)
    monkeypatch.setattr(packed,'quantize',trace)
    def feed(i,j):
        a,b = k[:,:,i:j],v[:,:,i:j]
        for x,y in zip(c.update(a,b,0),old.update(a,b,0)):
            assert torch.equal(x,y)
    feed(0,128)
    arena = c.layers[0].arena
    def ptrs():
        return tuple(t.data_ptr() for t in (arena.codes,arena.ends,arena.window,*arena.bounds))
    first = ptrs()
    assert all(t.is_contiguous() for t in (arena.codes,arena.ends,arena.window))
    initial = arena.codes[..., :96, :].clone()
    for i in range(128,224):
        feed(i,i+1)
        assert ptrs()==first
        assert torch.equal(initial,arena.codes[..., :96, :])
    assert calls==[96,96]+[32]*6 and arena.encoded_rows==192 and arena.growths==1
    feed(224,258)
    assert arena.encoded_rows==224
    for a,b in zip(c.layers[0].read(),old.layers[0].read()):
        assert torch.equal(a,b)
    assert c.storage()['total']==tensor_bytes(arena.codes,arena.ends,arena.window,arena.bounds)
    c.reorder_cache(torch.tensor([1,0,1]))
    assert torch.equal(c.layers[0].read()[0],old.layers[0].read()[0][[1,0,1]])
    c.reset()
    assert not c.storage()['total']


def test_growth_and_partial_sinks():
    q,k,v = sample(371,64)
    opts = dict(sinks=8,residual=24,refine=True)
    c, ref = KVGeomCache(**opts),KVGeomCache(**opts,preallocate=False)
    for a,b in [(0,3),(3,67),(67,98),(98,160),(160,161),(161,371)]:
        for cache in (c,ref):
            cache.update(k[:,:,a:b],v[:,:,a:b],0)
        for x,y in zip(c.layers[0].read(),ref.layers[0].read()):
            assert torch.equal(x,y)
    arena = c.layers[0].arena
    assert arena.growths>=2 and arena.encoded_rows==320
    with pytest.raises(OverflowError):
        c.update(k[:,:,:1]*1e9, v[:,:,:1],0)
    assert c.get_seq_length()==371


def test_peak_over_all_queries_and_no_decay():
    from kv_geom_cache.eviction import peak_mass
    q,k,v = sample(145)
    p = (q @ k.repeat_interleave(3,1).mT / math.sqrt(32))
    p = p.masked_fill(torch.ones(145,145).triu(1).bool(),-torch.inf).softmax(-1)
    p = p.reshape(2,2,-1,145)
    state = None
    for a,b in [(0,96),(96,128),(128,145)]:
        state = peak_mass(q[:,:,a:b],k[:,:,:b],state,chunk=13)
    torch.testing.assert_close(state[0],p.sum(-2))
    torch.testing.assert_close(state[1],p.amax(-2).half())


def test_safe_eviction_sinks_recent_peak_and_norm_guard():
    # Distinct early key captured once, and a value anomaly with no special query.
    q,k,v = (torch.zeros_like(x) for x in sample(220))
    k[:,:,12,0] = 2
    q[:,:,16,0] = 200
    v[:,:,18,1] = 300
    k[:,:,:8] = .125
    c = KVGeomCache(policy='safe',max_tokens=56,sinks=8,residual=8,group=8,
                    recent=16,prune=8,guard=.125,peak_weight=4.,refine=True)
    for start,end in [(0,100),(100,101),(101,172),(172,220)]:
        c.sdpa(*(x[:,:,start:end] for x in (q,k,v)))
        layer = c.layers[0]
        ids = layer.positions
        assert layer.live<=56 and torch.all(ids[...,1:] > ids[...,:-1])
        assert (ids[...,:8]==torch.arange(8)).all()
        assert (ids[...,-16:]==torch.arange(end-16,end)).all()
        for pos in (12,18):
            assert (ids==pos).any(-1).all()
        assert (layer.scores[1][ids==12]==1).all()
        assert torch.equal(layer.read()[0][:,:,:8],k[:,:,:8])
        assert c.storage()['policy']==layer.live*2*2*10
    c.batch_repeat_interleave(2)
    assert c.layers[0].scores[0].shape[0]==4
    c.reset()
    assert c.storage()['total']==0


@pytest.mark.parametrize('kwargs', [dict(frontier=64),dict(guard=0.),dict(peak_weight=-1),
                                    dict(mode='fp16'),dict(preallocate=True),dict(bits=2)])
def test_no_unsafe_safe_mix(kwargs):
    with pytest.raises(ValueError):
        KVGeomCache(policy='safe',max_tokens=64,sinks=8,recent=16,**kwargs)


@pytest.fixture(scope='module')
def kernel(tmp_path_factory):
    import kv_geom_cache
    path = tmp_path_factory.mktemp('kernel')/'decode.so'
    subprocess.run(['cc','-std=c11','-O3','-ffp-contract=off','-fPIC','-shared',
                    Path(kv_geom_cache.__file__).with_name('decode.c'),'-o',path,'-lm'],check=True)
    return path


@torch.inference_mode()
def test_native_fused_against_exact_materialization(kernel):
    q,k,v = sample(227,64)
    # Zero-step tiles test the affine biases, not only the multiplier.
    k[:,0,:,3] = 1.25
    v[:,1,:,:32] = -2.5
    opts = dict(sinks=4,residual=28,refine=True)
    c,ref = KVGeomCache(kernel=kernel,**opts),KVGeomCache(**opts,preallocate=False)
    for i,j in [(0,128)]+[(i,i+1) for i in range(128,227)]:
        x = [t[:,:,i:j] for t in (q,k,v)]
        torch.testing.assert_close(c.sdpa(*x),ref.sdpa(*x),atol=1e-5,rtol=2e-5)
    assert c.native.calls==99 and c.layers[0].arena.encoded_rows==192
    assert c.storage()['workspace']>0
    c.reset()
    assert c.storage()['total']==0


@torch.inference_mode()
def test_qwen_native_dispatch_and_restoration(kernel):
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=97,hidden_size=128,intermediate_size=96,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512,
        pad_token_id=0,attention_dropout=0.,attn_implementation='sdpa')).eval()
    ids = torch.randint(2,97,(1,131))
    def forward(c):
        with c.observe(model):
            model(ids[:,:128],cache=c)
            return model(ids[:,128:129],cache=c).logits
    fast = KVGeomCache(refine=True,kernel=kernel)
    torch.testing.assert_close(forward(fast),forward(KVGeomCache(refine=True)),atol=2e-6,rtol=1e-5)
    assert fast.native.calls==2
    with pytest.raises(RuntimeError),fast.observe(model):
        raise RuntimeError
    assert all('forward' not in vars(a.self_attn) for a in model.model.layers)


@torch.inference_mode()
def test_native_bridge_exact_all_heads_and_shared_scratch(kernel):
    q,k,v = sample(201,64)
    options = dict(refine=True,sinks=4,residual=28)
    fast = KVGeomCache(kernel=kernel,exact=True,reserve=224,**options)
    original = KVGeomCache(preallocate=False,**options)
    ptr = None
    for i,j in [(0,128)]+[(u,u+1) for u in range(128,201)]:
        for layer in range(2):
            args = [t[:,:,i:j]+layer*.2 for t in (q,k,v)]
            y = fast.sdpa(*args, layer_idx=layer)
            z = original.sdpa(*args, layer_idx=layer)
            assert torch.equal(y,z)
            if i:
                if ptr is None:
                    ptr = fast.native.scratch.data_ptr()
                assert ptr==fast.native.scratch.data_ptr()
    assert fast.native.calls==146
    assert fast.storage()['workspace']==tensor_bytes(fast.native.scratch)+8
    for layer in (0,1):
        for x,y in zip(fast.layers[layer].read(),original.layers[layer].read()):
            assert torch.equal(x,y)


def test_safe_protected_leverage_without_peak():
    from kv_geom_cache.eviction import safe_survivors
    k = torch.ones(1,1,80,32)
    v = k.clone()
    k[:,:,10] *= 1e3
    v[:,:,11] *= 1e3
    mass = torch.arange(80,dtype=torch.float32).reshape(1,1,80)
    peak = torch.zeros_like(mass)
    ids = safe_survivors((mass,peak),k,v,32,sinks=8,recent=8,reps=1,
                          peak_weight=1.,guard=.125)
    assert set([10,11]).issubset(ids.flatten().tolist())


@pytest.mark.parametrize('case',[0,1])
def test_decoder_order_regression(case):
    import base64,struct
    raw=('TtlKP09iRT+EDUw/7RlCPwHeQT/3XUk/v6NEP++DRj9a6Eg/R7pEP1PaRz+G61A/'
         'lRtOP/6SXT9VxT4/F0NEP6i0TD/mx1Q/J/xJP0TMRT/2g00/kp9KP+8ETz8OZU4/'
         'ZtY+P1AmRD8LEVA/BBxUPy3eRT8n+0I/6wNPPygTTz8=')
    vals=struct.unpack('<32f',base64.b64decode(raw)) if case else [-1.,0.]+[-.9333407282829285]*30
    x=torch.tensor(vals).view(1,1,1,32)
    base=quantize(x).decode()
    fine=quantize(x,refine=True).decode()
    assert torch.equal(base,fine)
    assert (x.double()-fine.double()).square().sum()<=(x.double()-base.double()).square().sum()


def test_public_update_is_owned_and_hot_bounds(kernel):
    c=KVGeomCache(preallocate=True,kernel=kernel,exact=True)
    q,k,v=sample(129,64,1)
    for i in range(2):
        c.update(k[:,:,:128]+i,v[:,:,:128]+i,i)
    # Public API must never expose scratch, even during an observation context.
    c._observing=True
    first=c.update(k[:,:,128:],v[:,:,128:],0)
    snapshot=tuple(x.clone() for x in first)
    second=c.update(k[:,:,128:]+1,v[:,:,128:]+1,1)
    for a,b,z in zip(first,second,snapshot):
        assert a.data_ptr()!=b.data_ptr() and torch.equal(a,z)
    arena=c.layers[0].arena
    arena.hot=arena.window.size(-2)
    with pytest.raises(ValueError,match="Corrupt arena"):
        c.native(arena,q[:,:,:1],k[:,:,:1],v[:,:,:1])


@pytest.mark.parametrize('bits',[2,4])
def test_pages_gather_bound_and_causality(bits):
    from kv_geom_cache.controls import Pages
    from kv_geom_cache.eviction import gather_rows
    q,k,v=sample(260,64,1)
    a=Pages(k[:,:,:256],v[:,:,:256],128,bits)
    ids=a.choose(q[:,:,256:])
    assert (ids[...,0]==0).all()
    idx=(ids[...,None]*32+torch.arange(32)).flatten(2)
    for ref,y,t in zip(a.cold.decode(),a.read(q[:,:,256:]),(k,v)):
        assert torch.equal(gather_rows(ref,idx),y[:,:,:96])
        assert torch.equal(t[:,:,224:256].half().float(),y[:,:,96:])
    assert a.accounting()['total']==(96 if bits==2 else 160)*224+512*32
    assert a.accounting()['index']==16*224
    assert a.accounting()['inspected']<a.accounting()['total']
    b=Pages(k[:,:,:256],v[:,:,:256],128,bits)
    arg=[x[:,:,256:].clone() for x in (q,k,v)]
    y=a.sdpa(*arg)
    for x in arg:
        x[:,:,1:]+=3
    assert torch.equal(y[:,:,:1],b.sdpa(*arg)[:,:,:1])


@pytest.mark.parametrize('name',['Safe','Guard','Peak','Mass','Snap','Stream','Off','Front'])
def test_ceiling_policy_and_positions(name):
    from kv_geom_cache.controls import control,cap_for
    q,k,v=sample(545,64,1)
    c=control(name,512,envelope=True)
    limit,cap=cap_for(512,mode=name,envelope=True)
    for i,j in [(0,512)]+[(u,u+1) for u in range(512,545)]:
        c.update(k[:,:,i:j],v[:,:,i:j],0,query=q[:,:,i:j])
        assert c.storage()['total']<=limit
        ids=c.layers[0].positions
        assert ids.size(-1)<=cap and (ids[...,1:]>ids[...,:-1]).all()
        assert (ids[...,:8]==torch.arange(8)).all()
        assert (ids[...,-64:]==torch.arange(j-64,j)).all()
        if name=='Stream':
            assert (ids[...,8:]==torch.arange(j-ids.size(-1)+8,j)).all()


def test_phase_only_is_default():
    from kv_geom_cache.calibration import fit
    triple=sample(1024,64,1)
    g,_=fit(triple)
    old,_=fit(triple,gain=True)
    torch.testing.assert_close(g.key.norm(dim=-2),torch.ones(2,64,dtype=torch.double))
    torch.testing.assert_close(old.key/old.key.norm(dim=-2,keepdim=True),g.key)
    assert torch.equal(g.value,old.value)


def test_observation_suffix():
    from kv_geom_cache.controls import control
    q,k,v=sample(512,64,1)
    def read(q):
        c=control('Snap',512)
        c.update(k,v,0,query=q)
        return c.layers[0].positions
    ids=read(q)
    q[:,:,:480]*=-1
    assert torch.equal(ids,read(q))


@torch.inference_mode()
def test_batched_teacher_forcing_matches_two_direct_caches():
    # Independent HF attention, no common hidden states after prefill.
    from kv_geom_cache.batch import Batch
    from kv_geom_cache.controls import control
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=97,hidden_size=256,intermediate_size=128,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=1024,
        pad_token_id=0,attention_dropout=0.,attn_implementation='sdpa')).eval()
    ids=torch.randint(1,97,(1,576))
    eye=torch.eye(64,dtype=torch.double).expand(2,64,64)
    maps=[([eye]*4,[eye]*4,[]) for _ in range(2)]
    names=['K','Safe']
    b=Batch(model,maps,ids[:,:512],names)
    assert b.gauge_bytes()==b.gauge_bytes(layer=0)==32768  # even shared across layers here
    got=model.lm_head(b.advance(ids[:,512:]))
    for i,name in enumerate(names):
        c=control(name,512,rows=True)
        with c.observe(model):
            model(ids[:,:512],cache=c,use_cache=True,logits_to_keep=1)
            expected=torch.cat([model(x,cache=c,use_cache=True).logits for x in ids[:,512:].split(32,1)],1)
        torch.testing.assert_close(got[i],expected[0],atol=1e-5,rtol=1e-5)
        assert b.sizes()[i]==c.storage()['total']


def test_fixed_map_storage_is_not_request_state():
    from kv_geom_cache.batch import Batch
    # Match the two-head layouts in the unfused runner. No cache payload
    # is needed to audit storage aliasing.
    b = Batch.__new__(Batch)
    b.stores = []
    for _ in range(24):
        eye = torch.eye(64, dtype=torch.double).expand(2, 64, 64)
        unit, full, selected = (eye.clone() for _ in range(3))
        b.stores.append([(Gauge(eye, eye), None), (Gauge(unit, selected), None),
                         (Gauge(full, selected), None), (Gauge(unit, selected), None)])
    assert b.gauge_bytes(layer=0) == 32768 + 3*65536
    assert b.gauge_bytes() == 24*(32768 + 3*65536)
    assert tensor_bytes([row[1][0] for row in b.stores]) == 3145728
    assert tensor_bytes([row[2][0] for row in b.stores]) == 3145728
    assert tensor_bytes([row[0][0] for row in b.stores]) == 786432


def test_block_winners_reset_and_pin_union(monkeypatch):
    from kv_geom_cache import eviction
    # Zero values remove the risk term. Within a block rank means, not
    # individual spikes. Equal row scores favor the lower index; equal
    # block strengths keep the first block. The last block has one query.
    calls = iter([[[.25, .75, 0], [.75, .25, 0]], [[.125, 0, .875]], [[0, .5, .5]]])
    def probs(q, k):
        a = torch.tensor(next(calls), dtype=q.dtype)
        return F.pad(a, (0, k.size(2)-3))[None, None]
    monkeypatch.setattr(eviction, '_probs', probs)
    x = torch.zeros(1, 1, 6, 4)
    _, peak = accumulate(x[:, :, :3], x, x, chunk=2)
    assert peak.item() == 2  # strictly stronger last block
    _, peak = accumulate(x[:, :, :1], x, x, chunk=2)
    assert peak.item() == 1  # fresh update, first tied row
    calls = iter([[[0, .125, .875], [0, .875, .125]], [[.5, 0, .5]]])
    _, peak = accumulate(x[:, :, :3], x, x, chunk=2, frontier=2)
    assert peak.item() == 1  # first block wins the tie, before frontier weighting
    ids = survivors(torch.arange(6.).view(1, 1, 6), 5, 1, sinks=1,
                    peaks=torch.cat([peak, peak, peak-1], -1))
    assert ids.flatten().tolist() == [0, 1, 3, 4, 5]
