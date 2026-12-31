"""Qwen2 / Llama 3.2 decoder; HF names, native MLX parameters and kernels."""
import gc
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

GROUP = {'mxfp4': 32, 'nvfp4': 16, 'affine': 32}


def cleanup():
    mx.synchronize()
    gc.collect()
    mx.clear_cache()


def memory_policy():
    mx.set_cache_limit(384_000_000)
    mx.set_memory_limit(8_500_000_000)


def flat(net):
    return dict(tree_flatten(net.parameters()))


def model_bytes(net):
    return sum(a.nbytes for a in flat(net).values())


class KVCache:
    """One sequence per batch entry, append-only, allocated in 128-token pages."""
    def __init__(self):
        self.offset = 0
        self.k = self.v = None

    def update(self, k, v):
        b, h, n, d = k.shape
        start = self.offset
        self.offset += n
        if self.k is None or self.offset > self.k.shape[2]:
            size = ((self.offset + 127) // 128) * 128
            def grow(a):
                pad = mx.zeros((b, h, size-start, d), k.dtype)
                return pad if a is None else mx.concatenate([a[:, :, :start], pad], axis=2)
            self.k, self.v = grow(self.k), grow(self.v)
        self.k[:, :, start:self.offset] = k
        self.v[:, :, start:self.offset] = v
        return self.k[:, :, :self.offset], self.v[:, :, :self.offset]


def wavelengths(c, d):
    base = c.get('rope_theta', 10000.)
    r = c.get('rope_scaling') or {}
    if r.get('rope_type', 'default') not in ('default', 'llama3'):
        raise ValueError('unsupported RoPE scaling')
    vals = [base ** (i / d) for i in range(0, d, 2)]
    if r.get('rope_type') == 'llama3':
        lo, hi = r['low_freq_factor'], r['high_freq_factor']
        def scale(x):
            f = r['original_max_position_embeddings'] / (2 * math.pi * x)
            a = min(1., max(0., (f-lo)/(hi-lo)))
            return x / ((1-a)/r['factor'] + a)
        vals = list(map(scale, vals))
    return mx.array(vals, mx.float32)


def eager_norm(layer, x):
    y = x.astype(mx.float32)
    # Use a wide sum of squares before the FP32 rsqrt boundary on CPU.
    variance = mx.mean((y*y).astype(mx.float64), -1, keepdims=True).astype(mx.float32)
    return (y * (1/mx.sqrt(variance + layer.eps))).astype(x.dtype) * layer.weight


def _cpu_dot(x, w):
    """Match ARM CPU BF16 dot-product order, without Torch or reference data."""
    z = x.astype(mx.float32)[..., None, :] * w.astype(mx.float32)
    lanes = z.reshape(*z.shape[:-1], -1, 32)
    partial = mx.cumsum(lanes, axis=-2)[..., -1, :]
    for _ in range(3):
        a, b = mx.split(partial, 2, axis=-1)
        partial = a + b
    return (partial[..., 0]+partial[..., 1]) + (partial[..., 2]+partial[..., 3])


def linear(layer, x, eager):
    if not eager:
        return layer(x)
    if x.dtype == mx.bfloat16 and x.shape[-1] % 32 == 0:
        # CPU parity path only: bound the transient outer product by tiling.
        step = max(1, min(2048, 16_777_216 // x.size))
        outputs = []
        for i in range(0, layer.weight.shape[0], step):
            out = _cpu_dot(x, layer.weight[i:i+step])
            if 'bias' in layer:
                out = out + layer.bias[i:i+step].astype(mx.float32)
            outputs.append(out.astype(x.dtype))
            mx.eval(outputs[-1])
        return mx.concatenate(outputs, -1)
    out = x.astype(mx.float32) @ layer.weight.astype(mx.float32).T
    if 'bias' in layer:
        out = out + layer.bias.astype(mx.float32)
    return out.astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kv = c['num_attention_heads'], c['num_key_value_heads']
        n = c['hidden_size']
        self.d = d = c.get('head_dim', n // self.h)
        if self.h % self.kv:
            raise ValueError('invalid GQA')
        qwen = c['model_type'] == 'qwen2'
        bias = qwen or c.get('attention_bias', False)
        self.q_proj = nn.Linear(n, self.h*d, bias=bias)
        self.k_proj = nn.Linear(n, self.kv*d, bias=bias)
        self.v_proj = nn.Linear(n, self.kv*d, bias=bias)
        self.o_proj = nn.Linear(self.h*d, n, bias=bias and not qwen)
        # Non-persistent: never serialized as model weights.
        object.__setattr__(self, '_periods', wavelengths(c, d))

    def __call__(self, x, cache=None, capture=None, eager=False):
        b, n, _ = x.shape
        offset = cache.offset if cache else 0
        def heads(layer):
            return linear(layer, x, eager).reshape(b, n, -1, self.d).transpose(0, 2, 1, 3)
        q, k, v = map(heads, (self.q_proj, self.k_proj, self.v_proj))
        if eager:
            f = mx.arange(offset, offset+n)[:, None] / self._periods
            f = mx.concatenate([f, f], axis=-1)
            cs, sn = mx.cos(f).astype(q.dtype), mx.sin(f).astype(q.dtype)
            def rope(t):
                l, r = mx.split(t, 2, axis=-1)
                return t * cs + mx.concatenate([-r, l], axis=-1) * sn
        else:
            def rope(t):
                return mx.fast.rope(t, self.d, traditional=False, base=None,
                                    freqs=self._periods, scale=1., offset=offset)
        q, k = rope(q), rope(k)
        if cache:
            k, v = cache.update(k, v)
        if eager:
            k, v = (mx.repeat(a, self.h//self.kv, axis=1) for a in (k, v))
            if q.dtype == mx.bfloat16 and self.d % 32 == 0 and n*(n+offset) <= 4096:
                scores = _cpu_dot(q, k[:, :, None]).astype(q.dtype)
            else:
                scores = q @ k.swapaxes(-1, -2)
            scores = scores * (self.d ** -.5)
            mask = mx.arange(n+offset) <= mx.arange(offset, offset+n)[:, None]
            scores = mx.where(mask, scores.astype(mx.float32), -math.inf)
            probs = mx.softmax(scores, -1).astype(q.dtype)
            fp = probs.astype(mx.float32)
            fv = v.astype(mx.float32)
            if q.dtype == mx.bfloat16 and n*(n+offset) <= 4096:
                # The short, non-transposed product reduces four independent sums.
                prod = fp[..., None]*fv[:, :, None]
                prod = mx.pad(prod, [(0,0)]*3 + [(0, -(n+offset) % 4), (0,0)])
                lanes = prod.reshape(b, self.h, n, -1, 4, self.d).sum(-3)
                y = mx.cumsum(lanes, axis=-2)[..., -1, :].astype(q.dtype)
            else:
                y = (fp @ fv).astype(q.dtype)
        else:
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.d**-.5,
                                                     mask='causal' if n > 1 else None)
        y = y.transpose(0, 2, 1, 3).reshape(b, n, -1)
        if capture is not None:
            capture['vo'] = y
        return linear(self.o_proj, y, eager)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        n, m = c['hidden_size'], c['intermediate_size']
        bias = c.get('mlp_bias', False)
        self.gate_proj = nn.Linear(n, m, bias=bias)
        self.up_proj = nn.Linear(n, m, bias=bias)
        self.down_proj = nn.Linear(m, n, bias=bias)

    def __call__(self, x, capture=None, eager=False):
        gate = linear(self.gate_proj, x, eager)
        gate = nn.silu(gate.astype(mx.float32)).astype(x.dtype) if eager else nn.silu(gate)
        y = gate * linear(self.up_proj, x, eager)
        if capture is not None:
            capture['ud'] = y
        return linear(self.down_proj, y, eager)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = nn.RMSNorm(c['hidden_size'], eps=c['rms_norm_eps'])
        self.post_attention_layernorm = nn.RMSNorm(c['hidden_size'], eps=c['rms_norm_eps'])

    def __call__(self, x, cache=None, capture=None, eager=False):
        norm = eager_norm if eager else lambda l, t: l(t)
        a = norm(self.input_layernorm, x)
        x = x + self.self_attn(a, cache, capture, eager)
        m = norm(self.post_attention_layernorm, x)
        if capture is not None:
            capture.update(qkv=a, gu=m)
        return x + self.mlp(m, capture, eager)


class Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c['vocab_size'], c['hidden_size'])
        self.layers = [Block(c) for _ in range(c['num_hidden_layers'])]
        self.norm = nn.RMSNorm(c['hidden_size'], eps=c['rms_norm_eps'])


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c['model_type'] not in ('llama', 'qwen2') or c.get('use_sliding_window') or c.get('hidden_act') != 'silu':
            raise ValueError('expected full-attention Llama 3 or Qwen2 with SwiGLU')
        object.__setattr__(self, 'config', c)
        self.model = Backbone(c)
        if not c.get('tie_word_embeddings', False):
            self.lm_head = nn.Linear(c['hidden_size'], c['vocab_size'], bias=False)

    def __call__(self, ids, cache=None, last=False, eager=None):
        # CPU dense forward is also the independent parity path. Metal and
        # cached/packed inference always use the native fast kernels by default.
        if eager is None:
            eager = (cache is None and mx.default_device() == mx.cpu and
                     not isinstance(self.model.embed_tokens, nn.QuantizedEmbedding))
        x = self.model.embed_tokens(ids)
        for i, layer in enumerate(self.model.layers):
            x = layer(x, cache[i] if cache else None, eager=eager)
        if last:
            x = x[:, -1:, :]
        x = eager_norm(self.model.norm, x) if eager else self.model.norm(x)
        if 'lm_head' in self:
            return linear(self.lm_head, x, eager)
        emb = self.model.embed_tokens
        return linear(emb, x, eager) if eager else emb.as_linear(x)


def shards(path):
    p = Path(path)
    index = p / 'model.safetensors.index.json'
    if index.exists():
        return [p / n for n in sorted(set(json.loads(index.read_bytes())['weight_map'].values()))]
    return sorted(p.glob('model*.safetensors'))


def load_model(path):
    p = Path(path)
    net = Model(json.loads((p/'config.json').read_bytes()))
    meta = p / 'bw_quant_meta.json'
    if meta.exists():
        q = json.loads(meta.read_bytes())
        if q['bits'] != 4 or q['group_size'] != GROUP[q['mode']]:
            raise ValueError('unsupported quantization metadata')
        nn.quantize(net, group_size=q['group_size'], bits=4, mode=q['mode'])
    weights = {}
    for file in shards(p):
        chunk = mx.load(str(file))
        if weights.keys() & chunk.keys():
            raise ValueError('duplicate tensors across shards')
        weights.update(chunk)
    if net.config.get('tie_word_embeddings') and 'lm_head.weight' in weights:
        if not mx.array_equal(weights.pop('lm_head.weight'), weights['model.embed_tokens.weight']).item():
            raise ValueError('inconsistent tied output')
    net.load_weights(list(weights.items()), strict=True)
    net.eval()
    mx.eval(net.parameters())
    return net


def sample(logits, temperature, top_p):
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError('temperature >= 0, 0 < top_p <= 1')
    if not temperature:
        return mx.argmax(logits)
    z = logits.astype(mx.float32) / temperature
    if top_p < 1:
        order = mx.argsort(-z)
        ordered = z[order]
        probs = mx.softmax(ordered)
        valid = mx.cumsum(probs) - probs < top_p
        return order[mx.random.categorical(mx.where(valid, ordered, -math.inf))]
    return mx.random.categorical(z)


def generate_stream(net, ids, max_tokens=128, temperature=0., top_p=1., stop=(), stats=None):
    if not ids or max_tokens < 1 or len(ids)+max_tokens-1 > net.config['max_position_embeddings']:
        raise ValueError('empty prompt or invalid context length')
    stats = {} if stats is None else stats
    cache = [KVCache() for _ in net.model.layers]
    prompt = mx.array([ids])
    elapsed = 0.
    stats.update(prompt_tokens=len(ids), decode_tok_s=None, token_ms=[], generated_tokens=0)
    for i in range(max_tokens):
        t = time.perf_counter()
        logits = net(prompt, cache, last=True)[0, -1]
        token = int(sample(logits, temperature, top_p).item())
        dt = time.perf_counter()-t
        stats['token_ms'].append(dt*1000)
        if not i:
            stats.update(prefill_tok_s=len(ids)/dt, ttft_s=dt)
        else:
            elapsed += dt
            stats['decode_tok_s'] = i/elapsed
        stats.update(peak_metal_gb=mx.get_peak_memory()/1e9, generated_tokens=i+1)
        if token in stop:
            break
        prompt = mx.array([[token]])
        yield token
