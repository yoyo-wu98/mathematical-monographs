"""Offline-only Metal FP8 E4M3 scale search + optional 16-column damped GPTQ for NVFP4."""
from functools import lru_cache
import math

import mlx.core as mx
import mlx.nn as nn

NV = dict(mode='nvfp4', group_size=16, bits=4)
DOWN_STEPS = 8
UP_STEPS = 2
DAMP = 0.1

# Two 16-weight NVFP4 blocks share each 32-lane SIMD group; reductions stay
# strictly within each 16-lane half-warp via simd_shuffle_xor(1,2,4,8) and
# simd_broadcast(..., (i & 16u) + a).
# MLX 0.32.1 nvfp4 uses non-NaN FP8 E4M3 scales (0..127 -> 0.0 .. 480.0).
_HEADER = r"""
inline uint bw_code(float v) {
    float a = metal::abs(v);
    uint k = a <= 2.f ? uint(metal::rint(2.f*a)) :
             a <= 4.f ? 2u+uint(metal::rint(a)) : (a <= 5.f ? 6u : 7u);
    return k | (v < 0.f ? 8u : 0u);
}
inline float bw_value(uint k) {
    uint a = k & 7u;
    float x = a <= 4u ? float(a)*.5f : a <= 6u ? float(a-2u) : 6.f;
    return (k & 8u) ? -x : x;
}
inline float bw_e4m3(int u) {
    int exp = (u >> 3) & 15;
    int man = u & 7;
    if (exp == 0) return float(man) * 0.001953125f;
    return (1.f + float(man) * 0.125f) * metal::exp2(float(exp - 7));
}
inline float half_sum(float x) {
    x += metal::simd_shuffle_xor(x, 1);
    x += metal::simd_shuffle_xor(x, 2);
    x += metal::simd_shuffle_xor(x, 4);
    x += metal::simd_shuffle_xor(x, 8);
    return x;
}
"""

_KERNEL = r"""
    uint i = thread_position_in_grid.x;
    uint j = i & 15u;
    uint b = i >> 4;
    uint col = i % w_shape[1];
    float val = float(w[i]), energy = diag[col];
    int e = int(scale[b]);
    uint shift = (i & 7u) * 4u;
    uint best = (uint(native_q[i >> 3]) >> shift) & 15u;
    float unit = bw_e4m3(e);
    float diff = val - bw_value(best) * unit;
    float cost = half_sum(energy * diff * diff);
    int chosen = e;
    bool tested_zero = (e == 0);

    for (int d = 1; d <= NDOWN; ++d) {
        int cand = e - d;
        if (cand < 0) break;
        if (cand == 0) tested_zero = true;
        float s = bw_e4m3(cand);
        uint k = (cand == 0) ? 0u : bw_code(val / s);
        float r = val - bw_value(k) * s;
        float c = half_sum(energy * r * r);
        if (c < cost) {
            cost = c;
            best = k;
            chosen = cand;
        }
    }
    if (!tested_zero) {
        float c = half_sum(energy * val * val);
        if (c < cost) {
            cost = c;
            best = 0u;
            chosen = 0;
        }
    }
    for (int u = 1; u <= NUP; ++u) {
        int cand = e + u;
        if (cand > 127) break;
        float s = bw_e4m3(cand);
        uint k = bw_code(val / s);
        float r = val - bw_value(k) * s;
        float c = half_sum(energy * r * r);
        if (c < cost) {
            cost = c;
            best = k;
            chosen = cand;
        }
    }
    if (j == 0) picked[b] = uchar(chosen);
    uint word = best << shift;
    word |= metal::simd_shuffle_down(word, 1);
    word |= metal::simd_shuffle_down(word, 2);
    word |= metal::simd_shuffle_down(word, 4);
    if ((i & 7u) == 0u) screened[i >> 3] = word;

    if (FEEDBACK && chosen != 0) {
        float s = bw_e4m3(chosen);
        float cur = val;
        uint off = (col >> 4) * 256u + j;
        uint half_base = (i & 16u);
        for (ushort a = 0; a < 16; ++a) {
            uint k = bw_code(cur / s);
            float r = metal::simd_broadcast(cur - bw_value(k) * s, half_base + a);
            if (j == a) best = k;
            if (j > a) cur -= r * upper[off + uint(a) * 16u];
        }
    }
    uint adj = best << shift;
    adj |= metal::simd_shuffle_down(adj, 1);
    adj |= metal::simd_shuffle_down(adj, 2);
    adj |= metal::simd_shuffle_down(adj, 4);
    if ((i & 7u) == 0u) corrected[i >> 3] = adj;
"""


@lru_cache(None)
def kernel():
    return mx.fast.metal_kernel(
        name='bw_e4m3_search', header=_HEADER, source=_KERNEL,
        input_names=['w', 'native_q', 'scale', 'diag', 'upper'],
        output_names=['screened', 'picked', 'corrected'])


def decode_e4m3(u):
    """Exact non-NaN FP8 E4M3 value matching MLX 0.32.1 nvfp4 scales."""
    sign = -1.0 if (u & 0x80) else 1.0
    exp = (u >> 3) & 15
    man = u & 7
    if exp == 0:
        return sign * (man / 8.0) * (2.0 ** -6)
    return sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))


def metrics(x, feedback):
    x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    energy = mx.mean(x * x, axis=0)
    if not feedback:
        return energy, None, mx.zeros((1,))
    a = x.reshape(x.shape[0], -1, 16).transpose(1, 0, 2)
    h = (a.transpose(0, 2, 1) @ a) / x.shape[0]
    lam = mx.maximum(energy.reshape(-1, 16).mean(1), 1e-12) * DAMP
    h = h + lam[:, None, None] * mx.eye(16)
    with mx.stream(mx.cpu):
        u = mx.linalg.cholesky(mx.linalg.inv(h), upper=True)
        u = u / mx.diagonal(u, axis1=-2, axis2=-1)[:, :, None]
        mx.eval(u)
    if not mx.all(mx.isfinite(u)).item():
        raise FloatingPointError('invalid NVFP4 GPTQ factor')
    return energy, h, u


def block_cost(w, q, s, h):
    err = w.astype(mx.float32) - mx.dequantize(q, s, dtype=mx.float32, **NV)
    err = err.reshape(w.shape[0], -1, 16).transpose(1, 0, 2)
    return mx.sum((err @ h) * err, axis=-1).T


def _tile(w, stats, down_steps, up_steps):
    diag, h, upper = stats
    q, s = mx.quantize(w, **NV)
    screened, picked, corrected = kernel()(
        inputs=[w, q, s, diag, upper],
        template=[('NDOWN', down_steps), ('NUP', up_steps), ('FEEDBACK', h is not None)],
        grid=(w.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[q.shape, s.shape, q.shape],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint32])
    wins = mx.array(0)
    if h is not None:
        orig = block_cost(w, q, s, h)
        plain = block_cost(w, screened, picked, h)
        gptq = block_cost(w, corrected, picked, h)
        use = gptq < mx.minimum(orig, plain)
        keep = orig <= mx.minimum(plain, gptq)
        wins = use.sum()
        def choose(mask, a, b):
            return mx.where(mask[..., None], a.reshape(*s.shape, 2),
                            b.reshape(*s.shape, 2)).reshape(q.shape)
        screened = choose(keep, q, choose(use, corrected, screened))
        picked = mx.where(keep, s, picked)
    delta = picked.astype(mx.int32) - s.astype(mx.int32)
    counts = mx.stack([
        (delta == 0).sum(),
        (delta > 0).sum(),
        (delta < 0).sum(),
        (s == 0).sum(),
        ((s == 0) & (picked > 0)).sum(),
        ((s > 0) & (picked == 0)).sum(),
        wins.astype(mx.uint32),
    ])
    mx.eval(screened, picked, counts)
    return screened, picked, counts


def optimize_nvfp4_blocks(w, x, feedback=False, down_steps=DOWN_STEPS, up_steps=UP_STEPS):
    """Return native NVFP4 packed weights and FP8 E4M3 scale bytes with decision counts."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise RuntimeError('Metal is required for offline NVFP4 search')
    if w.ndim != 2 or w.shape[1] % 16 or x.shape[-1] != w.shape[-1] or not x.size:
        raise ValueError('expected matching nonempty activations and block-16 weights')
    stats = metrics(x, feedback)
    chunks = []
    step = max(1, 4_194_304 // w.shape[1])
    for i in range(0, w.shape[0], step):
        chunks.append(_tile(w[i:i + step], stats, down_steps, up_steps))
    q, s, counts = (mx.concatenate(v, axis=0) if j < 2 else mx.stack(v).sum(0)
                    for j, v in enumerate(zip(*chunks)))
    mx.eval(q, s, counts)
    n = counts.tolist()
    if n[0] + n[1] + n[2] != s.size:
        raise ArithmeticError('unexpected NVFP4 scale count mismatch')
    return q, s, dict(
        blocks=s.size,
        unchanged=n[0],
        shifted_up=n[1],
        shifted_down=n[2],
        native_zero=n[3],
        rescued_from_zero=n[4],
        pruned_to_zero=n[5],
        feedback_wins=n[6],
    )


def lift_nvfp4(net, m_max=6, k_max=3, ceiling=2048.0):
    """Exact power-of-two scalar fold (Max κ = 1.0) lifting weights out of E4M3 subnormals."""
    from .precond import apply_site, sites
    exps = []
    for b in net.model.layers:
        a, m = b.self_attn, b.mlp
        def safe(ws, cap_e):
            pk = max(float(mx.max(mx.abs(w)).item()) for w in ws)
            return max(0, min(cap_e, int(math.floor(math.log2(ceiling / pk))))) if pk > 0 else 0
        m_qk = safe([a.q_proj.weight, a.k_proj.weight], m_max)
        m_v = safe([a.v_proj.weight], m_max)
        k_vo = min(safe([a.o_proj.weight], k_max), m_qk // 2)
        m_qkv = min(m_qk, m_v + k_vo)
        m_g = safe([m.gate_proj.weight], m_max)
        m_u = safe([m.up_proj.weight], m_max)
        k_ud = min(safe([m.down_proj.weight], k_max), m_g // 2)
        m_gu = min(m_g, m_u + k_ud)
        for key, e in (('qkv', m_qkv), ('vo', k_vo), ('gu', m_gu), ('ud', k_ud)):
            if e:
                n = sites(b)[key][0].weight.shape[0]
                apply_site(b, key, mx.full((n,), 2.0 ** (-e), dtype=mx.float32))
        exps.append(dict(qkv=m_qkv, vo=k_vo, gu=m_gu, ud=k_ud))
    mx.eval(net.parameters())
    return exps


def pack(layer, x, feedback=False, down_steps=DOWN_STEPS, up_steps=UP_STEPS):
    q, s, report = optimize_nvfp4_blocks(layer.weight, x, feedback, down_steps, up_steps)
    cls = nn.QuantizedEmbedding if isinstance(layer, nn.Embedding) else nn.QuantizedLinear
    if cls is nn.QuantizedEmbedding:
        packed = cls(*layer.weight.shape, **NV)
    else:
        packed = cls(*layer.weight.shape[::-1], bias=False, **NV)
    packed.weight, packed.scales = q, s
    if 'bias' in layer:
        packed.bias = layer.bias
    return packed, report
