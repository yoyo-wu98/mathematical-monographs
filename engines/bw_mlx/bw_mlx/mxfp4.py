"""Offline-only Metal E8M0 search + optional block-local damped GPTQ."""
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

MX = dict(mode='mxfp4', group_size=32, bits=4)
STEPS = (0, -1, -2, 1)
DAMP = 0.1

# Single SIMD group per 32 weights. Natural codes and exponents come from
# mx.quantize, not a reconstruction of its (version-dependent) scale rule.
# The additional +1 catches saturation from round-to-nearest log2 scales.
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
"""
_KERNEL = r"""
    uint i = thread_position_in_grid.x, j = i % 32, b = i / 32;
    uint col = i % w_shape[1];
    float val = float(w[i]), energy = diag[col];
    int e = int(scale[b]);
    uint shift = (i % 8) * 4;
    uint best = (uint(native_q[i/8]) >> shift) & 15u;
    float unit = metal::exp2(float(e-127));
    float diff = val - bw_value(best)*unit;
    float cost = metal::simd_sum(energy*diff*diff);
    int chosen = e;
    for (int t=0; t<3 && e!=0; ++t) {
        int step = (t==2) ? 1 : -1-t;
        int candidate = metal::clamp(e + step, 0, 254);
        float s = metal::exp2(float(candidate-127));
        uint k = bw_code(val / s);
        float r = val - bw_value(k)*s;
        float test = metal::simd_sum(energy*r*r);
        if (test < cost) {
            cost = test;
            best = k;
            chosen = candidate;
        }
    }
    if (e == 0) { // zero blocks: do not divide by a subnormal scale
        chosen = e;
        best = (uint(native_q[i/8]) >> shift) & 15u;
    }
    if (j == 0) picked[b] = uchar(chosen);
    uint word = best << shift;
    word |= metal::simd_shuffle_down(word, 1);
    word |= metal::simd_shuffle_down(word, 2);
    word |= metal::simd_shuffle_down(word, 4);
    if ((i % 8) == 0) screened[i/8] = word;
    if (FEEDBACK && chosen != 0) {
        float s = metal::exp2(float(chosen-127));
        float cur = val;
        uint off = (col / 32) * 1024 + j;
        for (ushort a=0; a<32; ++a) {
            uint k = bw_code(cur/s);
            float r = metal::simd_broadcast(cur - bw_value(k)*s, a);
            if (j == a) best = k;
            if (j > a) cur -= r * upper[off+uint(a)*32];
        }
    }
    uint adjusted = best << shift;
    adjusted |= metal::simd_shuffle_down(adjusted, 1);
    adjusted |= metal::simd_shuffle_down(adjusted, 2);
    adjusted |= metal::simd_shuffle_down(adjusted, 4);
    if ((i % 8) == 0) corrected[i/8] = adjusted;
"""


@lru_cache(None)
def kernel():
    return mx.fast.metal_kernel(
        name='bw_e8_search', header=_HEADER, source=_KERNEL,
        input_names=['w','native_q','scale','diag','upper'],
        output_names=['screened','picked','corrected'])


def metrics(x, feedback):
    x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    energy = mx.mean(x*x, axis=0)
    if not feedback:
        return energy, None, mx.zeros((1,))
    a = x.reshape(x.shape[0], -1, 32).transpose(1,0,2)
    h = (a.transpose(0,2,1) @ a) / x.shape[0]
    lam = mx.maximum(energy.reshape(-1,32).mean(1), 1e-12)*DAMP
    h = h + lam[:,None,None]*mx.eye(32)
    # U.T U = inv(H); normalized row i transfers error to columns > i.
    with mx.stream(mx.cpu):
        u = mx.linalg.cholesky(mx.linalg.inv(h), upper=True)
        u = u / mx.diagonal(u, axis1=-2, axis2=-1)[:,:,None]
        mx.eval(u)
    if not mx.all(mx.isfinite(u)).item():
        raise FloatingPointError('invalid GPTQ factor')
    return energy, h, u


def block_cost(w, q, s, h):
    err = w.astype(mx.float32) - mx.dequantize(q, s, dtype=mx.float32, **MX)
    err = err.reshape(w.shape[0], -1, 32).transpose(1,0,2)
    return mx.sum((err @ h)*err, axis=-1).T


def _tile(w, stats):
    diag, h, upper = stats
    q, s = mx.quantize(w, **MX)
    screened, picked, corrected = kernel()(
        inputs=[w, q, s, diag, upper], template=[('FEEDBACK', h is not None)],
        grid=(w.size,1,1), threadgroup=(256,1,1),
        output_shapes=[q.shape, s.shape, q.shape],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint32])
    wins = mx.array(0)
    if h is not None:
        orig = block_cost(w,q,s,h)
        plain = block_cost(w,screened,picked,h)
        gptq = block_cost(w,corrected,picked,h)
        use = gptq < mx.minimum(orig,plain)
        keep = orig <= mx.minimum(plain,gptq)
        wins = use.sum()
        def choose(mask, a, b):
            return mx.where(mask[...,None], a.reshape(*s.shape,4),
                            b.reshape(*s.shape,4)).reshape(q.shape)
        screened = choose(keep,q,choose(use,corrected,screened))
        picked = mx.where(keep,s,picked)
    delta = picked.astype(mx.int32)-s.astype(mx.int32)
    counts = mx.stack([(delta==k).sum() for k in STEPS]+[wins.astype(mx.uint32)])
    mx.eval(screened,picked,counts)
    return screened, picked, counts


def optimize_mxfp4_blocks(w, x, feedback=True):
    """Return native packed weights and E8M0 bytes, with audited decision counts."""
    if mx.default_device()!=mx.gpu or not mx.metal.is_available():
        raise RuntimeError('Metal is required for offline MXFP4 search')
    if w.ndim!=2 or w.shape[1]%32 or x.shape[-1]!=w.shape[-1] or not x.size:
        raise ValueError('expected matching nonempty activations and block-32 weights')
    stats = metrics(x, feedback)
    chunks = []
    step = max(1, 4_194_304 // w.shape[1])
    for i in range(0,w.shape[0],step):
        chunks.append(_tile(w[i:i+step], stats))
    q, s, counts = (mx.concatenate(v,axis=0) if j<2 else mx.stack(v).sum(0)
                    for j,v in enumerate(zip(*chunks)))
    mx.eval(q,s,counts)
    n = counts.tolist()
    if sum(n[:-1])!=s.size:
        raise ArithmeticError('unexpected exponent change')
    return q, s, dict(blocks=s.size, steps=dict(zip(map(str,STEPS), n[:-1])),
                      feedback_wins=n[-1])


def pack(layer, x, feedback):
    q,s,report = optimize_mxfp4_blocks(layer.weight, x, feedback)
    cls = nn.QuantizedEmbedding if isinstance(layer,nn.Embedding) else nn.QuantizedLinear
    if cls is nn.QuantizedEmbedding:
        packed = cls(*layer.weight.shape, **MX)
    else:
        packed = cls(*layer.weight.shape[::-1], bias=False, **MX)
    packed.weight, packed.scales = q,s
    if 'bias' in layer:
        packed.bias = layer.bias
    return packed, report
