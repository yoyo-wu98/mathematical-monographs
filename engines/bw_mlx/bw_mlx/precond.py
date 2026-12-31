"""Offline-only column balancing and target-quantizer search; no inference hooks."""
import json
import math
import shutil
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn

from .model import GROUP, flat, load_model, model_bytes
from .tokenizer import tokenizer_dir

METHODS = ('mlx_default', 'sq_fold', 'bw_cs_diag', 'bw_fold')
CONTROLS = ('sq_weight', 'cs_weight')
ROTATED = ('mxfp4_rot','bw_mxfp4_opt')
SPECIAL = ROTATED + ('mxfp4_e8m0_clip','mxfp4_e8m0','sq_cap4')
NV_SPECIAL = ('nvfp4_e4m3_clip', 'nvfp4_e4m3', 'nvfp4_lift', 'nvfp4_lift_e4m3_clip')
ALL_METHODS = METHODS + CONTROLS + SPECIAL + NV_SPECIAL
# Powers of two make the *fold* exact in BF16 (in the normal range). Both
# directions: bw_precond D multiplies W; the requested explicit s multiplies X.
GRID = ((0., 0.), (-.25, -.25), (-.5, -.5), (.25, .25), (.5, .5))
CLIPS = (.875, .75)


def sites(b):
    a, m = b.self_attn, b.mlp
    return {'qkv': (b.input_layernorm, [a.q_proj, a.k_proj, a.v_proj]),
            'gu': (b.post_attention_layernorm, [m.gate_proj, m.up_proj]),
            'vo': (a.v_proj, [a.o_proj]), 'ud': (m.up_proj, [m.down_proj])}


def expand(s, attn):
    # HF repeats each KV head contiguously, not the whole KV sequence.
    return mx.repeat(s.reshape(attn.kv, attn.d), attn.h//attn.kv, axis=0).reshape(-1)


def apply_site(b, key, s):
    before, after = sites(b)[key]
    def mul(t, f):
        return (t.astype(mx.float32)*f).astype(t.dtype)
    before.weight = mul(before.weight, s if before.weight.ndim == 1 else s[:, None])
    if 'bias' in before:
        before.bias = mul(before.bias, s)
    scale = expand(s, b.self_attn) if key == 'vo' else s
    for layer in after:
        w = layer.weight
        layer.weight = (w.astype(mx.float32)/scale).astype(w.dtype)


def _moments(x, ws, attn, peak):
    def reduce(a):
        return mx.max(mx.abs(a), axis=0) if peak else mx.mean(mx.square(a.astype(mx.float32)), axis=0)
    def stat(z):
        if attn is not None:
            z = z.reshape(-1, attn.kv, attn.h//attn.kv, attn.d)
            z = z.transpose(0, 2, 1, 3).reshape(-1, attn.kv*attn.d)
        v = reduce(z)
        return mx.maximum(v.astype(mx.float32) if peak else mx.sqrt(v), 1e-8)
    return stat(x), stat(mx.concatenate(ws, 0) if len(ws)>1 else ws[0])


def cs_diagonal(act_rms, weight_rms):
    """Fourth root of the ratio of diagonal second moments."""
    return mx.sqrt(act_rms / weight_rms)


def _scaled(a, w, gamma, beta, limit=6):
    if gamma == beta == 0:
        return mx.ones_like(a)
    v = gamma * mx.log2(a) - beta * mx.log2(w)
    return mx.power(2., mx.clip(mx.round(v - mx.mean(v)), -limit, limit))


def _simulate(w, mode):
    g = GROUP[mode]
    q = mx.quantize(w, group_size=g, bits=4, mode=mode)
    return mx.dequantize(*q, group_size=g, bits=4, mode=mode).astype(w.dtype)


def _loss(x, w, candidate, s, rows, mode):
    # ||X @ (W - diag(rows)^-1 deq(q(candidate)) diag(s))^T||² per output.
    est = _simulate(candidate, mode).astype(mx.float32)
    if rows is not None:
        est = est / rows[:, None]
    error = x @ (w.astype(mx.float32) - est*s).T
    return mx.mean(mx.square(error), axis=0)


def _candidate(w, s, rows):
    z = w / s.astype(w.dtype)
    return z if rows is None else z * rows[:, None].astype(w.dtype)


def _clip(x, w, candidate, s, rows, mode):
    """Screen independent group clips; accept rows only on true output error."""
    g = GROUP[mode]
    z = candidate.reshape(candidate.shape[0], -1, g)
    peak = mx.max(mx.abs(z), axis=-1, keepdims=True)
    act = (mx.mean(mx.square(x), axis=0)*mx.square(s)).reshape(1, -1, g)
    def score(v):
        dq = _simulate(v.reshape(w.shape), mode).reshape(z.shape)
        return mx.sum(mx.square((dq-z).astype(mx.float32))*act, axis=-1, keepdims=True)
    best = z
    err = score(z)
    base = _loss(x, w, candidate, s, rows, mode)
    mx.eval(err, base, peak)
    for r in CLIPS:
        bound = peak*r
        v = mx.minimum(mx.maximum(z, -bound), bound)
        e = score(v)
        best = mx.where(e < err, v, best)
        err = mx.minimum(e, err)
        mx.eval(best, err)
    best = best.reshape(w.shape)
    loss = _loss(x, w, best, s, rows, mode)
    picked = mx.where((loss < base)[:, None], best, candidate)
    result = mx.minimum(loss, base).sum()
    mx.eval(picked, result)
    return picked, result.item()


def search(b, key, x, mode, row_scale=None, clip=True, limit=6):
    """Exact finite scale grid, then greedy group clipping with an exact row guard."""
    attn = b.self_attn if key == 'vo' else None
    layers = sites(b)[key][1]
    ws = [l.weight for l in layers]
    rows = [None]*(len(ws)-1) + [row_scale]
    a, w = _moments(x, ws, attn, False)
    x = x.astype(mx.float32)
    mx.eval(x, a, w)
    def evaluate(s, mult):
        cost = sum(_loss(x, t, _candidate(t, s, r), s, r, mode).sum()
                   for t, r in zip(ws, mult))
        return cost.item()
    def full(s):
        return expand(s, attn) if attn else s
    scales = [_scaled(a, w, *power, limit=limit) for power in GRID]
    scores = [evaluate(full(s), rows) for s in scales]
    ref = scores[0] if row_scale is None else evaluate(full(scales[0]), [None]*len(ws))
    idx = min(range(len(scores)), key=scores.__getitem__)
    s = full(scales[idx])
    winners = [_candidate(t, s, r) for t, r in zip(ws, rows)]
    total = scores[idx]
    if clip:
        total = 0.
        for i, t in enumerate(ws):
            winners[i], cost = _clip(x, t, winners[i], s, rows[i], mode)
            total += cost
    n = sum(t.shape[0] for t in ws)
    if not all(map(math.isfinite, [ref, total, *scores])):
        raise FloatingPointError(key)
    return scales[idx], winners, dict(identity_mse=ref/n, grid_mse=[e/n for e in scores],
                                      choice=idx, mse=total/n)


def condition(s):
    if s is None:
        return 1.
    lo, hi = mx.min(s).item(), mx.max(s).item()
    if not (0 < lo <= hi < math.inf):
        raise FloatingPointError('invalid fold scale')
    return hi/lo


def fold_block(b, cap, method, mode, clip=True, conditions=None):
    if conditions is None:
        conditions = {}
    audit = {}
    for first, last in [('qkv','vo'), ('gu','ud')]:
        if method != 'bw_fold':
            for key in [first, last]:
                x = cap[key].reshape(-1, cap[key].shape[-1])
                a, w = _moments(x, [l.weight for l in sites(b)[key][1]],
                                b.self_attn if key == 'vo' else None, method in ('sq_fold', 'sq_weight', 'sq_cap4'))
                d = cs_diagonal(a, w)
                if method=='sq_cap4':
                    center = mx.power(2., mx.round(mx.mean(mx.log2(d))))
                    d = mx.clip(d, center/2, center*2)
                scale = 1/d if method in CONTROLS else d
                conditions[key] = condition(scale)
                apply_site(b, key, scale)
            continue
        def choose(k, rows=None):
            return search(b, k, cap[k].reshape(-1, cap[k].shape[-1]), mode, rows, clip)
        r, tail, a = choose(last)
        s, front, h = choose(first, r)
        # In a shared producer (V or up) row scaling might change the quantizer.
        # Compare against both untouched sites, reverting the pair if necessary.
        fallback = any(z['mse'] > z['identity_mse'] for z in (a, h))
        for k, z in [(first, h), (last, a)]:
            z['reverted_pair'] = fallback
            if fallback:
                z['mse'] = z['identity_mse']
            audit[k] = z
        if fallback:
            continue
        conditions.update({first:condition(s), last:condition(r)})
        apply_site(b, first, s)
        apply_site(b, last, r)
        for key, winner in [(first, front), (last, tail)]:
            for layer, weight in zip(sites(b)[key][1], winner):
                layer.weight = weight
    mx.eval(b.parameters())
    return audit


def convert(net, tokens, method='bw_fold', mode='mxfp4', *, pack=True, clip=True):
    if (method not in ALL_METHODS or mode not in GROUP
            or (method in SPECIAL and mode != 'mxfp4')
            or (method in NV_SPECIAL and mode != 'nvfp4')):
        raise ValueError((method, mode))
    if isinstance(net.model.embed_tokens, nn.QuantizedEmbedding):
        raise ValueError('input is already packed')
    start = time.perf_counter()
    args = dict(bits=4, group_size=GROUP[mode], mode=mode)
    audit = []
    conditions = []
    folding = method not in ('mlx_default','mxfp4_rot')
    if method in SPECIAL and method!='sq_cap4':
        return specialized(net,tokens,method,pack,start)
    if method in NV_SPECIAL:
        return specialized_nvfp4(net, tokens, method, pack, start)
    if folding:
        x = net.model.embed_tokens(mx.array(tokens))
        mx.eval(x)
    for b in net.model.layers:
        k = dict.fromkeys(sites(b),1.)
        conditions.append(k)
        if folding:
            cap = {}
            x = b(x, capture=cap)
            mx.eval(x, cap)
            audit.append(fold_block(b, cap, method, mode, clip=clip and pack, conditions=k))
            if method == "sq_cap4" and max(k.values())>4:
                raise ArithmeticError(k)
            del cap
        if pack:
            nn.quantize(b, **args)
            mx.eval(b.parameters())
    if pack:
        # Same default predicate as nn.quantize(net), staged to free dense blocks.
        nn.quantize(net, **args)
        mx.eval(net.parameters())
    return dict(method=method, **args, calibration_s=time.perf_counter()-start,
                grid=GRID if method=='bw_fold' else [], clips=CLIPS if method=='bw_fold' and clip and pack else [],
                search=audit, conditions=conditions, model_bytes=model_bytes(net), mlx=mx.__version__)


def save_quantized(net, source, out, meta):
    p, dest = Path(source), Path(out)
    arrays = flat(net)
    if not isinstance(net.model.embed_tokens, nn.QuantizedEmbedding):
        raise ValueError('expected packed model')
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if shutil.disk_usage(dest.parent).free < model_bytes(net) + 500_000_000:
        raise OSError('insufficient free disk space')
    tok = tokenizer_dir(source)
    dest.mkdir()
    try:
        for folder, names in [(p, ('config.json', 'generation_config.json')),
                              (tok, ('tokenizer.json','tokenizer_config.json','special_tokens_map.json',
                                     'merges.txt','vocab.json'))]:
            for name in names:
                if (folder/name).is_file():
                    shutil.copyfile(folder/name, dest/name)
        if meta['method'] in ROTATED:
            (dest/'config.json').write_text(json.dumps(net.config,indent=2)+'\n')
        mx.save_safetensors(str(dest/'model.safetensors'), arrays, metadata={'format':'mlx'})
        (dest/'bw_quant_meta.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    except BaseException:
        shutil.rmtree(dest)
        raise


def load_quantized(path):
    if not (Path(path)/'bw_quant_meta.json').is_file():
        raise ValueError('expected bw_quant_meta.json')
    return load_model(path)


def specialized(net, tokens, method, packing, start):
    """Capture dense, post-rotation inputs. Mutate/pack each block after capture."""
    from .rotation import rotate_dense
    from .mxfp4 import pack, MX, DAMP, STEPS
    rot = rotate_dense(net) if method in ROTATED else None
    feedback = method != 'mxfp4_e8m0_clip'
    optimize = method != 'mxfp4_rot'
    fold = method == 'bw_mxfp4_opt'
    audit, conditions, reports = [], [], {}
    if optimize:
        if not tokens:
            raise ValueError('calibration tokens required')
        x = net.model.embed_tokens(mx.array(tokens))
        mx.eval(x)
    for i,b in enumerate(net.model.layers):
        k = dict.fromkeys(sites(b), 1.)
        conditions.append(k)
        if not optimize:
            if packing:
                nn.quantize(b, **MX)
                mx.eval(b.parameters())
            continue
        cap = {}
        x = b(x,capture=cap)
        mx.eval(x,cap)
        record = {}
        if fold:
            for key in ('vo','ud'):
                # Producer row scaling is dyadic. Only consumer columns mix
                # scales within a block. Score those on the native quantizer.
                z = cap[key]
                s, candidates, record[key] = search(b,key,z.reshape(-1,z.shape[-1]),
                                           'mxfp4',clip=False,limit=1)
                del candidates
                k[key] = condition(s)
                if k[key]>4 or record[key]['mse']>record[key]['identity_mse']:
                    raise ArithmeticError('bounded search invariant')
                apply_site(b,key,s)
                cap[key] = z * (expand(s,b.self_attn) if key=='vo' else s)
                mx.eval(b.parameters(),cap[key])
        audit.append(record)
        if packing:
            for key, parent, names in (
                ('qkv',b.self_attn,('q_proj','k_proj','v_proj')),
                ('vo',b.self_attn,('o_proj',)),
                ('gu',b.mlp,('gate_proj','up_proj')),
                ('ud',b.mlp,('down_proj',)),
            ):
                for name in names:
                    path = f'{i}.{name}'
                    layer,reports[path] = pack(getattr(parent,name),cap[key],feedback)
                    setattr(parent,name,layer)
                    del layer
        del cap
    if packing and optimize:
        z = net.model.norm(x)
        mx.eval(z)
        if 'lm_head' in net:
            net.lm_head, reports['lm_head'] = pack(net.lm_head,z,feedback)
            # Untied lookup tables have no linear input. Use native MXFP4.
            net.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(
                net.model.embed_tokens, **MX)
        else:
            net.model.embed_tokens,reports['tied_head'] = pack(
                net.model.embed_tokens,z,feedback)
        mx.eval(net.parameters())
    elif packing:
        nn.quantize(net,**MX)
        mx.eval(net.parameters())
    return dict(method=method, **MX, calibration_s=time.perf_counter()-start,
                search=audit, conditions=conditions, rotation=rot,
                grid=GRID if fold else [], clips=[], exponents=STEPS if optimize else [],
                damping=DAMP if optimize and feedback else None, blocks=reports,
                model_bytes=model_bytes(net), mlx=mx.__version__)


def specialized_nvfp4(net, tokens, method, packing, start):
    """Offline NVFP4 FP8 E4M3 scale search and/or exact power-of-two subnormal lift."""
    from .nvfp4 import pack, lift_nvfp4, NV, DAMP, DOWN_STEPS, UP_STEPS
    do_lift = method in ('nvfp4_lift', 'nvfp4_lift_e4m3_clip')
    optimize = method != 'nvfp4_lift'
    feedback = method == 'nvfp4_e4m3'
    down_steps = 16 if method == 'nvfp4_lift_e4m3_clip' else DOWN_STEPS
    lift_exps = lift_nvfp4(net) if do_lift else None
    conditions = [dict.fromkeys(sites(b), 1.) for b in net.model.layers]
    reports = {}
    if optimize:
        if not tokens:
            raise ValueError('calibration tokens required')
        x = net.model.embed_tokens(mx.array(tokens))
        mx.eval(x)
        for i, b in enumerate(net.model.layers):
            cap = {}
            x = b(x, capture=cap)
            mx.eval(x, cap)
            if packing:
                for key, parent, names in (
                    ('qkv', b.self_attn, ('q_proj', 'k_proj', 'v_proj')),
                    ('vo', b.self_attn, ('o_proj',)),
                    ('gu', b.mlp, ('gate_proj', 'up_proj')),
                    ('ud', b.mlp, ('down_proj',)),
                ):
                    for name in names:
                        path = f'{i}.{name}'
                        layer, reports[path] = pack(
                            getattr(parent, name), cap[key], feedback, down_steps, UP_STEPS)
                        setattr(parent, name, layer)
                        del layer
            del cap
        if packing:
            z = net.model.norm(x)
            mx.eval(z)
            if 'lm_head' in net:
                net.lm_head, reports['lm_head'] = pack(
                    net.lm_head, z, feedback, down_steps, UP_STEPS)
                net.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(
                    net.model.embed_tokens, **NV)
            else:
                net.model.embed_tokens, reports['tied_head'] = pack(
                    net.model.embed_tokens, z, feedback, down_steps, UP_STEPS)
            mx.eval(net.parameters())
    elif packing:
        for b in net.model.layers:
            nn.quantize(b, **NV)
            mx.eval(b.parameters())
        nn.quantize(net, **NV)
        mx.eval(net.parameters())
    return dict(method=method, **NV, calibration_s=time.perf_counter() - start,
                search=[], conditions=conditions, lift=lift_exps,
                e4m3_range=dict(down=down_steps, up=UP_STEPS, zero=True) if optimize else None,
                damping=DAMP if optimize and feedback else None, blocks=reports,
                model_bytes=model_bytes(net), mlx=mx.__version__)
