"""One resident variant; synchronized timings and fixed contiguous test windows."""
import io
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import tempfile
import time

import mlx.core as mx
import mlx.nn as nn

from .model import (Model, GROUP, load_model, generate_stream, flat, model_bytes, cleanup,
                    memory_policy, shards)
from .precond import convert, save_quantized, load_quantized, METHODS
from .data import corpus
from .tokenizer import Tokenizer

SPEED = 'Apple silicon uses unified memory. One practical advantage of this design is'
PROMPTS = {'english':'The three main differences between a river and a lake are',
           'python':'def fibonacci(n: int) -> int:\n    """Return the nth Fibonacci number."""\n'}


def write_json(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def ppl(net, samples):
    nll, n = [], 0
    for sample in samples:
        x = mx.array([sample])
        logits = net(x[:, :-1])[0].astype(mx.float32)
        losses = nn.losses.cross_entropy(logits, x[0, 1:], reduction='sum')
        nll.append(losses.item())
        n += len(sample)-1
    return {'ppl':math.exp(math.fsum(nll)/n),'targets':n,'window_nll':nll}


def measure(net, tok, ev, repeats, steps):
    ids = tok.encode(SPEED, add_special_tokens=True)
    list(generate_stream(net, ids, 6))
    mx.synchronize()
    mx.reset_peak_memory()
    active = mx.get_active_memory()
    runs = []
    for _ in range(repeats):
        stat = {}
        decoded = list(generate_stream(net, ids, steps, stats=stat))
        stat['token_ids'] = decoded
        runs.append(stat)
    result = dict(runs=runs, active_gb=active/1e9,
                  peak_metal_gb=max(active,mx.get_peak_memory())/1e9,
                  decode_tok_s=statistics.median(r['decode_tok_s'] for r in runs),
                  prefill_tok_s=statistics.median(r['prefill_tok_s'] for r in runs))
    result['examples'] = {}
    for kind, prompt in PROMPTS.items():
        gen = list(generate_stream(net,tok.encode(prompt,add_special_tokens=True),48,stop=tok.stop))
        result['examples'][kind] = dict(prompt=prompt,completion=tok.decode(gen),token_ids=gen)
    for name, samples in ev.items():
        result[name] = ppl(net,samples)
    result['peak_including_ppl_gb'] = mx.get_peak_memory()/1e9
    return result


def pack_info(net, source, dest, meta):
    t = time.perf_counter()
    save_quantized(net, source, dest, meta)
    return dict(write_s=time.perf_counter()-t,
                weights_disk_bytes=(dest/'model.safetensors').stat().st_size,
                folder_bytes=sum(f.stat().st_size for f in dest.iterdir()))


def variant(source, method, mode, tok, cal, ev, manifest, demo, work, repeats, steps):
    cleanup()
    mx.reset_peak_memory()
    t = time.perf_counter()
    net = load_model(source)
    row = dict(method=method,mode=mode,group_size=GROUP.get(mode),
               dense_load_s=time.perf_counter()-t,calibration_s=0.,
               weights_disk_bytes=sum(f.stat().st_size for f in shards(source)))
    with tempfile.TemporaryDirectory(dir=work) as d:
        path = source
        if method != 'bf16':
            meta = convert(net, cal, method, mode)
            meta['calibration_sha256'] = manifest['cal_sha']
            for key in ('calibration_s','search','conditions','blocks','rotation','damping','exponents','lift','e4m3_range'):
                if key in meta:
                    row[key] = meta[key]
            path = demo or Path(d)/'pack'
            if shutil.disk_usage(path.parent).free > 18_150_000_000 + model_bytes(net):
                row.update(pack_info(net, source, path, meta))
                row['serialization'] = 'disk'
                row['free_after_save'] = shutil.disk_usage(path).free
            elif demo:
                raise OSError('not enough free space for demo plus 18 GB reserve')
            else:
                # A file-like object produces the same safetensors payload.
                # This is NOT a directory export or a disk throughput test.
                t = time.perf_counter()
                buf = io.BytesIO()
                config = json.dumps(net.config)
                mx.save_safetensors(buf, flat(net), metadata={'format':'mlx'})
                row.update(serialization='memory',weights_disk_bytes=buf.tell(),
                           write_s=time.perf_counter()-t)
                buf.seek(0)
        else:
            row['serialization'] = 'source disk'
            row['conditions'] = [dict(qkv=1.,gu=1.,ud=1.,vo=1.) for _ in net.model.layers]
        row['peak_build_gb'] = mx.get_peak_memory()/1e9
        probe = mx.array([tok.encode(SPEED, add_special_tokens=True)])
        before = net(probe,last=True)
        mx.eval(before)
        del net
        cleanup()
        t = time.perf_counter()
        if row['serialization']=='memory':
            net = Model(json.loads(config))
            nn.quantize(net, group_size=meta['group_size'],bits=4,mode=mode)
            weights = mx.load(buf,format='safetensors')
            net.load_weights(list(weights.items()),strict=True)
            net.eval()
            mx.eval(net.parameters())
            buf.close()
            del weights
        else:
            net = load_model(path) if method=='bf16' else load_quantized(path)
        row['reload_s'] = time.perf_counter()-t
        after = net(probe,last=True)
        row['reload_max_logit_diff'] = mx.abs(before-after).max().item()
        if row['reload_max_logit_diff'] != 0:
            raise AssertionError('export changed logits')
        row['peak_through_reload_gb'] = mx.get_peak_memory()/1e9
        del before, after
    row['max_kappa'] = max(max(site.values()) for site in row['conditions'])
    row['model_bytes'] = model_bytes(net)
    cleanup()
    row.update(measure(net, tok, ev, repeats, steps))
    if max(row[k] for k in ('peak_through_reload_gb','peak_metal_gb','peak_including_ppl_gb')) >= 9:
        raise MemoryError('9 GB measured peak exceeded')
    return row


def benchmark(source, cache, out, modes=tuple(GROUP), demo=None, windows=8, repeats=3,
              steps=64, methods=None, resume=False):
    if not mx.metal.is_available() or mx.default_device()!=mx.gpu:
        raise RuntimeError('Metal GPU required')
    if not modes or set(modes)-GROUP.keys() or steps<2 or repeats<1:
        raise ValueError('invalid benchmark parameters')
    source, out = Path(source), Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and not resume:
        raise FileExistsError(out)
    memory_policy()
    cfg=json.loads((source/'config.json').read_bytes())
    tok=Tokenizer(source)
    cal,ev,manifest=corpus(tok,cache,windows)
    if methods is None:
        methods = [m for m in METHODS if m!='bw_cs_diag' or cfg['hidden_size']<2048]
    spec = dict(model=str(source.resolve()),device=mx.device_info(),mlx=mx.__version__,
                python=platform.python_version(),corpus=manifest,speed_prompt=SPEED,
                repeats=repeats,decode_steps=steps-1,warmup_generated_tokens=6,
                methods=list(methods),modes=list(modes),group_sizes=GROUP,
                aggregation='median; synchronous; first token belongs to prefill; no EOS in speed test')
    data=json.loads(out.read_bytes()) if out.exists() else dict(spec=spec,rows=[])
    if spec!=data['spec']:
        raise ValueError('resume protocol mismatch')
    jobs=[('bf16',None)]+[(m,mode) for mode in modes for m in methods]
    for i,(method,mode) in enumerate(jobs):
        if i<len(data['rows']):
            if (method,mode)!=(data['rows'][i]['method'],data['rows'][i]['mode']):
                raise ValueError('row mismatch')
            continue
        print(time.strftime('%H:%M:%S'),source.name,mode,method,flush=True)
        dest = Path(demo) if demo and (method,mode)==('bw_fold','mxfp4') else None
        row=variant(source,method,mode,tok,cal,ev,manifest,dest,out.parent,repeats,steps)
        data['rows'].append(row)
        write_json(out,data)
        print(row['model_bytes'],row['peak_build_gb'],row['peak_metal_gb'],row['decode_tok_s'],
              row['calibration_s'],row['wt2']['ppl'],row['python']['ppl'],flush=True)
        cleanup()
    return data
