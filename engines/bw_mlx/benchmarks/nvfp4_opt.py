"""Fresh matched v0.3 NVFP4 measurements on Qwen2.5-0.5B and Qwen2.5-3B."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mlx.core as mx
from bw_mlx import __version__
from bw_mlx.bench import SPEED, variant, write_json, memory_policy, cleanup
from bw_mlx.data import corpus
from bw_mlx.tokenizer import Tokenizer

METHODS = ['bf16', 'mlx_default', 'sq_weight', 'bw_fold',
           'nvfp4_lift', 'nvfp4_e4m3_clip', 'nvfp4_e4m3']
SOURCES = {'0.5B': ('replay', 'qwen05'), '3B': ('scale_models/qwen2.5-3b', 'qwen3')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=ROOT.parent / '02_mxfp4_rotation/.cache')
    parser.add_argument('--out', type=Path, default=ROOT / 'benchmarks/nvfp4_opt_results.json')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    memory_policy()
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError('Metal required')
    (ROOT / '.work').mkdir(exist_ok=True)
    files = sorted((ROOT / 'bw_mlx').glob('*.py'))
    spec = dict(
        version=__version__, mlx=mx.__version__, python=platform.python_version(),
        device=mx.device_info(), mode='nvfp4', methods=METHODS,
        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        speed_prompt=SPEED, repeats=3, decode_steps=63, warmup_generated_tokens=6,
        aggregation='median synchronous greedy; first token belongs to prefill; no EOS stop',
        disk='weights_disk_bytes, incl safetensors headers; folder_bytes also includes metadata',
        gap='100*(mlx_default - method)/(mlx_default - bf16), per domain in PPL units',
        model_order=list(SOURCES),
    )
    if args.out.exists() and not args.resume:
        raise FileExistsError(args.out)
    data = json.loads(args.out.read_bytes()) if args.out.exists() else dict(spec=spec, models={})
    assert data['spec'] == spec
    for tag, (sub, baseline) in SOURCES.items():
        p = args.cache / sub
        tok = Tokenizer(p)
        cal, ev, manifest = corpus(tok, args.cache)
        prior = json.loads((ROOT / 'benchmarks' / f'{baseline}.json').read_bytes())
        assert prior['spec']['corpus'] == manifest and manifest['targets_per_domain'] == 2040
        entry = data['models'].setdefault(tag, dict(source=str(p.resolve()), corpus=manifest, rows=[]))
        assert entry['corpus'] == manifest and entry['source'] == str(p.resolve())
        rows = entry['rows']
        for i, method in enumerate(METHODS):
            if i < len(rows):
                assert rows[i]['method'] == method
                continue
            cleanup()
            print(time.strftime('%H:%M:%S'), tag, method, flush=True)
            row = variant(p, method, None if method == 'bf16' else 'nvfp4', tok, cal, ev, manifest,
                          None, ROOT / '.work', 3, 64)
            cleanup()
            assert len(row['conditions']) == (24 if tag == '0.5B' else 36)
            assert all(row[k]['targets'] == 2040 for k in ('wt2', 'python'))
            if method in ('nvfp4_lift', 'nvfp4_e4m3_clip', 'nvfp4_e4m3'):
                assert row['max_kappa'] == 1.0
            rows.append(row)
            if i:
                for domain in ('wt2', 'python'):
                    ref = rows[1][domain]['ppl']
                    row[domain]['gap_closed_pct'] = 100 * (ref - row[domain]['ppl']) / (ref - rows[0][domain]['ppl'])
            write_json(args.out, data)
            assert json.loads(args.out.read_bytes())['models'][tag]['rows'][-1] == json.loads(json.dumps(row))
            print(tag, method, *(row[k] for k in (
                'weights_disk_bytes', 'peak_build_gb', 'peak_metal_gb',
                'decode_tok_s', 'calibration_s', 'max_kappa', 'reload_max_logit_diff')),
                row['wt2']['ppl'], row['python']['ppl'], flush=True)
    data['complete'] = True
    write_json(args.out, data)
    print('DONE', args.out, args.out.stat().st_size)


if __name__ == '__main__':
    main()
