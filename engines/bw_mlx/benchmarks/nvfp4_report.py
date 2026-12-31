"""Verify the v0.3 NVFP4 raw traces and render the matched table and SVG chart."""
from pathlib import Path
import math
import hashlib
import statistics
import json
import xml.etree.ElementTree as ET
from html import escape

BASE = Path(__file__).resolve().parent
BLUE = '#155e82'
DARK = '#102f39'
TEAL = '#006c5f'
RED = '#a13d1f'
GRAY = '#47616b'


def verify(data):
    spec = data['spec']
    assert data['complete'] and spec['device']['device_name'] == 'Apple M4 Pro'
    for name, digest in spec['sources'].items():
        assert hashlib.sha256((BASE.parent / 'bw_mlx' / name).read_bytes()).hexdigest() == digest
    assert spec['mode'] == 'nvfp4' and len(spec['methods']) == 7 and set(data['models']) == {'0.5B', '3B'}
    for tag, group in data['models'].items():
        n = 24 if tag == '0.5B' else 36
        rows = group['rows']
        old = 'qwen05.json' if tag == '0.5B' else 'qwen3.json'
        prev = json.loads((BASE / old).read_bytes())
        assert prev['spec']['corpus'] == group['corpus']
        assert [r['method'] for r in rows] == spec['methods']
        for r in rows:
            assert len(r['runs']) == 3 and len(r['conditions']) == n
            assert all(len(run['token_ids']) == 64 for run in r['runs'])
            assert statistics.median(v['decode_tok_s'] for v in r['runs']) == r['decode_tok_s']
            assert r['reload_max_logit_diff'] == 0
            assert r['weights_disk_bytes'] >= r['model_bytes']
            assert max(r[k] for k in ('peak_metal_gb', 'peak_including_ppl_gb', 'peak_through_reload_gb')) < 9
            assert r['max_kappa'] == max(max(layer.values()) for layer in r['conditions'])
            if r['method'] in ('nvfp4_lift', 'nvfp4_e4m3_clip', 'nvfp4_e4m3'):
                assert r['max_kappa'] == 1.0
            if r.get('blocks'):
                assert len(r['blocks']) == n * 7 + 1
                for a in r['blocks'].values():
                    assert a['unchanged'] + a['shifted_up'] + a['shifted_down'] == a['blocks']
                    assert a['feedback_wins'] <= a['blocks']
            for key in ('wt2', 'python'):
                d = r[key]
                assert d['targets'] == 2040 and len(d['window_nll']) == 8
                assert math.isclose(math.exp(math.fsum(d['window_nll']) / 2040), d['ppl'], rel_tol=1e-12)
                if r != rows[0]:
                    b = rows[1][key]['ppl']
                    assert math.isclose(100 * (b - d['ppl']) / (b - rows[0][key]['ppl']), d['gap_closed_pct'])
        print(tag, 'NVFP4 checks passed', len(rows), 'rows')


def markdown(data):
    md = [
        '# NVFP4 • Qwen2.5 / Apple M4 Pro', '',
        'Matched v0.3.0 measurements for native MLX NVFP4 (group size 16, FP8 E4M3 per-block scales, no global tensor scale). Lower PPL is better.',
        'Weights = safetensors including header, decimal GB. Metal = decode peak. Build excludes source load and export.',
        'Gap % = 100 × (mlx_default PPL − row PPL) / (mlx_default PPL − BF16 PPL), separately for each domain. Negative means worse.',
        '', '![NVFP4 Ablation](nvfp4_opt_chart.svg)', '',
    ]
    for tag, group in data['models'].items():
        rows = group['rows']
        md.extend([
            f'## {tag}', '',
            '| Method | Weights GB | Metal GB | Max GB | tok/s | Build s | WT2 | Python | Gap % WT2 / Py | Max κ | Reload Δ | Storage |',
            '|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|',
        ])
        for r in rows:
            peak = max(r[k] for k in ('peak_through_reload_gb', 'peak_including_ppl_gb', 'peak_metal_gb'))
            gap = '—' if r == rows[0] else ' / '.join(f"{r[k]['gap_closed_pct']:.4f}" for k in ('wt2', 'python'))
            md.append(
                f"| {r['method']} | {r['weights_disk_bytes']/1e9:.9f} | {r['peak_metal_gb']:.6f} | "
                f"{peak:.6f} | {r['decode_tok_s']:.5f} | {r['calibration_s']:.5f} | {r['wt2']['ppl']:.6f} | "
                f"{r['python']['ppl']:.6f} | {gap} | {r['max_kappa']:.5f} | {r['reload_max_logit_diff']} | {r['serialization']} |"
            )
        md.extend([
            '', '### FP8 E4M3 scale decisions (16-weight blocks)', '',
            '| Method | Blocks | Unchanged | Shifted Up | Shifted Down | Native Zero | Rescued 0→+ | Pruned +→0 | Feedback wins |',
            '|:---|---:|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for r in rows:
            if r.get('blocks'):
                b = list(r['blocks'].values())
                keys = ('blocks', 'unchanged', 'shifted_up', 'shifted_down',
                        'native_zero', 'rescued_from_zero', 'pruned_to_zero', 'feedback_wins')
                totals = [sum(a[k] for a in b) for k in keys]
                md.append('| ' + r['method'] + ' | ' + ' | '.join(map(str, totals)) + ' |')
        md.extend([
            '', '### Paired stability against MLX default NVFP4', '',
            'Wins count held-out windows with lower NLL. A reversal means dropping one window flips the sign against mlx_default.', '',
            '| Method | Domain | Δ PPL vs default | Window wins | Leave-one-out reversals |',
            '|:---|:---|---:|---:|---:|',
        ])
        for r in (rows[5], rows[6]):
            for k in ('wt2', 'python'):
                a, b = r[k], rows[1][k]
                diff = [u - v for u, v in zip(a['window_nll'], b['window_nll'])]
                wins = sum(d < 0 for d in diff)
                flips = sum(math.fsum(diff) - d > 0 for d in diff)
                md.append(f"| {r['method']} | {k} | {a['ppl'] - b['ppl']:+.6f} | {wins}/8 | {flips}/8 |")
        md.append('')
    md.extend([
        '## Interpretation', '',
        'In MLX 0.32.1, native NVFP4 stores raw FP8 E4M3 block scales without an outer per-tensor scale. '
        'Over 95% of 16-weight blocks in Qwen2.5-0.5B and 3B fall into the E4M3 subnormal ramp (u = 1..7), '
        'and 3.63% of 3B blocks (5.96% in gate_proj, 7.39% in up_proj) underflow to exact zero (u = 0).', '',
        'Simply lifting weights out of subnormals (`nvfp4_lift`, exact power-of-two scalar fold, Max κ = 1.0, 0.0 pre-pack BF16 drift) '
        'improves 0.5B but worsens 3B WikiText-2 because peak-fitting normal E4M3 scales eliminates the accidental clipping that coarse subnormals provided. '
        'By contrast, direct activation-weighted discrete E4M3 scale search (`nvfp4_e4m3_clip`, Max κ = 1.0, zero coordinate distortion, zero extra FLOPs, '
        '1.74 GB weights) both rescues zero-underflow blocks and clips outlier-inflated blocks cleanly, recovering ~50% of the entire NVFP4 gap on both 0.5B and 3B '
        'and surpassing even larger 1.93 GB Affine 4-bit (`bw_fold`, 15.0649 WT2) on Qwen2.5-3B.', '',
        'Adding 16-column block-local damped Hessian feedback (`nvfp4_e4m3`) degrades 3B WT2 relative to `nvfp4_e4m3_clip` and takes longer, '
        'confirming that on 128 calibration tokens, pure diagonal activation-weighted discrete scale search generalizes better.', '',
        '[Raw data](nvfp4_opt_results.json)',
    ])
    return '\n'.join(md) + '\n'


def chart(data):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="880" viewBox="0 0 1240 880" role="img">',
        '<title>NVFP4 FP8 E4M3 discrete scale optimization on Qwen2.5 0.5B and 3B</title>',
        '<desc>Matched NVFP4 ablation on Apple M4 Pro MLX 0.32.1. Lower perplexity is better.</desc>',
        '<style>text{font-family:Helvetica Neue,Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
        '<rect width="1240" height="880" fill="#faf9f5"/>',
    ]
    def text(x, y, t, size=16, c=DARK, b=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}" font-weight="{b}">{escape(str(t))}</text>')
    def line(x, y, x2, y2, c='#d8e1de', style=''):
        out.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" {style}/>')
    text(40, 38, 'BW MLX    /    0.3.0     +     APPLE M4 PRO     ·     NATIVE NVFP4', 14, TEAL, 700)
    text(40, 83, 'Discrete FP8 E4M3 scale search closes ~50% of NVFP4 loss', 34, DARK, 700)
    text(40, 116, 'Qwen2.5 base   ·   2,040 held-out targets per domain   ·   Lower perplexity is better   ·   Dashed line: Apple MLX default NVFP4', 16, GRAY)
    labels_map = {
        'bf16': 'BF16 (uncompressed ref)',
        'mlx_default': 'MLX default [Apple]',
        'sq_weight': 'SmoothQuant [baseline]',
        'bw_fold': 'bw_fold v0.1 [Ours, old]',
        'nvfp4_lift': 'nvfp4_lift [control]',
        'nvfp4_e4m3_clip': 'nvfp4_e4m3_clip [Ours ★]',
        'nvfp4_e4m3': 'nvfp4_e4m3 + GPTQ [Ours]',
    }
    for i, (tag, g) in enumerate(data['models'].items()):
        top = 151 + 330 * i
        rows = g['rows']
        line(40, top, 1200, top, DARK, 'stroke-width="2"')
        text(40, top + 34, f'Qwen2.5-{tag}', 24, DARK, 700)
        text(1025, top + 34, 'Max κ', 15, GRAY, 600, 'end')
        text(1115, top + 34, 'tok/s', 15, GRAY, 600, 'end')
        text(1200, top + 34, 'GB¹', 15, GRAY, 600, 'end')
        for j, r in enumerate(rows):
            y = top + 78 + 34 * j
            is_win = r['method'] == 'nvfp4_e4m3_clip'
            if is_win:
                out.append(f'<rect x="36" y="{y-21}" width="1168" height="32" fill="#e1efe9"/>')
            co = TEAL if is_win else GRAY if j == 0 else DARK
            text(48, y, labels_map.get(r['method'], r['method']), 15, co, 700 if is_win else 400)
            for x, v in [(1025, f"{r['max_kappa']:,.1f}"), (1115, f"{r['decode_tok_s']:.1f}"), (1200, f"{r['peak_metal_gb']:.3f}")]:
                text(x, y, v, 15, co, 600 if is_win else 400, 'end')
        for k, off, title in [('wt2', 292, 'WikiText-2 ↓'), ('python', 626, 'Python ↓')]:
            values = [r[k]['ppl'] for r in rows]
            lo = math.floor(min(values) * 0.96 * 10) / 10
            hi = math.ceil(max(values) * 1.04 * 10) / 10
            def pos(v):
                return off + 195 * (v - lo) / (hi - lo)
            text(off, top + 32, title, 16, DARK, 700)
            text(off, top + 54, lo, 13, GRAY)
            text(off + 195, top + 54, hi, 13, GRAY, 400, 'end')
            line(pos(values[1]), top + 59, pos(values[1]), top + 298, BLUE, 'stroke-dasharray="4 4"')
            for j, v in enumerate(values):
                y = top + 73 + 34 * j
                line(off, y, off + 195, y)
                is_win = rows[j]['method'] == 'nvfp4_e4m3_clip'
                col = TEAL if is_win else GRAY if j == 0 else RED if (j == 3 and v > values[1]) else BLUE
                out.append(f'<circle cx="{pos(v):.2f}" cy="{y}" r="{6.2 if is_win else 5.2}" fill="{col}"/>')
                text(off + 298, y + 5, f'{v:,.3f}', 15, col, 700 if is_win else 500, 'end')
    line(40, 804, 1200, 804, DARK)
    text(40, 832, '★ nvfp4_e4m3_clip: Max κ = 1.0 (zero fold distortion), 0 extra runtime FLOPs, 1.74 GB (3B) — beats MLX default NVFP4, SmoothQuant, and 1.93 GB Affine bw_fold (15.065 WT2).', 14, TEAL, 600)
    text(40, 858, 'Source: local MLX 0.32.1 / nvfp4_opt_results.json · 128 calibration tokens · 8 × 255 held-out targets/domain · ¹ Decode peak in decimal GB.', 13.5, GRAY)
    out.append('</svg>')
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    data = json.loads((BASE / 'nvfp4_opt_results.json').read_bytes())
    verify(data)
    for name, render in [('nvfp4_opt_chart.svg', chart), ('NVFP4_OPT.md', markdown)]:
        path = BASE / name
        contents = render(data)
        path.write_text(contents)
        assert path.read_text() == contents
        if name.endswith('.svg'):
            ET.parse(path)
        print(path, path.stat().st_size, path.read_text().splitlines()[0])
