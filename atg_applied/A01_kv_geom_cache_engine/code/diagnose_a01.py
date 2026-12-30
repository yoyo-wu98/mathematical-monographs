"""Post hoc diagnostics on frozen CPU traces; launch in a disposable replay tree."""
import os
os.environ.update(OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTORCH_ENABLE_MPS_FALLBACK='0',
                  HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import json
from pathlib import Path
import torch
from benchmarks.r2 import cases, start, make, LENGTHS
from benchmarks.inputs import wiki, capture, LAYERS
from kv_geom_cache import Gauge, KVGeomCache
from kv_geom_cache.calibration import fit
from kv_geom_cache.eviction import peak_mass, survivors
from kv_geom_cache.diagnostics import compare


def ladder(trace, train):
    rows = []
    for layer in LAYERS:
        q, k, v = trace[layer]
        g, _ = fit(train[layer])
        eye = torch.eye(64, dtype=torch.double).expand_as(g.key)
        gain = torch.diag_embed(g.key.norm(dim=-2))
        phase = g.key @ torch.linalg.inv(gain)
        for name, t, s in [('base', eye, eye), ('sinks', eye, eye), ('refine', eye, eye),
                           ('gain', gain, eye), ('phase_gain', g.key, eye),
                           ('all', g.key, g.value), ('omit_gain', phase, g.value)]:
            gauge = Gauge(t, s)
            qt, kt, vt = gauge.transform(q, k, v)
            for n in LENGTHS:
                c = (KVGeomCache() if name == 'base' else
                     KVGeomCache(sinks=4, residual=28, refine=name != 'sinks'))
                c.update(kt[:, :, :n], vt[:, :, :n], 0)
                a, b = c.layers[0].read()
                m = compare(q[:, :, n:n+16], k[:, :, :n], v[:, :, :n],
                            qt[:, :, n:n+16], a, b, gauge=gauge)
                rows.append(dict(layer=layer, name=name, n=n, mse=m['mse']))
    return rows


def masks(tok, prompt, item, trace, mix):
    key, n, at = item['key'], item['length'], item['insertion']
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    digit = encode(key)
    clue = encode(f"\nThe secret pass key is {key}. Remember it. The secret pass key is {key}.\n")
    assert prompt[0, at:at+len(clue)].tolist() == clue and len(digit) == 4
    starts = [at+i for i in range(len(clue)) if clue[i:i+4] == digit]
    assert len(starts) == 2
    positions = torch.tensor([[j+i for i in range(4)] for j in starts])
    safe = make('Geom+SafeEvict', n, mix)
    cap = safe.config['cap']
    policies = {'safe': safe}
    if item['legacy']:
        for frontier in (0, 64):
            policies['old'+str(frontier)] = KVGeomCache(sinks=4, residual=28, refine=True,
                max_tokens=cap, recent=28, prune=32, frontier=frontier)
    results = {}
    def record(label, ids):
        present = (ids[0, :, None, None, :] == positions[None, :, :, None]).any(-1)
        # Per head, store two four-bit masks in prompt order.
        masks = (present.reshape(2, 8).int() * (2**torch.arange(8))).sum(-1)
        results.setdefault(label, []).extend(masks.tolist())
    for i in range(24):
        q, k, v = trace[i]
        for label, c in policies.items():
            c.update(k, v, i, query=q)
            record(label, c.layers[i].positions)
        mass, peak = peak_mass(q, k)
        for label, x in [('mass', mass/7), ('peak', mass/7 + mix[2]*peak.float())]:
            record(label, survivors(x, cap, mix[1], sinks=mix[0]))
    return dict(**item, starts=starts, cap=cap, masks=results)


@torch.inference_mode()
def main():
    tok, model, train, env = start()
    ids, validation = wiki(tok, 'validation', 17424)
    trace = capture(model, ids[:, 9216:], LAYERS)
    rows = ladder(trace, train)
    del trace
    for i, block in enumerate(model.model.layers):
        g, _ = fit(train[i], block.self_attn)
        g.fold_(block.self_attn)
    ids, test = wiki(tok, 'test', 30720)
    needles = []
    for prompt, _, item in cases(tok, ids):
        trace = capture(model, prompt, tuple(range(24)))
        needles.append(masks(tok, prompt, item, trace, env['mix']))
        del trace
    data = dict(selection=env['selection'], test=test, validation=validation,
                ladder=rows, needles=needles)
    path = Path('benchmarks/diagnostics_a01.json')
    path.write_text(json.dumps(data, allow_nan=False, indent=1)+'\n')
    assert json.loads(path.read_bytes()) == data
    print(path, len(rows), len(needles), path.stat().st_size)


if __name__ == '__main__':
    main()
