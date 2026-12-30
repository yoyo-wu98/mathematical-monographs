"""Run with python -m benchmarks.real. Requires offline Qwen2 and WikiText."""
import os
for name, value in dict(OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
                        PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1",
                        TOKENIZERS_PARALLELISM="false").items():
    os.environ[name] = value
from pathlib import Path
import hashlib
import json
import time
import math
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from tri_quant.modules import fold_, METHODS

clock = time.perf_counter
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parents[1]
N = 128
WINDOWS = 8
PREFIX = 32


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ids(tok, split, count):
    path, = Path(os.environ["WIKI_DIR"]).glob("*/wikitext-2-raw-v1/"+split+"-*.parquet")
    rows = pq.read_table(path, columns=["text"]).column(0)[:512].to_pylist()
    a = tok("\n\n".join(rows), add_special_tokens=False, truncation=False,
            return_attention_mask=False)["input_ids"][:count]
    assert len(a) == count
    digest = hashlib.sha256(np.asarray(a, dtype="<i4").tobytes()).hexdigest()
    return torch.tensor(a)[None], dict(parquet=sha(path), tokens=digest, count=count)


def load(p):
    return AutoModelForCausalLM.from_pretrained(str(p), local_files_only=True,
             dtype=torch.float32, attn_implementation="sdpa").eval()


def trace(m, batch):
    saved, handles = {}, []
    def make(i):
        def hook(mod, args, result):
            saved[i] = args[0].clone()
        return hook
    for i, layer in enumerate(m.model.layers):
        for j, norm in enumerate([layer.input_layernorm, layer.post_attention_layernorm]):
            handles.append(norm.register_forward_hook(make((i, j))))
    try:
        m.model(batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return saved


def nll(m, batch):
    scores = []
    for window in batch.split(1):
        y = m(window, use_cache=False).logits[:, PREFIX-1:-1]
        scores.append(float(F.cross_entropy(y[0], window[0, PREFIX:])))
    return scores


def components(layer):
    return [(layer.self_attn, layer.input_layernorm), (layer.mlp, layer.post_attention_layernorm)]


def run_block(layer, samples, i, rope):
    (a, an), (b, bn) = components(layer)
    x = an(samples[i, 0])
    d = a.head_dim
    def proj(p):
        return p(x).view(1, N, -1, d).transpose(1, 2)
    q, k = apply_rotary_pos_emb(proj(a.q_proj), proj(a.k_proj), *rope)
    k = k.repeat_interleave(q.size(1)//k.size(1), dim=1)
    logits = (q@k.transpose(-1, -2))*a.scaling
    keep = torch.ones(N, N, dtype=torch.bool).tril()
    out = a(x, position_embeddings=rope, attention_mask=None)[0]
    return out, b(bn(samples[i, 1])), logits[..., keep]


def diagnostics(layer, traces, i):
    (a, an), (b, bn) = components(layer)
    x, y = an(traces[i, 0]), bn(traces[i, 1])
    def gram(t):
        t = t.flatten(0, -2).double()
        return t.T@t
    def comm(p, q):
        return float((p@q-q@p).norm()/(p.norm()*q.norm()))
    d = a.head_dim
    q = gram(a.q_proj(x).reshape(-1, d))
    k = gram(a.k_proj(x).reshape(-1, d))
    idx = torch.arange(0, b.up_proj.out_features, 32)
    u = gram(b.up_proj(y)[..., idx])
    g = torch.diag(b.act_fn(b.gate_proj(y))[..., idx].flatten(0, 1).double().square().sum(0))
    return [comm(q, k), comm(u, g)]


def error(y, ref):
    diff = (y-ref).double()
    return [float(diff.square().mean()), float(diff.norm()/ref.double().norm())]


@torch.inference_mode()
def main():
    path = Path(os.environ["QWEN_DIR"])
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    train, a = ids(tok, "train", 256)
    test, b = ids(tok, "test", N*WINDOWS)
    fingerprints = lambda t: set(map(tuple, t.flatten().unfold(0, 32, 1).tolist()))
    overlap = len(fingerprints(train) & fingerprints(test))
    assert overlap == 0 and a["parquet"] != b["parquet"]
    test = test.reshape(WINDOWS, N)
    m = load(path)
    assert len(m.model.layers) == 24 and all(p.device.type == "cpu" for p in m.parameters())
    t = clock()
    cal = trace(m, train)
    trace_s = clock()-t
    ref = trace(m, test[:1])
    rope = m.model.rotary_emb(torch.zeros(1, N, 896), torch.arange(N)[None])
    targets = [run_block(l, ref, i, rope) for i, l in enumerate(m.model.layers)]
    base = nll(m, test)
    results = dict(model={f: sha(path/f) for f in ("config.json", "model.safetensors",
                         "tokenizer.json", "tokenizer_config.json")}, train=a, test=b,
                   overlap32=overlap, trace_s=trace_s, windows=WINDOWS, length=N,
                   prefix=PREFIX, base_nll=base, base_ppl=math.exp(np.mean(base)),
                   comm=[diagnostics(l, cal, i) for i, l in enumerate(m.model.layers)], rows=[])
    print("fp32", results["base_ppl"], "trace seconds", trace_s, flush=True)
    del m
    for fmt in ("mxfp4", "int4", "dyadic4"):
        for method in METHODS:
            m = load(path)
            times, shifts, errors = [], [], []
            for i, layer in enumerate(m.model.layers):
                start = clock()
                for j, (block, norm) in enumerate(components(layer)):
                    shifts.append(fold_(block, norm(cal[i, j]), norm=norm, method=method, fmt=fmt))
                times.append(clock()-start)
                yy = run_block(layer, ref, i, rope)
                errors.append([error(y, y0) for y, y0 in zip(yy, targets[i])])
            scores = nll(m, test)
            row = dict(format=fmt, method=method, layer_s=times, shifts=shifts, errors=errors,
                       nll=scores, ppl=math.exp(np.mean(scores)), fit_s=sum(times))
            results["rows"].append(row)
            print(fmt, method, row["ppl"], row["fit_s"], np.mean(errors, 0).tolist(), flush=True)
            (ROOT/"evidence/real.json").write_text(json.dumps(results, allow_nan=False, indent=1)+"\n")
            del m


if __name__ == "__main__":
    main()
