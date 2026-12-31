"""CPU pre-pack parity on the original seven-token probe. No quantization."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from cases import SMALL, BIG, PARITY_TEXT
from bw_mlx.model import cleanup, load_model, memory_policy, eager_norm
from bw_mlx.tokenizer import Tokenizer
from bw_mlx.rotation import Hadamard, rotate_dense


def delta(ref, out):
    assert ref.shape == out.shape and ref.dtype == out.dtype
    z = mx.abs(ref.astype(mx.float32)-out.astype(mx.float32))
    return dict(max_abs=z.max().item(), mean_abs=z.mean().item(),
                changed=(z!=0).sum().item(), count=z.size, dtype=str(out.dtype))


def fp32_control(net, ids):
    # BF16 checkpoint values, then entirely FP32 math before vs after the fold.
    # Only one block is promoted at a time; restore it for the real BF16 test.
    q = Hadamard(net.config['hidden_size'])
    emb = net.model.embed_tokens
    x = emb(ids).astype(mx.float32)
    y = q(x)
    for b in net.model.layers:
        old = b.parameters()
        b.set_dtype(mx.float32)
        x = b(x, eager=True)
        mx.eval(x)
        q.block(b)
        y = b(y, eager=True)
        mx.eval(y)
        b.update(old)
        del old
    norm = net.model.norm
    gain = norm.weight
    norm.weight = gain.astype(mx.float32)
    x = eager_norm(norm, x)
    norm.weight = mx.ones_like(norm.weight)
    y = eager_norm(norm, y)
    norm.weight = gain
    base, transformed = [], []
    for i in range(0, emb.weight.shape[0], 4096):
        w = emb.weight[i:i+4096].astype(mx.float32)
        base.append(x @ w.T)
        transformed.append(y @ q(w, gain).T)
        mx.eval(base[-1], transformed[-1])
    return delta(mx.concatenate(base,-1), mx.concatenate(transformed,-1))


def audit(path):
    ids = mx.array([Tokenizer(path).encode(PARITY_TEXT)])
    net = load_model(path)
    assert net.config['tie_word_embeddings']
    before = net(ids, eager=True)
    mx.eval(before)
    assert before.dtype == mx.bfloat16
    control = fp32_control(net, ids)
    assert mx.array_equal(before, net(ids, eager=True)).item()
    basis = rotate_dense(net)
    after = net(ids, eager=True)
    actual = delta(before, after)
    return dict(ids=ids.tolist(), basis=basis, bf16=actual, fp32=control,
                bf16_pass=actual['max_abs']<.02, fp32_pass=control['max_abs']<.02,
                cpu_peak_gb=mx.get_peak_memory()/1e9)


def run(file):
    memory_policy()
    result = dict(text=PARITY_TEXT, threshold_exclusive=.02, backend='CPU eager', mlx=mx.__version__)
    with mx.stream(mx.cpu):
        for tag,path in [('0.5B',SMALL),('3B',BIG)]:
            cleanup()
            mx.reset_peak_memory()
            result[tag] = row = audit(path)
            print(tag, row, flush=True)
            file.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            assert json.loads(file.read_bytes())==result
            assert row['fp32_pass'] and row['cpu_peak_gb']<9
            cleanup()
    return result


if __name__ == '__main__':
    data = run(Path(sys.argv[1]))
    if not all(data[t]['bf16_pass'] for t in ('0.5B','3B')):
        sys.exit('FAIL: BF16 max absolute logit difference >= 0.02. FP32 is a separate control.')
