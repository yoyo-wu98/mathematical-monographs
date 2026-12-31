import os
import json
import subprocess
import sys
from pathlib import Path
import mlx.core as mx
from bw_mlx.tokenizer import Tokenizer, tokenizer_dir
from bw_mlx.model import load_model, eager_norm, cleanup
from cases import CACHE, ROOT, SMALL, BIG, LLAMA, PROMPTS, PARITY_TEXT


def parity(work, debug=False):
    tokens = {}
    paths = [str(tokenizer_dir(d)) for d in (SMALL, BIG, LLAMA)]
    for path in paths:
        t = Tokenizer(path)
        tokens[path] = [t.encode(s) for s in PROMPTS]
        for s, ids in zip(PROMPTS, tokens[path]):
            assert t.decode(ids) == s, (s, ids, t.decode(ids))
    ids = Tokenizer(SMALL).encode(PARITY_TEXT)
    job = dict(prompts=PROMPTS, tokenizers=paths, model=str(SMALL), ids=ids, work=str(work))
    print('sequence', ids)
    out = subprocess.check_output([os.getenv('HF_PYTHON', str(ROOT.parent/'.venv/bin/python')),
                                   str(ROOT/'tests/reference.py')], input=json.dumps(job), text=True)
    ref = json.loads(out)
    for path in paths:
        for i, (a, b) in enumerate(zip(tokens[path], ref[path])):
            assert a == b, (path, PROMPTS[i], a, b)
        print(path, '10/10 ID parity + roundtrip')
    errors = {}
    with mx.stream(mx.cpu):
        net = load_model(SMALL)
        inputs = mx.array([ids])
        for tag in ['bf16', 'fp32']:
            if tag == 'fp32':
                net.set_dtype(mx.float32)
                mx.eval(net.parameters())
            tensors = mx.load(str(Path(work)/(tag+'.npz')))
            for eager in [None, False]:
                prediction = net(inputs, eager=eager)
                assert prediction.dtype == (mx.bfloat16 if tag == 'bf16' else mx.float32)
                assert prediction.shape == tensors['logits'].shape
                y = prediction.astype(mx.float32)
                diff = mx.abs(y - tensors['logits'])
                name = tag + ('_cpu' if eager is None else '_fast')
                errors[name] = diff.max().item()
                print(name, y.shape, errors[name], 'mean', diff.mean().item(),
                      'top1', y[0, -1].argmax().item(), tensors['logits'][0,-1].argmax().item())
            if debug:
                x = net.model.embed_tokens(inputs)
                for i, layer in enumerate(net.model.layers):
                    x = layer(x, eager=True)
                    if i == len(net.model.layers)-1:
                        x = eager_norm(net.model.norm, x)
                    diff = mx.abs(tensors[str(i+1)]-x.astype(mx.float32))
                    print(tag, i, diff.max().item(), (diff>0).sum().item())
        del net
    cleanup()
    return errors


if __name__ == '__main__':
    parity('.work', True)
