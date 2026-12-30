"""Unquantized fold audit on the same offline data; separate from fitting."""
from .real import (torch, os, Path, AutoTokenizer, ids, load, trace, ROOT, json,
                   components, run_block, fold_, error, N)


@torch.inference_mode()
def main():
    path = Path(os.environ["QWEN_DIR"])
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    m = load(path)
    cal = trace(m, ids(tok, "train", 256)[0])
    ref = trace(m, ids(tok, "test", N)[0])
    rope = m.model.rotary_emb(torch.zeros(1, N, 896), torch.arange(N)[None])
    errors = []
    for i, layer in enumerate(m.model.layers):
        truth = run_block(layer, ref, i, rope)
        for j, (block, norm) in enumerate(components(layer)):
            fold_(block, norm(cal[i, j]), norm=norm, method="joint", fmt=None)
        yy = run_block(layer, ref, i, rope)
        errors.append([error(y, t)[1] for y, t in zip(yy, truth)])
    print("clean fold relative maxima", list(map(max, zip(*errors))))
    (ROOT/"evidence/clean.json").write_text(json.dumps(errors, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
