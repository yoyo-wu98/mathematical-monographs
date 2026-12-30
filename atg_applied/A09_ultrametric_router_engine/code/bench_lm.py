"""CPU byte language model. Run pilot before final; see README.md."""
import os
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ultrametric_router.moe_router import UltrametricMoERouter

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
assert torch.empty(1).device.type == "cpu"
D, H, L, E, B, T = 48, 4, 4, 8, 8, 64
from protocol import MATCHED, METHODS, BIAS, PILOTS, SEEDS, PILOT, STEPS, GRID, blocks, select


def sha(data):
    return hashlib.sha256(data).hexdigest()


def corpus(path, final):
    raw, info = blocks(path, final)
    return {k: torch.frombuffer(bytearray(b), dtype=torch.uint8).long().view(-1, T+1)
            for k, b in raw.items()}, info


class Block(nn.Module):
    def __init__(self, method, config=0):
        super().__init__()
        self.method = method
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3*D)
        self.out = nn.Linear(D, D)
        _, self.eta, gamma = GRID[config]
        self.tree = method not in ("plain", "switch", "bias", "flatTune")
        if self.tree:
            guard = method in ("guard", "guardBias", "guardSwitch", "once", "clock",
                               "onceBias", "gainBias", "linearBias")
            self.router = UltrametricMoERouter(
                D, E, guarded=guard, capped=(guard or method == "cap") and method not in ("gainBias", "linearBias"),
                steps=1 if method in ("zero", "once", "onceBias", "linearBias") else 3,
                gain=gamma if guard or method == "gain" else 1.,
                cap=2.5 if method == "clock" else 1.)
        else:
            self.router = nn.Linear(D, E, bias=False)
        self.register_buffer("balance", torch.zeros(E))
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(D, 64), nn.GELU(),
                                                    nn.Linear(64, D)) for _ in range(E)])

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, H, d//H).permute(2, 0, 3, 1, 4)
        attention = getattr(self, "intervention", None)
        y = (F.scaled_dot_product_attention(q, k, v, is_causal=True)
             if attention is None else attention(q, k, v))
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        z = self.n2(x).reshape(-1, d)
        aux = z.new_zeros(())
        logits = self.router.log_probs(z) if self.tree else self.router(z)
        ids = (logits.detach() + self.balance).topk(2).indices
        mix = logits.gather(1, ids).softmax(-1)
        if not self.training:
            self.last = ids
        flat = ids.reshape(-1)
        counts = torch.bincount(flat, minlength=E)
        if self.training:
            if self.method in ("switch", "guardSwitch"):
                aux = E * (counts / flat.numel() * logits.softmax(-1).mean(0)).sum()
            if self.method in BIAS:
                self.balance.add_(self.eta * (flat.numel()/E - counts).sign())
                self.balance.sub_(self.balance.mean())
        order = flat.argsort()
        src = order // 2
        grouped = z.index_select(0, src).split(counts.tolist())
        outputs = torch.cat([expert(batch) for expert, batch in zip(self.experts, grouped)])
        weighted = outputs * mix.reshape(-1, 1).index_select(0, order)
        routed = torch.zeros_like(z).index_add(0, src, weighted)
        return x + routed.view_as(x), counts, aux


class LM(nn.Module):
    def __init__(self, method, config=0):
        super().__init__()
        self.token = nn.Embedding(256, D)
        self.pos = nn.Parameter(torch.randn(T, D) * 0.02)
        self.layers = nn.ModuleList([Block(method, config) for _ in range(L)])
        self.read = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256))

    def forward(self, x):
        z = self.token(x) + self.pos[:x.size(1)]
        counts, aux = [], []
        for layer in self.layers:
            z, c, a = layer(z)
            counts.append(c)
            aux.append(a)
        return self.read(z), torch.stack(counts), torch.stack(aux).mean()


def run(method, config, seed, train, held, steps, return_model=False, *, flat_eta=None, strength=None):
    lr = GRID[config][0]
    torch.random.default_generator.manual_seed(seed)
    model = LM(method, config)
    aux_weight = .01
    if strength is not None:
        if flat_eta is not None or method not in ("flatTune", "onceBias", "guardBias", "guardSwitch"):
            raise ValueError("unsupported controller")
        if method == "guardSwitch":
            aux_weight = strength
        else:
            for layer in model.layers:
                layer.eta = strength
    if flat_eta is not None:
        if method != "flatTune":
            raise ValueError("only flatTune overrides eta")
        for layer in model.layers:
            layer.eta = flat_eta
    params = list(model.parameters())
    initial = sha(b"".join(p.detach().numpy().tobytes() for p in params))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, foreach=False)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed+9))[:steps*B]
    trace, churn, previous = [], [], None
    def snapshot():
        model.eval()
        with torch.no_grad():
            model(train[:B, :-1])
            pairs = torch.stack([l.last.sort(1).values for l in model.layers])
        model.train()
        return pairs
    previous = snapshot()
    started = time.perf_counter()
    for i, idx in enumerate(order.view(steps, B)):
        data = train[idx]
        opt.zero_grad(set_to_none=True)
        y, counts, aux = model(data[:, :-1])
        nll = F.cross_entropy(y.flatten(0, 1), data[:, 1:].reshape(-1))
        (nll + aux_weight * aux).backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if (i+1) % 32 == 0:
            pairs = snapshot()
            churn.append((pairs != previous).any(-1).sum(1).tolist())
            previous = pairs
        if i % 32 == 0 or i+1 == steps:
            trace.append([i+1, nll.item()])
    seconds = time.perf_counter() - started
    model.eval()
    losses, batches = [], []
    load = torch.zeros(L, E, dtype=torch.long)
    start_eval = time.perf_counter()
    with torch.no_grad():
        for batch in held.split(B):
            y, counts, _ = model(batch[:, :-1])
            load += counts
            batches.append(counts.tolist())
            losses.append(F.cross_entropy(y.flatten(0, 1), batch[:, 1:].reshape(-1)).item())
    eval_s = time.perf_counter() - start_eval
    record = dict(method=method, seed=seed, lr=lr, initial=initial, order=sha(order.numpy().tobytes()),
                  parameters=sum(p.numel() for p in params), seconds=seconds, eval_s=eval_s,
                  config=config, trace=trace, losses=losses, load=load.tolist(),
                  batches=batches, churn=churn)
    if method in MATCHED and (flat_eta is not None or method not in METHODS):
        record["eta"] = model.layers[0].eta
    if strength is not None:
        record.update(strength=strength, aux=aux_weight if method == "guardSwitch" else 0.,
                      step=model.layers[0].eta if method in BIAS else 0.)
    return (record, model) if return_model else record


def fit(args):
    method, config, seed, data_path, final = args
    data, _ = corpus(data_path, final)
    return run(method, config, seed, data["train"],
               data["test" if final else "validation"], STEPS if final else PILOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "final", "smoke"])
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    final = args.stage == "final"
    data, info = corpus(args.data, final)
    args.out.mkdir(exist_ok=True)
    pilot = args.out / "pilot.json"
    if args.stage == "smoke":
        for method in dict.fromkeys(METHODS + MATCHED):
            r = run(method, 0, 37, data["train"], data["validation"][:B], 3)
            print(method, r["parameters"], r["seconds"], r["losses"])
        return
    if final:
        locked = json.loads(pilot.read_bytes())
        assert locked["info"] == {k: info[k] for k in ("train", "validation")}
        assert select(locked["rows"])[0] == locked["choice"]
        jobs = [(m, locked["choice"], s) for i, s in enumerate(SEEDS)
                for m in METHODS[i:] + METHODS[:i]]
    else:
        jobs = [(m, j, s) for s in PILOTS for j in range(len(GRID)) for m in METHODS]
    out = args.out / (args.stage + ".json")
    if out.exists():
        raise FileExistsError(out)
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=__import__("multiprocessing").get_context("spawn")) as pool:
        for r in pool.map(fit, [(*j, args.data, final) for j in jobs]):
            rows.append(r)
            print(len(rows), r["method"], r["seed"], r["config"], round(r["seconds"], 3),
                  round(math.exp(sum(r["losses"])/len(r["losses"])), 5), flush=True)
    result = dict(info=info, rows=rows, torch=str(torch.__version__), jobs=args.jobs)
    if final:
        result["pilot_sha"] = sha(pilot.read_bytes())
    else:
        result["choice"], result["scores"] = select(rows)
        print("choice", result["choice"], result["scores"])
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
