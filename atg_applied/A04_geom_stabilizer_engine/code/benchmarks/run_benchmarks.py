"""Reproducible CPU byte-LM trials. No downloads, synthetic rows or cached scores."""
from __future__ import annotations

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if (HERE / "__init__.py").is_file():
    # A unique-basename extraction has no package directory. Give the
    # local __init__ its real package name so relative imports stay local.
    import importlib.util
    spec = importlib.util.spec_from_file_location("geom_stabilizer", HERE / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
else:
    sys.path.insert(0, str(HERE.parent))
from geom_stabilizer import (DepthScaledMuon, DepthScaledPolar, EoSDampedPolar, GeomAttentionGuard, LearnedSafeQKNormGuard,
                             SoftTriggeredPolar, local_secant, Polar, PolarResidual, attention_health, context_scale,
                             fold_margin, layer_imbalance, oscillation_index)
from geom_stabilizer.attention_guard import masked_softmax, standardized_cosine

SEEDS = [17, 29, 43]
DEPTHS = [6, 8, 12, 24, 36]
LRS = [.01, .04, .16, .64]
DEPTH_GRID = {"adamw": [.0025, .01, .04, .16], "muon": LRS,
              "polar": LRS, "depth": LRS}
CAPS = {"safe": (.6, 6.), "fold": (2., 6.), "reentry": (5., 6.), "dynamic_fold": (2., 6.)}
RECIPES = ["vanilla", "qknorm", "gemma30", *CAPS, "guard"]
LENGTHS = [128, 512, 2048]
WIDTH, HEADS, BATCH = 32, 2, 4
STEPS = {"depth": 60, "context": 240, "eos": 100}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def corpus(paths=None, *, span=2049):
    """Hold out two disjoint equal-size spans per document. No window crosses a split."""
    if not paths:
        raise ValueError("Retraining requires user-supplied --corpus files")
    docs = [Path(p).read_bytes() for p in paths]
    if not docs or min(map(len, docs)) < 2*span + 129:
        raise ValueError(f"each file needs >={2*span+129} bytes")
    hashes = [sha(d) for d in docs]
    data = [torch.tensor(list(d), dtype=torch.long, device="cpu") for d in docs]
    return ([x[:-2*span] for x in data], torch.stack([x[-2*span:-span] for x in data]),
            torch.stack([x[-span:] for x in data]), hashes)


def batches(train, length, steps, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed + 10101)
    result = []
    for _ in range(steps):
        windows = []
        for i in torch.randint(len(train), (BATCH,), generator=rng).tolist():
            start = torch.randint(len(train[i]) - length, (), generator=rng).item()
            windows.append(train[i][start:start+length+1])
        result.append(torch.stack(windows))
    return result


def rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


class Attention(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        gain = 8. if recipe.endswith("_high") else 1.
        self.recipe = recipe = recipe.removesuffix("_high")
        if recipe == "learned":
            self.guard = LearnedSafeQKNormGuard(HEADS, init_gain=gain)
        self.pre = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        if recipe == "qknorm":
            self.gain = nn.Parameter(torch.full((HEADS,), gain))
        if recipe == "guard":
            self.guard = GeomAttentionGuard(a=.6, c=4.)
        self.metrics = None

    def attend(self, q, k, v, measure):
        n, d = q.size(-2), q.size(-1)
        if self.recipe == "vanilla" and not measure:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.recipe in ("guard", "learned"):
            if not measure:
                return self.guard(q, k, v, is_causal=True)
            # Observe exactly the tensors used by the guard, before dropout.
            from torch.utils.hooks import RemovableHandle
            def capture(weights, raw, logits, mask, margin):
                sl = slice(-n // 8, None)
                self.metrics = attention_health(weights[..., sl, :], raw[..., sl, :],
                                                logits[..., sl, :], mask[..., sl, :], margin)
            with RemovableHandle(self.guard._observers) as handle:
                self.guard._observers[handle.id] = capture
                return self.guard(q, k, v, is_causal=True)
        idx = torch.arange(n, device=q.device)
        mask = idx <= idx[:, None]
        margin = None
        cap = None
        if self.recipe in ("vanilla", "gemma30"):
            raw = (q @ k.transpose(-1, -2)) / math.sqrt(d)
            if self.recipe == "gemma30":
                cap = 30.
        elif self.recipe == "qknorm":
            raw = standardized_cosine(q, k) * self.gain[None, :, None, None]
        else:
            a, c = CAPS[self.recipe]
            if self.recipe == "dynamic_fold":
                ln = (idx + 1).clamp_min(2).float().log()[:, None]
                scale, cap = a * (2 * ln).sqrt(), c * ln
                margin = fold_margin(a, c)
            else:
                scale, cap = context_scale(128, a, c)
                margin = fold_margin(scale / math.sqrt(2 * math.log(n)), cap / math.log(n))
            raw = standardized_cosine(q, k) * scale
        scores = raw if cap is None else cap * (raw / cap).tanh()
        weights = masked_softmax(scores, mask)
        out = weights @ v
        if measure:
            # Last eighth of queries per nonoverlapping context, all heads and layers.
            sl = slice(-n // 8, None)
            self.metrics = attention_health(weights[..., sl, :], raw[..., sl, :],
                                            scores[..., sl, :], mask[sl], margin)
        return out

    def forward(self, x, cos, sin, measure):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.pre(x)).view(b, n, 3, HEADS, -1).permute(2, 0, 3, 1, 4).unbind(0)
        y = self.attend(rope(q, cos, sin), rope(k, cos, sin), v, measure)
        return self.out(y.transpose(1, 2).reshape(b, n, WIDTH))


class Branch(nn.Module):
    def __init__(self, depth, recipe):
        super().__init__()
        alpha = 1 / math.sqrt(2 * depth)
        self.attn = PolarResidual(Attention(recipe), depth, alpha)
        ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2*WIDTH, bias=False), nn.GELU(),
                           nn.Linear(2*WIDTH, WIDTH, bias=False))
        self.ff = PolarResidual(ff, depth, alpha)

    def forward(self, x, cos, sin, measure):
        x = self.attn(x, cos, sin, measure)
        return self.ff(x)


class LM(nn.Module):
    def __init__(self, depth, recipe="vanilla"):
        super().__init__()
        self.emb = nn.Embedding(256, WIDTH)
        self.blocks = nn.ModuleList(Branch(depth, recipe) for _ in range(depth))
        self.final = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 256, bias=False))
        d = WIDTH // HEADS
        angles = torch.outer(torch.arange(4096), 10000. ** (-torch.arange(0, d, 2) / d))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, measure=False):
        n = x.size(1)
        h = self.emb(x)
        for block in self.blocks:
            h = block(h, self.cos[:n], self.sin[:n], measure)
        return self.final(h)

    def matrices(self):
        return [p for p in self.blocks.parameters() if p.ndim == 2]


def optimizers(model, method, lr):
    mats = model.matrices()
    ids = {id(p) for p in mats}
    other = [p for p in model.parameters() if id(p) not in ids]
    aux = torch.optim.AdamW(other, lr=.004, weight_decay=.01)
    alpha = model.blocks[0].attn.alpha
    if method == "depth":
        budget = 6 if alpha == 1 else math.sqrt(6 / 2)
        opt = DepthScaledPolar(mats, depth=len(model.blocks), alpha=alpha,
                               lr=lr * budget, weight_decay=.01)
    elif method == "trigger":
        opt = SoftTriggeredPolar(mats, lr=lr, weight_decay=.01, cosine_trigger=False)
    elif method in ("branch_ns", "branch_exact"):
        opt = DepthScaledMuon(mats, depth=len(model.blocks), lr=lr, weight_decay=.01,
                              residual="unscaled" if alpha == 1 else "scaled",
                              backend=method.split("_")[1])
    else:
        cls = {"polar": Polar, "damped": EoSDampedPolar, "muon": torch.optim.Muon,
               "adamw": torch.optim.AdamW}[method]
        opt = cls(mats, lr=lr, weight_decay=.01)
    return opt, aux


def loss(model, windows):
    logits = model(windows[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), windows[:, 1:].reshape(-1))


@torch.no_grad()
def evaluate(model, data, n, measure=False):
    # Score the very same target bytes at every length, resetting only the context.
    x = data[:, :-1].reshape(-1, n)
    y = data[:, 1:].reshape(-1, n)
    losses, rows = [], []
    for xx, yy in zip(x.split(max(1, 2048 // n)), y.split(max(1, 2048 // n))):
        logits = model(xx, measure=measure)
        losses.append(F.cross_entropy(logits.flatten(0, 1), yy.flatten()).item())
        if measure:
            rows.extend(b.attn.branch.metrics for b in model.blocks)
    result = {"loss": statistics.fmean(losses)}
    if not math.isfinite(result["loss"]):
        raise FloatingPointError("nonfinite evaluation")
    if rows:
        for k in rows[0]:
            if rows[0][k] is not None:
                reduce = max if k in ("max_raw", "max_logit") else statistics.fmean
                result[k] = reduce(row[k] for row in rows)
        result["ppl"] = math.exp(result["loss"])
    return result


def imbalance(model):
    ws = [b.attn.branch.out.weight for b in model.blocks]
    return statistics.fmean(layer_imbalance(a, b).item() for a, b in zip(ws, ws[1:]))


def run_cell(data, suite, depth, method, lr, recipe, seed, steps, lengths=LENGTHS, *, role="legacy", scaled=True):
    train, val, test, hashes = data
    torch.random.default_generator.manual_seed(seed)
    seq = 128 if suite == "context" else 64
    model = LM(depth, recipe).to("cpu")
    if not scaled:
        for block in model.blocks:
            block.attn.alpha = block.ff.alpha = 1.
    opt, aux = optimizers(model, method, lr)
    initial = imbalance(model)
    windows = batches(train, seq, steps, seed)
    probe = batches(train, seq, 1, seed + 98765)[0]
    rec = dict(suite=suite, seed=seed, method=method, depth=depth, recipe=recipe, lr=lr,
               eta=opt.effective_lr(opt.param_groups[0]) if hasattr(opt, "effective_lr") else lr,
               steps=steps, train_tokens=seq*BATCH*steps, corpus=hashes,
               params=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__),
               init_sha=sha(b"".join(p.detach().numpy().tobytes() for p in model.matrices())),
               batch_sha=sha(bytes(torch.stack(windows).flatten().tolist())),
               status="ok", train=[], probe_loss=[], oscillation=[], grad_norm=[])
    if role != "legacy":
        assert role in ("validation", "heldout")
        rec.update(role=role, scaled=scaled, alpha=model.blocks[0].attn.alpha,
                   device=str(model.emb.weight.device), threads=torch.get_num_threads(),
                   interop=torch.get_num_interop_threads(), deterministic=torch.are_deterministic_algorithms_enabled())
    if method == "trigger":
        rec.update(secants=[], curvature=[], tau=[], tau0=opt.param_groups[0]["tau0"])
    prev = None
    try:
        for batch in windows:
            model.zero_grad(set_to_none=True)
            cost = loss(model, batch)
            if not torch.isfinite(cost):
                raise FloatingPointError("nonfinite training loss")
            cost.backward()
            if not torch.stack([p.grad.isfinite().all() for p in model.parameters()]).all():
                raise FloatingPointError("nonfinite gradient")
            rec["train"].append(cost.item())
            if method == "trigger":
                sample = local_secant(model.matrices(), lambda: loss(model, batch))
                opt.param_groups[0]["curvature"] = sample
                rec["secants"].append(sample)
            opt.step()
            if method == "trigger":
                state = opt.state[model.matrices()[0]]
                rec["curvature"].append(state["curvature"])
                rec["tau"].append(state["tau"])
            aux.step()
            if suite == "eos":
                ref = loss(model, probe)
                grads = torch.autograd.grad(ref, model.matrices())
                g = torch.cat([v.flatten() for v in grads])
                if not torch.isfinite(ref) or not torch.isfinite(g).all():
                    raise FloatingPointError("nonfinite probe")
                rec["probe_loss"].append(ref.item())
                rec["grad_norm"].append(g.norm().item())
                if prev is not None:
                    rec["oscillation"].append(oscillation_index(prev, g))
                prev = g
        model.eval()
        rec["drift"] = imbalance(model) - initial
        rec["val"] = evaluate(model, val, seq)["loss"]
        if suite == "context":
            if recipe.startswith(("qknorm", "learned")):
                heads = [block.attn.branch for block in model.blocks]
                gains = [getattr(a, "guard", a).gain.detach() for a in heads]
                rec["gains"] = torch.cat(gains).tolist()
                rec["effective_gains"] = {
                    str(n): torch.cat([a.guard.effective_gain(n).detach() for a in heads]).tolist()
                    if recipe.startswith("learned") else rec["gains"] for n in lengths}
            rec["lengths"] = {str(n): evaluate(model, val if role == "validation" else test, n, True) for n in lengths}
        elif role != "validation":
            rec["test"] = evaluate(model, test, seq)["loss"]
        if method in ("damped", "trigger"):
            rec["tau_median"] = statistics.median(state["tau"] for state in opt.state.values())
    except (FloatingPointError, torch.linalg.LinAlgError, OverflowError) as err:
        rec.update(status="failed", reason=str(err), failed_at=len(rec["train"]))
    return rec


def grid(suite):
    if suite == "depth":
        for depth in DEPTHS:
            for method, rates in DEPTH_GRID.items():
                for lr in rates:
                    yield depth, method, lr, "vanilla"
    elif suite == "context":
        for recipe in RECIPES:
            yield 6, "adamw", .004, recipe
    elif suite == "eos":
        for method in ("polar", "damped"):
            for lr in LRS + [1.28]:
                yield 6, method, lr, "vanilla"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", *STEPS], default="all")
    parser.add_argument("--corpus", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new JSONL file")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.get_default_device().type != "cpu":
        raise RuntimeError("CPU required")
    data = corpus(args.corpus)
    print("cpu", torch.__version__, torch.get_num_threads(), data[-1], flush=True)
    with args.output.open("x", encoding="utf8") as out:
        for suite in (STEPS if args.suite == "all" else [args.suite]):
            for spec in grid(suite):
                if args.smoke and (spec[0] != 6 or spec[2] not in (.0025, .01, .004)):
                    continue
                for seed in (SEEDS[:1] if args.smoke else SEEDS):
                    rec = run_cell(data, suite, *spec, seed, 2 if args.smoke else STEPS[suite],
                                   [128] if args.smoke else LENGTHS)
                    out.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
                    out.flush()
                print(suite, *spec, "last seed:", rec["status"], rec.get("val"), flush=True)


if __name__ == "__main__":
    main()
