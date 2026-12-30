"""CPU only, paired synthetic retrieval, stress tests and trained LM."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics as st
import sys
import time

import torch
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skip_cayley_ssm import SkipCayleyHybridBlock, SkipRouter, scan
from skip_cayley_ssm.cayley_state import unit
from skip_cayley_ssm.diagnostics import adversarial_frame, state_bytes

SEEDS = (17, 41, 83, 109, 127, 151, 179, 197, 223, 251)
LENGTHS = (128, 256, 512, 1024, 2048)
DESIGNS = ("Frame", "Sphere", "Token", "Synthetic-Zipf-KV")
# Each tuple is (recurrence, capacity, skip). Same routing for every cache arm.
ARMS = {
    "GLA": ("gla", 0, False),
    "GDN": ("delta", 0, False),
    "AllD": ("delta", 8, False),
    "AllC": ("cayley", 8, False),
    "SkipD": ("delta", 8, True),
    "SkipC": ("cayley", 8, True),
}


def rng(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    paths = [Path(__file__).resolve(), ROOT / "benchmarks/timing.py", *sorted((ROOT / "skip_cayley_ssm").glob("*.py"))]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def perm(b, n, g):
    return torch.rand(b, n, generator=g).argsort(-1)


def take(x, ids):
    return x.gather(1, ids.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def episodes(design, seed, b):
    """Single pass of 24 distinct addresses followed by multiple queries."""
    g = rng(seed)
    k = unit(torch.randn(b, 24, 16, generator=g))
    v = unit(torch.randn(b, 24, 8, generator=g))
    code = v  # continuous: candidate retrieval among the 24 loaded values
    labels = torch.arange(24).expand(b, -1)
    order = perm(b, 24, g)
    if design == "Frame":
        k[:, :16] = torch.linalg.qr(torch.randn(b, 16, 16, generator=g)).Q
    elif design in ("Token", "Synthetic-Zipf-KV"):
        dictionary = unit(torch.randn(24, 16, generator=g))
        ranks = perm(b, 24, g)
        k = dictionary[ranks]
        code = unit(torch.eye(8) - 1/8).expand(b, -1, -1)
        labels = torch.randint(8, (b, 24), generator=g)
        v = take(code, labels)
        if design == "Synthetic-Zipf-KV":
            probs = torch.arange(1., 25.).pow(-1.2)
            draws = torch.multinomial(probs, b*48, replacement=True, generator=g).view(b, 48)
            order = ranks.argsort(-1).gather(1, draws)
    u = torch.randn(k.shape, generator=g)
    return (k[:, None], v[:, None], u[:, None], take(k, order)[:, None],
            take(v, order)[:, None], code[:, None], labels.gather(1, order)[:, None])


def gates(k, kind):
    a = torch.full_like(k[..., :1], .995)
    if kind == "gla":
        a = 1 - .025 * k.abs()
    return a, torch.full_like(a[..., :1], .75), torch.full_like(a[..., :1], .10)


def update(arm, k, v, u, memory=None, cache=None):
    kind, m, skip = ARMS[arm]
    cache, keep, _, _ = SkipRouter(m)(k, v, cache)
    _, memory = scan(k, k, v, u, *gates(k, kind), state=memory, kind=kind,
                     skip=keep if skip else None)
    return memory, cache


def score(pred, hit, target, code, labels):
    right = ((pred @ code.mT).argmax(-1) == labels)
    loss = (pred - target).square().sum(-1)
    return dict(n=hit.numel(), hits=int(hit.sum()), correct=int(right.sum()),
                miss_correct=int((right & ~hit).sum()), mse=float(loss.double().mean()))


@torch.no_grad()
def recall(seed, design, train=32, test=64):
    k, v, u, q, target, code, labels = episodes(design, seed, train + test)
    rows = []
    for arm in ARMS:
        memory, cache = update(arm, k, v, u)
        plain = q @ memory.mT
        pred, hit = cache.lookup(q, plain)
        # One common read scalar per arm, fitted only on training misses.
        x = plain[:train][~hit[:train]].double()
        y = target[:train][~hit[:train]].double()
        gain = float((x * y).sum() / x.square().sum().clamp_min(1e-12))
        pred = torch.where(hit[..., None], pred, gain * pred)
        metrics = score(*(z[train:] for z in (pred, hit, target, code, labels)))
        raw = torch.where(hit[..., None], target, plain)
        unscaled = (raw[train:] - target[train:]).square().sum(-1).double().mean()
        rows.append(dict(seed=seed, design=design, arm=arm, gain=gain, raw_mse=float(unscaled),
                         slots=int(cache.valid[train:].sum()), **metrics))
    return rows


@torch.no_grad()
def long_recall(seed, b=16):
    k, v, u, q, target, code, labels = episodes("Token", seed + 10000, b)
    g = rng(seed + 20000)
    rest = (b, 1, LENGTHS[-1] - 24)
    def extend(x, normalize=True):
        tail = torch.randn(*rest, x.size(-1), generator=g)
        return torch.cat([x, unit(tail) if normalize else tail], 2).double()
    k, v, u = extend(k), extend(v), extend(u, False)
    q, target, code = q.double(), target.double(), code.double()
    rows = []
    for arm in [*ARMS, "Asym"]:
        memory = cache = None
        start = 0
        for length in LENGTHS:
            # Causal continuation; query the original 24 after distractor writes.
            for i in range(start, length, 32):
                x, y, z = (f[:, :, i:i+32] for f in (k, v, u))
                if arm == "Asym":
                    if memory is None:
                        memory = k.new_zeros(b, 1, 8, 16)
                        cache = SkipRouter(0).empty(x, y)
                    for key, val, aux in zip(x.unbind(2), y.unbind(2), unit(z).unbind(2)):
                        key = key.unsqueeze(-1)
                        memory = .995 * (memory - .75 * (memory @ key) @ aux.unsqueeze(-2))
                        memory = memory + val.unsqueeze(-1) @ key.mT
                else:
                    memory, cache = update(arm, x, y, z, memory, cache)
            pred, hit = cache.lookup(q, q @ memory.mT)
            metrics = score(pred, hit, target, code, labels)
            rows.append(dict(seed=seed, length=length, arm=arm,
                             max_norm=float(memory.norm(dim=(-2, -1)).max()), **metrics))
            start = length
    return rows


@torch.no_grad()
def stress():
    """Homogeneous rank-one switching. Log-rescale each 32-token panel."""
    k = torch.eye(2, dtype=torch.float64).repeat(16, 1)[None, None]
    u = k.flip(-1)
    a = torch.full_like(k[..., :1], .9)
    out = []
    for arm in [*ARMS, "Asym"]:
        s = torch.eye(2, dtype=k.dtype)[None, None]
        scale, cache = 0., None
        for i in range(32, 2049, 32):
            if arm == "Asym":
                # U and U^T, radius .9, norm 1.5. No forcing in any arm.
                for x, y in zip(k.unbind(2), u.unbind(2)):
                    s = .9*s + .96*(s @ x.unsqueeze(-1)) @ y.unsqueeze(-2)
            else:
                kind, m, skip = ARMS[arm]
                cache, keep, _, _ = SkipRouter(m)(k, k, cache)
                _, s = scan(k, k, 0*k, u, a, a*0+.75, a*0+.10, s,
                            skip=keep if skip else None, kind=kind)
            norm = float(torch.linalg.matrix_norm(s, ord=2).item())
            if arm != "Asym" and norm > 1 + 1e-11:
                raise ArithmeticError("expansive bounded transition")
            s = s / norm
            scale += math.log10(norm)
            if i in LENGTHS:
                if arm == "Asym" and abs(scale - i*math.log10(1.5)) > 1e-9:
                    raise ArithmeticError("incorrect shear witness")
                out.append(dict(length=i, arm=arm, log10_norm=scale))
    return out


WORDS = ("<bos> . ? ada ben cy dan eve fox gia hal red blue tan lime pink gold teal gray "
         "the sky sea looks calm bright").split()


def text_batch(b, t, generator):
    """Tokenized synthetic text. Never feed the answer to the prediction position."""
    if t < 56 or t % 4:
        raise ValueError("text length must be a multiple of four >= 56")
    colors = torch.randint(11, 19, (b, 8), generator=generator)
    facts = perm(b, 8, generator)
    queries = perm(b, 8, generator)
    dot = torch.ones_like(facts)
    first = torch.stack([3+facts, colors.gather(1, facts), dot], -1)
    last = torch.stack([2*dot, 3+queries, colors.gather(1, queries), dot], -1)
    # Filler clauses: "the sky looks bright" / "the sea looks calm" etc.
    middle = torch.randint(2, (b, (t-56)//4, 2), generator=generator)
    one = torch.ones_like(middle[..., 0])
    middle = torch.stack([19*one, 20+middle[..., 0], 22*one, 23+middle[..., 1]], -1)
    text = torch.cat([torch.zeros(b, 1, dtype=torch.long), first.flatten(1),
                      middle.flatten(1), last.flatten(1)], 1)
    index = torch.arange(t-30, t, 4)
    return text[:, :-1], text[:, 1:], index


def split_scores(logits, y, q):
    losses = -logits.double().log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    ans, fill = float(losses[:,q].sum()), float(losses[:,24:-32].sum())
    return dict(answer=ans, filler=fill, other=float(losses.sum())-ans-fill)


def swap_first(x, q):
    # Swap two actual facts, never touch query order, filler or feedback.
    cf = x.clone()
    i = (x[:,1:25:3] == x[:,q[0],None]).int().argmax(1)
    rows = torch.arange(len(x))
    a, b = 2 + 3*i, 2 + 3*((i+1)%8)
    cf[rows,a], cf[rows,b] = x[rows,b], x[rows,a]
    return cf, x[rows,a], x[rows,b]


def follow(original, swapped, old, new):
    # Contrast on changed bindings, before the first answer enters the stream.
    i = torch.arange(len(old))
    mask = old != new
    d = swapped.double()-original.double()
    return dict(changed=int(mask.sum()), both=int((mask & (original.argmax(-1)==old)
                 & (swapped.argmax(-1)==new)).sum()),
                shift=float((d[i,new]-d[i,old])[mask].sum()))


def bigram(seed):
    counts = torch.ones(625, dtype=torch.double)
    g = rng(seed+30000)
    for _ in range(160):
        x,y,_ = text_batch(8,128,g)
        counts += (25*x+y).flatten().bincount(minlength=625)
    log = counts.reshape(25,25).log().log_softmax(-1)
    rows = []
    for t in LENGTHS:
        x,y,q = text_batch(32,t,rng(seed+40000+t))
        cf,a,b = swap_first(x,q)
        logits = log[x]
        split = split_scores(logits,y,q)
        rows.append(dict(seed=seed, length=t, arm="Bigram", tokens=y.numel(),
                         n=256, nll=sum(split.values()), **split,
                         correct=int((logits[:,q].argmax(-1)==y[:,q]).sum()),
                         **follow(logits[:,q[0]],log[cf[:,q[0]]],a,b)))
    return rows


class TinyLM(nn.Module):
    """Bigram front-end is shared across arms; no pin labels or answer oracle."""

    def __init__(self, arm):
        super().__init__()
        kind, m, skip = ARMS[arm]
        d = 24
        self.token = nn.Embedding(len(WORDS), d)
        self.prev = nn.Embedding(len(WORDS), d)
        self.mixer = SkipCayleyHybridBlock(d, 2, m, kind=kind, skip_write=skip)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(WORDS)))

    def forward(self, x):
        prev = F.pad(x[:, :-1], (1, 0))
        return self.head(self.mixer(self.token(x) + self.prev(prev)))

    def step(self, x, prev, state):
        out, state = self.mixer.step(self.token(x) + self.prev(prev), state)
        return self.head(out), state


@torch.inference_mode()
def latency(model, x, repeats=3):
    """Batch-one, includes embedding and head; fixed tokens, no sampler."""
    stream = x[:1, :128].unbind(1)
    first = torch.zeros_like(stream[0])
    runs = []
    for _ in range(1 + repeats):
        state, prev = None, first
        t = time.perf_counter_ns()
        for tok in stream:
            _, state = model.step(tok, prev, state)
            prev = tok
        runs.append((time.perf_counter_ns()-t) / (1e6 * len(stream)))
    return runs[1:], state_bytes(state)


def lm(seed, arm, steps=160, batch=8, test=32, models=None):
    torch.random.default_generator.manual_seed(seed)
    model = TinyLM(arm).cpu()
    optim = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01, foreach=False)
    train = rng(seed + 30000)
    losses = []
    for _ in range(steps):
        x, y, _ = text_batch(batch, 128, train)
        optim.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        losses.append(float(loss.detach()))
    model.eval()
    rows = []
    with torch.inference_mode():
        for length in LENGTHS:
            x, y, query = text_batch(test, length, rng(seed + 40000 + length))
            total = correct = 0
            outs = []
            for j in range(0, test, 8):
                logits, target = model(x[j:j+8]), y[j:j+8]
                outs.append(logits)
                total += float(F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum"))
                correct += int((logits[:, query].argmax(-1) == target[:, query]).sum())
            out = torch.cat(outs)
            cf,old,new = swap_first(x,query)
            counter = torch.cat([model(z)[:,query[0]] for z in cf.split(8)])
            rows.append(dict(seed=seed, arm=arm, length=length, tokens=y.numel(),
                             **split_scores(out,y,query),
                             **follow(out[:,query[0]], counter, old, new),
                             nll=total, ppl=math.exp(total/y.numel()), n=test*8, correct=correct))
        ms, payload = latency(model, x)
    if models is not None:
        models[arm] = model
    from timing import fingerprint
    return rows, dict(arm=arm, seed=seed, checkpoint=fingerprint(model), losses=losses, timings=ms, ms=st.median(ms),
                      parameters=sum(p.numel() for p in model.parameters()), bytes=payload)


@torch.inference_mode()
def route_latency():
    """One saturated cache, admission + cache maintenance only (no attention)."""
    k = torch.randn(1, 2, 8, 12, generator=rng(1))
    cache = SkipRouter(8, policy="prefix")(k, k)[0]
    mask = torch.zeros(1, 1, dtype=torch.bool)
    x = k[:, :, :1]
    timings = {}
    for policy in ("known", "coherence"):
        router = SkipRouter(8, policy=policy)
        pin = mask if policy == "known" else None
        runs = []
        for _ in range(4):
            start = time.perf_counter_ns()
            for _ in range(128):
                router(x, x, cache, pin_mask=pin)
            runs.append((time.perf_counter_ns() - start) / 128e6)
        timings[policy] = runs[1:]
    return timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="in-memory path test, never writes results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.empty(0).device.type == "cpu"
    smoke = args.smoke
    from timing import measure, cpu_name
    data = dict(cpu=cpu_name(), inter=[], local=[], sources=sources(), python=sys.version, torch=torch.__version__,
                host=platform.platform(), threads=torch.get_num_threads(), device="cpu",
                frame=adversarial_frame(), A=[], B=[], stress=stress(), C=[], runs=[],
                route_ms=route_latency())
    for seed in SEEDS[:1 if smoke else 10]:
        for design in DESIGNS:
            data["A"].extend(recall(seed, design))
    print("A", len(data["A"]), "rows; adversarial", data["frame"], flush=True)
    for seed in SEEDS[:1 if smoke else 3]:
        data["B"].extend(long_recall(seed, b=2 if smoke else 16))
    print("B", len(data["B"]), "rows", flush=True)
    for i, seed in enumerate(SEEDS[:1 if smoke else 3]):
        models = {}
        data["local"].extend(bigram(seed))
        names = list(ARMS)
        for arm in names[i*2:] + names[:i*2]:
            rows, info = lm(seed, arm, models=models, steps=2 if smoke else 160, test=2 if smoke else 32)
            data["C"].extend(rows)
            data["runs"].append(info)
            print(seed, arm, "PPL", rows[0]["ppl"], rows[-1]["ppl"], "ms", info["ms"], flush=True)
        x = text_batch(32,2048,rng(seed+42048))[0][:8,:128].contiguous()
        tokens = x[:1].unbind(1)
        first = torch.zeros_like(tokens[0])
        def step(net):
            state, prev = None,first
            for tok in tokens:
                _, state = net.step(tok,prev,state)
                prev = tok
        data["inter"].extend(measure(seed,models,dict(step=step,prefill=lambda n:n(x[:1]),
                                    batch=lambda n:n(x)),dict(step=128,prefill=128,batch=1024)))
    if sources() != data["sources"]:
        raise RuntimeError("benchmark sources changed during execution")
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if not smoke:
        path = ROOT / "benchmarks/results.json"
        path.write_text(encoded, encoding="utf8")
        print(path, path.stat().st_size, digest(path), path.read_text().splitlines()[0])


if __name__ == "__main__":
    main()
