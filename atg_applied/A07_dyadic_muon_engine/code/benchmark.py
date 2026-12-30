"""Single-thread CPU benchmark. Run from a structured checkout, never from tests."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dyadic_muon import DyadicMuon, BF16AdamW, FP32ReferenceMuon, quantize
from dyadic_muon.optimizer import RawMuon
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
assert torch.empty(0).device.type == "cpu"
DATA = ROOT / "evidence"
T, B, D, HEADS, LAYERS = 48, 8, 16, 2, 6
GRID = [.001, .004, .016, .064]
PILOT = [101, 102]
HELD = [301, 302, 303, 304, 305]
ARMS = ["FP32", "Adam"] + [a + "-" + f for f in ("BF16", "E4M3")
                            for a in ("Raw", "SR", "EF", "Scale", "Dyadic")]
FORMATS = ["BF16", "E4M3", "E5M2", "MXFP4"]


def make(params, name, lr, seed):
    kw = dict(lr=lr, seed=seed + 50000)
    if name == "Adam":
        return BF16AdamW(params, **kw)
    if name == "FP32":
        return FP32ReferenceMuon(params, **kw)
    arm, fmt = name.split("-")
    if arm in ("Raw", "SR"):
        return RawMuon(params, fmt=fmt, stochastic_rounding=arm == "SR", **kw)
    if arm not in ("Scale", "EF", "Dyadic"):
        raise ValueError(name)
    return DyadicMuon(params, fmt=fmt, exponent_separation=arm != "EF",
                      guard=arm == "Dyadic", compensate=arm == "Dyadic",
                      error_feedback_bits=0 if arm == "Scale" else 16, **kw)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3*D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, 2*D, bias=False)
        self.down = nn.Linear(2*D, D, bias=False)
        self.ln = nn.LayerNorm(D, elementwise_affine=False)
        d = D // HEADS
        phi = torch.outer(torch.arange(T).float(), 10000. ** (-torch.arange(0, d, 2)/d))
        self.register_buffer("c", phi.cos())
        self.register_buffer("s", phi.sin())
        self.register_buffer("mask", torch.ones(T, T, dtype=torch.bool).triu(1))

    def rot(self, x):
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack([a*self.c-b*self.s, a*self.s+b*self.c], -1).flatten(-2)

    def forward(self, x):
        q, k, v = self.qkv(self.ln(x)).reshape(len(x), T, 3, HEADS, D//HEADS).permute(2,0,3,1,4)
        score = self.rot(q) @ self.rot(k).transpose(-1,-2) / math.sqrt(D//HEADS)
        attn = score.masked_fill(self.mask, -math.inf).softmax(-1) @ v
        x = x + self.out(attn.transpose(1,2).reshape(len(x), T, D))
        return x + self.down(F.gelu(self.up(self.ln(x))))


def model():
    net = nn.Sequential(nn.Embedding(128, D), *[Block() for _ in range(LAYERS)],
                        nn.LayerNorm(D, elementwise_affine=False), nn.Linear(D,128,bias=False))
    nn.init.normal_(net[0].weight, std=.2)
    return net


def load(name):
    return torch.tensor(list((DATA / (name+".txt")).read_bytes()), dtype=torch.long)


def ce(net, batch):
    y = net(batch[:, :-1])
    return F.cross_entropy(y.flatten(0,1), batch[:, 1:].flatten())


@torch.no_grad()
def evaluate(net, split):
    windows = load(split).unfold(0, T+1, T)
    return sum(len(b)*ce(net, b).item() for b in windows.split(32)) / len(windows)


def train(opt, lossfn, steps):
    stats = dict(total=0, stalled=0, polar_calls=0, fallbacks=0)
    times = []
    for i in range(steps):
        t = time.perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        loss = lossfn(i)
        loss.backward()
        opt.step()
        times.append(time.perf_counter_ns() - t)
        for k in stats:
            stats[k] += opt.last[k]
        if not math.isfinite(loss.item()):
            raise FloatingPointError(i)
    return dict(**stats, **opt.memory(), steps=steps, ns=sum(times),
                median_ns=statistics.median(times))


def language(arm, seed, lr, pilot):
    torch.random.default_generator.manual_seed(seed)
    net = model()
    opt = make(net.parameters(), arm, lr, seed)
    steps = 48 if pilot else 144
    corpus = load("train")
    indices = np.random.default_rng(10000+seed).integers(0, len(corpus)-T, (steps,B))
    batches = corpus[torch.from_numpy(indices)[:,:,None] + torch.arange(T+1)]
    row = dict(arm=arm, seed=seed, lr=lr, pilot=pilot,
               batches=hashlib.sha256(batches.numpy().astype("<i8").tobytes()).hexdigest(),
               initial_val=evaluate(net,"val"))
    row.update(train(opt, lambda i: ce(net,batches[i]), steps))
    row.update(val=evaluate(net,"val"))
    if not pilot:
        row["test"] = evaluate(net,"test")
    return row


def matrix(task, fmt, kappa, seed, arm):
    torch.random.default_generator.manual_seed(seed)
    def orth():
        return torch.linalg.qr(torch.randn(8,8)).Q
    target = (orth() * torch.logspace(0,-math.log10(kappa),8)) @ orth().T
    u, v = [nn.Parameter(.2*torch.randn(8,8)) for _ in range(2)]
    opt = make([u] if task=="tied" else [u,v],arm+"-"+fmt,.004,seed)
    current = 0
    def loss(i):
        nonlocal current
        current = i
        err = u @ (u.T if task=="tied" else v.T)
        goal = tied_goal if task=="tied" else target
        return .5 * (err-goal).square().mean()
    if task=="tied":
        q = torch.linalg.svd(target).U
        tied_goal = (q * torch.logspace(0,-math.log10(kappa),8)) @ q.T
    row = dict(task=task, fmt=fmt, kappa=kappa, seed=seed, arm=arm,
               initial=loss(0).item(), lr=.004)
    start = time.perf_counter_ns()
    try:
        stats = train(opt,loss,48)
        final = loss(48).item()
        if not math.isfinite(final):
            raise FloatingPointError("nonfinite endpoint")
    except (FloatingPointError, np.linalg.LinAlgError, ValueError) as err:
        if isinstance(err, ValueError) and "finite" not in str(err):
            raise
        row.update(loss=None, failure=type(err).__name__+": "+str(err),
                   failed_at=current, elapsed_ns=time.perf_counter_ns()-start)
        return row
    row.update(stats,loss=final)
    return row


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False)+"\n")
    print(path.name, path.stat().st_size, path.open().readline().strip(), flush=True)


def run(out,matrix_only=False):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use an empty output directory")
    schedule = random.Random(8102)
    def collect(key, jobs, fn):
        schedule.shuffle(jobs)
        rows = []
        for i, job in enumerate(jobs):
            rows.append(fn(*job))
            if not i % 12:
                print(key, i+1, "/", len(jobs), job, flush=True)
        write(out/(key+".json"), rows)
        return rows
    if matrix_only:
        # Preserve the original schedule without touching the frozen LM rows.
        schedule.shuffle(list(range(len(PILOT)*len(ARMS)*len(GRID))))
        schedule.shuffle(list(range(len(HELD)*len(ARMS))))
    else:
        pilot = collect("pilot", [(a,s,l,True) for s in PILOT for a in ARMS for l in GRID],language)
        def select(a):
            return min(GRID, key=lambda l:statistics.mean(r["val"] for r in pilot
                       if r["arm"]==a and r["lr"]==l))
        pick = {a:select(a) for a in ARMS}
        write(out/"selected.json",pick)
        print(pick,flush=True)
        collect("held", [(a,s,pick[a],False) for s in HELD for a in ARMS],language)
    collect("matrix", [(t,f,k,s,a) for s in range(201,211)
          for t in ("tied","bilinear") for f in FORMATS for k in (10,100,1000)
          for a in ("Raw","SR","EF","Dyadic")],matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--matrix-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.matrix_only)
