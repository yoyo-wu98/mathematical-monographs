"""One process per stage; no test metric is computed by the pilot command."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tt_shampoo import TTShampoo, diagnose, solve, apply, factor_ratio
from archive import Archived as TTShampoo, diagnose

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
PILOT, TEST = (17, 29), tuple(range(101, 111))
METHODS = ("SGD", "AdamW", "Muon", "Shampoo", "SOAP", "TT1", "TT2", "Gate")
GRID = (.0003, .001, .003, .01, .03, .1, .3)
TASKS = ("attention", "coupled")
STEPS = 120
PATH = ROOT/"evidence"


def nbytes(obj):
    if torch.is_tensor(obj):
        return obj.numel()*obj.element_size()
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(map(nbytes, obj.values()))
    if isinstance(obj, (list, tuple)):
        return sum(map(nbytes, obj))
    return 0


class Net(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.emb = nn.Embedding(27, 16)
        self.pos = nn.Parameter(torch.randn(16, 16)*.02, requires_grad=task == "attention")
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 27, bias=False)
        self.hidden = nn.ModuleDict()
        sizes = (dict(qkv=(16,48), out=(16,16), up=(16,32), down=(32,16))
                 if task == "attention" else
                 dict(left=(32,32), right=(32,32), mix=(32,16)))
        for key, dims in sizes.items():
            self.hidden[key] = nn.Linear(*dims, bias=False)

    def forward(self, idx):
        x, m = self.emb(idx), self.hidden
        if self.task == "attention":
            x = x + self.pos
            b, t, d = x.shape
            q, k, v = [a.reshape(b,t,2,8).transpose(1,2)
                       for a in m.qkv(F.layer_norm(x, (d,))).chunk(3, dim=-1)]
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + m.out(a.transpose(1,2).reshape(b,t,d))
            x = x + m.down(F.gelu(m.up(F.layer_norm(x, (d,)))))
        else:
            z = torch.cat((x, F.pad(x[:, :-1], (0,0,1,0))), dim=-1)
            x = x + m.mix(F.gelu(m.left(z))*m.right(z))
        return self.head(self.norm(x))


def corpus(stage):
    raw = (ROOT/"data/alice.bin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "bd60ecebe17ac69c7915826f997144c7a5f5bc1a2894cbc76bc8b6ac92d67830"
    start = 102000 if stage == "pilot" else 118320
    return (torch.tensor(list(raw[:102000])),
            torch.tensor(list(raw[start:start+16320])).view(-1,17))


class Reference:
    """Exact SVD polar momentum, EMA Shampoo or moving-basis diagonal."""
    def __init__(self, params, lr, name):
        self.params, self.lr, self.name = params, lr, name
        self.state = {p: dict(m=torch.zeros_like(p)) for p in params}
        self.t = 0

    @torch.no_grad()
    def step(self):
        for p in self.params:
            s, g = self.state[p], p.grad
            m = s["m"].lerp_(g, .1)
            if self.name == "Muon":
                u, z, h = torch.linalg.svd(m, full_matrices=False)
                direction = (u*(z > z.max()*1e-6)) @ h
            else:
                for key, gram in (("l", g@g.T), ("r", g.T@g)):
                    if not self.t:
                        s[key] = torch.zeros_like(gram)
                    s[key].lerp_(gram, .05)
                if self.t % 8 == 0:
                    a, u = torch.linalg.eigh(s["l"])
                    b, v = torch.linalg.eigh(s["r"])
                    if self.name == "Shampoo":
                        def power(x, q):
                            x = x.clamp_min(0)
                            return (q*(x + 1e-3*x.mean() + 1e-12)**(-.25)) @ q.T
                        s.update(u=power(a,u), v=power(b,v))
                    else:
                        s["var"] = (torch.zeros_like(g) if not self.t else
                            (u.T@s["u"]).square() @ s["var"] @ (s["v"].T@v).square())
                        s.update(u=u, v=v)
                u, v = s["u"], s["v"]
                if self.name == "Shampoo":
                    direction = u@m@v
                else:
                    var = s["var"].lerp_((u.T@g@v).square(), .05)
                    direction = u @ ((u.T@m@v)/(var.sqrt()+1e-8)) @ v.T
            p.mul_(1-.01*self.lr).add_(direction, alpha=-self.lr*math.sqrt(
                p.numel())/max(float(direction.norm()), 1e-20))
        self.t += 1


def train(task, seed, method, lr, data):
    trainset, evaluation = data
    torch.random.default_generator.manual_seed(seed)
    net = Net(task)
    hidden = list(net.hidden.parameters())
    aux = [p for name,p in net.named_parameters() if not name.startswith("hidden.")]
    other = torch.optim.AdamW(aux, lr=lr, foreach=False)
    if method == "SGD":
        opt = torch.optim.SGD(hidden, lr=lr, momentum=.9, weight_decay=.01)
    elif method == "AdamW":
        opt = torch.optim.AdamW(hidden, lr=lr, foreach=False)
    elif method in ("TT1", "TT2", "Gate"):
        opt = TTShampoo(hidden, lr=lr, bond={"TT1":1, "TT2":2, "Gate":"auto"}[method],
                        fallback="muon", weight_decay=.01)
    else:
        opt = Reference(hidden, lr, method)
    idx = torch.randint(len(trainset)-16, (STEPS,16,1),
                        generator=torch.Generator().manual_seed(7000+seed))
    batches = trainset[idx + torch.arange(17)]
    tail = {k:[] for k in net.hidden}
    def ce(b):
        return F.cross_entropy(net(b[:, :-1]).flatten(0,1), b[:,1:].reshape(-1))
    start = perf_counter()
    optwall = 0.
    for t, batch in enumerate(batches):
        net.zero_grad(set_to_none=True)
        loss = ce(batch)
        if not torch.isfinite(loss):
            return dict(loss=None, failed_at=t)
        loss.backward()
        if t >= STEPS-8:
            for k, layer in net.hidden.items():
                tail[k].append(layer.weight.grad.clone().numpy())
        tick = perf_counter()
        opt.step()
        other.step()
        optwall += perf_counter()-tick
    elapsed = perf_counter()-start
    with torch.no_grad():
        val = sum(float(ce(b))*len(b) for b in evaluation.split(64))/len(evaluation)
    return dict(loss=val if math.isfinite(val) else None, us=elapsed*1e6/STEPS,
                opt_us=optwall*1e6/STEPS, bytes=nbytes(opt.state)+nbytes(other.state),
                diag={k:diagnose(g)[0] for k,g in tail.items()},
                counts=[s["counts"] for s in opt.state.values() if "counts" in s])


def run(stage, suite):
    if suite == "net":
        tasks, methods, grid = TASKS, METHODS, GRID
        data = corpus(stage)
        call = lambda *args: train(*args, data)
    else:
        from quadratics import tasks, methods, grid, trial
        call = trial
    pilot = PATH/(suite+"_pilot.json")
    def save(filename, payload):
        with filename.open("x") as f:
            json.dump(payload, f, sort_keys=True, allow_nan=False, separators=(",",":"))
            f.write("\n")
        raw = filename.read_bytes()
        print(filename.name, len(raw), hashlib.sha256(raw).hexdigest(), raw[:24], flush=True)
    if stage == "pilot":
        records, chosen = [], {}
        for task in tasks:
            chosen[task] = {}
            for method in methods:
                candidates = []
                for lr in grid:
                    scores = []
                    for seed in PILOT:
                        row = call(task,seed,method,lr)
                        records.append(dict(task=task, seed=seed, method=method, lr=lr, **row))
                        scores.append(row["loss"] if row["loss"] is not None else 1e100)
                    candidates.append((sum(scores)/len(scores),lr))
                chosen[task][method] = min(candidates)[1]
                print(task, method, min(candidates), flush=True)
        save(pilot, dict(chosen=chosen, records=records))
    else:
        raw = pilot.read_bytes()
        chosen = json.loads(raw)["chosen"]
        records = []
        for task in tasks:
            for seed in TEST:
                order = list(methods)
                random.Random(seed).shuffle(order)
                for method in order:
                    lr = chosen[task][method]
                    records.append(dict(task=task, seed=seed, method=method, lr=lr,
                                        **call(task,seed,method,lr)))
            print(task,len(records),flush=True)
        save(PATH/(suite+"_test.json"),
             dict(pilot_sha=hashlib.sha256(raw).hexdigest(), records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=("net","quad"))
    p.add_argument("stage", choices=("pilot","test"))
    args = p.parse_args()
    run(args.stage, args.suite)
