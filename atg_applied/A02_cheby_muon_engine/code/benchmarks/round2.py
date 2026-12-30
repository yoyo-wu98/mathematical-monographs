"""One CPU thread per job. Pilot, freeze, then evaluate without choosing on test loss."""
import argparse
import hashlib
import json
import math
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns as clock

import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.workloads import Task, corpus, pretrain
from benchmarks.controls import UNSPLIT, optimizer
from benchmarks.probes import probe

CORE = ["AdamW", "Raw", "Soft", "BulkBoost", "Gate", "Cheby"]
EXTRA = ["Lazy", "Cap1", "Pure", "RMS", "Shift", "Matched", "LegacyGate", "Unsplit"]
GRID = [.00003, .00015, .000375, .00075, .0015, .003, .006, .012, .025, .05, .1, .2, .4, .8]
STEPS = 150


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sources():
    return {str(p.relative_to(ROOT)):sha(p) for d in ("cheby_muon","benchmarks")
            for p in sorted((ROOT/d).glob("*.py"))}


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    assert json.loads(p.read_bytes()) == obj


class Spike:
    """Three-spike stochastic quadratic. Full gradient W-T plus white matrix noise."""
    name = "D"
    def __init__(self, instance):
        gen = torch.Generator().manual_seed(instance)
        u, v = [torch.linalg.qr(torch.randn(k,3,generator=gen)).Q for k in (96,128)]
        self.target = (u * (torch.tensor([1.2, 1., .8])*(96/128)**.25)) @ v.T

    def instance(self, seed):
        model = nn.Linear(128,96,bias=False)
        model.weight.detach().zero_()
        rng = torch.Generator().manual_seed(seed+10000)
        def loss(gen=rng, *, halves=False):
            e = torch.randn(2,96,128,generator=gen)*math.sqrt(2/128)
            d = model.weight-self.target
            def half(a):
                return .5*(d+a).square().sum()
            return (half(e[0]),half(e[1])) if halves else half(e.mean(0))
        def val():
            return (model.weight-self.target).square().sum()
        return model, loss, val


def train(task, arm, seed, lr, steps=STEPS, probes=False):
    model, loss, val = task.instance(seed)
    clean = task.name == "C-clean"
    opt = optimizer(model, arm, lr, clean)
    params = [p for p in model.parameters() if p.requires_grad]
    mats = {p for k,p in model.named_parameters() if p.requires_grad and p.ndim == 2
            and k not in ("token.weight", "pos.weight")}
    @torch.no_grad()
    def score():
        v = float(val())
        if not math.isfinite(v) or v >= 1e6:
            raise FloatingPointError("validation")
        return v
    rec = dict(arm=arm, seed=seed, lr=lr, curve=[score()], ms=[0.], failed=None, probes=[])
    total = optim = splits = pos = raw = calls = 0
    hist = Counter()
    clean_screen = clean_zero = 0
    if probes:
        rec["probes"] += probe(model, loss, seed, 0)
    try:
        for i in range(steps):
            start = clock()
            rate = lr*(.55+.45*math.cos(math.pi*i/(steps-1)))
            for g in opt.param_groups:
                g["lr"] = rate
            opt.zero_grad(set_to_none=True)
            split = not clean and arm not in UNSPLIT and (arm != "Lazy" or i%8 == 0)
            if split:
                a,b = loss(halves=True)
                ga,gb = torch.autograd.grad(a,params),torch.autograd.grad(b,params)
                for p,x,y in zip(params,ga,gb):
                    p.grad = (x+y)*.5
                mid = clock()
                opt.step(split_grads={p:(x,y) for p,x,y in zip(params,ga,gb) if p in mats})
                del ga,gb,a,b,x,y
                splits += 1
            else:
                loss().backward()
                mid = clock()
                opt.step()
            end = clock()
            if clean and arm == "BulkBoost":
                for p in mats:
                    clean_screen += 1
                    clean_zero += opt.state[p]["sample_var"] == 0.
            total += end-start
            optim += end-mid
            for v in getattr(opt,"diagnostics",{}).values():
                raw += v.route == "raw"
                if v.mp_weight:
                    calls += 1
                    if arm not in ("Gate","LegacyGate","Shift"):
                        hist[str(v.degree)] += 1
                    pos += v.amplitude > 0
            if probes and i+1 in (75,150):
                rec["probes"] += probe(model, loss, seed, i+1)
            if (i+1)%10 == 0:
                rec["curve"].append(score())
                rec["ms"].append(total/1e6)
    except FloatingPointError as exc:
        rec["failed"] = str(exc)
    if clean and arm == "BulkBoost":
        rec.update(screen_count=clean_screen, screen_zero=clean_zero)
    rec.update(hist=dict(hist), calls=calls, positive=pos, raw=raw, splits=splits, opt_ms=optim/1e6)
    return rec


def search(evaluate):
    # Every method gets the same initial rates and two neighboring midpoints.
    # Extend endpoints geometrically, retain failures, never hide a null boundary.
    scores = {}
    def add(r):
        scores[r] = evaluate(r)
    for r in GRID:
        add(r)
    for _ in range(10):
        _, best = min((v,k) for k,v in scores.items() if v is not None)
        if best not in (min(scores),max(scores)):
            break
        add(best/4 if best == min(scores) else best*2)
    rates = sorted(scores)
    j = rates.index(best)
    if 0 < j < len(rates)-1:
        for k in (j-1,j+1):
            add(math.sqrt(best*rates[k]))
    score, rate = min((v,k) for k,v in scores.items() if v is not None)
    return dict(lr=rate, mean=score, boundary=rate in (min(scores),max(scores)),
                tried=sorted(scores), coarse=best)


def make(name, test, block, data, checkpoint, manifest):
    if name == "D":
        return Spike((5300 if test else 5200)+block)
    if name[0] in "AB":
        prefix = name[0]
        split = prefix+("-test" if test else "-pilot")
        data[split] = corpus(split,manifest)
        if not test and name == "B-noisy":
            # Broaden the single-file validation domain without using the test file.
            from sysconfig import get_path
            for f in ("email/policy.py","email/parser.py","email/_policybase.py"):
                p = Path(get_path("stdlib"))/f
                manifest[f] = sha(p)
                data[split] = torch.cat((data[split],torch.frombuffer(bytearray(p.read_bytes()),dtype=torch.uint8).long()))
    task = Task(name,test,data,checkpoint)
    if name == "C-noisy":
        x,y = task.train
        gen = torch.Generator().manual_seed(450)
        u,v = (torch.linalg.qr(torch.randn(64,64,generator=gen)).Q for _ in range(2))
        s = torch.arange(1.,65).pow(-1.25)
        w = (u*(s*(8/s.norm())))@v.T
        z = torch.randn(512,64,generator=torch.Generator().manual_seed((470 if test else 460)+block))
        task.val = z,z@w
    return task


def job(out, name, block):
    out.mkdir(parents=True,exist_ok=False)
    manifest, data, ck = {}, {}, None
    if name[0] in "AB":
        data["A-train"] = corpus("A-train",manifest)
        ck, _ = pretrain(data["A-train"],400)
        if name[0] == "B":
            data["B-train"] = corpus("B-train",manifest)
    arms = CORE + (EXTRA if name in ("C-noisy","D") else ["Lazy"] if name=="C-clean" else [])
    pilot = list(range(3101+block*100,3104+block*100))
    seeds = list(range(12101+block*100,12111+block*100))
    design = dict(name=name, block=block, pilot=pilot, seeds=seeds, arms=arms, sources=sources(),
                  torch=str(torch.__version__), device=str(torch.get_default_device()), threads=torch.get_num_threads())
    save(out/"design.json",design)
    rng = random.Random(501+block)
    chosen = {}
    task = make(name,False,block,data,ck,manifest)
    with (out/"pilot.jsonl").open("x") as fp:
        for arm in arms:
            def score(rate):
                rows = [train(task,arm,seed,rate) for seed in pilot]
                for r in rows:
                    print(json.dumps(r,allow_nan=False),file=fp,flush=True)
                if not any(r["failed"] for r in rows):
                    return st.mean(r["curve"][-1] for r in rows)
            chosen[arm] = search(score)
            print(name,block,arm,chosen[arm]["lr"],chosen[arm]["boundary"],flush=True)
    assert sources()==design["sources"]
    save(out/"freeze.json",dict(chosen=chosen,pilot=sha(out/"pilot.jsonl"),design=sha(out/"design.json")))
    frozen = json.loads((out/"freeze.json").read_bytes())
    task = make(name,True,block,data,ck,manifest)
    save(out/"protocol.json",dict(corpus=manifest,freeze=sha(out/"freeze.json")))
    with (out/"eval.jsonl").open("x") as fp:
        for seed in seeds:
            order = arms.copy()
            rng.shuffle(order)
            for arm in order:
                rec = train(task,arm,seed,frozen["chosen"][arm]["lr"],
                            probes=arm=="Cheby" and name in ("C-noisy","A-low","B-noisy"))
                print(json.dumps(rec,allow_nan=False),file=fp,flush=True)
    assert sources()==design["sources"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("block", type=int)
    ap.add_argument("out",type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_default_device().type=="cpu"
    job(args.out,args.name,args.block)
