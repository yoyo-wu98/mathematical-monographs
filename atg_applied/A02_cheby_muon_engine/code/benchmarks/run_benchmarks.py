"""One CPU thread. Fresh output directory per invocation; no test-time selection."""
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import math
import platform
import random
import statistics as stats
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cheby_muon import ChebySoftPolarMuon
from benchmarks.probes import probe
from benchmarks.workloads import BATCH, Task, corpus, pretrain

METHODS = ("AdamW", "Raw", "Soft", "Cheby")
PILOT = (2101, 2102, 2103)
TEST = tuple(range(9101, 9111))
INTERVAL = 10
STEPS = 150
PRETRAIN = 400
GRID = (.00075, .003, .006, .012, .025, .05, .1, .2)


def optimizer(model, task, method, lr):
    if method == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    return ChebySoftPolarMuon(model, lr=lr, mode={"Cheby": "auto", "Raw": "raw", "Soft": "soft"}[method],
                              adam_lr_scale=0.15)


def run(task, method, seed, lr, steps):
    model, batch_loss, val_loss = task.instance(seed)
    opt = optimizer(model, task, method, lr)
    row = dict(task=task.name, method=method, seed=seed, lr=lr, failed=None, curve=[], elapsed_ms=[0.])
    total = optim = matrices = mp = k = nonzero = 0
    frac = weight = 0.
    raw = 0
    routes = {}
    params = [p for p in model.parameters() if p.requires_grad]
    matrices_only = {p for name, p in model.named_parameters() if p.requires_grad and
                     p.ndim == 2 and name not in ("token.weight", "pos.weight")}
    measure = method == "Cheby" and seed in TEST and task.name in ("A-low", "B-noisy")
    if measure:
        row["probes"] = probe(model, batch_loss, seed, 0)
    step = 0
    try:
        with torch.no_grad():
            row["curve"].append(float(val_loss()))
        for step in range(1, steps + 1):
            t0 = perf_counter_ns()
            rate = lr * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / (steps - 1)))
            for group in opt.param_groups:
                group["lr"] = rate
            opt.zero_grad(set_to_none=True)
            if task.name == "C-clean":
                loss = batch_loss()
                loss.backward()
                t1 = perf_counter_ns()
                opt.step()  # no split, no full-batch flag, no task hint
            else:
                # Same two graphs and mean gradient for every method.
                left, right = batch_loss(halves=True)
                a = torch.autograd.grad(left, params)
                b = torch.autograd.grad(right, params)
                loss = (left.detach() + right.detach()) * .5
                for p, x, y in zip(params, a, b):
                    p.grad = (x + y).mul_(.5)
                t1 = perf_counter_ns()
                if method == "Cheby":
                    pairs = {p: (x, y) for p, x, y in zip(params, a, b) if p in matrices_only}
                    opt.step(split_grads=pairs)
                else:
                    opt.step()
            t2 = perf_counter_ns()
            total += t2 - t0
            optim += t2 - t1
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("training loss")
            if method == "Cheby":
                for s in opt.diagnostics.values():
                    matrices += 1
                    frac += s.bulk_fraction
                    assert s.source == ("bulk" if task.name == "C-clean" else "split")
                    mp += s.mp_weight > 0
                    weight += s.mp_weight
                    raw += s.route == "raw"
                    routes[s.route] = routes.get(s.route, 0) + 1
                    k += s.degree
                    nonzero += s.amplitude > 0
            if measure and step in (steps//2, steps):
                row["probes"].extend(probe(model, batch_loss, seed, step))
            if step % INTERVAL == 0:
                with torch.no_grad():
                    val = float(val_loss())
                    if not math.isfinite(val) or val >= 1e6:
                        raise FloatingPointError("validation loss invalid or >= 1e6")
                    row["curve"].append(val)
                    row["elapsed_ms"].append(total / 1e6)
    except FloatingPointError as exc:
        row.update(failed=f"step {step}: {exc}")
        return row
    row.update(final=row["curve"][-1], ms=total / steps / 1e6, opt_ms=optim / steps / 1e6)
    if matrices:
        row.update(mp_rate=mp/matrices, degree=k/max(mp, 1), calibrated=nonzero/max(mp, 1),
                   bulk=frac/matrices, matrices=matrices, mp_steps=mp, raw_steps=raw,
                   mp_weight=weight/matrices, routes=routes)
    return row


def reached(row, target):
    if row["failed"]:
        return None
    return next((i * INTERVAL for i, loss in enumerate(row["curve"]) if loss <= target), None)


def grid(method):
    return list(GRID)


def tune(task, steps, seeds, emit, rng, smoke):
    rates = {m: grid(m) if not smoke else [.012] for m in METHODS}
    results = {}
    jobs = [(m, lr, seed) for m in METHODS for lr in rates[m] for seed in seeds]
    rng.shuffle(jobs)
    for m, lr, seed in jobs:
        row = run(task, m, seed, lr, steps)
        results[m, lr, seed] = row
        emit(row)
    chosen = {}
    for m in METHODS:
        trials = []
        for lr in rates[m]:
            rows = [results[m, lr, s] for s in seeds]
            if all(not r["failed"] for r in rows):
                trials.append((stats.mean(r["final"] for r in rows), lr))
        if not trials:
            raise RuntimeError(f"no complete pilot rate: {task.name}, {m}")
        score, lr = min(trials)
        chosen[m] = dict(lr=lr, mean=score, boundary=lr in (min(rates[m]), max(rates[m])),
                         tried=rates[m])
    start = stats.mean(results[METHODS[0], rates[METHODS[0]][0], s]["curve"][0] for s in seeds)
    target = 0.2 * start + 0.8 * min(v["mean"] for v in chosen.values())
    return dict(selected=chosen, initial=start, target=target)


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n")
    assert json.loads(path.read_bytes()) == obj


def source_hashes():
    files = [*ROOT.glob("cheby_muon/*.py"), *ROOT.glob("benchmarks/*.py")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="development only; different seed IDs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.get_default_device().type != "cpu":
        raise RuntimeError("CPU required")
    if args.smoke:
        steps, warm, pilot, test = 20, 25, [21], [31]
    else:
        steps, warm, pilot, test = STEPS, PRETRAIN, list(PILOT), list(TEST)
    assert not set(pilot) & set(test)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    order = random.Random(202913)
    manifest = {}
    data = {f"{task}-{s}": corpus(f"{task}-{s}", manifest)
            for task in ("A", "B") for s in ("train", "pilot")}
    checkpoint, losses = pretrain(data["A-train"], warm)
    meta = dict(cpu=platform.machine(), platform=platform.platform(), version=sys.version,
                torch=str(torch.__version__), threads=torch.get_num_threads(), smoke=args.smoke,
                device=str(torch.get_default_device()), cuda_visible=os.environ["CUDA_VISIBLE_DEVICES"],
                omp=os.environ["OMP_NUM_THREADS"], grid=list(GRID) if not args.smoke else [.012],
                pilot=pilot, test=test, interval=INTERVAL, steps=steps, pretrain=warm,
                pretrain_first_last=losses, sources=source_hashes(), corpus=manifest)
    meta.update(near_band=[.75, 1.25], probe_steps=[0, steps//2, steps],
                probe_draws_per_half=32, comparison_family=len(BATCH)*(len(METHODS)-1),
                task_batches=BATCH, methods=list(METHODS))
    save(out / "design.json", meta)
    choices = {}
    with (out / "pilot.jsonl").open("x") as fp:
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=fp, flush=True)
        for name in BATCH:
            task = Task(name, False, data, checkpoint)
            choices[name] = tune(task, steps, pilot, emit, order, args.smoke)
            print("frozen", name, choices[name], flush=True)
    if source_hashes() != meta["sources"]:
        raise RuntimeError("source changed during pilot")
    save(out / "selection.json", choices)
    choices = json.loads((out / "selection.json").read_bytes())
    meta["selection_sha256"] = hashlib.sha256((out / "selection.json").read_bytes()).hexdigest()
    meta["pilot_sha256"] = hashlib.sha256((out / "pilot.jsonl").read_bytes()).hexdigest()
    # No evaluation corpus constructed and no evaluation seed used before this line.
    for name in ("A", "B"):
        data[name + "-test"] = corpus(name + "-test", manifest)
    save(out / "protocol.json", meta)
    with (out / "heldout.jsonl").open("x") as fp:
        for name in BATCH:
            task = Task(name, True, data, checkpoint)
            for seed in test:
                methods = list(METHODS)
                order.shuffle(methods)
                for m in methods:
                    row = run(task, m, seed, choices[name]["selected"][m]["lr"], steps)
                    row["hit"] = reached(row, choices[name]["target"])
                    row["hit_ms"] = (None if row["hit"] is None else
                                     row["elapsed_ms"][row["hit"] // INTERVAL])
                    print(json.dumps(row, allow_nan=False), file=fp, flush=True)
            print("evaluated", name, flush=True)
    if source_hashes() != meta["sources"]:
        raise RuntimeError("source changed during run")
    for name in ("pilot", "heldout"):
        rows = [json.loads(line) for line in (out / (name + ".jsonl")).read_text().splitlines()]
        print(name, len(rows), "failures", sum(bool(r["failed"]) for r in rows))


if __name__ == "__main__":
    main()
