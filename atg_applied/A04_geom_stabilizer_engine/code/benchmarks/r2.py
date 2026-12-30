"""Two-stage single-thread CPU trials. Freeze LR choices before reading held-out scores."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

import run_benchmarks as b

VALIDATION = tuple(b.SEEDS)
HELDOUT = (101, 137, 173)
DEPTHS = (6, 12, 24, 36)
RATES = {**b.DEPTH_GRID, "branch_ns": b.LRS, "branch_exact": b.LRS}
EOS_RATES = (*b.LRS, 1.28, 2.56)
EOS = ("polar", "damped", "trigger")
CONTEXT = (*b.RECIPES, "learned")
STRESS = ("qknorm", "learned", "qknorm_high", "learned_high")
STAGES = ("control", "transfer", "context", "stress", "eos")
assert not set(VALIDATION) & set(HELDOUT)


def plan(stage, frozen=None):
    """Specs: suite, depth, optimizer, base, recipe, scaled, seed."""
    if stage in ("control", "transfer"):
        if frozen is None:
            if stage == "control":
                configs = ((True, d, m, lr) for d, m, lr, _ in b.grid("depth"))
            else:
                configs = ((scaled, 6, m, rate) for scaled, m in product((True, False), RATES)
                           if not scaled or m not in b.DEPTH_GRID for rate in RATES[m])
        else:
            if stage == "control":
                return
            configs = ((scaled, d, m, frozen[str(scaled)][m])
                       for scaled, d, m in product((True, False), DEPTHS, RATES))
        rows = (("depth", d, m, lr, "vanilla", scaled) for scaled, d, m, lr in configs)
    elif stage in ("context", "stress"):
        rows = (("context", 6, "adamw", .004, recipe, True)
                for recipe in (CONTEXT if stage == "context" else STRESS))
    elif stage == "eos":
        rows = (("eos", 6, m, lr, "vanilla", True) for m, lr in product(EOS, EOS_RATES))
    else:
        raise ValueError(stage)
    for row in rows:
        for seed in (VALIDATION if frozen is None else HELDOUT):
            yield (*row, seed)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def select(directory):
    rows = []
    for stage in ("control", "transfer"):
        trials = read(directory / f"validation-{stage}.jsonl")
        if [key(r) for r in trials] != list(plan(stage)) or any(
                r["role"] != "validation" or "test" in r or r["steps"] != b.STEPS["depth"]
                for r in trials):
            raise ValueError("incomplete or contaminated validation grid")
        rows.extend(trials)
    choices = {}
    for scaled in (True, False):
        choices[str(scaled)] = {}
        for m, rates in RATES.items():
            scores = []
            for lr in rates:
                rs = [r for r in rows if r["depth"] == 6 and r["scaled"] == scaled
                      and r["method"] == m and r["lr"] == lr]
                if all(r["status"] == "ok" for r in rs):
                    scores.append((fmean(r["val"] for r in rs), lr))
            choices[str(scaled)][m] = min(scores)[1]
    return choices


def key(r):
    return tuple(r[k] for k in ("suite", "depth", "method", "lr", "recipe", "scaled", "seed"))


def init(stress, paths):
    global DATA
    t = b.torch
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    t.use_deterministic_algorithms(True)
    if t.get_default_device().type != "cpu":
        raise RuntimeError("CPU required")
    DATA = b.corpus(paths, span=4097) if stress else b.corpus(paths)


def trial(task):
    spec, role, stress = task
    suite, d, m, lr, recipe, scaled, seed = spec
    lengths = [128, 512, 2048, 4096] if stress else b.LENGTHS
    return b.run_cell(DATA, suite, d, m, lr, recipe, seed, b.STEPS[suite],
                      lengths, role=role, scaled=scaled)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("validation", "freeze", "heldout"))
    ap.add_argument("stage", nargs="?", choices=STAGES)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--corpus", nargs="+", type=Path)
    args = ap.parse_args()
    folder, stage = args.directory, args.stage
    folder.mkdir(parents=True, exist_ok=True)
    frozen = None
    lock = folder / "frozen.json"
    if args.role == "freeze":
        frozen = select(folder)
        with lock.open("x") as f:
            print(json.dumps(frozen, sort_keys=True), file=f)
        print(lock.read_text())
        return
    if args.role == "heldout":
        frozen = json.loads(lock.read_text())
        if select(folder) != frozen:
            raise ValueError("LR choices differ from validation")
    specs = list(plan(stage, frozen))
    if not specs:
        ap.error("empty plan")
    print(args.role, stage, len(specs), "trials", args.workers, "single-thread CPU workers", flush=True)
    tasks = [(spec, args.role, stage == "stress") for spec in specs]
    out = folder / f"{args.role}-{stage}.jsonl"
    with out.open("x") as f, ProcessPoolExecutor(args.workers, initializer=init,
                                                initargs=(stage == "stress", args.corpus)) as ex:
        for i, row in enumerate(ex.map(trial, tasks), 1):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            if i % 12 == 0 or i == len(tasks):
                print(i, "/", len(tasks), key(row), row["status"], flush=True)


if __name__ == "__main__":
    main()
