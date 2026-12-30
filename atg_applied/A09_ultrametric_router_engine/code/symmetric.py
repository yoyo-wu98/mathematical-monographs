"""Fresh, equally tuned CPU controllers. Refuses to overwrite the lock."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import multiprocessing
from pathlib import Path
from bench_lm import ROOT, corpus, run, sha, torch, STEPS
from matched import write
from decision import ARMS, LEVELS, VALID, TEST, choose, commitment


def fit(job):
    seed, arm, coefficient, test = job
    data, _ = corpus(ROOT/"corpus", test)
    return run(arm, 7, seed, data["train"], data["test" if test else "validation"],
               STEPS, strength=coefficient)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    lock = args.out/"controller_lock.json"
    meta = dict(protocol=commitment(ROOT/"evidence"), torch=str(torch.__version__))
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        def batch(jobs):
            rows = []
            for r in pool.map(fit, jobs):
                rows.append(r)
                if len(rows) % 8 == 0:
                    print(len(rows), "of", len(jobs), round(r["seconds"], 3), flush=True)
            return rows
        _, info = corpus(ROOT/"corpus", False)
        val = batch([(s,m,x,False) for s in VALID for x in LEVELS for m in ARMS])
        winners, scores = choose(val)
        write(lock, dict(**meta, info=info, rows=val, winners=winners, scores=scores))
        print("locked", winners, flush=True)
        _, info = corpus(ROOT/"corpus", True)
        rows = batch([(s,m,winners[m],True) for s in TEST for m in ARMS])
        write(args.out/"controllers.json", dict(**meta, info=info, rows=rows,
                                                 lock=sha(lock.read_bytes())))


if __name__ == "__main__":
    main()
