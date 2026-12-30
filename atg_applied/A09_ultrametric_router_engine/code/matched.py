"""Post hoc matched CPU controls. Select the flat step without opening test."""
from pathlib import Path
import argparse
import json
from bench_lm import (ROOT, corpus, run, sha, torch, GRID, PILOTS, STEPS, SEEDS)
from protocol import MATCHED, ETAS, flat_choice, select
from replay import check


def write(path, result):
    with path.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    if json.loads(path.read_bytes()) != result:
        raise IOError(path)
    print(path, path.stat().st_size, sha(path.read_bytes()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    pilot = json.loads((ROOT/"evidence/pilot.json").read_bytes())
    config = select(pilot["rows"])[0]
    assert config == pilot["choice"] == 7
    data, info = corpus(ROOT/"corpus", False)
    assert info == pilot["info"]
    validation = []
    for eta in ETAS:
        for seed in PILOTS:
            validation.append(run("flatTune", config, seed, data["train"],
                                  data["validation"], STEPS, flat_eta=eta))
            print("validation", eta, seed, flush=True)
    choice, scores = flat_choice(validation)
    lock = args.out/"flat_validation.json"
    write(lock, dict(info=info, rows=validation, choice=choice, scores=scores))
    print("locked eta", choice, scores, flush=True)
    data, info = corpus(ROOT/"corpus", True)
    original = ROOT/"evidence/final.json"
    final = json.loads(original.read_bytes())
    assert info == final["info"]
    refs = {(r["method"],r["seed"]):r for r in final["rows"]}
    rows = []
    for i, seed in enumerate(SEEDS):
        for method in MATCHED[i:] + MATCHED[:i]:
            row = run(method, config, seed, data["train"], data["test"], STEPS,
                      flat_eta=choice if method == "flatTune" else None)
            if method in ("bias", "guardBias"):
                check(row, refs[method, seed])
            row["eta"] = row.get("eta", GRID[config][1])
            rows.append(row)
            print(method, seed, row["eta"], flush=True)
    write(args.out/"matched.json", dict(info=info, rows=rows, torch=str(torch.__version__),
          lock_sha=sha(lock.read_bytes()), final_sha=sha(original.read_bytes())))


if __name__ == "__main__":
    main()
