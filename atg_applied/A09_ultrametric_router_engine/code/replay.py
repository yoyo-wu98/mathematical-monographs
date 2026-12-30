"""Compare fresh CPU training to archived individual records; never compare times."""
import argparse
import json
from pathlib import Path
from protocol import select

FIELDS = ("method","config","seed","lr","initial","order","parameters","trace",
          "losses","load","batches","churn")


def check(actual, target):
    for key in FIELDS:
        if actual[key] != target[key]:
            raise ValueError(f"{target['method']} {target['seed']}: {key} differs")


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("directory",type=Path,nargs="?")
    ap.add_argument("--refit",action="store_true")
    opt = ap.parse_args()
    for stage in ("pilot","final","flat_validation","matched"):
        target = json.loads((root/"evidence"/(stage+".json")).read_bytes())
        if opt.directory:
            fresh = json.loads((opt.directory/(stage+".json")).read_bytes())
            assert fresh["info"]==target["info"] and len(fresh["rows"])==len(target["rows"])
            for actual,ref in zip(fresh["rows"],target["rows"]):
                check(actual,ref)
                if "eta" in ref:
                    assert actual["eta"]==ref["eta"]
            if stage=="flat_validation":
                from protocol import flat_choice
                assert fresh["choice"]==target["choice"]==flat_choice(fresh["rows"])[0]
            if stage=="pilot":
                assert fresh["choice"]==target["choice"]==select(fresh["rows"])[0]
            print("exact non-time rows",stage,len(target["rows"]))
    if opt.refit:
        from bench_lm import corpus, run, STEPS
        data, meta = corpus(root/"corpus",True)
        assert meta==target["info"]
        for name in ("onceBias","guardBias"):
            row = next(r for r in target["rows"] if r["seed"]==101 and r["method"]==name)
            check(run(name,row["config"],row["seed"],data["train"],data["test"],STEPS),row)
            print(name,"101 refit: non-time training fields exact")
    elif not opt.directory:
        ap.error("use --refit or supply an output directory")


if __name__=="__main__":
    main()
