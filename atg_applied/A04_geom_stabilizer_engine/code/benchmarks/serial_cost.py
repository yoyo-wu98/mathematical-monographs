"""Post-hoc serial timing panel. No new quality samples or tuning."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from open_plan import TEST, OPEN
from replay_open import compare

HERE = Path(__file__).resolve().parent
PANEL = {"A":["Q1","Q8","Clip","Fold"],"D":["Muon","RMS","Exact"],"E":["Raw","SameGate"]}

def plan(rates):
    for s in TEST:
        for k in PANEL:
            for a in PANEL[k]:
                yield k,a,rates[k],s
        yield "E","SameGate",.64,s

def worker(spec):
    import open_fit as f
    f.torch.set_num_threads(1)
    f.torch.set_num_interop_threads(1)
    f.torch.use_deterministic_algorithms(True)
    start = time.process_time()
    r = f.fit(spec)
    r["cost"]["process"] = time.process_time()-start
    print(json.dumps(r,allow_nan=False,separators=(",",":")))

def main(output, first=False):
    d = OPEN
    ref = {tuple(r["spec"]):r for r in map(json.loads,(d/"test.jsonl").read_text().splitlines())}
    rates = json.loads((d/"selection.json").read_text())
    jobs = list(plan(rates))
    # Block by seed, shuffle families, rotate order within family.
    todo = []
    rng = random.Random(6241)
    for i,seed in enumerate(TEST):
        for k in rng.sample(list(PANEL),len(PANEL)):
            block = [j for j in jobs if j[0]==k and j[-1]==seed]
            todo.extend(block[i:]+block[:i])
    with output.open("x") as out:
        for j in (todo[:1] if first else todo):
            cmd = [sys.executable,"-B",str(Path(__file__).resolve()),"--fit",json.dumps(j)]
            p = subprocess.run(cmd,capture_output=True,text=True)
            if p.returncode or p.stderr:
                print(cmd,p.returncode,p.stderr,file=sys.stderr)
            p.check_returncode()
            r = json.loads(p.stdout)
            match = compare(r,ref[j])
            print(json.dumps(dict(spec=j,match=match,final=r["final"],cost=r["cost"]),
                             allow_nan=False,separators=(",",":")),file=out,flush=True)
            print(j,"match",match,"wall",round(r["cost"]["wall"],3),flush=True)
            if not match:
                raise ValueError("serial replay differs")

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit",help=argparse.SUPPRESS)
    g.add_argument("--output",type=Path)
    p.add_argument("--first",action="store_true",help="compare just the first full serial replay")
    args = p.parse_args()
    if args.fit:
        worker(json.loads(args.fit))
    else:
        main(args.output,args.first)
