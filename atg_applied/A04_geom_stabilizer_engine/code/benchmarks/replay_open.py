"""Offline, from-scratch training, optional comparison to released results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import json
import math
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from open_plan import design, select, OPEN

HERE = Path(__file__).resolve().parent

def one(spec):
    cmd = [sys.executable,"-B",str(HERE/"open_fit.py"),json.dumps(spec)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode or p.stderr:
        print(cmd,p.returncode,p.stderr,file=sys.stderr)
    p.check_returncode()
    return json.loads(p.stdout)

def compare(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in b if k!="cost")
    if isinstance(b,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if isinstance(b,float):
        return math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-6)
    return a==b

def run(args):
    d = args.output
    d.mkdir(parents=True,exist_ok=True)
    frozen = None
    for stage in ["dev","test"]:
        specs = list(design(frozen))
        random.Random(2741).shuffle(specs)
        if args.first:
            specs = specs[:1]
        file = d/(stage+".jsonl")
        rows = []
        if args.resume and file.exists():
            rows = [json.loads(x) for x in file.read_text().splitlines()]
            if [tuple(r["spec"]) for r in rows]!=specs[:len(rows)]:
                raise ValueError("resume grid")
        with file.open("a" if args.resume else "x") as out, ThreadPoolExecutor(args.jobs) as pool:
            for row in pool.map(one,specs[len(rows):]):
                print(json.dumps(row,separators=(",",":"),allow_nan=False),file=out,flush=True)
                rows.append(row)
                print(stage,len(rows),row["spec"],row["status"],round(row["cost"].get("wall",0),3),flush=True)
        if args.compare:
            ref = {tuple(r["spec"]):r for r in map(json.loads,(OPEN/file.name).read_text().splitlines())}
            for r in rows:
                if not compare(r,ref[tuple(r["spec"])]):
                    raise ValueError(("numerical mismatch",r["spec"]))
            print("matched",len(rows),"fits; cost excluded")
        if args.first:
            return
        if stage=="dev":
            frozen = select(rows)
            lock = d/"selection.json"
            if not (args.resume and lock.exists()):
                with lock.open("x") as f:
                    print(json.dumps(frozen,sort_keys=True),file=f)
            assert json.loads(lock.read_bytes())==frozen
            if args.compare and frozen!=json.loads((OPEN/"selection.json").read_bytes()):
                raise ValueError("selection mismatch")
            print("locked",frozen,flush=True)
            if args.dev_only:
                return

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,choices=range(1,5),default=1)
    for flag in ("compare","resume","first","dev-only"):
        p.add_argument("--"+flag,action="store_true")
    run(p.parse_args())
