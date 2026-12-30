"""Sensitivity only: replay the old clean rates where reselection changed them."""
import json,sys
from pathlib import Path
import torch
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from benchmarks.round2 import make,train,sha,save

def main(old,new):
    def rates(folder):
        table=json.loads((folder/"C-clean-0/freeze.json").read_bytes())["chosen"]
        return {k:v["lr"] for k,v in table.items()}
    a,b=rates(old),rates(new)
    arms=sorted(k for k in a if a[k]!=b[k])
    design={"old":sha(old/"C-clean-0/freeze.json"),"new":sha(new/"C-clean-0/freeze.json"),
            "arms":arms,"seeds":list(range(12101,12111))+[15101,15102,15103]}
    save(new/"clean-design.json",design)
    task=make("C-clean",True,0,{},None,{})
    with (new/"clean.jsonl").open("x") as f:
        for seed in design["seeds"]:
            for arm in arms:
                r=train(task,arm,seed,a[arm])
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    print("C-clean same-rate sensitivity",arms,len(design["seeds"])*len(arms))

def omitted(old,new):
    def units(folder):
        rows=(folder/"C-clean-0/pilot.jsonl").read_bytes().splitlines()
        return {(r["arm"],r["seed"],r["lr"]) for r in map(json.loads,rows)}
    missing=sorted(units(old)-units(new))
    task=make("C-clean",False,0,{},None,{})
    with (new/"clean-pilot.jsonl").open("x") as f:
        for unit in missing:
            r=train(task,*unit)
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
    print("C-clean old pilot rates missing from new grid",len(missing))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main(Path(sys.argv[1]),Path(sys.argv[2]))
    omitted(Path(sys.argv[1]),Path(sys.argv[2]))
