"""Transport the frozen D rates to independently rotated target frames and noise tapes."""
import sys
import json
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.round2 import CORE, Spike, train, sha, save


def main(root):
    frozen=root/"D-0/freeze.json"
    rates={a:c["lr"] for a,c in json.loads(frozen.read_bytes())["chosen"].items()}
    design=dict(freeze=sha(frozen),arms=CORE+["Cap1","Pure","Matched","Lazy","Unsplit"],
                frames=list(range(5601,5607)),fixed=["Cap1","Gate","Pure","Matched"])
    save(root/"depth-design.json",design)
    with (root/"depth.jsonl").open("x") as fp:
        for frame in design["frames"]:
            task=Spike(frame)
            for fixed in (False,True):
                for arm in design["fixed" if fixed else "arms"]:
                    r=train(task,arm,frame+12000,rates["Cheby" if fixed else arm])
                    print(json.dumps(dict(r,frame=frame,fixed=fixed),allow_nan=False),file=fp,flush=True)
            print("frame",frame,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main(Path(sys.argv[1]))
