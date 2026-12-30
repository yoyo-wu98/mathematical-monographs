"""Independent maps, crossed noise and batch, and fixed-rate interventions."""
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.round2 import ROOT, CORE, make, train, save, sha

ARMS = CORE+["Lazy","Cap1","Matched","RMS"]


def panel(seed,batch,sigma):
    rng = torch.Generator().manual_seed(seed)
    task = make("C-noisy", True, 0, {}, None, {})
    task.batch = batch
    def draw(n):
        return torch.randn(n,64,generator=rng)
    u,v = (torch.linalg.qr(draw(64)).Q for _ in range(2))
    s = torch.arange(1.,65).pow(-1.25)
    w = (u*(s*(8/s.norm())))@v.T
    x,e,z = draw(2048), draw(2048), draw(512)
    task.train,task.val = (x,x@w+sigma*e),(z,z@w)
    return task


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path(sys.argv[1])
    frozen = root/"C-noisy-0/freeze.json"
    rates = {k:v["lr"] for k,v in json.loads(frozen.read_bytes())["chosen"].items()}
    save(root/"panel-design.json",dict(arms=ARMS,freeze=sha(frozen),maps=list(range(6501,6507)),
         batches=[8,32],noise=[0,2],equal=["Cheby","Cap1","Gate","Matched","Pure","LegacyGate"]))
    with (root/"panel.jsonl").open("x") as f:
        def emit(r,**kw):
            print(json.dumps(dict(r,**kw),allow_nan=False),file=f,flush=True)
        for seed in range(6501,6507):
            for batch in (8,32):
                for sigma in (0,2):
                    task = panel(seed,batch,sigma)
                    for a in ARMS:
                        emit(train(task,a,seed+7000,rates[a]),map=seed,batch=batch,noise=sigma)
            print("map",seed,flush=True)
        task = make("C-noisy",True,0,{},None,{})
        for seed in range(12101,12111):
            for a in ("Cheby","Cap1","Gate","Matched","Pure","LegacyGate"):
                emit(train(task,a,seed,rates["Cheby"]),map=None)
