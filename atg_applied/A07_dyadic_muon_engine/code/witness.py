"""Small autograd trajectories, distinct from the paired benchmark."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                  PYTORCH_ENABLE_MPS_FALLBACK="0")
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dyadic_muon import quantize, polar, separate
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def trajectory(fmt, step, tau, kind, n=40):
    x = torch.tensor(.25, dtype=torch.float64, requires_grad=True)
    path = [float(x.detach())]
    residual = 0.
    for i in range(n):
        loss = (x.square()-1).square()/4
        g, = torch.autograd.grad(loss, x)
        d = g if not tau else g / (g.abs()+tau)
        with torch.no_grad():
            y = x-step*d+residual
            x.copy_(quantize(y,fmt,"SR" if kind=="SR" else "RN",seed=600+i))
            if kind=="EF":
                residual = quantize(y-x,"BF16")
            path.append(x.item())
    return path


def stall(fmt, which, kind):
    x = torch.tensor(1.,dtype=torch.float64,requires_grad=True)
    # The gradient-store witness is at the zero/subnormal midpoint.
    tick = 2.**(-133 if fmt=="BF16" else -9)
    lam = tick/2 if which=="gradient" else 1.
    step = .125 if which=="gradient" else (2.**(-9 if fmt=="BF16" else -5))
    history = [1.]
    residual = 0.
    for _ in range(32):
        g, = torch.autograd.grad(.5*lam*(x-2)**2,x)
        with torch.no_grad():
            if kind=="separate+EF":
                g = torch.tensor(float(separate(g.numpy())[0]),dtype=torch.float64)
            d = quantize(g,fmt).sign()
            y = x-step*d+residual
            x.copy_(quantize(y,fmt))
            if kind=="separate+EF":
                residual = quantize(y-x,"BF16")
            history.append(x.item())
    return history


def collect():
    data = {}
    for fmt, gd, damp in (("BF16",19/16,7/8),("E4M3",51/32,77/64)):
        rows = {}
        for tau, step in [(0,gd),(.5,damp)]:
            for kind in ("RN","SR","EF"):
                rows[f"cycle:{tau}:{kind}"] = trajectory(fmt,step,tau,kind)
        for which in ("gradient","weight"):
            for kind in ("RN","separate+EF"):
                rows[which+":"+kind] = stall(fmt,which,kind)
        for guard in (False,True):
            rows["unit:"+str(guard)] = [polar(torch.ones(1,1,dtype=torch.float64),
                fmt, steps=i, guard=guard, compensate=guard,
                exponent_separation=guard).item() for i in range(1,13)]
        data[fmt] = rows
    return data


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.write_text(json.dumps(collect(),indent=1,sort_keys=True)+"\n")
    print(out,out.stat().st_size,out.open().readline().strip())
    for f, entries in json.loads(out.read_text()).items():
        for name, seq in entries.items():
            print(f, name, seq[:15], seq[-4:])
