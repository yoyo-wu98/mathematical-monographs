"""Separate oracle-scale experiment and layer batching microbenchmark."""
import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cheby_muon import ChebySoftPolarMuon, chebyshev_mp, polar_ns


def spike_rows():
    m, n = 128, 256
    for seed in range(8201, 8233):
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(m, n, generator=gen, dtype=torch.float64) / math.sqrt(n)
        for strength in (0., .6, 1.6):
            y = noise.clone()
            y[0, 0] += strength
            r = chebyshev_mp(y, 1.)
            results = {"Raw": polar_ns(y, 0), "Soft": polar_ns(y), "MP": r.signal, "Input": y}
            row = dict(seed=seed, x=strength, degree=int(r.degree), crossed=bool(r.crossed),
                       nonzero=bool(r.amplitude), amplitude=float(r.amplitude))
            for method, value in results.items():
                size = float(value.norm())
                row[method] = float(value[0, 0]) / size if size else 0.
            yield row


def router_rows():
    """Independent half splits. No scale or spike size passed to optimizer."""
    m, n = 128, 256
    for seed in range(8301, 8333):
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(2, m, n, generator=gen, dtype=torch.double)*math.sqrt(2/n)
        for strength in (0., (m/n)**.25, 1.6):
            a, b = noise.clone()
            a[0, 0] += strength
            b[0, 0] += strength
            grad = (a+b)/2
            for source in ("split", "bulk"):
                p = torch.nn.Parameter(torch.zeros_like(grad))
                opt = ChebySoftPolarMuon([p], lr=1., momentum=0., weight_decay=0.)
                p.grad = grad
                opt.step(split_grads=(a,b) if source == "split" else None)
                s = opt.diagnostics["0:0"]
                u = -p.detach()
                yield dict(seed=seed, source=source, x=strength, entry_variance=s.entry_variance,
                           nu=s.nu, weight=s.mp_weight, degree=s.degree, crossed=s.crossed,
                           amplitude=s.amplitude, cosine=float(u[0,0]/u.norm()) if u.norm() else 0.)


def clean_rows():
    """Compare raw NS to automatic and declared-clean at identical gradients."""
    gen = torch.Generator().manual_seed(682)
    for m, n in [(64, 64), (128, 256)]:
        methods = {"Raw": dict(mode="raw"), "Auto": {}, "Declared": dict(noise_estimator="full_batch")}
        params = {k: [torch.nn.Parameter(torch.zeros(m,n)) for _ in range(3)] for k in methods}
        opts = {k: ChebySoftPolarMuon(params[k], lr=0., **kwargs) for k, kwargs in methods.items()}
        us = {k: [] for k in methods}
        order = list(methods)
        for i in range(96):
            grads = [torch.randn(m,4,generator=gen) @ torch.randn(4,n,generator=gen) for _ in range(3)]
            order = order[1:] + order[:1]
            for k in order:
                for p, g in zip(params[k], grads):
                    p.grad = g
                t = time.perf_counter_ns()
                opts[k].step()
                elapsed = time.perf_counter_ns()-t
                assert all(s.route == "raw" for s in opts[k].diagnostics.values())
                if i >= 16:
                    us[k].append(elapsed/1000)
        yield dict(shape=[m,n], samples=us, median={k:statistics.median(v) for k,v in us.items()})


def timing_rows():
    # Time exactly the same eight parameters; warmed loop, switch order by block.
    torch.random.default_generator.manual_seed(681)
    for shape in [(48, 48), (4, 48), (64, 64), (128, 256)]:
        groups = {}
        for batch in (1, 8):
            ps = [torch.nn.Parameter(torch.zeros(shape)) for _ in range(8)]
            groups[batch] = (ps, ChebySoftPolarMuon(ps, lr=0, matrix_batch=batch,
                                                     momentum=0, noise_decay=.9))
        samples = {1: [], 8: []}
        for block in range(12):
            gradients = [[torch.randn(shape) for _ in range(8)] for _ in range(8)]
            for batch in ((1, 8) if block % 2 == 0 else (8, 1)):
                ps, opt = groups[batch]
                for grads in gradients:
                    for p, g in zip(ps, grads):
                        p.grad = g
                    start = time.perf_counter_ns()
                    opt.step()
                    us = (time.perf_counter_ns() - start) / 1000
                    if block >= 2:
                        samples[batch].append(us)
        yield dict(shape=list(shape), unbatched=statistics.median(samples[1]),
                   batched=statistics.median(samples[8]), samples={str(k): v for k, v in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_default_device().type == "cpu"
    info = {"spikes": list(spike_rows()), "timing": list(timing_rows()),
            "router": list(router_rows()), "clean": list(clean_rows())}
    with args.out.open("x") as fp:
        json.dump(info, fp, indent=2, allow_nan=False)
        fp.write("\n")
    assert json.loads(args.out.read_bytes()) == info
    for x in info["timing"]:
        print(x["shape"], x["unbatched"], x["batched"])
