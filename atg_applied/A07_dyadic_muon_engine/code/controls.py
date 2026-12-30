"""Post-hoc controls. Write new files only; never replace the archived trajectories."""
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import null_probe
import probes as p
import study as s
from study import b, np


def archived(name):
    return json.loads((b.DATA/"r2"/(name+".json")).read_bytes())


def mix_factory(params, name, lr, seed):
    arm, fmt = name.split("-")
    if fmt != "MXFP4" or arm not in ("MixOff", "MixOn", "GSR"):
        raise ValueError(name)
    return s.DyadicMuon(params, fmt=fmt, lr=lr, seed=50000+seed,
                        schedule="mix", guard=arm!="MixOff",
                        recovery="all" if arm=="GSR" else "none",
                        stochastic_rounding=True, accumulator_bits=32,
                        exponent_separation=False, compensate=False,
                        error_feedback_bits=0)


def matrix_row(task, kappa, seed, arm):
    # Count optimizer decompositions only, not the tied target construction.
    counts = dict(checked=0, escaped=0, svds=0, replacements=0)
    train = b.train
    svd = np.linalg.svd

    def observed(opt, loss, steps):
        step = opt.step

        def count_svd(*a, **kw):
            counts["svds"] += 1
            return svd(*a, **kw)

        def update():
            step()
            for k in ("checked", "escaped"):
                counts[k] += opt.last[k]
            counts["replacements"] += opt.last["fallbacks"]

        with patch.object(opt, "step", update), patch.object(np.linalg, "svd", count_svd):
            return train(opt, loss, steps)

    with patch.object(b, "make", mix_factory), patch.object(b, "train", observed):
        r = b.matrix(task, "MXFP4", kappa, seed, arm)
    for key in ("ns", "median_ns", "elapsed_ns"):
        r.pop(key, None)
    return dict(**r, **counts)


def mix(out):
    rows = []
    for old in archived("stress"):
        if old["arm"] != "GSR":
            continue
        for arm in ("MixOff", "MixOn", "GSR"):
            r = matrix_row(old["task"], old["kappa"], old["seed"], arm)
            if r["initial"] != old["initial"]:
                raise ValueError("unpaired initial loss")
            if arm=="GSR" and any(r[k] != v for k,v in old.items()
                                 if not k.startswith("bad_") and k not in ("ns","median_ns")):
                raise ValueError("GSR replay")
            rows.append(r)
    s.write(out, "mix", rows)


def refined(g, y, axis):
    base = null_probe.certificate(g, y, axis)
    fro = float(np.linalg.norm(g))/math.sqrt(min(g.shape))
    row = float(np.linalg.norm(g,axis=1).max())
    col = float(np.linalg.norm(g,axis=0).max())
    eta = base["eta"]*(fro/max(fro,row,col))
    leak = base["leak"]
    return dict(fro=fro, row=row, col=col, eta=eta, lower=leak*(leak-2*eta))


def replay_bank(out):
    # Observe the original diagnostic, without feeding any probe back to training.
    picks, bounds = [], []

    def observed(arm, row, g, y, info):
        if arm in ("NoRank", "Select"):
            key = {k:row[k] for k in ("seed","step","block","digest")}
            picks.append(dict(**key, arm=arm, selected=info["selected"], escaped=info["escaped"]))
            if row["step"]==1 and arm=="NoRank":
                bounds.append(dict(**key, **refined(g,y,row["axis"])))

    def check(_, name, rows):
        if name!="directions" or rows!=archived(name):
            raise ValueError("direction replay")
    with patch.object(s,"write",check):
        p.bank(out, observed)
    s.write(out, "choices", picks)
    s.write(out, "refinement", bounds)


def austen(out):
    rows = []
    for seed in range(511,516):
        net,opt,x = s.init("Austen","Full",seed,.064,1)
        gs = []
        opt.observe = gs.append
        s.update(net,opt,x[0])
        ranks = []
        for g in gs:
            _,info = p.polar(g,"E4M3",return_info=True)
            ranks.append([info["rank_in"], info["rank_candidate"]])
        rows.append(dict(seed=seed, distinct=len(np.unique(x[0,:,:-1].numpy())), ranks=ranks))
    s.write(out, "austen_ranks", rows)


if __name__=="__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    mix(out)
    replay_bank(out)
    austen(out)
