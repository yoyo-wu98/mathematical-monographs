"""Historical cast/sketch ablation, not the old eigensolver.
The current projected-kernel tables are the canonical reproducible results.
Pre-projection skew values are historical observations only; no frozen
pre-projection solver is included. See Section 19 and replay_controls.py skew.
Never imported by the optimizer.
"""
import math
import torch
import numpy as np
from tt_shampoo import TTShampoo, solve
from tt_shampoo.diagnostics import _component, _contract
from tt_shampoo.optimizer import _encode, _decode

def diagnose(scores, damping=.1, alpha=.25):
    """Return projected diagnostics and an SPD-safe, trace-anchored two-term fit.
    Scores are matrices, not necessarily per-example. Ratios are estimates.
    """
    g = np.asarray(scores, dtype=float)
    if (g.ndim != 3 or min(g.shape) == 0 or not np.isfinite(g).all()
            or not 0 < damping <= 1 or not 0 <= alpha <= 1):
        raise ValueError("bad scores or regularization")
    _, m, n = g.shape
    norm = np.linalg.norm(g)
    if norm == 0:
        return dict(ratio=0., proxy=1., shrink=0., skew=False), (
            (np.eye(m), np.eye(n)), (np.zeros((m, m)), np.zeros((n, n))))
    g = g*(np.sqrt(m*n)/norm)
    gt = g.transpose(0, 2, 1)
    l, r = (g @ gt).sum(0)/n, (gt @ g).sum(0)/m
    rng = np.random.default_rng(41)
    cs = [_component(g, l, r, sign, rng) for sign in (1, -1)]
    c, d = max(cs, key=lambda p: np.linalg.norm(p[1]))
    skew = c is cs[1][0]
    span = np.stack((np.eye(m), l, cs[0][0], cs[1][0])).reshape(4, -1)
    u, s, _ = np.linalg.svd(span.T, full_matrices=False)
    q = u[:, s > 1e-11].T.reshape(-1, m, m)
    sv = np.linalg.svd(_contract(gt, q).reshape(len(q), -1), compute_uv=False)
    ratio = float(sv[1]/sv[0]) if len(sv) > 1 else 0.
    a, b = l + damping*np.eye(m), r + damping*np.eye(n)
    x, u = np.linalg.eigh(a)
    y, v = np.linalg.eigh(b)
    w = ((u.T @ g @ v)**2).sum(0) + damping
    res = w/(x[:, None]*y[None, :])**alpha
    proxy = (res.max()/res.min())/(w.max()/w.min())
    p, t = u/np.sqrt(x), v/np.sqrt(y)
    radius = np.linalg.norm(p.T @ c @ p, 2)*np.linalg.norm(t.T @ d @ t, 2)
    shrink = .9/max(.9, radius)
    return dict(ratio=ratio, proxy=float(proxy), shrink=float(shrink), skew=skew), (
        (a, b), (c, d*shrink))


def route(info, bond, threshold, fallback, limit):
    if bond != "auto":
        return bond
    if fallback and info["proxy"] > limit:
        return fallback
    return 2 if info["ratio"] >= threshold else 1


class Archived(TTShampoo):
    """Reproduce the earlier cast-before-RMS and proxy experiment at ordinary scales."""
    @staticmethod
    def _matrix(g, v, s, cfg):
        t, w = s["t"], cfg["window"]
        if not t:
            s["ring"] = g.new_zeros((w, *g.shape))
        s["ring"][t % w].copy_(g)
        if t % cfg["refresh"] == 0:
            info, terms = diagnose(s["ring"][:min(w, t+1)].numpy(), cfg["damping"])
            choice = route(info, cfg["bond"], cfg["threshold"], cfg["fallback"], cfg["limit"])
            s.update(info=info, choice=choice, blocks=[])
            if choice in (1, 2):
                s["blocks"] = _encode(terms[:choice], cfg["storage"])
        choice = s["choice"]
        if choice in (1, 2):
            try:
                v = torch.from_numpy(solve(_decode(s["blocks"]), v.numpy())).to(g.dtype)
            except (ValueError, np.linalg.LinAlgError):
                if not cfg["storage"]:
                    raise
                s["rejects"] += 1
                choice = s["choice"] = "sgd"
        if choice == "muon":
            u, z, h = torch.linalg.svd(v, full_matrices=False)
            v = (u*(z > z.max()*1e-6)) @ h
        s["counts"][(1, 2, "sgd", "muon").index(choice)] += 1
        if cfg["normalize"]:
            v = v*(math.sqrt(g.numel())/v.norm().clamp_min(1e-20))
        return v
