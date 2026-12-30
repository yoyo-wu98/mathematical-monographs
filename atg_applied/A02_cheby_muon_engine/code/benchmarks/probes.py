"""Training-only, off-clock checks of actual stochastic gradient scales."""
import math

import torch


def probe(model, loss, seed, step, draws=32):
    # Stream independent of training, held-out files and optimizer. Estimate
    # the leading direction on one set and project on disjoint fresh draws.
    gen = torch.Generator().manual_seed(2000000 + seed * 1000 + step)
    params = {k: p for k, p in model.named_parameters()
              if p.requires_grad and p.ndim == 2 and k not in ("token.weight", "pos.weight")}
    samples = [torch.autograd.grad(loss(gen), list(params.values())) for _ in range(draws*2)]
    rows = []
    for name, grads in zip(params, zip(*samples)):
        g = torch.stack(grads).double()
        m, n = sorted(g.shape[-2:])
        fit, check = g.chunk(2)
        avg = fit.mean(0)
        noise = math.sqrt(float(check.var(0, unbiased=True).sum()) / m)
        row = dict(step=step, layer=name, nu=noise, bbp=(m/n)**.25, draws=draws, ratio=None)
        rows.append(row)
        if not noise or not avg.norm():
            continue
        v = torch.randn(avg.size(1), generator=gen, dtype=avg.dtype)
        for _ in range(12):
            v = avg.T @ (avg @ v)
            v /= v.norm().clamp_min(1e-100)
        u = avg @ v
        u /= u.norm().clamp_min(1e-100)
        projections = (check @ v) @ u
        scale = noise * row["bbp"]
        row.update(ratio=float(projections.mean()) / scale,
                   projection_se=float(projections.std()) / (math.sqrt(draws) * scale))
    return rows
