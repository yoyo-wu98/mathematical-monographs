"""Shared-GQA attention eviction. Exact observed-query oracle and bounded online proxy."""
import torch

from .quant import _probs


def cumulative_order(logits, values, keep):
    """Greedy backward path for one KV group, relative to the ORIGINAL output.

    [query heads, tokens] logits, [tokens, dim] values. Returns dropped ids and
    joint coordinate MSE after each deletion. Optimal one-step choice; not a
    global subset or future-query oracle. Intended for small diagnostic problems.
    """
    n = values.size(0)
    if logits.ndim != 2 or values.ndim != 2 or logits.size(1) != n or not 0 < keep <= n:
        raise ValueError("Invalid removal problem")
    logits, v = logits.double(), values.double()
    if not (logits.isfinite().all() and v.isfinite().all()):
        raise ValueError("Expected finite inputs")
    target = logits.softmax(-1) @ v
    live = torch.arange(n)
    dropped, losses = [], []
    while len(live) > keep:
        z, x = logits[:, live], v[live]
        p = z.softmax(-1)
        pred = ((p @ x)[:, None] - p[..., None]*x) / (1-p[..., None]).clamp_min(1e-15)
        # Avoid catastrophic cancellation for a saturated softmax.
        for h, i in (p > .99).nonzero().tolist():
            mask = live != live[i]
            pred[h, i] = z[h, mask].softmax(-1) @ x[mask]
        cost = (pred-target[:, None]).square().mean((0, 2))
        j = int(cost.argmin())
        dropped.append(int(live[j]))
        losses.append(float(cost[j]))
        live = live[live != live[j]]
    return dropped, losses


def accumulate(q, k, v, previous=None, policy="geometry", chunk=128, frontier=0):
    """Causal scores for all new queries, retaining only one float per KV row.

    For geometry, normalize the singleton residual per query before sharing
    scores, and retain a current peak for each query head. H2O sums attention.
    """
    b, h, n, d = k.shape
    m, r = q.size(2), q.size(1)//h
    if policy not in ("geometry", "h2o") or q.size(1) % h or not r or m > n:
        raise ValueError("Invalid GQA scoring inputs")
    total = torch.zeros(b, h, n)
    if previous is not None:
        total[..., :n-m] = previous
    if frontier and policy != "geometry":
        raise ValueError("Frontier weighting is specific to the geometry policy")
    if frontier and m < frontier:
        total.mul_(1 - m/frontier)
    q, k, v = q.float(), k.float(), v.float()
    best = torch.full((b, h, r), -1.)
    peaks = torch.zeros_like(best, dtype=torch.long)
    focus = torch.zeros_like(total) if frontier and m >= frontier else None
    for start in range(0, m, chunk):
        end = min(m, start+chunk)
        length = n-m+end
        p = _probs(q[:, :, start:end], k[..., :length, :])
        if policy == "geometry":
            x = v[..., :length, :]
            o = p @ x
            # ||v_i - o|| without a [batch, head, query, token, width] tensor.
            dist = (x.square().sum(-1).unsqueeze(-2) + o.square().sum(-1, keepdim=True)
                    - 2*(o @ x.mT)).clamp_min_(0)
            risk = dist.sqrt_().mul_(p).div_((1-p).clamp_min_(1e-5))
            # A saturated singleton can round to exactly zero distance.
            risk = torch.where(p > .99, risk + p, risk)
            p = .25*p + .75*risk/risk.sum(-1, keepdim=True).clamp_min(1e-12)
            strength, winner = p.view(b, h, r, -1, length).mean(3).max(-1)
            peaks = torch.where(strength > best, winner, peaks)
            best = torch.maximum(best, strength)
        total[..., :length] += p.sum(-2)
        if focus is not None and end > m-frontier:
            recent = p.view(b, h, r, end-start, length)[..., max(0, m-frontier-start):, :]
            focus[..., :length] += recent.sum((2, 3))
    if focus is not None:
        # Retain a cumulative floor; normalize to one window of attention mass.
        mass = total.sum(-1, keepdim=True).clamp_min_(1e-12)
        total = total * (.01*frontier*r/mass) + .99*focus
    return total, peaks if policy == "geometry" else None


def survivors(score, keep, recent, *, sinks=0, peaks=None):
    """Chronological indices with protected endpoints and optional per-head peaks."""
    n = score.size(-1)
    if min(recent, sinks) < 0 or not 0 < keep <= n or recent+sinks > keep:
        raise ValueError("Invalid cache budget")
    priority = score.clone()
    if peaks is not None:
        if peaks.size(-1) + recent + sinks > keep:
            raise ValueError("Increase budget to reserve a peak for every query head")
        priority.scatter_(-1, peaks, torch.inf)
    priority[..., :sinks] = torch.inf
    priority[..., n-recent:] = torch.inf
    return priority.topk(keep, sorted=False).indices.sort().values


def gather_rows(x, index):
    return x.gather(-2, index[..., None].expand(-1, -1, -1, x.size(-1)))


def peak_mass(q, k, previous=None, *, chunk=128):
    """Full causal history per KV row; peak over queries AND sharing heads.

    Carry sum in FP32 and maximum in FP16 (monotone rounding preserves max).
    Neither statistic is reset when pruning or decayed between updates.
    """
    b, h, n, d = k.shape
    m = q.size(2)
    if not 0 < m <= n or not q.size(1) or q.size(1)%h or chunk <= 0:
        raise ValueError("Invalid causal GQA inputs")
    mass = k.new_zeros((b, h, n), dtype=torch.float32)
    peak = torch.zeros_like(mass)
    if previous is not None:
        mass[..., :n-m], peak[..., :n-m] = previous
    q, k = q.float(), k.float()
    for start in range(0, m, chunk):
        stop = min(start+chunk, m)
        end = n-m+stop
        prob = _probs(q[..., start:stop, :], k[..., :end, :])
        mass[..., :end].add_(prob.sum(-2))
        old = peak[..., :end]
        torch.maximum(old, prob.amax(-2), out=old)
    return mass, peak.half()


def safe_survivors(state, k, v, keep, *, sinks, recent, reps, peak_weight, guard):
    """Pin endpoints and reserve middle slots for either K or V norm outliers."""
    mass, peak = state
    n = mass.size(-1)
    budget = keep-sinks-recent
    if not (0 <= budget and 0 < keep <= n and 0 <= guard < 1 and peak_weight >= 0):
        raise ValueError("Invalid safe retention mix")
    score = mass / reps + peak.float()*peak_weight
    if budget and guard:
        # Compare norms only to the middle, not to the usually extreme sinks.
        # Do not use token IDs, future queries or a passkey detector.
        mid = slice(sinks, n-recent)
        def leverage(x):
            norm2 = x[..., mid, :].float().square().sum(-1)
            return norm2 / norm2.mean(-1, keepdim=True).clamp_min_(1e-20)
        risk = torch.maximum(leverage(k), leverage(v))
        slots = max(1, int(budget*guard))
        ids = risk.topk(slots, sorted=False).indices
        score[..., mid].scatter_(-1, ids, torch.inf)
    return survivors(score, keep, recent, sinks=sinks)
