"""Opt-in detached, bounded, per-layer training diagnostics."""
from __future__ import annotations

import torch
from torch.utils.hooks import RemovableHandle

from .depth_polar import layer_imbalance


@torch.no_grad()
def attention_health(weights, raw, logits, mask=None, margin=None):
    """Mean over nonempty rows. Sink = first physical key; peak = any key."""
    p = weights.detach().float()
    if mask is None:
        n = torch.full_like(p[..., 0], p.size(-1))
    else:
        mask = mask.expand_as(p)
        n = mask.sum(-1).float()
        raw, logits = (x.masked_fill(~mask, 0.) for x in (raw, logits))
    valid = n > 0
    entropy = -torch.special.xlogy(p, p).sum(-1)
    peak = p.amax(-1)

    def mean(x, keep=valid):
        return (x.masked_fill(~keep, 0.).sum() / keep.sum().clamp_min(1)).item()

    return dict(entropy=mean(entropy),
                entropy_fraction=mean(entropy / n.clamp_min(2).log(), n > 1),
                sink_mass=mean(p[..., 0]), sink_ratio=mean(n * p[..., 0]),
                sink_fraction=mean((p[..., 0] > .5).float()),
                peak_fraction=mean((peak > .5).float()), participation=mean(p.square().sum(-1)),
                max_raw=raw.abs().amax().item(), max_logit=logits.abs().amax().item(),
                fold_margin=margin)


@torch.no_grad()
def oscillation_index(previous, current):
    """Negative part of cosine on two gradients, with zero for a zero norm."""
    x, y = previous.detach().flatten().double(), current.detach().flatten().double()
    if x.numel() != y.numel() or not x.numel():
        raise ValueError("gradient sizes must match and be nonempty")
    return (-torch.nn.functional.cosine_similarity(x, y, dim=0, eps=1e-30)).clamp(0, 1).item()


class GeometryTelemetry:
    """Install removable hooks. No hooks, reductions or tensor history by default.

    Set step with begin_step before forward; sampling uses relative step numbers.
    The gradient index uses consecutive *sampled* gradients, so use every=1
    for period-two analysis.
    """

    def __init__(self, every=1):
        if type(every) is not int or every < 1:
            raise ValueError("every must be a positive integer")
        self.every = every
        self.step = 0
        self.latest = {}
        self._handles = []

    def begin_step(self, step):
        self.step = step

    def watch_attention(self, name, guard):
        @torch.no_grad()
        def observe(weights, raw, logits, mask, margin):
            if self.step % self.every == 0:
                metrics = attention_health(weights, raw, logits, mask, margin)
                self.latest[name] = {"step": self.step, **metrics}

        handle = RemovableHandle(guard._observers)
        guard._observers[handle.id] = observe
        self._handles.append(handle)
        return handle

    def watch_optimizer(self, optimizer, layers):
        """layers maps unique names to composable matrices in forward order."""
        items = list(layers.items())
        history, first = {}, {}
        for (prev, a), (name, b) in zip(items, items[1:]):
            first[name] = layer_imbalance(a, b).item()

        @torch.no_grad()
        def after_step(opt, args, kwargs):
            if self.step % self.every:
                return
            for i, (name, p) in enumerate(items):
                metrics = {"step": self.step}
                if i:
                    defect = layer_imbalance(items[i-1][1], p).item()
                    metrics.update(imbalance=defect, imbalance_drift=defect - first[name])
                if p.grad is not None:
                    if name in history:
                        metrics["eos_index"] = oscillation_index(history[name], p.grad)
                    history[name] = p.grad.detach().clone()
                elif name in history:
                    del history[name]
                self.latest[name] = metrics

        handle = optimizer.register_step_post_hook(after_step)
        self._handles.append(handle)
        return handle

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
