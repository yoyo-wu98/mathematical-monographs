"""Optimizer integration, independent of model forward or loss function."""
import math
from contextlib import nullcontext
from collections import defaultdict
from dataclasses import replace

import torch
from torch import nn
from torch.optim.adamw import adamw

from .diagnostics import LayerStats, noise_stats, weights
from .spectral_filter import _norm, _checked, _check_half, _entry_variance, _mp, _polar


def _check(g):
    for key in ("lr", "weight_decay", "adam_lr_scale", "residual"):
        if not (0 <= g[key] < math.inf):
            raise ValueError(f"invalid {key}")
    if not (0 < g["eps"] < math.inf and 0 < g["damping"] < math.inf):
        raise ValueError("eps and damping must be finite and positive")
    if len(g["betas"]) != 2 or not all(0 <= b < 1 for b in (*g["betas"], g["momentum"], g["noise_decay"])):
        raise ValueError("decays must be in [0,1)")
    if g["noise_estimator"] not in ("auto", "split", "full_batch"):
        raise ValueError("unknown noise estimator")
    if g["mode"] not in ("auto", "raw", "soft", "mp"):
        raise ValueError("unknown mode")
    if g["route"] not in ("auto", "matrix", "adamw"):
        raise ValueError("unknown route")
    for key, lower in (("max_degree", 0), ("refresh", 1), ("matrix_batch", 1)):
        v = g[key]
        if v is None and key == "max_degree":
            continue
        if type(v) is not int or v < lower:
            raise ValueError(f"invalid {key}")


class ChebySoftPolarMuon(torch.optim.Optimizer):
    """CPU Muon with small-side NS or MP filtering and exact dense AdamW.

    Pass a module to discover embeddings (including shared weights) by
    identity. With iterables, pass embedding parameters via embeddings= or
    a route='adamw' group. Plain tensors do not encode module ownership.
    Only 2-D nonembedding weights are eligible for the matrix path.
    """
    def __init__(self, params, lr=0.02, *, momentum=0.9, damping=1.,
                 weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8,
                 adam_lr_scale=1., mode="auto", refresh=1,
                 noise_estimator="auto", noise_decay=0., max_degree=None, residual=0.25,
                 matrix_batch=8, embeddings=()):
        self._micro = {}
        self._embedding_ids = {id(p) for p in embeddings}
        self._names = {}
        self.diagnostics: dict[str, LayerStats] = {}
        if isinstance(params, nn.Module):
            for layer in params.modules():
                if isinstance(layer, (nn.Embedding, nn.EmbeddingBag)):
                    self._embedding_ids.add(id(layer.weight))
            self._names = {id(p): name for name, p in params.named_parameters()}
            params = params.parameters()
        super().__init__(params, dict(
            lr=lr, momentum=momentum, damping=damping, weight_decay=weight_decay,
            betas=betas, eps=eps, adam_lr_scale=adam_lr_scale, mode=mode,
            route="auto", refresh=refresh, noise_decay=noise_decay,
            noise_estimator=noise_estimator, max_degree=max_degree,
            residual=residual, matrix_batch=matrix_batch))

    def add_param_group(self, param_group):
        if {"batch_size", "lora"} & param_group.keys():
            raise ValueError("removed group option")
        _check({**self.defaults, **param_group})
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        # Persist the routing decision even if reloading with bare parameters.
        group["embedding_indices"] = [i for i, p in enumerate(group["params"])
                                      if id(p) in self._embedding_ids]

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict otherwise downcasts FP32 momentum to BF16.
        saved = {}
        for src, dst in zip(state_dict["param_groups"], self.param_groups):
            for key, p in zip(src["params"], dst["params"]):
                s = state_dict["state"].get(key, {})
                if "momentum_buffer" in s and p.dtype in (torch.bfloat16, torch.float16):
                    saved[p] = s["momentum_buffer"].float().clone()
        with getattr(torch.optim, "preserve_state_dtype_on_load", nullcontext)():
            super().load_state_dict(state_dict)
        for p, buf in saved.items():
            self.state[p]["momentum_buffer"] = buf
        for group in self.param_groups:
            group.setdefault("refresh", 1)
            group.pop("batch_size", None)
            group.pop("lora", None)
            if "noise_estimator" not in group:  # discard v0.1 drift estimates
                group.update(noise_estimator="auto", noise_decay=0.)
                for p in group["params"]:
                    self.state.get(p, {}).pop("noise_power", None)
        self.diagnostics.clear()
        self._micro.clear()

    def _adam(self, ps, g, staged):
        states = []
        for p in ps:
            s = staged[p][0]
            if "exp_avg" not in s:
                s.update(step=torch.zeros((), device="cpu",
                                          dtype=torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32),
                         exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
            states.append(s)
        adamw([staged[p][1] for p in ps], [p.grad for p in ps], [s["exp_avg"] for s in states],
              [s["exp_avg_sq"] for s in states], [], [s["step"] for s in states],
              foreach=False, fused=False, amsgrad=False, beta1=g["betas"][0],
              beta2=g["betas"][1], lr=g["lr"] * g["adam_lr_scale"],
              weight_decay=g["weight_decay"], eps=g["eps"], maximize=False)

    @torch.no_grad()
    def record_microbatch_grad(self, param, grad):
        """Record one unscaled microbatch mean, not a cumulative .grad.

        Supply an even number per parameter; alternating means form the two
        halves. The caller still sets .grad to the overall mean before step.
        """
        _check_half(param, grad)
        if param.ndim != 2 or not any(param is p for g in self.param_groups for p in g["params"]):
            raise ValueError("expected a matrix parameter of this optimizer")
        value = grad.double()
        record = self._micro.setdefault(param, [0, None, None])
        i = 1 + record[0] % 2
        if record[i] is None:
            record[i] = value.clone()
        else:
            record[i].add_(value)
        record[0] += 1

    def _splits(self, supplied):
        pending = self._micro
        active = {}
        for g in self.param_groups:
            for i, p in enumerate(g["params"]):
                if p.grad is None or not p.numel():
                    continue
                if (p.device.type != "cpu" or p.grad.layout != torch.strided
                        or not p.is_floating_point()):
                    raise RuntimeError("only dense real CPU gradients are supported")
                if not torch.isfinite(p.grad).all():
                    raise FloatingPointError("nonfinite gradient")
                if (p.ndim == 2 and i not in g["embedding_indices"] and
                        g["route"] != "adamw" and g["mode"] in ("auto", "mp")):
                    active[p] = g["noise_estimator"]
        if isinstance(supplied, (tuple, list)):
            if len(active) != 1:
                raise ValueError("pass a split_grads mapping for multiple matrices")
            supplied = {next(iter(active)): supplied}
        pairs = {} if supplied is None else dict(supplied)
        for p, (count, a, b) in pending.items():
            if count % 2 or p in pairs:
                self._micro.clear()  # discard malformed input, not valid retry data
                raise ValueError("expected even microbatch count and only one source")
            pairs[p] = (a / (count // 2), b / (count // 2))
        for p, pair in pairs.items():
            if (p not in active or active[p] == "full_batch" or
                    not isinstance(pair, (tuple, list)) or len(pair) != 2):
                raise ValueError("invalid split_grads parameter or pair")
            for h in pair:
                _check_half(p, h)
        if any(active[p] == "split" and p not in pairs and self._due(p, g)
               for g in self.param_groups for p in g["params"] if p in active):
            raise ValueError("missing split_grads for a matrix")
        return pairs

    def _due(self, p, g):
        state = self.state.get(p, {})
        return "sample_var" not in state or state["step"] % g["refresh"] == 0

    def _prepare(self, p, key, g, halves, s):
        grad = p.grad if p.dtype == torch.float64 else p.grad.float()
        if "momentum_buffer" not in s:
            s.update(step=0, momentum_buffer=torch.zeros_like(grad))
        due = self._due(p, g)
        s["step"] += 1
        buf, beta = s["momentum_buffer"], g["momentum"]
        buf.lerp_(grad, 1 - beta)
        d = torch.lerp(grad, buf, beta)
        mode = g["mode"]
        info = None
        if mode in ("auto", "mp"):
            m, n = sorted(p.shape)
            full = g["noise_estimator"] == "full_batch"
            source = "full_batch" if full else "split" if halves is not None else "bulk"
            if full or halves is not None or due:
                var = 0. if full else _entry_variance(grad, halves)
                s["sample_var"] = var
            else:
                var, source = s["sample_var"], "cached"
            a, nu, edge, snr, bbp, frac = noise_stats(
                s, n * var, d, beta, m, n, g["noise_decay"])
            soft, mp = weights(frac)
            if mode == "mp" and a and nu > 1e-4 * a:
                soft, mp = 0., 1.
            mode = ("mp" if mp == 1 else "soft_mp" if mp else
                    "soft" if soft == 1 else "raw_soft" if soft else "raw")
            info = LayerStats(s["step"], mode, nu, edge, snr, bbp, frac,
                              entry_variance=var, source=source, tau=g["damping"] * edge,
                              soft_weight=soft, mp_weight=mp)
            return mode, (p, key, d, info, a)
        return mode, (p, key, d, info, None)

    def _direction(self, x, update):
        return update

    def _filtered(self, x, scale, rms, g):
        scale, rms = scale.double(), rms.double()
        f = _mp(x.double() / scale[:, None, None], scale, g["max_degree"], smooth=g["mode"] == "auto")
        gain = torch.hypot(f.amplitude[:, None, None], rms)
        rem = x - f.signal
        denom = torch.hypot(_norm(rem)[:, None, None], rms)
        mp = rem.div_(denom).mul_(g["residual"]).addcdiv_(f.signal, gain)
        return mp, zip(f.degree.tolist(), f.crossed.tolist(), f.amplitude.tolist())

    def _apply_batch(self, items, mode, g, staged, diagnostics):
        p0 = items[0][0]
        tall = p0.size(0) > p0.size(1)
        x = (items[0][2].unsqueeze(0) if len(items) == 1
             else torch.stack([t[2] for t in items]))
        if tall:
            x = x.mT
        extra = [None] * len(items)
        if mode in ("raw", "raw_soft"):
            update = _polar(x, 0, 5)
        if mode in ("soft", "raw_soft", "soft_mp"):
            shift = (g["damping"] if items[0][3] is None else
                     x.new_tensor([t[3].tau / t[4] for t in items]))
            soft = _polar(x, shift, 10)
            if mode == "raw_soft":
                w = x.new_tensor([t[3].soft_weight for t in items])
                update.lerp_(soft, w[:, None, None])
            else:
                update = soft
        if mode in ("mp", "soft_mp"):
            scale = x.new_tensor([t[3].nu for t in items], dtype=torch.float64)
            rms = x.new_tensor([t[4] for t in items], dtype=torch.float64)[:, None, None]
            mp, extra = self._filtered(x, scale, rms, g)
            mp = _checked(mp, x.dtype)
            if mode == "soft_mp":
                w = x.new_tensor([t[3].mp_weight for t in items])
                update.lerp_(mp, w[:, None, None])
            else:
                update = mp
        update = _checked(self._direction(x, update), x.dtype)
        if tall:
            update = update.mT
        lr = g["lr"]
        factor = math.sqrt(max(1., p0.size(0) / p0.size(1)))
        for (p, key, _, info, _), u, fields in zip(items, update.unbind(), extra):
            if info is not None:
                if fields:
                    info = replace(info, degree=fields[0], crossed=fields[1], amplitude=fields[2])
                diagnostics[key] = info
            candidate = staged[p][1]
            if g["weight_decay"]:
                candidate.mul_(1 - lr * g["weight_decay"])
            if lr * factor > torch.finfo(candidate.dtype).max:
                raise FloatingPointError("step scale exceeds parameter precision")
            candidate.add_(u, alpha=-lr * factor)

    @torch.no_grad()
    def step(self, closure=None, *, split_grads=None):
        """Update from .grad; optional {param: (half_mean_1, half_mean_2)}.

        Stage every active group, including AdamW. Numerical failure before
        commit leaves parameters, state, diagnostics and valid splits intact.
        Closure side effects and overlapping parameter storage are not covered.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        pairs = self._splits(split_grads)
        staged, diagnostics = {}, {}
        with torch.autocast("cpu", enabled=False):
            for gi, g in enumerate(self.param_groups):
                adam, buckets = [], defaultdict(list)
                embeddings = set(g["embedding_indices"])
                for i, p in enumerate(g["params"]):
                    if p.grad is None or not p.numel():
                        continue
                    state = {k: v.clone() if torch.is_tensor(v) else v
                             for k, v in self.state.get(p, {}).items()}
                    staged[p] = state, p.detach().clone()
                    if p.ndim != 2 or i in embeddings or g["route"] == "adamw":
                        adam.append(p)
                        continue
                    name = (g["param_names"][i] if "param_names" in g else
                            self._names.get(id(p), f"{gi}:{i}"))
                    mode, item = self._prepare(p, name, g, pairs.get(p), state)
                    key = mode, tuple(p.shape), p.dtype
                    bucket = buckets[key]
                    bucket.append(item)
                    # Bound the transient stack for large parameters.
                    if len(bucket) >= min(g["matrix_batch"], max(1, 65536 // p.numel())):
                        self._apply_batch(bucket, mode, g, staged, diagnostics)
                        bucket.clear()
                for (mode, _, _), bucket in buckets.items():
                    if bucket:
                        self._apply_batch(bucket, mode, g, staged, diagnostics)
                if adam:
                    self._adam(adam, g, staged)
            for state, candidate in staged.values():
                for v in (candidate, *state.values()):
                    if torch.is_tensor(v):
                        if not torch.isfinite(v).all():
                            raise FloatingPointError("nonfinite parameter or optimizer state")
                    elif isinstance(v, float) and not math.isfinite(v):
                        raise FloatingPointError("nonfinite running statistic")
            for p, (state, candidate) in staged.items():
                p.copy_(candidate)
                self.state[p] = state
            self.diagnostics = diagnostics
            self._micro.clear()
        return loss
