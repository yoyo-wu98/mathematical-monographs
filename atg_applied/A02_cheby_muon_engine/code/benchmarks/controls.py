"""Benchmark-only interventions; the library itself uses no decomposition."""
import math
import torch
from cheby_muon import ChebySoftPolarMuon
from cheby_muon.spectral_filter import _norm, _polar, _unit


class Control(ChebySoftPolarMuon):
    def _filtered(self, x, scale, rms, g):
        if self.arm == "Shift":
            return _polar(x, scale * (1 + math.sqrt(x.size(1)/x.size(2))) / rms.flatten(), 10), [None]*len(x)
        if self.arm == "LegacyGate":
            return .25*x/rms, [None]*len(x)
        return .25*x/torch.hypot(_norm(x)[:, None, None], rms), [None]*len(x)


class Matched(ChebySoftPolarMuon):
    def _direction(self, x, update):
        # Replace direction AFTER blending; match the norm at the same state.
        return _unit(x) * _norm(update)[:, None, None]


class RMS(ChebySoftPolarMuon):
    def _apply_batch(self, items, mode, g, staged, diagnostics):
        for p, _, d, _, _ in items:
            staged[p][1].mul_(1-g["lr"]*g["weight_decay"])
            staged[p][1].add_(d/d.norm().clamp_min(1e-30), alpha=-g["lr"]*math.sqrt(p.shape[0]))


def bulkboost(d, var, t, beta):
    """Exact two-band target, not the approximate tracker (Chaitanya et al., App C).

    On nonzero inputs, gains include zero singular directions: the thin-SVD
    completion is basis-dependent at rank deficiency. Only all-zero D abstains.
    """
    m, n = d.shape
    q = (1-beta)**2*((1+beta)**2+beta**4*(1-beta**(2*(t-1)))/(1-beta**2))
    edge = math.sqrt(var*q)*(math.sqrt(m)+math.sqrt(n))
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    gains = torch.where(s > edge, 1., 4.).to(d)
    if not s[0]:
        return torch.zeros_like(d)
    return (u*(gains*(math.sqrt(len(s))/gains.norm()))) @ vh


class BulkBoost(ChebySoftPolarMuon):
    def _prepare(self, p, key, g, halves, s):
        # Share the actual Nesterov input and split statistic, NOT its propagation.
        _, item = super()._prepare(p, key, g, halves, s)
        var = item[3].entry_variance
        s["ema"] = .95*s.get("ema", var) + .05*var
        return "bb", item

    def _apply_batch(self, items, mode, g, staged, diagnostics):
        for p, _, d, info, _ in items:
            u = bulkboost(d, staged[p][0]["ema"], info.step, g["momentum"])
            staged[p][1].mul_(1-g["lr"]*g["weight_decay"])
            staged[p][1].add_(u, alpha=-g["lr"]*math.sqrt(max(1, p.size(0)/p.size(1))))


UNSPLIT = {"AdamW", "Raw", "Soft", "RMS", "Unsplit"}


def optimizer(model, arm, lr, clean):
    # Clean skips the split but uses the auto screen, not forced zero variance.
    if arm == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, foreach=False, weight_decay=.01)
    cls = {"BulkBoost": BulkBoost, "RMS": RMS, "Matched": Matched,
           "Gate": Control, "Shift": Control, "LegacyGate": Control}.get(arm, ChebySoftPolarMuon)
    opt = cls(model, lr=lr, adam_lr_scale=.15, mode={"Raw":"raw", "RMS":"raw", "Soft":"soft"}.get(arm,"auto"),
              max_degree=1 if arm == "Cap1" else None, residual=0. if arm == "Pure" else .25,
              noise_estimator="auto" if clean or arm in UNSPLIT else "split",
              refresh=8 if arm == "Lazy" else 1)
    opt.arm = arm
    return opt
