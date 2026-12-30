"""CPU-only PyTorch optimizers. All low-bit state is simulated in carriers."""
import math
from time import perf_counter_ns as clock
import numpy as np
import torch
from .formats import quantize, canonical, packed_bytes
from .polar_lowprec import polar, store_block


def _array(t):
    return t.detach().numpy()


def _tensor(x, dtype=torch.float32):
    a = torch.from_numpy(np.asarray(x)).to(dtype).clone()
    if not torch.isfinite(a).all():
        raise FloatingPointError("carrier overflow")
    return a


class DyadicMuon(torch.optim.Optimizer):
    """Polar momentum for matrices, sign momentum for scalar/vector groups.

    Initialization stores visible weights with RN. master_bits and
    error_feedback_bits name mutually exclusive extra registers. Set
    error_feedback_bits=None for automatic BF16 feedback in RN mode.
    """
    def __init__(self, params, lr=.01, *, fmt="BF16", momentum=.9, steps=5,
                 master_bits=0, stochastic_rounding=False, error_feedback_bits=None,
                 exponent_separation=True, guard=True, compensate=True,
                 weight_decay=0., seed=0, adam=False, accumulator_bits=None,
                 schedule=None, recovery=None, profile=False):
        fmt = canonical(fmt)
        if error_feedback_bits is None:
            error_feedback_bits = 0 if master_bits or stochastic_rounding or adam else 16
        if (master_bits not in (0, 16, 32, 64) or error_feedback_bits not in (0, 16, 32)
                or (master_bits and error_feedback_bits)):
            raise ValueError("choose one supported auxiliary register")
        if (not 0 <= momentum < 1 or not 0 <= lr < math.inf or
                not 0 <= weight_decay < math.inf or steps < 1):
            raise ValueError("invalid optimization hyperparameters")
        if fmt == "FP32" and stochastic_rounding:
            raise ValueError("FP32 is an RN reference")
        if adam and (fmt != "BF16" or master_bits or error_feedback_bits or stochastic_rounding):
            raise ValueError("AdamW reference uses direct BF16 RN")
        if accumulator_bits is None:
            accumulator_bits = 64 if exponent_separation else 32
        if recovery is None:
            recovery = "all" if guard else "none"
        if accumulator_bits not in (32, 64) or recovery not in ("all","none","first","later"):
            raise ValueError("unknown accumulator or recovery")
        if schedule not in (None,"raw","mix","pe","wide") or (schedule=="pe" and steps!=5):
            raise ValueError("invalid schedule")
        self.profile = profile
        self.observe = None
        defaults = dict(lr=lr, fmt=fmt, momentum=momentum, steps=steps,
                        master_bits=master_bits, stochastic_rounding=stochastic_rounding,
                        error_feedback_bits=error_feedback_bits,
                        exponent_separation=exponent_separation, guard=guard,
                        compensate=compensate, weight_decay=weight_decay, adam=adam,
                        accumulator_bits=accumulator_bits, schedule=schedule,
                        recovery=recovery)
        super().__init__(params, defaults)
        self.rng = np.random.default_rng(seed)
        self.last = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.device.type != "cpu" or p.dtype != torch.float32 or not p.numel():
                    raise ValueError("use nonempty CPU FP32 carrier parameters")
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    bits = group["master_bits"]
                    if bits:
                        self.state[p]["master"] = self._register(_array(p), bits)
                    p.copy_(_tensor(quantize(_array(p), group["fmt"])))

    @staticmethod
    def _register(x, bits):
        if bits == 16:
            return _tensor(quantize(x, "BF16"))
        return _tensor(x, torch.float64 if bits == 64 else torch.float32)

    def state_dict(self):
        state = super().state_dict()
        state["rounding_stream"] = self.rng.bit_generator.state
        return state

    def load_state_dict(self, state_dict):
        saved = state_dict.copy()
        stream = saved.pop("rounding_stream")
        from contextlib import nullcontext
        preserve = getattr(torch.optim, "preserve_state_dtype_on_load", nullcontext)
        with preserve():
            super().load_state_dict(saved)
        # Older torch may cast floating state to the parameter dtype. Recover FP64.
        for old, new in zip(saved["param_groups"], self.param_groups):
            if new["master_bits"] == 64:
                for key, p in zip(old["params"], new["params"]):
                    self.state[p]["master"] = saved["state"][key]["master"].clone()
        self.rng.bit_generator.state = stream

    def memory(self):
        """Count persistent tensor payload; include logical int16 scale words.

        Decoded bytes exclude Python/control objects (including scale ints),
        allocator slack, gradients and temporaries. Call after a full step.
        """
        n = packed = actual = 0
        for group in self.param_groups:
            for p in group["params"]:
                m = p.numel()
                n += m
                st = self.state[p]
                packed += packed_bytes(m, group["fmt"])
                actual += m * p.element_size()
                for key, value in st.items():
                    if key == "exponent":
                        packed += 2
                    if isinstance(value, torch.Tensor):
                        actual += value.element_size() * value.numel()
                        bits = {"master": group["master_bits"],
                                "residual": group["error_feedback_bits"]}.get(key)
                        packed += m * bits // 8 if bits else packed_bytes(m, group["fmt"])
        return dict(n=n, packed=packed, decoded=actual)

    def _direction(self, p, st, h, stats):
        fmt, beta = h["fmt"], h["momentum"]
        mode = "SR" if h["stochastic_rounding"] else "RN"
        g = _array(p.grad)
        if not np.isfinite(g).all():
            raise FloatingPointError("nonfinite gradient")
        start = clock() if self.profile else 0
        first = "moment" not in st
        prev = _array(st["moment"]) if "moment" in st else np.zeros_like(g)
        if h["adam"]:
            st["t"] = st.get("t", 0) + 1
            t = st["t"]
            v = _array(st["variance"]) if "variance" in st else np.zeros_like(g)
            st["moment"] = _tensor(quantize(beta * prev + (1 - beta) * g, fmt))
            st["variance"] = _tensor(quantize(.999 * v + .001 * g**2, fmt))
            m = _array(st["moment"]) / (1 - beta**t)
            out = m / (np.sqrt(_array(st["variance"]) / (1 - .999**t)) + 1e-8)
            if self.profile:
                stats["state_ns"] += clock() - start
            return out
        sep = h["exponent_separation"]
        if h.get("accumulator_bits", 64 if sep else 32) == 64:
            prev = prev.astype(np.float64)
        if sep:
            prev = np.ldexp(prev, st.get("exponent", 0))
        block = beta * prev + g
        mant, exp = store_block(block, fmt, sep, mode, self.rng)
        st["moment"] = _tensor(mant)
        if sep:
            st["exponent"] = exp
        if self.profile:
            stats["state_ns"] += clock() - start
        if p.ndim < 2:
            return np.sign(mant)
        # In SR mode the working copy and persistent state use fresh draws.
        rule = h.get("recovery", "all" if h["guard"] else "none")
        recover = rule == "all" or (rule == "first" and first) or (rule == "later" and not first)
        if self.observe is not None:
            self.observe(block.copy())
        x, info = polar(block.reshape(p.shape[0], -1), fmt, steps=h["steps"],
                        exponent_separation=sep, guard=h["guard"],
                        compensate=h["compensate"], stochastic_rounding=mode == "SR",
                        rng=self.rng, return_info=True, recover=recover,
                        schedule=h.get("schedule"), profile=self.profile)
        if "rank_in" in info:
            stats["checked"] += 1
            diff = info["rank_candidate"] - info["rank_in"]
            stats["inflated"] += int(diff > 0)
            stats["lost"] += int(diff < 0)
            stats["dminus"] += int(info["rank_in"] == min(p.shape[0],p.numel()//p.shape[0])-1
                                   and diff == 1)
        stats["escaped"] += int(info["escaped"])
        if self.profile:
            for key in ("checks_ns","replacement_ns","direct_ns"):
                stats[key] += info[key]
        stats["polar_calls"] += 1
        stats["fallbacks"] += int(info["fallback"])
        return x.reshape(p.shape).astype(np.float32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        stats = dict(total=0, stalled=0, fallbacks=0, polar_calls=0,
                     checked=0, inflated=0, lost=0, dminus=0, escaped=0,
                     state_ns=0, checks_ns=0, replacement_ns=0, direct_ns=0)
        for h in self.param_groups:
            for p in h["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("dense gradients required")
                st = self.state[p]
                d = self._direction(p, st, h, stats)
                start = clock() if self.profile else 0
                a = _array(p)
                base = _array(st["master"]) if h["master_bits"] else a
                delta = -h["lr"] * (d + h["weight_decay"] * base)
                if "residual" in st:
                    delta = delta + _array(st["residual"])
                proposal = base + delta
                if h["master_bits"]:
                    st["master"] = self._register(proposal, h["master_bits"])
                    proposal = _array(st["master"])
                mode = "SR" if h["stochastic_rounding"] else "RN"
                q = quantize(proposal, h["fmt"], mode, rng=self.rng)
                visible = _tensor(q)
                if h["error_feedback_bits"]:
                    st["residual"] = self._register(delta - (_array(visible) - a),
                                                    h["error_feedback_bits"])
                stats["stalled"] += int(np.count_nonzero(a == _array(visible)))
                stats["total"] += p.numel()
                p.copy_(visible)
                if self.profile:
                    stats["state_ns"] += clock() - start
        self.last = stats
        return loss


class RawMuon(DyadicMuon):
    def __init__(self, params, lr=.01, *, fmt="BF16", **kw):
        super().__init__(params, lr, fmt=fmt, guard=False, compensate=False,
                         exponent_separation=False, error_feedback_bits=0, **kw)


class RawBF16Muon(RawMuon):
    pass


class RawFP8Muon(RawMuon):
    def __init__(self, params, lr=.01, *, fmt="E4M3", **kw):
        super().__init__(params, lr, fmt=fmt, **kw)


class SRBF16Muon(RawBF16Muon):
    def __init__(self, params, lr=.01, **kw):
        super().__init__(params, lr, stochastic_rounding=True, **kw)


class SRFP8Muon(RawFP8Muon):
    def __init__(self, params, lr=.01, **kw):
        super().__init__(params, lr, stochastic_rounding=True, **kw)


class FP32ReferenceMuon(RawMuon):
    def __init__(self, params, lr=.01, **kw):
        super().__init__(params, lr, fmt="FP32", **kw)


class BF16AdamW(DyadicMuon):
    def __init__(self, params, lr=.001, **kw):
        super().__init__(params, lr, adam=True, exponent_separation=False, **kw)
