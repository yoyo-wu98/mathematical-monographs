"""Optional CPU-only single-token path. Load only a trusted local build."""
import ctypes
from contextlib import contextmanager
from pathlib import Path

import torch


class Decode64:
    def __init__(self, path, exact=False):
        lib = ctypes.CDLL(str(Path(path).resolve(strict=True)))
        self.exact = exact
        self.bridge = lib.geom4_materialize
        self.bridge.argtypes = [ctypes.c_size_t]*6 + [ctypes.c_void_p]*6
        self.bridge.restype = ctypes.c_int
        self.fn = lib.geom4_decode
        self.fn.argtypes = [ctypes.c_size_t]*6 + [ctypes.c_void_p]*8
        self.fn.restype = ctypes.c_int
        self.scratch = None
        self.calls = 0

    def __call__(self, a, q, k, v):
        # Only reached after the ordinary layer shape/device/dtype checks.
        b, h, m, d = k.shape
        if (m != 1 or d != 64 or a.g != 32 or not a.used or
                any(t.device.type != 'cpu' or t.dtype != torch.float32 for t in ((k,v) if self.exact else (q,k,v)))):
            raise ValueError("Native path expects single-token FP32 CPU inputs and 32x64 tiles")
        if v.shape != k.shape:
            raise ValueError("Mismatched K and V")
        r, rem = (1,0) if self.exact else divmod(q.size(1), h)
        if not self.exact and (rem or not r or q.shape != (b, h*r, 1, 64)):
            raise ValueError("Invalid query group")
        slots = a.window.size(-2)
        cap = a.capacity*32
        if (a.window.shape != (2, b, h, slots, 64) or a.codes.shape != (2, b, h, cap, 32)
                or a.ends.shape != (4, b, h, a.capacity, 64)
                or not (0 < a.used <= cap and a.used%32==0 and 0 <= a.hot < slots)
                or any(t.device.type != 'cpu' or not t.is_contiguous() or t.dtype != dtype
                       for t, dtype in ((a.window, torch.float16), (a.codes, torch.uint8),
                                        (a.ends, torch.float16)))):
            raise ValueError("Corrupt arena")
        if self.scratch is not None and (self.scratch.dtype != torch.float32 or
                self.scratch.device.type != 'cpu' or not self.scratch.is_contiguous()):
            raise ValueError("Invalid CPU workspace")
        if self.exact:
            # Shared between sequential layers; attention must consume before next update.
            if not 0 <= a.sinks <= a.hot:
                raise ValueError("Invalid sink region")
            n = a.used+a.hot+1
            need = 2*b*h*(cap+slots)*64
            if self.scratch is None or self.scratch.numel() < need:
                self.scratch = k.new_empty(need)
            buf = self.scratch[:2*b*h*n*64].view(2,b,h,n,64)
            args = (a.codes,a.ends,a.window,k.contiguous(),v.contiguous(),buf)
            appended = self.bridge(b*h,a.sinks,a.used,cap,a.hot,slots,
                                   *(x.data_ptr() for x in args))
            if appended<0:
                raise OverflowError("KV outside FP16 storage range")
            if appended:
                a.hot += 1
            else:
                a.append(k,v)
            self.calls += 1
            return buf.unbind(0)
        if self.scratch is None or self.scratch.numel() < cap+slots+1:
            self.scratch = q.new_empty(cap+slots+1)
        out = q.new_empty(q.shape)
        args = (a.codes, a.ends, a.window, q.contiguous(), k.contiguous(), v.contiguous(),
                self.scratch, out)
        self.fn(b*h, r, a.used, cap, a.hot, slots, *(x.data_ptr() for x in args))
        self.calls += 1
        return out


@contextmanager
def qwen_decode(cache, model):
    """Override only this request's eval Qwen2 single-query, unmasked SDPA.

    Keep the installed attention for prefill, masks, other caches and chunks.
    No class, Transformers registry or config mutations.
    """
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, Qwen2Attention
    if model.training or model.config.model_type != 'qwen2' or cache._observing:
        raise ValueError("Use a dedicated CPU eval Qwen2 model")
    restore = []
    def wrap(attn, original):
        def forward(*args, **kw):
            x = kw.get('hidden_states')
            active = kw.get('cache', kw.get('past_key_values'))
            if (args or active is not cache or x is None or x.size(1)!=1
                    or x.device.type!='cpu' or x.dtype!=torch.float32
                    or kw.get('attention_mask') is not None or attn.training
                    or kw.get('output_attentions') or 'position_embeddings' not in kw):
                return original(*args, **kw)
            q, k, v = (proj(x).view(x.size(0), 1, -1, 64).transpose(1, 2)
                       for proj in (attn.q_proj, attn.k_proj, attn.v_proj))
            q, k = apply_rotary_pos_emb(q, k, *kw['position_embeddings'])
            y = cache.sdpa(q, k, v, attn.layer_idx)
            return attn.o_proj(y.reshape(x.size(0), 1, -1)), None
        return forward
    cache._observing = True
    try:
        for block in model.model.layers:
            a = block.self_attn
            if (type(a) is not Qwen2Attention or a.head_dim!=64 or a.scaling!=.125
                    or getattr(a, 'sliding_window', None) or a.config._attn_implementation!='sdpa'
                    or 'forward' in vars(a) or a.q_proj.weight.device.type!='cpu'):
                raise ValueError("Use standard CPU Qwen2 SDPA layers with width 64")
            a.forward = wrap(a, a.forward)
            restore.append(a)
        yield cache
    finally:
        for a in restore:
            del a.forward
        cache._observing = False
