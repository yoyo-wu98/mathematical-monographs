"""Dynamic CPU inference cache. No global attention monkey patches."""
from contextlib import contextmanager
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin

from .diagnostics import tensor_bytes
from .eviction import accumulate, gather_rows, survivors, peak_mass, safe_survivors
from .packed import Packed4
from .native import Decode64, qwen_decode
from .quant import Block, _probs


def _half(x):
    y = x.detach().to(dtype=torch.float16, copy=True, memory_format=torch.contiguous_format)
    if not y.isfinite().all():
        raise OverflowError("KV outside FP16 storage range")
    return y


class _Layer(CacheLayerMixin):
    is_sliding = False
    is_croppable = False

    def __init__(self, config, codec):
        super().__init__()
        self.cfg = config
        self.codec = codec
        self.reset()

    def reset(self):
        self.seen = self.live = 0
        self.blocks = []
        self.arena = None
        self.prefix = self.tail = None
        self.scores = self.positions = None
        self.is_initialized = False
        self.times = dict(unpack=0., pack=0., policy=0.)
        if hasattr(self, "batch_size"):
            del self.batch_size

    def lazy_initialization(self, key_states, value_states):
        self.batch_size, self.heads, _, self.dim = key_states.shape
        self.dtype, self.device = key_states.dtype, key_states.device
        if self.cfg['packed']:
            if self.dim%2 or self.dim%self.cfg['group']:
                raise ValueError("Need aligned width for packed INT4")
            self.arena = Packed4(key_states, self.cfg)
        self.is_initialized = True

    def get_seq_length(self):
        return self.seen

    def get_mask_sizes(self, query_length):
        # Absolute logical positions advance even when old K/V rows disappear.
        return self.live + query_length, self.seen - self.live

    def get_max_length(self):
        return -1

    def get_max_cache_shape(self):
        return -1

    def crop(self, *args):
        raise NotImplementedError("Cannot reverse lossy packing or eviction; reset and replay")

    def reorder_cache(self, beam_idx):
        if not self.is_initialized:
            return
        if self.arena is not None:
            self.arena.select(beam_idx)
        for block in self.blocks:
            for grid in block.keys + block.values:
                grid.select(beam_idx)
        for name in ("prefix", "tail"):
            data = getattr(self, name)
            if data:
                setattr(self, name, tuple(x.index_select(0, beam_idx) for x in data))
        if self.scores is not None:
            if self.cfg['policy']=='safe':
                self.scores = tuple(x.index_select(0, beam_idx) for x in self.scores)
            else:
                self.scores = self.scores.index_select(0, beam_idx)
            self.positions = self.positions.index_select(0, beam_idx)
        self.batch_size = len(beam_idx)

    batch_select_indices = reorder_cache

    def batch_repeat_interleave(self, repeats):
        if self.is_initialized:
            self.reorder_cache(torch.arange(self.batch_size).repeat_interleave(repeats))

    def read(self, extra=None):
        """Materialize once for the consumer; no persistent full-precision shadow."""
        if self.arena is not None:
            return self.arena.read(self.dtype, extra)
        pieces = []
        if self.prefix:
            pieces.append(self.prefix)
        pieces.extend(block.decode(self.codec) for block in self.blocks)
        if self.tail:
            pieces.append(self.tail)
        if extra:
            pieces.append(extra)
        if not pieces:
            raise ValueError("Empty cache")
        def merge(seq):
            if len(seq) == 1:
                return seq[0].to(self.dtype)
            return torch.cat(seq, -2).to(self.dtype)
        return tuple(merge(seq) for seq in zip(*pieces))

    def _store(self, new, replace):
        cfg = self.cfg
        blocks = [] if replace else self.blocks.copy()
        tail = None if replace else self.tail
        prefix = None if replace else self.prefix
        if cfg['mode'] == 'fp16':
            fresh = tuple(map(_half, new))
            stored = fresh if tail is None else tuple(torch.cat(t, -2) for t in zip(tail, fresh))
            return None, [], stored

        have = 0 if prefix is None else prefix[0].size(-2)
        take = min(new[0].size(-2), cfg['sinks'] - have)
        if take:
            piece = tuple(_half(x[..., :take, :]) for x in new)
            prefix = piece if not prefix else tuple(torch.cat(t, -2) for t in zip(prefix, piece))
            new = tuple(x[..., take:, :] for x in new)
        if tail:
            new = tuple(torch.cat(t, -2) for t in zip(tail, new))
        n = new[0].size(-2)
        g = cfg['group']
        cut = max(0, (n - cfg['residual']) // g * g)
        if cut:
            k, v = (x[..., :cut, :] for x in new)
            blocks.append(Block.encode(k, v, cfg['bits'], g, symmetric=cfg['mode']=='symmetric',
                                       refine=cfg['refine'], codec=self.codec))
        remainder = tuple(_half(x[..., cut:, :]) for x in new) if cut < n else None
        return prefix, blocks, remainder

    @torch.no_grad()
    def update(self, key_states, value_states, *, query=None, native=None):
        k, v = key_states, value_states
        cfg = self.cfg
        if k.ndim != 4 or k.shape != v.shape or k.dtype != v.dtype or not k.is_floating_point() or not k.numel():
            raise ValueError("K,V must have matching nonempty floating [B,H,N,D] shapes")
        if k.device.type != 'cpu' or v.device.type != 'cpu':
            raise ValueError("CPU only")
        b, h, m, d = k.shape
        if cfg['cap'] is not None:
            if query is None:
                raise ValueError("Eviction requires rotated queries: use cache.observe(model) or cache.sdpa")
            if (query.device != k.device or query.ndim != 4 or query.size(1) % h or
                    query.shape[0] != b or query.shape[2:] != (m, d)):
                raise ValueError("Invalid query")
            if self.seen + m >= 2**31:
                raise OverflowError("Position counter exceeds int32")
        if self.is_initialized:
            if (b, h, d, k.dtype) != (self.batch_size, self.heads, self.dim, self.dtype):
                raise ValueError("KV shape or dtype changed; reset first")
        else:
            self.lazy_initialization(k, v)

        start = perf_counter()
        if native is not None:
            full = native(self.arena, query, k, v)
        else:
            full = self.read((k, v)) if self.live else (k, v)
        unpacked = perf_counter()
        new, replace, length = (k, v), False, self.live + m
        score = positions = None
        if cfg['cap'] is not None:
            safe = cfg['policy']=='safe'
            peaks = None
            if cfg['policy']=='stream':
                score = torch.arange(length, dtype=torch.float32).expand(b,h,length).clone()
            elif cfg['policy']=='snap':
                # Visible suffix only, mean across GQA heads and width-five max pooling.
                # Following prefill, carry initial salience and add causal chunk mass.
                if not self.live:
                    obs = query[..., -32:, :].float()
                    prob = _probs(obs, full[0].float())
                    score = F.max_pool1d(prob.sum(-2), 5, 1, 2)
                else:
                    score, _ = accumulate(query, *full, self.scores, 'h2o')
            elif safe:
                score = peak_mass(query, full[0], self.scores)
            else:
                score, peaks = accumulate(query, *full, self.scores, cfg['policy'], frontier=cfg['frontier'])
            pos = torch.arange(self.seen, self.seen+m, dtype=torch.int32).expand(b, h, m)
            positions = torch.cat((self.positions, pos), -1) if self.live else pos.clone()
            if length > cfg['cap']:
                # Batch prune on incremental overflow; avoid repacking every step.
                length = cfg['cap'] - (cfg['prune']-1 if self.live and m == 1 else 0)
                if safe:
                    ids = safe_survivors(score, *full, length, sinks=cfg['sinks'], recent=cfg['recent'],
                                         reps=query.size(1)//h, peak_weight=cfg['peak_weight'],
                                         guard=cfg['guard'])
                    score = tuple(x.gather(-1, ids) for x in score)
                else:
                    ids = survivors(score, length, cfg['recent'], sinks=cfg['sinks'], peaks=peaks)
                    score = score.gather(-1, ids)
                new = tuple(gather_rows(x, ids) for x in full)
                positions = positions.gather(-1, ids)
                replace = True
        scored = perf_counter()
        if self.arena is not None:
            if native is None or not native.exact:
                self.arena.append(k, v)
        else:
            self.prefix, self.blocks, self.tail = self._store(new, replace)
        self.scores, self.positions = score, positions
        self.seen += m
        self.live = length
        self.times['unpack'] += unpacked-start
        self.times['policy'] += scored-unpacked
        self.times['pack'] += perf_counter()-scored
        # Current queries attend the old survivors plus ALL uncompressed new rows.
        return full


class KVGeomCache(Cache):
    """Transformers dynamic Cache for CPU decoder-only full attention.

    mode: kivi, fp16 or symmetric. Optional per-layer post-RoPE codecs.
    A cap enables query-aware eviction; use observe(model) for Qwen2 generation.
    """
    def __init__(self, *, bits=4, group=32, residual=32, sinks=0, mode="kivi",
                 refine=False, max_tokens=None, recent=16, policy="geometry",
                 prune=1, codecs=None, frontier=0, peak_weight=1., guard=.125,
                 preallocate=None, reserve=0, kernel=None, exact=False):
        super().__init__(layers=[])
        widths = (bits,) if isinstance(bits, int) else tuple(bits)
        if not widths or any(w not in (2, 4) for w in widths):
            raise ValueError("Choose INT2/4 per physical KV head")
        if mode not in ("kivi", "symmetric", "fp16") or policy not in ("h2o", "geometry", "safe", "snap", "stream", "peak", "guard"):
            raise ValueError("Unknown codec or policy")
        if group <= 0 or min(residual, sinks, recent, frontier) < 0 or prune < 1:
            raise ValueError("Invalid group or window")
        if max_tokens is not None and max_tokens < max(1, recent+sinks)+prune-1:
            raise ValueError("Infeasible cache cap")
        if policy != "geometry" and frontier:
            raise ValueError("Only geometry supports a frontier")
        if codecs and (mode != 'kivi' or refine or max_tokens is not None):
            raise ValueError("Fitted post-RoPE codecs require unrefined KIVI without eviction")
        if policy == 'safe':
            if (not max_tokens or not sinks or not recent or frontier or mode != 'kivi'
                    or widths != (4,) or not 0 < guard < 1 or not 0 < peak_weight < float('inf')
                    or max_tokens < sinks+recent+prune):
                raise ValueError("Safe eviction needs sinks, recent, middle, finite mix and INT4")
        if policy in ('guard', 'peak'):
            if not (max_tokens and 0 < guard < 1 and 0 < peak_weight < float('inf')):
                raise ValueError("Invalid partial mix")
            guard, peak_weight = (guard, 0.) if policy=='guard' else (0., peak_weight)
            policy = 'safe'
        eligible = bits == 4 and mode=='kivi' and not codecs and max_tokens is None
        packed = (eligible and refine) if preallocate is None else preallocate
        if (packed and not eligible or not packed and (reserve or kernel is not None)
                or not isinstance(reserve, int) or reserve < 0):
            raise ValueError("Preallocation requires uncapped uniform INT4")
        if kernel is not None and group!=32:
            raise ValueError("Native kernel requires group=32")
        if exact and kernel is None:
            raise ValueError("Exact CPU bridge requires kernel")
        self.native = Decode64(kernel, exact) if kernel is not None else None
        self.config = dict(packed=packed, reserve=reserve, peak_weight=peak_weight, guard=guard,
                           bits=bits if isinstance(bits, int) else widths, group=group,
                           residual=residual, sinks=sinks, mode=mode, refine=refine,
                           cap=max_tokens, recent=recent, policy=policy, prune=prune, frontier=frontier)
        self.codecs = dict(codecs or {})
        self._queries = {}
        self._observing = False

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, *, query=None, **kwargs):
        if layer_idx < 0:
            raise ValueError("Negative layer index")
        while len(self.layers) <= layer_idx:
            self.layers.append(_Layer(self.config, self.codecs.get(len(self.layers))))
        if query is None:
            query = self._queries.pop(layer_idx, None)
        layer = self.layers[layer_idx]
        # Never lend mutable scratch to an external Cache.update consumer.
        # Only sdpa can consume the exact kernel result within its lifetime.
        return layer.update(key_states, value_states, query=query)

    def get_max_length(self, layer_idx=None):
        return -1

    def get_max_cache_shape(self, layer_idx=0):
        return -1

    def storage(self):
        """All retained tensor bytes, including calibration maps and eviction state."""
        arenas = [a.arena for a in self.layers if a.arena is not None]
        grids = [g for a in self.layers for b in a.blocks for g in b.keys+b.values]
        counts = dict(codes=tensor_bytes([g.payload for g in grids], [a.codes for a in arenas]),
                      metadata=tensor_bytes([(g.low, g.high) for g in grids], [a.ends for a in arenas]),
                      fp16=tensor_bytes([(a.prefix, a.tail) for a in self.layers],
                                        [a.window for a in arenas]),
                      workspace=tensor_bytes([a.bounds for a in arenas],
                                             self.native.scratch if self.native else None),
                      policy=tensor_bytes([(a.scores, a.positions) for a in self.layers]),
                      maps=tensor_bytes(self.codecs), pending=tensor_bytes(self._queries))
        return dict(**counts, total=sum(counts.values()))

    def reset(self):
        super().reset()
        self._queries.clear()
        if self.native:
            self.native.calls = 0
            self.native.scratch = None

    @torch.no_grad()
    def sdpa(self, q, k, v, layer_idx=0):
        """Causal, unpadded, already-rotated Q/K. Lower-right alignment on chunked decode."""
        if (q.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]
                or q.size(1) % k.size(1) or q.dtype != k.dtype or q.device != k.device):
            raise ValueError("Incompatible Q/K")
        if (self.native and q.shape[2:]==(1, 64) and q.dtype==torch.float32
                and 0 <= layer_idx < len(self.layers)):
            layer = self.layers[layer_idx]
            if layer.arena is not None and layer.arena.used:
                result = layer.update(k, v, query=q, native=self.native)
                if self.native.exact:
                    return F.scaled_dot_product_attention(q, *result, enable_gqa=q.size(1)!=k.size(1))
                return result
        keys, values = self.update(k, v, layer_idx, query=q)
        m, n = q.size(-2), keys.size(-2)
        mask = None
        if n > m > 1:
            mask = torch.arange(n)[None, :] <= torch.arange(n-m, n)[:, None]
        return F.scaled_dot_product_attention(q, keys, values, attn_mask=mask,
                is_causal=m==n and m>1, enable_gqa=q.size(1)!=keys.size(1))

    @contextmanager
    def observe(self, model):
        """Supply missing Q via scoped projection hooks, without repeating the Q GEMM."""
        if self.native:
            with qwen_decode(self, model):
                yield self
            return
        if self.config['cap'] is None:
            yield self
            return
        if self._observing or model.training or model.config.model_type != "qwen2":
            raise ValueError("Use one observer on an eval-mode Qwen2 model")
        handles, rotary = [], {}
        def check(module, args, kwargs):
            mask = kwargs.get("attention_mask")
            if mask is not None and (not torch.is_tensor(mask) or mask.ndim != 2 or not torch.all(mask == 1)):
                raise ValueError("Eviction requires unpadded full causal attention")
        def before(attn, args, kwargs):
            active = kwargs.get('cache', kwargs.get('past_key_values'))
            if active is self:
                rotary[attn.layer_idx] = kwargs["position_embeddings"]
        def hook(attn):
            def save(proj, args, out):
                i = attn.layer_idx
                if i not in rotary:
                    return
                cos, sin = rotary.pop(i)
                q = out.detach().view(*out.shape[:2], -1, attn.head_dim).transpose(1, 2)
                x, y = q.chunk(2, -1)
                self._queries[i] = q*cos[:, None] + torch.cat((-y, x), -1)*sin[:, None]
            return save
        self._observing = True
        try:
            handles.append(model.model.register_forward_pre_hook(check, with_kwargs=True))
            for block in model.model.layers:
                attn = block.self_attn
                if getattr(attn, 'sliding_window', None):
                    raise ValueError("Sliding windows unsupported")
                handles.append(attn.register_forward_pre_hook(before, with_kwargs=True))
                handles.append(attn.q_proj.register_forward_hook(hook(attn)))
            yield self
        finally:
            self._observing = False
            self._queries.clear()
            for handle in handles:
                handle.remove()
