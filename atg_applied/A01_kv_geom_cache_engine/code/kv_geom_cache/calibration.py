"""Fit and fold the benchmark INT4 recipe into a disposable Qwen2 model."""
import torch

from .gauge import Gauge, fit_phase
from .quant import quantize


@torch.inference_mode()
def capture(model, ids, layers):
    """Intercept the true layer inputs, recomputing only the selected Q/K/V on CPU."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    trace = {}
    handles = []
    def save(attn, args, kw):
        x = kw['hidden_states'] if 'hidden_states' in kw else args[0]
        cos, sin = kw["position_embeddings"]
        q, k, v = [proj(x).view(*x.shape[:2], -1, attn.head_dim).transpose(1, 2)
                   for proj in (attn.q_proj, attn.k_proj, attn.v_proj)]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        trace[attn.layer_idx] = tuple(t.contiguous() for t in (q, k, v))
    try:
        for i in layers:
            handles.append(model.model.layers[i].self_attn.register_forward_pre_hook(save, with_kwargs=True))
        model.model(ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    assert set(trace) == set(layers)
    return trace


def fit(triple, attn=None, *, gain=False, split=4):
    """First half fits the metric. Second half selects the free value transform."""
    q, k, v = (t[..., :512, :] for t in triple)
    phase = fit_phase(k[..., split:512-32+split, :], refine=True)
    out = attn.o_proj.weight if attn is not None else None
    choices = ('identity', 'hadamard', 'balance')
    gauges = [Gauge.fit(q, k, v, out, phase=phase, value_mode=m) for m in choices]
    x = triple[2][..., 512:, :]
    costs = []
    for g in gauges:
        y = x @ g.value.float().mT
        pred = g.restore_values(quantize(y, refine=True).decode())
        costs.append((x-pred).square().mean((0, 2, 3)))
    idx = torch.stack(costs).argmin(0)
    s = torch.stack([gauges[i].value[h] for h, i in enumerate(idx.tolist())])
    t = gauges[0].key
    if not gain:
        t = t / t.norm(dim=-2, keepdim=True)
    return Gauge(t, s), [choices[i] for i in idx.tolist()]


@torch.no_grad()
def fold_qwen2_(model, calibration_ids):
    """Fold a CPU eval model in place using 512 fit + 512 selection tokens.

    Returns the selected per-group value modes. Never save over the checkpoint.
    """
    if model.config.model_type != "qwen2" or model.training or model.device.type != 'cpu':
        raise ValueError("Use an eval-mode CPU Qwen2ForCausalLM")
    if (calibration_ids.ndim != 2 or calibration_ids.size(1) != 1024
            or calibration_ids.device.type != "cpu"):
        raise ValueError("Provide 1024 unpadded CPU tokens per calibration sequence")
    layers = model.model.layers
    for layer in layers:
        a = layer.self_attn
        if getattr(a, "_kv_geom_folded", False) or getattr(a, "sliding_window", None):
            raise ValueError("Require an unfolded full-attention model")
        if a.head_dim < 32 or a.head_dim & (a.head_dim - 1):
            raise ValueError("Use a power-of-two head dimension of at least 32")
    data = capture(model, calibration_ids, tuple(range(len(layers))))
    plans = [fit(data[i], layer.self_attn) for i, layer in enumerate(layers)]
    for layer, (gauge, _) in zip(layers, plans):
        gauge.fold_(layer.self_attn)
    return [modes for _, modes in plans]
