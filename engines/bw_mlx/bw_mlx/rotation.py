"""Offline signed, block-orthogonal residual basis for the existing decoder."""
from random import Random

import mlx.core as mx
import mlx.nn as nn


class Hadamard:
    """Q = diag(sign) @ blockdiag(H / sqrt(n)); compute A @ Q in FP32."""
    def __init__(self, width, seed=41):
        self.size = 2048 if width == 2048 else 128
        if width % self.size:
            raise ValueError("residual width must be divisible by 128")
        rng = Random(seed)
        self.sign = mx.array([1. if rng.getrandbits(1) else -1. for _ in range(width)])
        self.info = dict(width=width, block=self.size, seed=seed, kappa=1)

    def __call__(self, w, gain=None):
        x = w.astype(mx.float32)
        if gain is not None:
            x = x * gain.astype(mx.float32)
        x = (x*self.sign).reshape(-1, self.size)
        return mx.hadamard_transform(x, scale=self.size**-.5).reshape(w.shape)

    def block(self, b):
        a, m = b.self_attn, b.mlp
        for norm, consumers in (
            (b.input_layernorm, (a.q_proj, a.k_proj, a.v_proj)),
            (b.post_attention_layernorm, (m.gate_proj, m.up_proj)),
        ):
            for l in consumers:
                l.weight = self(l.weight, norm.weight).astype(l.weight.dtype)
                mx.eval(l.weight)
            norm.weight = mx.ones_like(norm.weight)
        for out in (a.o_proj, m.down_proj):
            out.weight = self(out.weight.T).T.astype(out.weight.dtype)
            if 'bias' in out:
                out.bias = self(out.bias).astype(out.bias.dtype)
            mx.eval(out.parameters())
        mx.eval(b.parameters())

    def endpoints(self, net):
        """Untie before changing E. Work in tiles to avoid a whole FP32 vocabulary."""
        emb, norm = net.model.embed_tokens, net.model.norm
        tied = net.config.get('tie_word_embeddings', False)
        if tied:
            head = nn.Linear(net.config['hidden_size'], net.config['vocab_size'], bias=False)
            head.weight = emb.weight
            net.lm_head = head
            object.__setattr__(net, 'config', dict(net.config, tie_word_embeddings=False))
        for layer, gain in ((net.lm_head, norm.weight), (emb, None)):
            pieces = []
            for start in range(0, layer.weight.shape[0], 4096):
                z = self(layer.weight[start:start+4096], gain).astype(layer.weight.dtype)
                mx.eval(z)
                pieces.append(z)
            layer.weight = mx.concatenate(pieces, 0)
            mx.eval(layer.weight)
            del pieces
        norm.weight = mx.ones_like(norm.weight)
        mx.eval(norm.weight)
        self.info.update(untied=bool(tied), final_norm_absorbed=True)


def rotate_dense(net):
    q = Hadamard(net.config['hidden_size'])
    for layer in net.model.layers:
        q.block(layer)
    q.endpoints(net)
    return q.info
