"""NVFP4 FP8 E4M3 numerical unit tests."""
import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx

from bw_mlx.cli import parser
from bw_mlx.model import cleanup, memory_policy, Model
from bw_mlx.nvfp4 import (
    NV, block_cost, decode_e4m3, lift_nvfp4, metrics, optimize_nvfp4_blocks,
)
from bw_mlx.precond import convert, save_quantized, load_quantized

memory_policy()


def tiny(tied=True):
    c = dict(hidden_size=128, intermediate_size=256, vocab_size=256,
             num_attention_heads=4, num_key_value_heads=2,
             num_hidden_layers=2, rms_norm_eps=1e-6,
             model_type='llama', hidden_act='silu', tie_word_embeddings=tied,
             attention_bias=True, mlp_bias=True)
    net = Model(c)
    for b in net.model.layers:
        for l in (b.self_attn.o_proj, b.mlp.down_proj):
            l.bias = mx.random.normal(l.bias.shape) * .02
        for n in (b.input_layernorm, b.post_attention_layernorm):
            n.weight = mx.linspace(.25, 1.5, 128)
    net.model.norm.weight = mx.linspace(.5, 2., 128)
    return net


class NVFP4(unittest.TestCase):
    def setUp(self):
        mx.random.seed(123)

    def tearDown(self):
        cleanup()

    def test_e4m3_lut_exact_all_256(self):
        q_one = mx.full((256, 2), 0x22222222, dtype=mx.uint32)
        s_all = mx.arange(256, dtype=mx.uint8).reshape(256, 1)
        dq = mx.dequantize(q_one, s_all, dtype=mx.float32, **NV)[:, 0]
        mx.eval(dq)
        for u, val in enumerate(dq.tolist()):
            self.assertEqual(val, decode_e4m3(u), f'mismatch at byte {u}')

    def test_native_zero_underflow_and_rescue(self):
        # Peak 0.004 is below MLX nvfp4 u=1 rounding boundary (~0.00586) -> native scale==0.
        w = mx.array([[0.004] * 16, [0.0] * 16], dtype=mx.bfloat16)
        q0, s0 = mx.quantize(w, **NV)
        self.assertEqual(s0.flatten().tolist(), [0, 0])
        x = mx.ones((4, 16), dtype=mx.float32)
        q, s, rep = optimize_nvfp4_blocks(w, x, feedback=False)
        self.assertEqual(s.flatten().tolist(), [1, 0])
        self.assertEqual(rep['native_zero'], 2)
        self.assertEqual(rep['rescued_from_zero'], 1)
        self.assertEqual(rep['blocks'], 2)
        y = mx.dequantize(q, s, dtype=mx.float32, **NV)
        self.assertLess(
            mx.sum((w[0].astype(mx.float32) - y[0]) ** 2).item(),
            mx.sum(w[0].astype(mx.float32) ** 2).item(),
        )

    def test_diagonal_bruteforce_16(self):
        # Verify half-warp reductions across two 16-weight blocks per 32-lane SIMD group.
        w = (mx.random.normal((37, 96)) * 0.04).astype(mx.bfloat16)
        x = mx.random.normal((48, 96)) * mx.linspace(.01, 4.0, 96)
        q, s, rep = optimize_nvfp4_blocks(w, x, feedback=False, down_steps=8, up_steps=2)
        self.assertEqual(rep['unchanged'] + rep['shifted_up'] + rep['shifted_down'], rep['blocks'])
        a = mx.mean(x * x, axis=0)
        ref = mx.quantize(w, **NV)
        def loss(y):
            return ((w.astype(mx.float32) - y) ** 2 * a).reshape(37, 6, 16).sum(-1)
        best = loss(mx.dequantize(*ref, dtype=mx.float32, **NV))
        mag = mx.abs(w.astype(mx.float32))
        e2m1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)
        ref_u = ref[1].astype(mx.int32)
        lut = mx.array([decode_e4m3(u) for u in range(128)], dtype=mx.float32)
        for step in (-8, -7, -6, -5, -4, -3, -2, -1, 1, 2):
            cand = mx.clip(ref_u + step, 0, 127)
            scale = mx.repeat(lut[cand], 16, axis=1)
            err = mx.min(mx.stack([mx.abs(mag - v * scale) for v in e2m1]), axis=0)
            trial = (err ** 2 * a).reshape(37, 6, 16).sum(-1)
            best = mx.minimum(best, trial)
        # Also explicit zero candidate
        best = mx.minimum(best, ((mag ** 2) * a).reshape(37, 6, 16).sum(-1))
        got = loss(mx.dequantize(q, s, dtype=mx.float32, **NV))
        self.assertTrue(mx.allclose(best, got, rtol=2e-5, atol=1e-7).item())

    def test_feedback_guard_16(self):
        w = (mx.random.normal((53, 128)) * 0.05).astype(mx.bfloat16)
        x = mx.random.normal((64, 128))
        h = metrics(x, True)[1]
        q, s, r = optimize_nvfp4_blocks(w, x, feedback=True)
        score = block_cost(w, q, s, h)
        self.assertGreater(r['feedback_wins'], 0)
        for qa, sa in (mx.quantize(w, **NV), optimize_nvfp4_blocks(w, x, False)[:2]):
            self.assertTrue(mx.all(score <= block_cost(w, qa, sa, h) + 1e-6).item())

    def test_lift_exact_bf16_equivalence(self):
        net = tiny()
        net.set_dtype(mx.bfloat16)
        ids = mx.array([[3, 5, 7, 9, 11]])
        ref = net(ids)
        mx.eval(ref)
        exps = lift_nvfp4(net)
        self.assertEqual(len(exps), 2)
        got = net(ids)
        mx.eval(got)
        self.assertEqual(mx.max(mx.abs(ref - got)).item(), 0.0)

    def test_cli_export_and_mode_guard(self):
        cal = [[1, 2, 3, 7], [2, 4, 8, 11]]
        net_bad = tiny()
        with self.assertRaises(ValueError):
            convert(net_bad, cal, 'nvfp4_e4m3_clip', mode='mxfp4')
        for method in ('nvfp4_e4m3_clip', 'nvfp4_e4m3', 'nvfp4_lift', 'nvfp4_lift_e4m3_clip'):
            args = parser().parse_args(['quantize', '--model', 'src', '--out', 'q', '--method', method])
            self.assertEqual(args.method, method)
            net = tiny()
            net.set_dtype(mx.bfloat16)
            cfg = dict(net.config)
            meta = convert(net, [] if method == 'nvfp4_lift' else cal, method, mode='nvfp4')
            self.assertEqual(meta['mode'], 'nvfp4')
            self.assertEqual(max(max(z.values()) for z in meta['conditions']), 1.0)
            with tempfile.TemporaryDirectory(dir='.work') as d:
                p = Path(d)
                (p / 'config.json').write_text(json.dumps(cfg))
                (p / 'tokenizer.json').write_text('{}')
                save_quantized(net, p, p / 'export', meta)
                ref = net(mx.array(cal))
                mx.eval(ref)
                del net
                cleanup()
                net = load_quantized(p / 'export')
                self.assertTrue(mx.array_equal(ref, net(mx.array(cal))).item())
                del net
