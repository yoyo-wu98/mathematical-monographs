"""MXFP4 numerical unit tests. Run rotation_audit.py separately on both checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn

from bw_mlx.cli import parser
from bw_mlx.model import cleanup, memory_policy, Model
from bw_mlx.mxfp4 import optimize_mxfp4_blocks, block_cost, metrics, MX
from bw_mlx.precond import convert, save_quantized, load_quantized
from bw_mlx.rotation import Hadamard, rotate_dense

memory_policy()


def tiny(tied=True):
    c = dict(hidden_size=128, intermediate_size=256, vocab_size=256,
             num_attention_heads=4, num_key_value_heads=2,
             num_hidden_layers=2, rms_norm_eps=1e-6,
             model_type='llama', hidden_act='silu', tie_word_embeddings=tied,
             attention_bias=True, mlp_bias=True)
    net = Model(c)
    for b in net.model.layers:
        for l in (b.self_attn.o_proj,b.mlp.down_proj):
            l.bias = mx.random.normal(l.bias.shape)*.02
        for n in (b.input_layernorm,b.post_attention_layernorm):
            n.weight = mx.linspace(.25,1.5,128)
    net.model.norm.weight = mx.linspace(.5,2.,128)
    return net


class MXFP4(unittest.TestCase):
    def setUp(self):
        mx.random.seed(123)

    def tearDown(self):
        cleanup()

    def test_native_exponent_cliff(self):
        peaks = [6.,6.05,8.48,8.49]
        w = mx.array([[v]+[0.]*31 for v in peaks])
        self.assertEqual(mx.quantize(w,**MX)[1].flatten().tolist(),[127,127,127,128])

    def test_weighted_exponents_and_layout(self):
        # First outlier is invisible to calibration. Ensure both negative
        # offsets are reachable; guard against inadvertent unsigned wrap.
        w = mx.array([[6.]+[v]*31 for v in (.25,-.125,.5)]+[[0.]*32])
        x = mx.array([[0.]+[1.]*31])
        q,s,a = optimize_mxfp4_blocks(w,x,False)
        self.assertEqual(s[:3,0].tolist(),[126,125,127])
        self.assertEqual(q.dtype,mx.uint32)
        self.assertEqual(s.dtype,mx.uint8)
        y = mx.dequantize(q,s,dtype=mx.float32,**MX)
        self.assertTrue(mx.array_equal(w[:,1:],y[:,1:]).item())
        self.assertEqual(a['steps']['-2'],1)
        self.assertEqual(a['steps']['-1'],1)
        self.assertEqual(a['blocks'],4)

    def test_diagonal_bruteforce(self):
        # Exhaustive independent E2M1 magnitude reference, mixed signs/energies.
        w = mx.random.normal((41,96)).astype(mx.bfloat16)
        x = mx.random.normal((55,96))*mx.linspace(.001,5,96)
        q,s,_ = optimize_mxfp4_blocks(w,x,False)
        a = mx.mean(x*x,axis=0)
        ref = mx.quantize(w,**MX)
        def loss(y):
            return ((w.astype(mx.float32)-y)**2*a).reshape(41,3,32).sum(-1)
        best = loss(mx.dequantize(*ref,dtype=mx.float32,**MX))
        for step in (-1,-2,1):
            scale = mx.power(2., ref[1].astype(mx.float32)-127+step)
            scale = mx.repeat(scale,32,axis=1)
            mag = mx.abs(w.astype(mx.float32))
            err = mx.min(mx.stack([mx.abs(mag-v*scale) for v in
                                   (0.,.5,1.,1.5,2.,3.,4.,6.)]),axis=0)
            trial = (err**2*a).reshape(41,3,32).sum(-1)
            best = mx.minimum(best,trial)
        got = loss(mx.dequantize(q,s,dtype=mx.float32,**MX))
        self.assertTrue(mx.allclose(best,got,rtol=2e-5,atol=1e-6).item())

    def test_feedback_guard(self):
        w = mx.random.normal((67,128)).astype(mx.bfloat16)
        x = mx.random.normal((64,128))
        h = metrics(x,True)[1]
        q,s,r = optimize_mxfp4_blocks(w,x,True)
        score = block_cost(w,q,s,h)
        self.assertGreater(r['feedback_wins'],0)
        for a,b in (mx.quantize(w,**MX),optimize_mxfp4_blocks(w,x,False)[:2]):
            self.assertTrue(mx.all(score <= block_cost(w,a,b,h)+1e-6).item())

    def test_orthogonality(self):
        for n in (896,2048):
            q = Hadamard(n)(mx.eye(n))
            self.assertLess(mx.max(mx.abs(q.T@q-mx.eye(n))).item(),2e-5)

    def test_absorption_fp32_including_output_bias(self):
        with mx.stream(mx.cpu):
            for tied in (True,False):
                net = tiny(tied)
                ids = mx.array([[3,5,7,9,10]])
                ref = net(ids)
                mx.eval(ref)
                rotate_dense(net)
                self.assertFalse(net.config['tie_word_embeddings'])
                self.assertLess(mx.max(mx.abs(ref-net(ids))).item(),2e-5)

    def test_cli_and_export(self):
        cal = [[1,2,3,7],[2,4,8,11]]
        for method in ('bw_mxfp4_opt','mxfp4_rot','mxfp4_e8m0','mxfp4_e8m0_clip','sq_cap4'):
            args = parser().parse_args(['quantize','--model','src','--out','q','--method',method])
            self.assertEqual(args.method,method)
            net = tiny()
            net.set_dtype(mx.bfloat16)
            cfg = dict(net.config)
            meta = convert(net,cal,method)
            self.assertEqual(len(meta['conditions']),2)
            self.assertLessEqual(max(max(z.values()) for z in meta['conditions']),4.)
            if method == 'bw_mxfp4_opt':
                self.assertEqual(meta['rotation']['kappa'],1)
                self.assertEqual(len(meta['blocks']),15)
                self.assertIsInstance(net.lm_head,nn.QuantizedLinear)
            with tempfile.TemporaryDirectory(dir='.work') as d:
                p = Path(d)
                (p/'config.json').write_text(json.dumps(cfg))
                (p/'tokenizer.json').write_text('{}')
                save_quantized(net,p,p/'export',meta)
                ref = net(mx.array(cal))
                mx.eval(ref)
                del net
                cleanup()
                net = load_quantized(p/'export')
                self.assertTrue(mx.array_equal(ref,net(mx.array(cal))).item())
                del net
