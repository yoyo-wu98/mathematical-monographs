"""Offline local integration tests. Run via unittest discover from the project root."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn

from bw_mlx.tokenizer import Tokenizer
from bw_mlx.model import GROUP, KVCache, cleanup, flat, generate_stream, load_model, memory_policy
from bw_mlx.precond import apply_site, convert, load_quantized, save_quantized, sites
from bw_mlx.data import corpus
from cases import CACHE, ROOT, SMALL, BIG, LLAMA, PROMPTS, PARITY_TEXT
from parity import parity

memory_policy()


def maximum(a,b):
    return mx.max(mx.abs(a.astype(mx.float32)-b.astype(mx.float32))).item()


class OfflineIntegration(unittest.TestCase):
    def tearDown(self):
        cleanup()

    def test_01_tokenizer_and_cpu_logits(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.work') as d:
            type(self).errors=parity(d)
        self.assertLess(self.errors['fp32_fast'],1e-2)
        self.assertLess(self.errors['fp32_cpu'],1e-2)

    def test_02_strict_bf16_native(self):
        if not hasattr(self,'errors'):
            with tempfile.TemporaryDirectory(dir=ROOT/'.work') as d:
                type(self).errors=parity(d)
        self.assertLess(self.errors['bf16_cpu'],1e-2, 'stock Transformers vs default MLX CPU, all logits')

    def test_03_disjoint(self):
        cal,ev,m=corpus(Tokenizer(SMALL),CACHE)
        self.assertEqual(len(cal),2)
        self.assertEqual(m['targets_per_domain'],2040)
        self.assertEqual(m['shared_cal_test_16grams'],0)
        self.assertEqual(len(ev['python']),8)
        self.assertNotIn(m['python_train'][0],{r[0] for r in m['python_test']})

    def test_04_fold_each_site(self):
        net=load_model(SMALL)
        ids=mx.array([Tokenizer(SMALL).encode(PARITY_TEXT)])
        b=net.model.layers[0]
        x=net.model.embed_tokens(ids)
        y=b(x)
        mx.eval(y)
        for key,(source,_) in sites(b).items():
            s=mx.power(2.,(mx.arange(source.weight.shape[0])%5-2).astype(mx.float32))
            apply_site(b,key,s)
            diff=maximum(y,b(x))
            print('site',key,'BF16 max |block delta|',diff)
            self.assertLess(diff,5e-2)
            apply_site(b,key,1/s)

    def test_05_dry_fold_logits(self):
        t=Tokenizer(SMALL)
        cal,_,_=corpus(t,CACHE)
        ids=mx.array([t.encode(PARITY_TEXT)])
        for mode in GROUP:
            net=load_model(SMALL)
            ref=net(ids)
            mx.eval(ref)
            meta=convert(net,cal,'bw_fold',mode,pack=False)
            diff=maximum(ref,net(ids))
            print(mode,'before packing or clipping: BF16 max |logit delta|',diff)
            self.assertLess(diff,5e-2)
            self.assertTrue(any(z['choice'] and not z['reverted_pair'] for b in meta['search'] for z in b.values()))
            del net
            cleanup()

    def test_06_packed_roundtrip(self):
        t=Tokenizer(SMALL)
        cal,_,_=corpus(t,CACHE)
        ids=mx.array([t.encode(PARITY_TEXT)])
        for mode in GROUP:
            with tempfile.TemporaryDirectory(dir=ROOT/'.work') as d:
                net=load_model(SMALL)
                meta=convert(net,cal,'bw_fold',mode)
                self.assertEqual(len(meta['search']),24)
                for b in meta['search']:
                    for z in b.values():
                        self.assertLessEqual(z['mse'],z['identity_mse'])
                self.assertIsInstance(net.model.layers[0].self_attn.q_proj,nn.QuantizedLinear)
                self.assertEqual(net.model.embed_tokens.weight.dtype,mx.uint32)
                out=Path(d)/'q'
                save_quantized(net,SMALL,out,meta)
                ref=net(ids)
                mx.eval(ref)
                del net
                cleanup()
                net=load_quantized(out)
                err=maximum(ref,net(ids))
                print('roundtrip',mode,meta['model_bytes'],err)
                self.assertEqual(err,0)
                self.assertEqual(Tokenizer(out).encode(PARITY_TEXT),ids[0].tolist())
                del net
                cleanup()

    def test_07_cache_and_sampling(self):
        net=load_model(SMALL)
        ids=Tokenizer(SMALL).encode(PARITY_TEXT)
        cache=[KVCache() for b in net.model.layers]
        mx.eval(net(mx.array([ids[:-1]]),cache,last=True))
        a=net(mx.array([ids[-1:]]),cache,last=True)
        b=net(mx.array([ids]),last=True)
        print('cache BF16 difference',maximum(a,b))
        self.assertEqual(a.argmax(-1).item(),b.argmax(-1).item())
        self.assertLess(maximum(a,b),1.)
        s={}
        out=list(generate_stream(net,ids,4,.8,.9,stats=s))
        self.assertEqual(len(out),4)
        self.assertGreater(s['decode_tok_s'],0)
        cache=KVCache()
        z=mx.ones((1,2,127,4))
        cache.update(z,z)
        k,v=cache.update(2*z[:,:,:2],3*z[:,:,:2])
        self.assertEqual(k.shape[2],129)
        self.assertEqual(v[0,0,-1,0].item(),3.)

    def test_08_llama(self):
        net=load_model(LLAMA)
        tok=Tokenizer(LLAMA)
        ids=tok.encode(PARITY_TEXT,add_special_tokens=True)
        self.assertEqual(ids[0],128000)
        out=list(generate_stream(net,ids,6))
        print('Llama 3.2 3B BF16:',tok.decode(out))
        self.assertEqual(len(out),6)
        self.assertNotIn('bias',net.model.layers[0].self_attn.v_proj)

    def test_09_cli(self):
        def run(*args,stdin=''):
            r=subprocess.run([sys.executable,'-m','bw_mlx',*map(str,args)],
                             text=True,input=stdin,capture_output=True,cwd=ROOT)
            print(r.stdout[:280],r.stderr[:400])
            self.assertEqual(r.returncode,0,r.stderr)
            return r.stdout+r.stderr
        for cmd in ('generate','chat','quantize','benchmark'):
            self.assertIn('--model',run(cmd,'--help'))
        with tempfile.TemporaryDirectory(dir=ROOT/'.work') as d:
            dest=Path(d)/'q'
            run('quantize','--model',SMALL,'--method','mlx_default','--mode','affine','--out',dest)
            self.assertIn('tok/s',run('generate','--model',dest,'--prompt','Hello','--max-tokens',4))
            self.assertIn('Metal',run('chat','--model',dest,'--max-tokens',4,stdin='Hi\n/reset\n/quit\n'))


if __name__=='__main__':
    unittest.main(verbosity=2)
