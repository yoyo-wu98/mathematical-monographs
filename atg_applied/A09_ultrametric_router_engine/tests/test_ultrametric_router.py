"""Run with python -m unittest discover -s tests. CPU only."""
import itertools
import math
import unittest

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE / "verify_a09.py").exists():
    # A flat export has no package directory. Exercise the archived wheel.
    sys.path.insert(0, str(next(HERE.glob("ultrametric_router-0.4.0-*.whl"))))
    sys.path.insert(0, str(HERE))
else:
    sys.path.insert(0, str(HERE.parent / "code"))
    if (HERE.parent / "ultrametric_router").is_dir():
        sys.path.insert(0, str(HERE.parent))

import numpy as np
import torch
from ultrametric_router import UltrametricMoERouter, UltrametricPrefixAttention, guarded_gain
from ultrametric_router.geometry import (balanced_offsets, choose_cut, conductance,
                                        minimax_coefficients, minimax_counts, profile)
from ultrametric_router.prefix_attention import softmax, StratifiedAttention, winners
from bench_lm import Block, METHODS, BIAS, MATCHED


class Geometry(unittest.TestCase):
    def test_pool(self):
        self.assertEqual(profile([5, 1, 3, 2])["knots"], [1, 4])

    def test_clock(self):
        s = profile([2, 0.5])
        self.assertAlmostEqual(s["theta"][0], math.sqrt(math.log(2)))

    def test_suffix(self):
        s = profile([0.01, 5.0])
        self.assertGreater(s["S"][1], 0.6)
        self.assertAlmostEqual(s["R"][1], 0)

    def test_zero(self):
        self.assertAlmostEqual(profile([0]*5)["R"][-1], math.log(32))

    def test_zero_beta(self):
        self.assertAlmostEqual(profile([1,2], 0)["S"][-1], math.log(4))

    def test_bad_variance(self):
        for x in (-1.0, math.nan, math.inf):
            self.assertRaises(ValueError, profile, [x])

    def test_fallback(self):
        self.assertEqual(choose_cut(profile([1]*10)), 5)

    def test_split(self):
        ids = balanced_offsets(6)
        self.assertEqual(sorted(ids), list(range(64)))
        for k in range(1, 65):
            for width in (2, 4, 8, 16, 32):
                counts = np.bincount(np.array(ids[:k])//width, minlength=64//width)
                self.assertLessEqual(int(np.ptp(counts)), 1)

    def test_resistance(self):
        self.assertAlmostEqual(conductance((2, 1))[2], 1/2.5)

    def test_concavity(self):
        self.assertTrue(np.all(np.diff(conductance((2, 1, 3, 2)), n=2) <= 1e-14))

    def test_invalid_budget(self):
        self.assertRaises(ValueError, minimax_counts, [1], 3, (1,1))

    def test_invalid_mass(self):
        self.assertRaises(ValueError, minimax_counts, [0.5,0.2], 1, (1,1))

    def test_empty(self):
        self.assertEqual(minimax_counts([0.6,0.4], 0, (1,2)), [0,0])

    def test_exact_minimax(self):
        # Independent exhaustive Gaussian projection; no conductance in oracle.
        v = (1.3, 0.2, 1.7)
        x = np.arange(8)
        cov = sum(a * np.equal.outer(x//m, x//m) for a,m in zip(v,(4,2,1)))
        masses = [0.72,0.28]
        w = np.repeat(masses,4) / 4
        b = cov @ w
        for k in range(1,9):
            counts = minimax_counts(masses,k,v)
            ids = [4*i+a for i,j in enumerate(counts) for a in balanced_offsets(2)[:j]]
            coef = minimax_coefficients(masses,counts,v)
            def score(sel):
                sub = cov[np.ix_(sel,sel)]
                z = b[list(sel)]
                return z @ np.linalg.solve(sub,z)
            best = max(score(s) for s in itertools.combinations(range(8),k))
            self.assertAlmostEqual(score(ids), best)
            np.testing.assert_allclose(cov[np.ix_(ids,ids)] @ coef,b[ids])


class Attention(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(4)
        self.x, self.q, self.v = r.normal(size=(64,7)), r.normal(size=7), r.normal(size=(64,5))
        self.tree = UltrametricPrefixAttention(self.x)

    def test_scatter(self):
        s = self.x @ self.q / math.sqrt(7)
        self.assertAlmostEqual(sum(self.tree.clock(self.q)["variance"]), s.var())

    def test_centroid(self):
        np.testing.assert_allclose(self.tree.centroids[0][0], self.x.mean(0))

    def test_snapshot(self):
        self.x.fill(0)
        self.assertNotEqual(self.tree.keys.std(), 0)

    def test_full(self):
        for order in ("prefix","median"):
            tree = UltrametricPrefixAttention(self.x, order=order)
            np.testing.assert_allclose(tree(self.q,self.v,64),softmax(self.x@self.q/math.sqrt(7))@self.v)

    def test_every_budget(self):
        for k in range(1,65):
            p = self.tree.plan(self.q,k)
            self.assertEqual(len(set(p["indices"])),k)
            self.assertEqual(sum(p["counts"]),k)

    def test_tensor_grad(self):
        v = torch.tensor(self.v, requires_grad=True)
        z = self.tree(torch.tensor(self.q),v,9)
        z.sum().backward()
        self.assertEqual(int((v.grad.abs().sum(1)>0).sum()),9)

    def test_constant(self):
        np.testing.assert_allclose(self.tree(self.q,self.v*0+3,4),3)

    def test_proxy(self):
        z,p = self.tree(self.q,self.v,13,estimator="minimax",return_plan=True)
        np.testing.assert_allclose(z,p["weights"]@self.v[p["indices"]])

    def test_correction(self):
        _,p = self.tree(self.q,self.v,17,return_plan=True)
        self.assertAlmostEqual(np.exp(p["correction"]).sum(),
                               sum(j>0 for j in p["counts"])*(64 >> p["cut"]))

    def test_bad_n(self):
        self.assertRaises(ValueError,UltrametricPrefixAttention,self.x[:-1])

    def test_bad_k(self):
        self.assertRaises(ValueError,self.tree.plan,self.q,0)

    def test_bad_q(self):
        self.assertRaises(ValueError,self.tree.plan,self.q*math.nan,1)

    def test_bad_values(self):
        self.assertRaises(ValueError,self.tree,self.q,self.v[:-1],3)

    def test_bad_cut(self):
        self.assertRaises(ValueError,self.tree.plan,self.q,1,cut=6)


class Router(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(9)
        self.m = UltrametricMoERouter(12)
        self.x = torch.randn(2,7,12)

    def test_guard(self):
        for c,a in itertools.product((0.1,1,20),repeat=2):
            g = guarded_gain(c,a)
            self.assertLess(g*a,1)
            self.assertLess(g*c,math.sqrt(2*math.log(2)))

    def test_gain_input(self):
        self.assertRaises(ValueError, guarded_gain,0,1)
        self.assertRaises(ValueError, guarded_gain,1,1,margin=1)

    def test_bad_experts(self):
        self.assertRaises(ValueError,UltrametricMoERouter,12,6)

    def test_haar(self):
        b = self.m.basis
        torch.testing.assert_close(b @ b.T,torch.eye(7))
        torch.testing.assert_close(b.sum(1),torch.zeros(7))

    def test_normalized(self):
        torch.testing.assert_close(self.m.log_probs(self.x).exp().sum(-1),torch.ones(2,7))

    def test_weights(self):
        ids,w = self.m(self.x)
        self.assertEqual(ids.shape,(2,7,2))
        torch.testing.assert_close(w.sum(-1),torch.ones(2,7))
        self.assertTrue((ids[...,0]!=ids[...,1]).all())

    def test_global(self):
        prob = self.m.log_probs(self.x).exp()
        ids,w = self.m(self.x)
        selected = prob.gather(-1,ids)
        torch.testing.assert_close(selected,prob.topk(2).values)
        torch.testing.assert_close(selected/selected.sum(-1,keepdim=True),w)

    def test_grad(self):
        self.m(self.x)[1][...,0].sum().backward()
        self.assertTrue(self.m.proj.weight.grad.norm().item()>0)

    def test_cap(self):
        self.assertLessEqual(float(self.m.contrasts(torch.tensor([1e6])).abs().max()),0.720001)

    def test_symmetric(self):
        p = self.m.log_probs(self.x*0).exp()
        torch.testing.assert_close(p,torch.full_like(p,1/8))

    def test_identical_tokens_can_collapse(self):
        ids,_ = self.m(self.x[0,:1].expand(50,-1))
        self.assertEqual(ids.unique().numel(),2)

    def test_control(self):
        self.assertGreater(UltrametricMoERouter(12,guarded=False).gamma,self.m.gamma)


class EndToEnd(unittest.TestCase):
    def test_partial_ratio_original_ids(self):
        rng = np.random.default_rng(712)
        x, v, q = rng.normal(size=(64,7)), rng.normal(size=(64,3)), rng.normal(size=7)*2
        for order in ("median","prefix"):
            a = UltrametricPrefixAttention(x, order=order)
            z, p = a(q,v,19,cut=3,return_plan=True)
            c = p["counts"]
            self.assertGreater(len(set(j for j in c if j)),1)
            ids = [a.ids[8*g+i] for g,j in enumerate(c) for i in (0,4,2,6,1,5,3,7)[:j]]
            np.testing.assert_array_equal(ids,p["indices"])
            w = np.exp(x[ids]@q/math.sqrt(7))*np.repeat([8/j if j else 0 for j in c],c)
            np.testing.assert_allclose(z, w @ v[ids]/w.sum(), rtol=1e-12,atol=1e-13)

    def test_two_leaf_and_path_sign(self):
        for e in (2,4,8):
            m = UltrametricMoERouter(e,e).double()
            with torch.no_grad():
                m.proj.weight.copy_(torch.eye(e,dtype=torch.double))
            x = torch.arange(e,0,-1,dtype=torch.double)/3
            expected = []
            for i in range(e):
                score = 1
                for width in [e >> j for j in range(e.bit_length()-1)]:
                    start = i//width*width
                    left,right = x[start:start+width].chunk(2)
                    b = float(left.sum()-right.sum())/math.sqrt(width)
                    a = 0
                    for _ in range(3):
                        a = .72*math.tanh(b + 1.25*math.tanh(a))
                    sign = 1 if i%width < width//2 else -1
                    score /= 1+math.exp(-2*sign*a)
                expected.append(score)
            np.testing.assert_allclose(m.log_probs(x).exp().detach(),expected,rtol=2e-7)
            if e==2:
                self.assertEqual(m(x)[0].tolist(),[0,1])

    def test_stable(self):
        self.assertEqual(minimax_counts([1-1e-10,1e-10],2,(1,1e-16)),[2,0])
        self.assertEqual(minimax_counts([.5,.5],6,(1e16,1,1)),[3,3])
        self.assertRaises(ValueError,conductance,(1,1e-320))
        self.assertRaises(ValueError,UltrametricPrefixAttention,np.ones((4,1)),
                          value_variances=(1,1e-320))
        a = UltrametricPrefixAttention(np.zeros((8,1)),value_variances=(1e16,1,1))
        self.assertEqual(a.plan([0],6,cut=1)["counts"],[3,3])

    def test_tie_order(self):
        for k in range(1,33):
            a = np.tile([4.,2.,2.,1.],(8,1))
            expected = np.sort(np.argsort(-a.ravel(),kind="stable")[:k])
            np.testing.assert_array_equal(winners(a,k),expected)

    def test_fixed_has_no_profile(self):
        a = UltrametricPrefixAttention(np.ones((16,2)))
        a.clock = lambda q: self.fail("fixed read projected scatter")
        p = a.plan([2,1],6,cut=2)
        self.assertIsNone(p["profile"])

    def test_calibration_boundary_and_exact(self):
        r = np.random.default_rng(71)
        x,v,q = r.normal(size=(512,8)),r.normal(size=(512,4)),r.normal(size=8)
        a = StratifiedAttention(x,v,16,detect=True)
        z, ok = a(q,16,return_route=True)
        self.assertFalse(ok)
        np.testing.assert_array_equal(z,softmax(x@(q/math.sqrt(8)))@v)
        x = np.repeat(x[:16],32,0)
        a = StratifiedAttention(x,v,16,detect=True)
        self.assertFalse(a(q,16,return_route=True)[1])
        v = np.repeat(v[:16],32,0)
        a = StratifiedAttention(x,v,16,detect=True)
        self.assertTrue(a(q,16,return_route=True)[1])
        np.testing.assert_array_equal(a(q,16,exact=True),softmax(x@(q/math.sqrt(8)))@v)
        b = StratifiedAttention(x,v,[np.arange(11),np.arange(11,512)])
        np.testing.assert_allclose(b(q,512),softmax(x@(q/math.sqrt(8)))@v)

    def test_outlier_veto(self):
        rng = np.random.default_rng(181)
        x = np.repeat(rng.normal(size=(64,32)),64,axis=0)
        v = x.copy()
        x[7] += 3
        a = StratifiedAttention(x,v,64,detect=True,residual_limit=.5)
        q = np.ones(32)
        z, ok = a(q,410,return_route=True)
        self.assertGreater(a.max_residual,.5)
        self.assertFalse(ok)
        np.testing.assert_array_equal(z,a(q,410,exact=True))

    def test_bias_rank_only(self):
        m = UltrametricMoERouter(6)
        a = torch.randn(12,6)
        b = torch.tensor([100.,50.,0,0,0,0,0,0],requires_grad=True)
        ids,w = m(a,bias=b)
        self.assertTrue((ids==torch.tensor([0,1])).all())
        torch.testing.assert_close(w,m.log_probs(a)[:,:2].softmax(1))
        w[:,0].sum().backward()
        self.assertIsNone(b.grad)

    def test_sparse_dense_outputs_and_expert_gradients(self):
        import copy
        for method in dict.fromkeys(METHODS+MATCHED):
            torch.random.default_generator.manual_seed(210)
            m = Block(method).double().eval()
            if method in BIAS:
                m.balance.copy_(torch.linspace(.2,-.2,8))
            ref = copy.deepcopy(m)
            a = torch.randn(2,9,48,dtype=torch.double,requires_grad=True)
            x = a.detach().clone().requires_grad_()
            calls = []
            for net in m.experts:
                net.register_forward_hook(lambda module,args,y:calls.append(len(y)))
            y,counts,_ = m(a)
            self.assertEqual(sum(calls),36)
            self.assertEqual(calls,counts.tolist())
            q,k,v = ref.qkv(ref.n1(x)).view(2,9,3,4,12).permute(2,0,3,1,4)
            s = q@k.transpose(-1,-2)/math.sqrt(12)
            att = s.masked_fill(torch.ones(9,9,dtype=torch.bool).triu(1),-math.inf).softmax(-1)@v
            residual = x+ref.out(att.transpose(1,2).reshape_as(x))
            u = ref.n2(residual).flatten(0,1)
            score = ref.router.log_probs(u) if ref.tree else ref.router(u)
            ids = (score.detach()+ref.balance).topk(2).indices
            sparse = torch.zeros_like(score).scatter(1,ids,score.gather(1,ids).softmax(1))
            z = sum(expert(u)*sparse[:,i:i+1] for i,expert in enumerate(ref.experts))
            truth = residual+z.reshape_as(x)
            torch.testing.assert_close(y,truth)
            y.square().sum().backward()
            truth.square().sum().backward()
            torch.testing.assert_close(a.grad,x.grad)
            for (name,p),(_,r) in zip(m.named_parameters(),ref.named_parameters()):
                self.assertIsNotNone(p.grad,name)
                torch.testing.assert_close(p.grad,r.grad,atol=1e-10,rtol=1e-9)
            torch.testing.assert_close(m.balance,ref.balance)

    def test_sign_update_freeze_and_causality(self):
        for method in BIAS:
            m = Block(method,0)
            x = torch.randn(2,8,48)
            _,counts,_ = m(x)
            b = m.eta*(4-counts).sign()
            torch.testing.assert_close(m.balance,b-b.mean())
            m.eval()
            a = m(x)[0]
            x[:,5:] *= -4
            torch.testing.assert_close(m(x)[0][:,:5],a[:,:5],atol=2e-6,rtol=1e-5)
            torch.testing.assert_close(m.balance,b-b.mean())


class MatchedControls(unittest.TestCase):
    def test_constant_and_ulp_fallback(self):
        for n in (64,512,4096):
            group = np.repeat(np.arange(8.),n//8)[:,None]
            sign = np.where(group < 4,1.,-1.)
            for src in (group,sign):
                for drift in (0.,np.spacing(.1)):
                    const = np.full((n,1),.1)
                    const[n//2:] += drift
                    for x,v in ((const,src),(src,const)):
                        a = StratifiedAttention(x,v,8,detect=True,thresholds=(.65,.8),
                                                residual_limit=.5)
                        y,used = a([1.],6,return_route=True)
                        self.assertFalse(used)
                        self.assertEqual(a.strength([1.]) if x is const else a.alignment,0.)
                        np.testing.assert_array_equal(y,a([1.],6,exact=True))

    def test_null_projection(self):
        v = np.repeat(np.arange(8.),8)[:,None]
        x = np.hstack((v,v))
        for eps in (0.,1e-14):
            q = np.array([1.,-1.+eps])
            a = StratifiedAttention(x,v,8,detect=True,thresholds=(0.,0.))
            self.assertEqual(a.strength(q),0.)
            self.assertFalse(a(q,6,return_route=True)[1])

    def test_fraction_scale_and_bounds(self):
        r = np.random.default_rng(872)
        x = r.normal(size=(512,4))
        q = r.normal(size=4)
        v = np.repeat(r.normal(size=(8,3)),64,axis=0)
        t = x@q
        k = t.reshape(8,64).mean(1).var()/t.var()
        for scale in (1e-95,1.,1e95):
            a = StratifiedAttention(scale*x,v*scale,8,detect=True)
            for score in (a.strength(q),a.alignment):
                self.assertTrue(0 <= score <= 1)
            self.assertAlmostEqual(a.strength(q),k)
            self.assertAlmostEqual(a.alignment,1.)

    def test_bool_is_not_an_integer_option(self):
        x = np.ones((8,1))
        tree = UltrametricPrefixAttention(x)
        for b in (False,True):
            self.assertRaises(ValueError,tree.plan,[1],b)
            self.assertRaises(ValueError,tree.plan,[1],1,cut=b)
            self.assertRaises(ValueError,StratifiedAttention,x,x,b)
            self.assertRaises(ValueError,StratifiedAttention(x,x,2),[1],b)
            self.assertRaises(ValueError,UltrametricMoERouter,b)
            for key in ("steps","top_k","num_experts"):
                self.assertRaises(ValueError,UltrametricMoERouter,4,**{key:b})
            self.assertRaises(ValueError,minimax_counts,[1],b,(1.,))
            self.assertRaises(ValueError,balanced_offsets,b)
            self.assertRaises(ValueError,minimax_coefficients,[1],[b],(1.,))
        self.assertRaises(ValueError,StratifiedAttention,x,x,[[False,1,2,3],[4,5,6,7]])

    def test_unselected_nan_and_inf(self):
        x = np.ones((8,1))
        a = UltrametricPrefixAttention(x)
        for bad in (math.nan,math.inf,-math.inf):
            v = x.copy()
            v[-1,0] = bad
            self.assertNotIn(7,a.plan([1],1)["indices"])
            self.assertRaises(ValueError,a,[1],v,1)
            self.assertRaises(ValueError,a,[1],torch.tensor(v,requires_grad=True),1)
            self.assertRaises(ValueError,UltrametricPrefixAttention,x,values=v)

    def test_finite_snapshot(self):
        rng = np.random.default_rng(91)
        x,v,q = rng.normal(size=(64,4)),rng.normal(size=(64,8)),rng.normal(size=4)
        a = UltrametricPrefixAttention(x,values=v,order="median")
        ref = a(q,v,13)
        v[:] = np.nan
        np.testing.assert_array_equal(a(q,None,13),ref)
        self.assertRaises(ValueError,a,q,v,13)

    def test_gain_only_has_no_floor(self):
        x = torch.tensor([120.,110.,10.,-1.,0.,0.,0.,0.],dtype=torch.double)
        for capped in (False,True):
            m = UltrametricMoERouter(8,guarded=True,capped=capped).double()
            with torch.no_grad():
                m.proj.weight.copy_(torch.eye(8,dtype=torch.double))
                p = m.log_probs(x).exp().min().item()
            self.assertAlmostEqual(m.gamma,.72)
            floor = (1+math.exp(2*m.gamma*m.cap))**-3
            if capped:
                self.assertGreaterEqual(p,floor-1e-12)
            else:
                self.assertLess(p,floor/1000)

    def test_matched_steps_and_cap(self):
        b = torch.linspace(-1.,1.,7)
        for name,steps,cap in (("onceBias",1,True),("guardBias",3,True),
                               ("linearBias",1,False),("gainBias",3,False)):
            layer = Block(name,7)
            m = layer.router
            self.assertIn(name,BIAS)
            self.assertEqual((m.steps,m.capped,m.gamma,layer.eta,m.feedback,m.cap),
                             (steps,cap,.54,.01,1.25,1.))
            x = torch.zeros_like(b)
            for i in range(steps):
                z = b+1.25*x
                a = .54*(z.tanh() if cap else z)
                x = a.tanh()
            torch.testing.assert_close(m.contrasts(b),a)
            if steps == 1:
                m.feedback = 900.
                torch.testing.assert_close(m.contrasts(b),a)

    def test_reject_duplicated_unused_trial(self):
        from metrics import calibration_ids
        rows = [[s,kind,d,.5,.5,0.,0.,q] for s in range(601,606)
                for kind in ("hier","flat","perm") for d in (5,6,7) for q in range(24)]
        calibration_ids(rows)
        rows[73] = rows[72].copy()
        with self.assertRaisesRegex(ValueError,"query ID"):
            calibration_ids(rows)
        rows[73][-1] = True
        self.assertRaises(ValueError,calibration_ids,rows)


class PrecisionHistory(unittest.TestCase):
    def setUp(self):
        from ultrametric_router.geometry import network
        self.network = network
        network.cache_clear()
        self.addCleanup(network.cache_clear)

    def test_helper_orders_coefficients_and_ties(self):
        # Cold double oracle plus a separate dense normal-equation solve.
        net = self.network
        weights = [.75, .25]
        offsets = balanced_offsets(2)
        for values in ((1.,1.,1.), (.25,1.5,3.)):
            net.cache_clear()
            ref = net(values)
            counts = minimax_counts(weights, 5, values)
            coef = minimax_coefficients(weights, counts, values)
            x = np.arange(8)
            cov = sum(r*np.equal.outer(x//m,x//m) for r,m in zip(values,(4,2,1)))
            sel = [i*4+j for i,n in enumerate(counts) for j in offsets[:n]]
            rhs = (cov @ (np.repeat(weights,4)/4))[sel]
            np.testing.assert_allclose(coef, np.linalg.solve(cov[np.ix_(sel,sel)],rhs))
            for types in ((np.float16,)*3, (np.float32,)*3, (np.float16,float,np.float64)):
                low = tuple(t(v) for t,v in zip(types,values))
                for first,second in ((values,low),(low,values)):
                    for warm in (net, conductance,
                                 lambda r: minimax_counts(weights,5,r),
                                 lambda r: minimax_coefficients(weights,counts,r)):
                        net.cache_clear()
                        warm(first)
                        self.assertEqual(net(second),ref)
                        self.assertTrue(all(type(x) is float for seq in net(first) for x in seq))
                        self.assertEqual(minimax_counts(weights,5,second),counts)
                        self.assertEqual(minimax_coefficients(np.array(weights,dtype=np.float16),
                                                              counts,second),coef)
                        self.assertEqual(minimax_counts([.5,.5],1,second),[1,0])
        net.cache_clear()
        net((1.,1.))
        net(np.ones(2,dtype=np.float16))
        self.assertEqual(net.cache_info().misses,1)
        for x in (True,np.bool_(True),np.nan,np.inf,0.,1e-41,1e41):
            self.assertRaises(ValueError,net,(x,1.))
        self.assertEqual(net.cache_info().misses,1)

    def test_eight_rows(self):
        x = np.repeat([[0.],[1.]],4,axis=0)
        P = UltrametricPrefixAttention
        for first in (None,np.ones(3,dtype=np.float16),[np.float32(1),1.,np.float16(1)]):
            self.network.cache_clear()
            P(x,value_variances=first)
            tree = P(x,values=x)
            self.assertEqual(tree.delta[1].dtype,np.float64)
            y,p = tree([-1.156586],None,4,return_plan=True)
            self.assertEqual(p["indices"].tolist(),[0,2,1,4])
            self.assertAlmostEqual(float(y[0]),1/(1+math.exp(1.156586)),places=14)
            self.assertEqual(tree.plan([0.],1)["indices"].tolist(),[0])

    def test_history_grid_and_cast_mutation(self):
        from unittest.mock import patch
        from ultrametric_router import geometry
        from study import PRIMARY, STRESS, BUDGETS, context
        P = UltrametricPrefixAttention
        low = np.ones(12,dtype=np.float16)
        changed = {}
        total = 0
        # NumPy 2 weak promotion exposes this particular historical mutation.
        weak = isinstance(1. / np.float16(1), np.float16)
        for kind in PRIMARY + STRESS:
            start = 701 if kind in PRIMARY else 801
            changed[kind] = 0
            for seed in range(start,start+5):
                x,v,qs = context(seed,4096,kind)
                self.network.cache_clear()
                oracle = P(x,values=v)
                reverse = P(x,values=v,value_variances=low)
                self.network.cache_clear()
                P(x,value_variances=low)
                warm = P(x,values=v)
                for tree in (warm,reverse):
                    for cut,delta in oracle.delta.items():
                        self.assertEqual(tree.delta[cut].dtype,np.float64)
                        np.testing.assert_array_equal(tree.delta[cut],delta)
                if weak:
                    self.network.cache_clear()
                    # Undo just scalar canonicalization for one build. Restore
                    # the function before querying a new all-default index.
                    with patch.object(geometry,"real",lambda x:x), np.errstate(over="ignore"):
                        P(x,value_variances=low)
                    mutant = P(x,values=v)
                    self.network.cache_clear()
                for f in BUDGETS:
                    k = round(4096*f/100)
                    for i,q in enumerate(qs):
                        total += 1
                        y,p = oracle(q,None,k,return_plan=True)
                        ids = p["indices"]
                        for tree in (warm,reverse):
                            z,r = tree(q,None,k,return_plan=True)
                            self.assertTrue(np.array_equal(ids,r["indices"]))
                            self.assertTrue(np.array_equal(y,z))
                            self.assertTrue(np.array_equal(p["weights"],r["weights"]))
                        if weak:
                            z,r = mutant(q,None,k,return_plan=True)
                            other = r["indices"]
                            changed[kind] += int(not np.array_equal(ids,other))
                            if (kind,seed,i,k)==("flat",703,10,205):
                                self.assertEqual(np.setdiff1d(ids,other).tolist(),[1744])
                                self.assertEqual(np.setdiff1d(other,ids).tolist(),[344])
                                self.assertAlmostEqual(float(max(abs(y-z))),.105238,places=6)
        self.assertEqual(total,2880)
        if weak:
            self.assertEqual(changed,dict(hier=31,flat=15,perm=31,shuffle=19,
                                          mixed=20,irregular=19,noisy=23,shift=24))
            self.assertEqual(sum(changed.values()),182)


class NumericalBoundary(unittest.TestCase):
    def test_scalar_types(self):
        x = np.arange(8.)[:,None]
        a = StratifiedAttention(x,x,np.int64(2),detect=True)
        b = StratifiedAttention(x,x,2,detect=True)
        np.testing.assert_array_equal(a([1.],3),b([1.],3))
        for v in (True,False,np.bool_(True),np.bool_(False)):
            self.assertRaises(ValueError,StratifiedAttention,x,x,v)
            self.assertRaises(ValueError,StratifiedAttention,x,x,2,detect=True,residual_limit=v)
            for t in ((v,.8),(.65,v)):
                self.assertRaises(ValueError,StratifiedAttention,x,x,2,detect=True,thresholds=t)
            self.assertRaises(ValueError,UltrametricPrefixAttention,x,value_variances=(1,1,v))
            self.assertRaises(ValueError,profile,[v])
            self.assertRaises(ValueError,profile,[1],v)
            for name in ("cap","feedback","gain","margin"):
                self.assertRaises(ValueError,UltrametricMoERouter,2,guarded=False,**{name:v})

    def test_masses_priorities_and_overflow(self):
        for bad in (np.nan,np.inf,-np.inf):
            self.assertRaises(ValueError,winners,np.array([0,bad]),1)
        for masses in ([np.nan],[np.inf],[True],[.5],[1.2,-.2]):
            counts = [1]*len(masses)
            self.assertRaises(ValueError,minimax_counts,masses,1,(1.,))
            self.assertRaises(ValueError,minimax_coefficients,masses,counts,(1.,))
        x = np.array([[2.],[2.],[-2.],[-2.]])
        q = [1e308]
        tree = UltrametricPrefixAttention(x,values=x)
        self.assertRaises(ValueError,tree.plan,q,1,cut=1)
        self.assertRaises(ValueError,tree.plan,q,1)
        s = StratifiedAttention(x,x,2)
        for dense in (True,False):
            self.assertRaises(ValueError,s,q,1,exact=dense)
        # Finite centroids alone cannot validate the selected leaf logits.
        tree = UltrametricPrefixAttention(x[[0,2,1,3]],values=x)
        self.assertRaises(ValueError,tree,q,None,1,cut=1)

    def test_invalid_ranking(self):
        m = UltrametricMoERouter(4)
        for v in (math.nan,math.inf,-math.inf):
            bias = torch.zeros(8)
            bias[5] = v
            self.assertRaises(ValueError,m,torch.zeros(4),bias)
            self.assertRaises(ValueError,m,torch.full((4,),v))
        with torch.no_grad():
            m.proj.weight.fill_(torch.finfo(torch.float32).max)
        self.assertRaises(ValueError,m,torch.ones(4))

    def test_half_logit_derivative(self):
        m = UltrametricMoERouter(2,guarded=False,capped=False).double()
        b = torch.zeros(1,dtype=torch.double,requires_grad=True)
        a = m.contrasts(b)
        branch = torch.cat((a,-a)).log_softmax(0)[0]
        da,db = torch.autograd.grad(branch,(a,b))
        self.assertEqual((da.item(),db.item()),(1.,3.8125))

    def test_integer_grids(self):
        import metrics
        from verify_a09 import read
        study, heads, shared, veto, control = (read("evidence/"+name+".json") for name in
                                              ("study","heads","scale_shared","veto","depth"))
        def reject(row,key,bad,label,fn,*args):
            saved = row[key]
            self.assertEqual(saved,bad)
            row[key] = bad
            try:
                with self.assertRaisesRegex(ValueError,label):
                    fn(*args)
            finally:
                row[key] = saved
        for bad in (False,True,1.0):
            i = int(bad)
            reject(study["rows"][0]["records"][i],"q",bad,"frontier query ID",
                   metrics.frontier,study,heads,shared)
            reject(veto[0]["obs"][i],1,bad,"veto query ID",metrics.residual_control,veto)
            reject(control["test"][0]["records"][i],1,bad,"depth query ID",
                   metrics.depth_controls,control,study,profile,choose_cut)
        reject(heads["rows"]["visible"][0],0,False,"frozen query ID",
               metrics.frontier,study,heads,shared)


class ReleaseBoundary(unittest.TestCase):
    def test_extreme_translation(self):
        v = np.array([[0.],[0.],[1.],[1.]])
        for shift in (0.,2.**53,-2.**53):
            x = np.full_like(v,shift)
            for allocation in ("minimax","proportional"):
                y,p = UltrametricPrefixAttention(x,values=v)([1.],None,3,cut=1,
                        return_plan=True,allocator=allocation)
                self.assertEqual(p["counts"],[2,1])
                self.assertAlmostEqual(y[0],.5)
            for groups in (2,[[0,1],[2,3]]):
                direct = StratifiedAttention(x,v,groups)
                self.assertAlmostEqual(direct([1.],3)[0],.5)
                self.assertAlmostEqual(direct([1.],3,exact=True)[0],.5)

    def test_positive_subnormal(self):
        p = profile([1e-310],1e155)
        self.assertAlmostEqual(p["theta"][0]/1e155,1.177410022515475)
        self.assertAlmostEqual(p["S"][1],math.log(2)-.5)
        self.assertTrue(math.isfinite(profile([math.ulp(0.)])["theta"][0]))
        self.assertTrue(math.isinf(profile([0])["theta"][0]))

    def test_extreme_pav(self):
        p = profile([6e307,6e307,5e307,5e307])
        self.assertEqual(p["knots"],[2,4])
        self.assertLess(p["theta"][0],p["theta"][2])
        for v in (sys.float_info.max,math.ulp(0.)):
            p = profile([v]*5)
            self.assertEqual(p["knots"],[5])
            self.assertAlmostEqual(p["theta"][0]*math.sqrt(v),math.sqrt(2*math.log(2)))

    def test_zero_between(self):
        r = np.random.default_rng(419)
        x = np.tile(r.normal(size=(17,3)),(4,1))
        for groups in (1,4):
            a = StratifiedAttention(x,x,groups,detect=True,thresholds=(0.,0.))
            self.assertEqual(a.strength([1,2,3]),0.)
            self.assertEqual(a.alignment,0.)
            self.assertFalse(a([1,2,3],4,return_route=True)[1])
        self.assertEqual(StratifiedAttention._fraction(1e-32,.1,1e-26),0.)

    def test_guard_resolution(self):
        self.assertRaisesRegex(ValueError,"binary64",guarded_gain,1,1,1,2**-55)
        m = UltrametricMoERouter(2,cap=1,feedback=1,gain=1,margin=1e-10)
        self.assertRaisesRegex(ValueError,"working dtype",m,torch.zeros(2))
        self.assertTrue(torch.isfinite(m.double().log_probs(torch.zeros(2).double())).all())

    def test_bias_dtype(self):
        m = UltrametricMoERouter(2)
        for dtype in (torch.bool,torch.int64,torch.complex64):
            self.assertRaises(ValueError,m,torch.zeros(2),torch.ones(8,dtype=dtype))

    def test_real_contract(self):
        x = np.arange(8.).reshape(-1,1)
        for z in (x.astype(complex),torch.tensor(x,dtype=torch.complex128)):
            z[0,0] = complex(0,math.nan)
            self.assertRaises(ValueError,UltrametricPrefixAttention,z)
            self.assertRaises(ValueError,StratifiedAttention,x,z,2)
            a = UltrametricPrefixAttention(x,values=x)
            self.assertRaises(ValueError,a,z[0],None,1)
            self.assertRaises(ValueError,a,[1.],z,1)
        for g in (2.,np.array(2),np.bool_(True)):
            self.assertRaises(ValueError,StratifiedAttention,x,x,g)
        b = torch.tensor(x,dtype=torch.bfloat16)
        for cls in (UltrametricPrefixAttention,StratifiedAttention):
            def get(z):
                if cls==StratifiedAttention:
                    return cls(z,z,2)(z[1],3)
                return cls(z,values=z)(z[1],None,3)
            np.testing.assert_array_equal(get(b),get(x))

    def test_frozen_tail_oracle(self):
        from learned import attend, build
        rng = np.random.default_rng(52)
        x,v,q = rng.standard_normal((3,19,4))
        for method in ("fixed","trace","query"):
            index = build(x[:16],v[:16],method,False)
            for j in range(4):
                n = 16+j
                y,_,used = attend(q[j],x[:n],v[:n],16,16,index)
                self.assertTrue(used)
                np.testing.assert_allclose(y,softmax(x[:n]@(q[j]/2))@v[:n],atol=1e-13)
                y,d,_ = attend(q[j],x[:n],v[:n],16,5,index)
                tree = index[0]
                plan = tree.plan(q[j],5,cut=d,allocator="proportional")
                ids = plan["indices"]
                self.assertEqual(len(set(ids)),5)
                w = np.exp(tree.keys[ids]@(q[j]/2)+plan["correction"])
                recent = np.exp(x[16:n]@(q[j]/2))
                ref = (w@tree.values[ids]+recent@v[16:n])/(w.sum()+recent.sum())
                np.testing.assert_allclose(y,ref,atol=1e-13)

    def test_active_strength(self):
        import bench_lm as lm
        from decision import ARMS
        data = torch.arange(8*65).reshape(8,65)%256
        for arm in ARMS:
            small,big = [lm.run(arm,7,811,data,data,1,return_model=True,strength=x)
                         for x in (.003,.3)]
            self.assertEqual(small[0]["initial"],big[0]["initial"])
            self.assertEqual(small[0]["order"],big[0]["order"])
            layer = lambda result:result[1].layers[0]
            if arm=="guardSwitch":
                self.assertFalse(torch.equal(layer(small).router.proj.weight,
                                             layer(big).router.proj.weight))
                self.assertTrue(torch.equal(layer(big).balance,torch.zeros(8)))
            else:
                self.assertGreater(layer(big).balance.abs().max().item(),0.)
                torch.testing.assert_close(layer(big).balance,100*layer(small).balance)

    def test_intervention_causal_and_active(self):
        from learned import Intervention
        torch.random.default_generator.manual_seed(212)
        a = Block("plain",7).eval()
        z = torch.randn(1,31,48)
        with torch.no_grad():
            ref = a(z)[0]
            a.intervention = Intervention(16,"fixed",16,False)
            torch.testing.assert_close(a(z)[0],ref,atol=2e-6,rtol=1e-5)
            a.intervention = Intervention(16,"query",2,False)
            pred = a(z)[0]
            self.assertGreater((pred[:,15:]-ref[:,15:]).abs().max().item(),1e-4)
            z[:,22:] += torch.randn_like(z[:,22:])
            torch.testing.assert_close(a(z)[0][:,:22],pred[:,:22])
            torch.testing.assert_close(pred[:,:15],ref[:,:15])


if __name__ == "__main__":
    unittest.main()
