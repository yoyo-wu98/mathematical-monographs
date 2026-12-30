"""Independent dense oracles on tiny instances; production kernels stay factored."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from tt_shampoo import (TTShampoo, Window, diagnose, factor_ratio, inflation,
                        pack, unpack, apply, solve)
from tt_shampoo.codec import layout, encode, decode, shared
from tt_shampoo.optimizer import route

I = np.eye(2)
J = np.array([[0., -1.], [1., 0.]])
Z = np.diag([1., -1.])
G = np.arange(4.).reshape(2, 2)
A = np.array([[3., 1.], [1., 2.]])
B = np.diag([2., 3., 4.])


def dense(t):
    return sum(np.kron(a,b) for a,b in t)


def score(c):
    return np.linalg.cholesky(np.eye(4)+.8*np.kron(c,c)).T.reshape(-1,2,2)


class Solver(unittest.TestCase):
    def compare(self, t, g=G):
        target = np.linalg.solve(dense(t),g.ravel()).reshape(g.shape)
        np.testing.assert_allclose(solve(t,g),target,atol=1e-11,rtol=1e-10)

    def test_rank1(self):
        self.compare([(A,I)])

    def test_skew(self):
        self.compare([(I,I),(.8*J,J)])

    def test_parity(self):
        self.compare([(I,I),(.8*Z,Z)])

    def test_rectangular(self):
        self.compare([(A,B),(Z,np.ones((3,3))*.1)], np.arange(6).reshape(2,3))

    def test_nondiagonal_skew(self):
        self.compare([(A,A),(.9*J,J)])

    def test_random(self):
        rng = np.random.default_rng(37)
        for m,n in ((3,5),(6,4),(1,3)):
            def spd(k):
                x = rng.normal(size=(k,k))
                return x@x.T + np.eye(k)
            self.compare([(spd(m),spd(n)),(spd(m),spd(n))], rng.normal(size=(m,n)))

    def test_apply_three(self):
        t = [(I,A),(Z,Z),(J,J)]
        np.testing.assert_allclose(apply(t,G).ravel(),dense(t)@G.ravel())

    def test_no_joint(self):
        with patch.object(np,"kron",side_effect=AssertionError):
            np.testing.assert_allclose(solve([(I,I)],G),G)

    def test_singular(self):
        self.assertRaises(ValueError, solve, [(I,I),(J,J)],G)

    def test_bad_anchor(self):
        self.assertRaises(ValueError, solve, [(Z,A)],G)

    def test_mixed(self):
        self.assertRaises(ValueError, solve, [(I,A),(Z,J)],G)

    def test_shape(self):
        self.assertRaises(ValueError, solve, [(I,B)],G)

    def test_rank3(self):
        self.assertRaises(ValueError, solve, [(I,I)]*3,G)

    def test_nonfinite(self):
        self.assertRaises(ValueError, solve, [(I,I)],G+np.inf)


class Diagnostic(unittest.TestCase):
    def test_skew_detection(self):
        info,t = diagnose(score(J))
        self.assertTrue(info["skew"])
        self.assertAlmostEqual(info["ratio"],.8)
        np.testing.assert_allclose(dense(t),1.21*np.eye(4)+.8*np.kron(J,J),atol=1e-10)

    def test_parity_detection(self):
        info,_ = diagnose(score(Z))
        self.assertFalse(info["skew"])
        self.assertAlmostEqual(info["ratio"],.8)

    def test_product(self):
        x = np.linalg.cholesky(np.kron(A,A)).T.reshape(-1,2,2)
        self.assertLess(diagnose(x)[0]["ratio"],1e-10)

    def test_exact(self):
        self.assertAlmostEqual(factor_ratio([(I,I),(J,.8*J)]),.8)

    def test_window(self):
        w = Window(4)
        w.update(G)
        for g in score(J):
            w.update(g)
        self.assertEqual(len(w.scores),4)
        self.assertAlmostEqual(w.fit()[0]["ratio"],.8)

    def test_inflation(self):
        self.assertAlmostEqual(inflation(81,81*1.1**.5,81)[1],1.1**.5)
        self.assertEqual(inflation(4,3),(.75,None))

    def test_damping(self):
        self.assertRaises(ValueError,diagnose,[G],0)

    def test_zero(self):
        info,terms = diagnose([0*G])
        self.assertEqual(info["ratio"],0)
        for a in terms[0]:
            np.testing.assert_array_equal(a,I)
        for a in terms[1]:
            np.testing.assert_array_equal(a,0*I)

    def test_spd(self):
        for k in range(8):
            info,t = diagnose(np.random.default_rng(k).normal(size=(5,3,7)))
            self.assertGreater(min(np.linalg.eigvalsh(dense(t))),0)
            self.assertLessEqual(info["ratio"],1+1e-12)


class Spectrum(unittest.TestCase):
    def test_schur(self):
        from tt_shampoo.spectrum import score_inflation
        rng = np.random.default_rng(332)
        for m,n,k in ((2,3,1),(5,6,7),(4,4,12),(9,3,4)):
            g = rng.normal(size=(k,m,n))
            for alpha in (0.,.25,1.):
                result = score_inflation(g,.25,alpha)
                a = g*np.sqrt(m*n)/np.linalg.norm(g)
                z = a.reshape(k,m*n)
                h = z.T@z+.25*np.eye(m*n)
                def power(x):
                    e,b = np.linalg.eigh(x)
                    return (b*e**(-alpha/2))@b.T
                p = np.kron(power(sum(x@x.T for x in a)/n+.25*np.eye(m)),
                            power(sum(x.T@x for x in a)/m+.25*np.eye(n)))
                self.assertAlmostEqual(result["raw"]/np.linalg.cond(h),1.,places=8)
                self.assertAlmostEqual(result["marginal"]/np.linalg.cond(p@h@p),1.,places=8)

    def test_zero(self):
        from tt_shampoo.spectrum import score_inflation
        self.assertEqual(score_inflation([G*0])["ratios"],(1.,None))

    def test_window_size(self):
        from tt_shampoo.spectrum import score_inflation
        self.assertRaises(ValueError,score_inflation,[G]*4)


class Codec(unittest.TestCase):
    def test_fp16(self):
        np.testing.assert_allclose(unpack(pack(A,"fp16")),A)

    def test_int8(self):
        np.testing.assert_allclose(unpack(pack(A)),A,atol=2/127)

    def test_zero(self):
        np.testing.assert_array_equal(unpack(pack(G*0)),G*0)

    def test_theorem4(self):
        a = (1,7/16,3/16,1/16)
        self.assertEqual(layout(a,.125),((8,4,2,1),4,6))
        for i in range(64):
            self.assertEqual(encode(decode(i,a,.125),a,.125,4,6),i)
        self.assertLessEqual(max(abs(x-y) for x,y in zip(
            decode(encode(a,a,.125,4,6),a,.125),a)),.125)

    def test_budget(self):
        self.assertRaises(ValueError,encode,[1],[1],.125,1,8)
        self.assertRaises(ValueError,encode,[1],[1],.125,2,2)

    def test_saturation(self):
        self.assertEqual(shared([.125,.9,.2],2,2,0),(0,.75,0))


class Optimizer(unittest.TestCase):
    def setUp(self):
        self.p = torch.nn.Parameter(torch.tensor(G,dtype=torch.float32))

    def test_routing(self):
        info = dict(ratio=.6,inflation=1.)
        self.assertEqual(route(info,"auto",.5,None,1.05),2)
        self.assertEqual(route(info,"auto",.7,None,1.05),1)
        self.assertEqual(route(info,"auto",.7,"muon",.9),"muon")

    def test_closure(self):
        o = TTShampoo([self.p],bond=1)
        def f():
            loss = self.p.square().sum()
            loss.backward()
            return loss
        self.assertEqual(float(o.step(f).detach()),14)
        self.assertLess(float(self.p.detach().square().sum()),14)

    def test_none(self):
        o = TTShampoo([self.p])
        o.step()
        self.assertFalse(o.state)

    def test_vector(self):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = p.detach().clone()
        TTShampoo([p],lr=.25).step()
        torch.testing.assert_close(p.detach(),torch.full_like(p,.75))

    def test_momentum(self):
        o = TTShampoo([self.p],momentum=.5)
        self.p.grad = torch.ones_like(self.p)
        o.step()
        o.step()
        torch.testing.assert_close(o.state[self.p]["buf"],torch.full_like(self.p,1.5))

    def test_checkpoint(self):
        for mode in (None,"fp16","int8"):
            a = TTShampoo([self.p],storage=mode,bond=2)
            self.p.grad = torch.ones_like(self.p)
            a.step()
            p = torch.nn.Parameter(self.p.detach().clone())
            b = TTShampoo([p])
            b.load_state_dict(copy.deepcopy(a.state_dict()))
            p.grad = self.p.grad.clone()
            a.step()
            b.step()
            torch.testing.assert_close(p,self.p,atol=0,rtol=0)

    def test_nonfinite(self):
        self.p.grad = torch.full_like(self.p,float("nan"))
        self.assertRaises(ValueError,TTShampoo([self.p]).step)

    def test_hyper(self):
        self.assertRaises(ValueError,TTShampoo,[self.p],window=0)

    def test_forced(self):
        o = TTShampoo([self.p],bond=2)
        self.p.grad = torch.ones_like(self.p)
        o.step()
        self.assertEqual(o.state[self.p]["counts"],[0,1,0,0])


if __name__ == "__main__":
    unittest.main()
