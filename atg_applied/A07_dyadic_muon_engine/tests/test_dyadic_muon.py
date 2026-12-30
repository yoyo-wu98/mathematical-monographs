"""Unit, arithmetic and optimizer regressions. No data download."""
import copy
import math
import unittest
import numpy as np
import torch
import dyadic_muon as dm
from dyadic_muon.formats import FORMATS


def param(shape=(3,4)):
    return torch.nn.Parameter(torch.ones(shape, dtype=torch.float32))


def advance(opt, p, scale=1.):
    p.grad = torch.arange(1,p.numel()+1,dtype=p.dtype).reshape_as(p)*scale
    opt.step()


class Stores(unittest.TestCase):
    def test_fields(self):
        self.assertEqual({k:(v.p,v.emin) for k,v in FORMATS.items()},
                         dict(E2M1=(1,0), E4M3=(3,-6), E5M2=(2,-14),
                              BF16=(7,-126), FP16=(10,-14)))

    def test_e4_finite_top(self):
        self.assertEqual(dm.quantize(1e36,"FP8-E4M3"),448.)
        self.assertEqual(dm.quantize(432.,"E4M3"),448.)

    def test_e5_top(self):
        self.assertEqual(dm.quantize(-1e36,"FP8-E5M2","SR"),-57344.)

    def test_half_all_words(self):
        codes = np.arange(65536,dtype=np.uint16).view(np.float16)
        a = codes[np.isfinite(codes)]
        q = dm.quantize(a,"FP16").astype(np.float16)
        np.testing.assert_array_equal(a.view(np.uint16),q.view(np.uint16))

    def test_bf_all_words(self):
        words = np.arange(65536,dtype=np.uint32)<<16
        a = words.view(np.float32)
        a = a[np.isfinite(a)]
        q = dm.quantize(a,"BF16").astype(np.float32)
        np.testing.assert_array_equal(a.view(np.uint32),q.view(np.uint32))

    def test_all_small_cells(self):
        for fmt,p,bias,last in (("E4M3",3,7,126),("E5M2",2,15,123),("E2M1",1,1,7)):
            words = []
            for i in range(last+1):
                e,m = divmod(i,1<<p)
                words.append(math.ldexp(int(e>0)+m/(1<<p),max(e,1)-bias))
            for i,(a,b) in enumerate(zip(words,words[1:])):
                samples = np.linspace(a,b,5)
                expected = np.array([a,a,b if i%2 else a,b,b])
                np.testing.assert_equal(dm.quantize(samples,fmt),expected)
                np.testing.assert_equal(dm.quantize(-samples,fmt),-expected)

    def test_halfway_both_sides(self):
        for name,f in FORMATS.items():
            h = f.tick
            np.testing.assert_equal(dm.quantize([.5*h,1.5*h,2.5*h],name),[0,2*h,2*h])

    def test_rank_obstruction_rounding_mode(self):
        class Fixed:
            def __init__(self, draw):
                self.draw = draw

            def random(self, shape):
                return np.full(shape, self.draw)
        g = np.diag([1., 2.**-14])
        np.testing.assert_equal(dm.quantize(g,"E4M3"),np.diag([1.,0.]))
        for draw,expected in ((np.nextafter(1/32,0.),2.**-9),(1/32,0.)):
            z = dm.quantize(g,"E4M3","SR",rng=Fixed(draw))
            np.testing.assert_equal(z,np.diag([1.,expected]))

    def test_asymmetric(self):
        np.testing.assert_equal(dm.quantize([1-2**-9,1+2**-8],"BF16"),[1.,1.])

    def test_signed_zero(self):
        self.assertTrue(np.signbit(dm.quantize(-1e-300,"BF16")))

    def test_clamp(self):
        for name,f in FORMATS.items():
            for mode in ["RN","SR"]:
                self.assertEqual(dm.quantize(1e300,name,mode),f.maximum)

    def test_sr_seed(self):
        a = np.full(128,1.0625)
        x = dm.quantize(a,"E4M3","SR",seed=19)
        np.testing.assert_equal(x,dm.quantize(a,"E4M3","SR",seed=19))
        self.assertFalse(np.array_equal(x,dm.quantize(a,"E4M3","SR",seed=20)))
        np.testing.assert_equal(x,1.+.125*(np.random.default_rng(19).random(128)<.5))

    def test_sr_all_exact(self):
        for fmt,f in FORMATS.items():
            a = [0,-1,f.tick,f.maximum]
            np.testing.assert_equal(dm.quantize(a,fmt,"SR"),a)

    def test_sr_neighbors(self):
        for name,f in FORMATS.items():
            y = dm.quantize(np.full(20000,-.25*f.tick),name,"SR",seed=13)
            self.assertTrue(set(y)=={-f.tick,0.})
            self.assertLess(abs(y.mean()/f.tick+.25),.015)

    def test_tiny_probability(self):
        class Zero:
            def random(self,shape):
                return np.ones(shape)*.9
            def bytes(self,n):
                return bytes(n)
        x = np.array([2.**-1074,2.**130])
        self.assertEqual(dm.quantize(x,"MXFP4","SR",rng=Zero())[0],2.**126)

    def test_mx_block(self):
        x = np.r_[np.zeros(31),6.,.25]
        np.testing.assert_equal(dm.mx_exponents(x),[0,-4])
        np.testing.assert_equal(dm.quantize(x,"MXFP4"),x)

    def test_e8m0_limits(self):
        np.testing.assert_equal(dm.mx_exponents([1e-200]),[-127])
        np.testing.assert_equal(dm.mx_exponents([1e200]),[127])
        self.assertEqual(dm.quantize(1e200,"MXFP4"),6*2.**127)

    def test_zero_mx(self):
        np.testing.assert_equal(dm.mx_exponents(np.zeros(33)),[0,0])

    def test_mx_sr(self):
        a = np.tile([1.25,6.],16)
        y = dm.quantize(a,"MXFP4","SR")
        self.assertEqual(set(y),{1.,1.5,6.})

    def test_counts(self):
        self.assertEqual(dm.packed_bytes(33,"MXFP4"),34)
        self.assertEqual(dm.packed_bytes(3,"BF16"),6)

    def test_bad_values(self):
        for x in (np.inf,-np.inf,np.nan,1j):
            with self.assertRaises(ValueError):
                dm.quantize(x)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            dm.quantize(1.,"E4M3","up")

    def test_tensor(self):
        a = torch.tensor([1.,1.0625],requires_grad=True)
        self.assertTrue(torch.equal(dm.quantize(a,"E4M3"),torch.ones(2)))


class Polar(unittest.TestCase):
    def test_zero(self):
        np.testing.assert_equal(dm.polar(np.zeros((2,4))),np.zeros((2,4)))

    def test_scale(self):
        a = np.array([[1.,2.],[2.,-1.]])
        np.testing.assert_equal(dm.polar(a*2.**-140,"E4M3"),dm.polar(a,"E4M3"))

    def test_raw_collapse(self):
        a = np.eye(2)*2.**-140
        self.assertFalse(dm.polar(a,"BF16",guard=False,exponent_separation=False).any())
        self.assertEqual(np.linalg.matrix_rank(dm.polar(a,"BF16")),2)

    def test_guard(self):
        x, log = dm.polar(np.diag([1.,2.**-14]),"E4M3",return_info=True)
        self.assertTrue(log["fallback"])
        np.testing.assert_equal(x,np.eye(2))

    def test_partial(self):
        a = dm.polar(np.diag([1.,0.]),"E4M3")
        np.testing.assert_equal(a,np.diag([1.,0.]))

    def test_tall(self):
        a = np.arange(10,dtype=float).reshape(2,5)
        np.testing.assert_allclose(dm.polar(a.T),dm.polar(a).T,atol=1e-6)

    def test_unit(self):
        a = np.ones((1,1))
        self.assertEqual(dm.polar(a,"E4M3",steps=1).item(),1.)
        self.assertEqual(dm.polar(a,"E4M3",guard=False,steps=1).item(),.6875)

    def test_shape(self):
        with self.assertRaises(ValueError):
            dm.polar(np.arange(3))

    def test_torch(self):
        self.assertEqual(dm.polar(torch.eye(3)).dtype,torch.float32)

    def test_scale_extreme(self):
        a, e = dm.separate([2.**-1074])
        self.assertEqual(e,-1074)
        self.assertEqual(a[0],1.)

    def test_sr_stream(self):
        a = np.arange(6).reshape(2,3)
        np.testing.assert_equal(dm.polar(a,"E4M3",stochastic_rounding=True),
                                dm.polar(a,"E4M3",stochastic_rounding=True))


class Optimizers(unittest.TestCase):
    def test_all(self):
        for cls in [dm.RawFP8Muon,dm.RawBF16Muon,dm.BF16AdamW,dm.DyadicMuon,
                    dm.FP32ReferenceMuon,dm.SRBF16Muon,dm.SRFP8Muon]:
            p = param()
            op = cls([p])
            advance(op,p)
            self.assertEqual(op.last["total"],p.numel())
            self.assertTrue(torch.isfinite(p).all())

    def test_weight_stall(self):
        p = param((1,))
        op = dm.RawBF16Muon([p],lr=2.**-10)
        for _ in range(20):
            advance(op,p)
        self.assertEqual(p.item(),1.)

    def test_feedback_escape(self):
        p = param((1,))
        op = dm.DyadicMuon([p],lr=2.**-10)
        for _ in range(4):
            advance(op,p)
        self.assertEqual(p.item(),1-2.**-8)

    def test_master_escape(self):
        p = param((1,))
        op = dm.DyadicMuon([p],lr=2.**-10,master_bits=32)
        for _ in range(4):
            advance(op,p)
        self.assertEqual(p.item(),1-2.**-8)

    def test_underflow(self):
        p = param((1,))
        op = dm.DyadicMuon([p],lr=.25,fmt="E4M3")
        advance(op,p,1e-12)
        self.assertEqual(p.item(),.75)

    def test_incompatible(self):
        with self.assertRaises(ValueError):
            dm.DyadicMuon([param()],master_bits=32,error_feedback_bits=16)

    def test_memory(self):
        p = param()
        op = dm.DyadicMuon([p],fmt="E4M3")
        advance(op,p)
        self.assertEqual(op.memory(),dict(n=12,packed=50,decoded=144))

    def test_state_replay(self):
        for bits in (0,64):
            p = param()
            op = dm.DyadicMuon([p],fmt="E4M3",master_bits=bits,stochastic_rounding=True)
            advance(op,p)
            q = torch.nn.Parameter(p.detach().clone())
            replay = dm.DyadicMuon([q])
            replay.load_state_dict(copy.deepcopy(op.state_dict()))
            for _ in range(3):
                advance(op,p)
                advance(replay,q)
            self.assertTrue(torch.equal(p,q))

    def test_checkpoint_precision(self):
        import warnings
        p = param()
        op = dm.DyadicMuon([p],master_bits=64)
        advance(op,p)
        tiny = 1+2.**-40
        op.state[p]["master"].fill_(tiny)
        q = param()
        replay = dm.DyadicMuon([q],master_bits=64)
        with warnings.catch_warnings():
            warnings.simplefilter("error",FutureWarning)
            replay.load_state_dict(copy.deepcopy(op.state_dict()))
        self.assertEqual(replay.state[q]["master"].dtype,torch.float64)
        self.assertEqual(replay.state[q]["master"][0,0].item(),tiny)

    def test_closure(self):
        p = param()
        op = dm.DyadicMuon([p])
        def closure():
            loss = p.sum()
            loss.backward()
            return loss
        self.assertEqual(op.step(closure).item(),12.)

    def test_missing(self):
        p = param()
        op = dm.DyadicMuon([p])
        op.step()
        self.assertEqual(op.last["total"],0)

    def test_nan(self):
        p = param()
        op = dm.DyadicMuon([p])
        with self.assertRaises(FloatingPointError):
            advance(op,p,float("nan"))

    def test_adam_decay(self):
        p = param()
        op = dm.BF16AdamW([p],lr=.25,weight_decay=.5)
        advance(op,p,0.)
        self.assertTrue(torch.all(p==.875))


if __name__ == "__main__":
    unittest.main()
