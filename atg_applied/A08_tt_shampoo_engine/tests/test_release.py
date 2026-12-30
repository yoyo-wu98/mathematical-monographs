"""Scale, serialization, selection, and matrix-free diagnostic regression tests."""
import unittest
import io
import copy
import numpy as np
import torch
from tt_shampoo import solve,apply,TTShampoo,diagnose
from tt_shampoo.diagnostics import fit
from tt_shampoo.optimizer import route
from tt_shampoo.spectrum import score_inflation
from tt_shampoo.tt_precond import factorize,cached

I=np.eye(2)
J=np.array([[0.,-1.],[1.,0.]])
Z=np.diag([1.,-1.])
G=np.array([[1.,2.],[3.,-4.]])


class Release(unittest.TestCase):
    def test_rescale(self):
        for z in (J,Z):
            for a in (1.,1e-14,1e-75,1e75):
                for b in (1.,1e-40,1e40):
                    pairs=[(a*I,a*I),(.8*a*b*z,(a/b)*z)]
                    for rhs in (a*a*G,G,np.array([[0.,1.],[0.,0.]])):
                        x=solve(pairs,rhs)
                        ref=np.linalg.solve(np.eye(4)+.8*np.kron(z,z),rhs.ravel())
                        np.testing.assert_allclose(a*a*x.ravel(),ref,rtol=1e-11,atol=1e-12)
                        self.assertLess(np.linalg.norm((apply(pairs,x)-rhs)/abs(rhs).max()),1e-10)

    def test_zero_and_invalid(self):
        bad=np.triu(G)
        np.testing.assert_allclose(solve([(I,I),(0*I,bad)],G),G)
        for pairs in ([(1e-15*bad,I)],[(I,I),(1e-20*bad,1e-20*bad)],
                      [(I,I),(1e-14*Z,1e-14*J)]):
            self.assertRaises(ValueError,solve,pairs,G)

    def test_score_scale(self):
        for c in (1e-200,1e200,1.):
            for z in (I,G):
                a=diagnose([c*z])[0]
                b=diagnose([z])[0]
                self.assertAlmostEqual(a['ratio'],b['ratio'])
                self.assertAlmostEqual(score_inflation([c*z])['raw'],41.)
                self.assertAlmostEqual(a['inflation'],b['inflation'])

    def test_gradient_scale(self):
        for scale in (1e20,1e-30,1.):
            p=torch.nn.Parameter(torch.zeros(2,2))
            p.grad=torch.eye(2)*scale
            TTShampoo([p],lr=1,bond=1).step()
            self.assertAlmostEqual(float(p.detach().norm()),2.,places=5)

    def test_overflow(self):
        p=torch.nn.Parameter(torch.zeros(2,2))
        p.grad=torch.full_like(p,3e38)
        opt=TTShampoo([p],bond=1)
        opt.step()
        self.assertRaises(FloatingPointError,opt.step)

    def test_resume(self):
        grad=torch.tensor([[1.,2.],[3.,6.]])
        v=torch.tensor([1.,.49,.53],dtype=torch.float64)
        for cfg,choice,g in [(dict(bond=1),1,grad),(dict(bond=2),2,grad),
               (dict(fallback='muon',limit=.001),'muon',grad),
               (dict(fallback='sgd',limit=.001),'sgd',grad),
               (dict(storage='int8',damping=1e-5,bond=2),'sgd',grad),
               (dict(storage='int8',damping=1e-7,bond=2),'sgd',torch.outer(v,v))]:
            p=torch.nn.Parameter(torch.zeros_like(g))
            opt=TTShampoo([p],**cfg)
            p.grad=g
            opt.step()
            self.assertEqual(opt.state[p]['choice'],choice)
            self.assertEqual(opt.state[p]['rejects'],int('storage' in cfg))
            q=torch.nn.Parameter(p.detach().clone())
            other=TTShampoo([q])
            stream=io.BytesIO()
            torch.save(opt.state_dict(),stream)
            stream.seek(0)
            other.load_state_dict(torch.load(stream,map_location='cpu',weights_only=True))
            for step in range(18):
                p.grad=q.grad=g*(1+step/31)
                opt.step()
                other.step()
                torch.testing.assert_close(p,q,rtol=0,atol=0)
                self.assertEqual(opt.state[p]['choice'],other.state[q]['choice'])
                self.assertEqual(opt.state[p].keys(),other.state[q].keys())
                for key in opt.state[p].keys()-{'choice'}:
                    torch.testing.assert_close(opt.state[p][key],other.state[q][key],rtol=0,atol=0)

    def test_bad_choice(self):
        p=torch.nn.Parameter(torch.ones(2,2))
        p.grad=torch.ones_like(p)
        o=TTShampoo([p],bond=2)
        o.step()
        state=copy.deepcopy(o.state_dict())
        state['state'][0]['choice']='unknown'
        self.assertRaises(ValueError,o.load_state_dict,state)

    def test_ties(self):
        info=dict(ratio=.5,inflation=1.05)
        self.assertEqual(route(info,'auto',.5,'sgd',1.05),2)
        self.assertEqual(route(info,'auto',.5001,'muon',1.05),1)
        self.assertEqual(route(info,'auto',.5,'muon',1.049),'muon')

    def test_ring(self):
        p=torch.nn.Parameter(torch.ones(3,2))
        opt=TTShampoo([p],bond=1)
        target=torch.zeros(8,3,2)
        for j in range(18):
            p.grad=torch.full_like(p,j+1.)
            target[j%8]=p.grad
            opt.step()
            torch.testing.assert_close(opt.state[p]['ring'],target)

    def test_bound(self):
        for m,n,w in [(2,3,1),(3,5,4),(2,2,8),(8,8,8)]:
            for alpha in (.25,1.):
                g=np.random.default_rng(485).normal(size=(w,m,n))
                ref=score_inflation(g,alpha=alpha,allow_long=True)
                ratio=ref['ratios'][0]
                lo,hi=ref['bounds']
                self.assertLessEqual(lo,ratio+1e-8)
                self.assertLessEqual(ratio,hi+1e-8)
                for limit in (.0001,1.05,12.,1e5):
                    decision=score_inflation(g,alpha=alpha,limit=limit,allow_long=True)
                    self.assertEqual(decision['above'],ratio>limit)
                if w>=m*n:
                    z=g.reshape(w,-1)
                    self.assertAlmostEqual(ref['raw'],np.linalg.cond(m*n*z.T@z/(z*z).sum()+.1*np.eye(m*n)))

    def test_action_and_clip(self):
        g=np.random.default_rng(32).normal(size=(5,6,4))
        for kind in ('anchor','sym','both','power'):
            info,p=fit(g,kind=kind,cap=.45)
            anchor=np.kron(*p[0])
            h=sum(np.kron(*x) for x in p)
            l=np.linalg.inv(np.linalg.cholesky(anchor))
            self.assertLess(np.linalg.norm(l@h@l.T-np.eye(24),2),.45000001)
            np.testing.assert_allclose(cached(factorize(p),g[0]).ravel(),
                                       np.linalg.solve(h,g[0].ravel()),rtol=1e-9)

    def test_skew_cache(self):
        p=[(I+np.ones((2,2)),I),(.8*J,J)]
        x=cached(factorize(p),G)
        np.testing.assert_allclose(apply(p,x),G,rtol=1e-11,atol=1e-11)

    def test_exact_small_range(self):
        g=np.random.default_rng(67).normal(size=(3,2,5))
        r=np.einsum('tij,tkl->ikjl',g,g).reshape(4,25)
        s=np.linalg.svd(r,compute_uv=False)
        self.assertAlmostEqual(diagnose(g)[0]['ratio'],s[1]/s[0])

    def test_optimizer_route(self):
        g=np.random.default_rng(29).normal(size=(8,4,6))
        info=diagnose(g)[0]
        for limit in (.001,1e5):
            p=torch.nn.Parameter(torch.zeros(4,6,dtype=torch.float64))
            o=TTShampoo([p],fallback='muon',limit=limit,refresh=7)
            for a in g:
                p.grad=torch.from_numpy(a)
                o.step()
            self.assertEqual(o.state[p]['choice'],route(info,'auto',.5,'muon',limit))

    def test_tiny_route(self):
        for ridge,limit in ((1e-9,2e8),(1e-10,1e8),(1e-17,12.),(1e-18,1.05)):
            p=torch.nn.Parameter(torch.zeros(3,3,dtype=torch.float64))
            p.grad=torch.diag(p.new_tensor([1.,1.,0.]))
            o=TTShampoo([p],damping=ridge,fallback="muon",limit=limit)
            o.step()
            s=o.state[p]
            expected=(1.5+ridge)**2/(ridge*(9+ridge))
            self.assertTrue(s["info"]["above"])
            self.assertEqual(s["choice"],"muon")
            self.assertEqual(s["counts"],[0,0,0,1])
            self.assertAlmostEqual(s["info"]["ratios"][0]/expected,1.,places=10)
            low,high=s["info"]["bounds"]
            self.assertTrue(low<=expected<=high*(1+1e-12))
            # Falling below the limit can legitimately select two channels.
            b=TTShampoo([p],damping=ridge,fallback="muon",limit=2*expected)
            b.step()
            self.assertFalse(b.state[p]["info"]["above"])
            self.assertEqual(b.state[p]["choice"],2)

    def test_resolution(self):
        from tt_shampoo.spectrum import _edges
        d=np.array([1e-18]*3+[1.,1.,1e18])
        y=np.ones((6,1))
        self.assertRaises(ArithmeticError,_edges,d,y,1)
        (l,u),(a,b)=_edges(d,y)
        self.assertAlmostEqual(l/1e-18,1.,places=10)
        self.assertLessEqual(u-l,1e-12*l)
        self.assertLessEqual(b-a,1e-12*a)
        g=[np.diag([1.,1.,0.])]
        lo,hi=score_inflation(g,alpha=1.)['bounds']
        for z in (lo,hi):
            self.assertFalse(score_inflation(g,alpha=1.,limit=z)['screen'])
        self.assertTrue(score_inflation(g,alpha=1.,limit=hi+1e-5)['screen'])
        self.assertIs(score_inflation([I],alpha=1.,limit=1.)["above"],False)
        self.assertRaises(ValueError,score_inflation,g,limit=float("nan"))

    def test_gauge(self):
        for a in (1e-280,1e280):
            for rhs in (1e-200*G,1e200*G):
                for corr in ([],[(.8*J,J)],[(.8*a*Z,Z/a)],[(.8*Z/a,a*Z)]):
                    pairs=[(a*I,I/a)]+corr
                    m=sum(np.kron(*p) for p in pairs)
                    x=solve(pairs,rhs)
                    scale=abs(rhs).max()
                    np.testing.assert_allclose(m@(x.ravel()/scale),rhs.ravel()/scale,
                                               rtol=2e-12,atol=2e-12)

    def test_projection(self):
        from tt_shampoo.diagnostics import _project
        rng=np.random.default_rng(453)
        a=rng.normal(size=(3,5,5))
        np.testing.assert_allclose(_project(a,1).trace(axis1=1,axis2=2),0.,atol=1e-14)
        _,terms=fit(rng.normal(size=(6,5,4)),kind='sym')
        for block in terms[1]:
            self.assertGreater(abs(block).max(),.001)
            self.assertAlmostEqual(block.trace(),0.,places=12)

    def test_hermitian(self):
        from unittest.mock import patch
        orig=np.linalg.eigh
        def exact(x):
            np.testing.assert_array_equal(x,x.conj().T)
            return orig(x)
        with patch.object(np.linalg,"eigh",exact):
            for z in (J,Z):
                a=z.copy()
                a[0,1]+=1e-12
                factorize([(I,I),(.4*a,z)])

    def test_reraise(self):
        from unittest.mock import patch
        p=torch.nn.Parameter(torch.ones(2,2))
        p.grad=torch.eye(2)
        o=TTShampoo([p],bond=2,refresh=1)
        o.step()
        old=copy.deepcopy(o.state_dict())
        before=p.detach().clone()
        p.grad=-torch.eye(2)
        with patch("tt_shampoo.optimizer.cached",side_effect=ValueError("broken")):
            self.assertRaisesRegex(ValueError,"broken",o.step)
        torch.testing.assert_close(old,o.state_dict(),rtol=0,atol=0)
        torch.testing.assert_close(p,before,rtol=0,atol=0)

    def test_odd_half(self):
        from tt_shampoo.codec import shared
        self.assertEqual(shared([.375],1,2,0),(.25,))

    def test_skew_resume(self):
        gs=torch.tensor(np.linalg.cholesky(np.eye(4)+.8*np.kron(J,J)).T.reshape(4,2,2),
                        dtype=torch.float32)
        p=torch.nn.Parameter(torch.zeros_like(gs[0]))
        o=TTShampoo([p],bond=2,window=4,refresh=3)
        for g in gs:
            p.grad=g
            o.step()
        self.assertTrue(o.state[p]['info']['skew'])
        self.assertEqual(o.state[p]['cache'][0].dtype,torch.complex128)
        stream=io.BytesIO()
        torch.save(o.state_dict(),stream)
        stream.seek(0)
        q=torch.nn.Parameter(p.detach().clone())
        other=TTShampoo([q])
        other.load_state_dict(torch.load(stream,map_location='cpu',weights_only=True))
        self.assertEqual(other.state[q]['cache'][0].dtype,torch.complex128)
        for g in gs.repeat(3,1,1):
            p.grad=q.grad=g
            o.step()
            other.step()
            torch.testing.assert_close(p,q,rtol=0,atol=0)
            torch.testing.assert_close(o.state[p],other.state[q],rtol=0,atol=0)

    def test_recover(self):
        p=torch.nn.Parameter(torch.zeros(2,2))
        p.grad=torch.full_like(p,3e38)
        o=TTShampoo([p],bond=1)
        o.step()
        old=copy.deepcopy(o.state_dict())
        self.assertRaises(FloatingPointError,o.step)
        torch.testing.assert_close(old,o.state_dict(),rtol=0,atol=0)
        p.grad.zero_()
        o.step()
        self.assertEqual(o.state[p]['t'],2)
        self.assertTrue(torch.isfinite(o.state[p]['buf']).all())

    def test_groups(self):
        p=torch.nn.Parameter(torch.ones(2,2))
        for bad in (dict(window=0),dict(momentum=1.3),dict(bond=3),dict(lr=float('inf')),
                    dict(refresh=False),dict(normalize=1),dict(storage='bad')):
            self.assertRaises(ValueError,TTShampoo,[dict(params=[p],**bad)])
            o=TTShampoo([p])
            state=copy.deepcopy(o.state_dict())
            state["param_groups"][0].update(bad)
            self.assertRaises(ValueError,o.load_state_dict,state)
        o=TTShampoo([p])
        self.assertRaises(ValueError,o.add_param_group,dict(params=[p],window=0))

    def test_corrupt(self):
        for mode in (None,'int8','fp16'):
            p=torch.nn.Parameter(torch.ones(2,2))
            p.grad=torch.eye(2)
            o=TTShampoo([p],bond=2,storage=mode)
            o.step()
            initial=copy.deepcopy(o.state_dict())
            bad=[dict(choice=1),dict(t=-1),dict(rejects=-1),dict(counts=[0]*4),
                 dict(ring=torch.zeros(3,2,2)),dict(buf=p.double()),dict(blocks=[()])]
            if mode:
                blocks=initial["state"][0]["blocks"]
                for k in (-1074,1025):
                    bad.append(dict(blocks=[(blocks[0][0],torch.tensor(k,dtype=torch.int16))]+blocks[1:]))
                bad.extend([dict(blocks=blocks[:-1]),
                            dict(blocks=[(p,blocks[0][1])]+blocks[1:])])
            else:
                cache=initial["state"][0]["cache"]
                bad.extend([dict(cache=cache[:2]),dict(cache=cache[:2]+[-cache[2]]),
                            dict(cache=[cache[0].real.float()]+cache[1:])])
            for fields in bad:
                state=copy.deepcopy(initial)
                state['state'][0].update(fields)
                self.assertRaises(ValueError,o.load_state_dict,state)
                self.assertEqual(initial["param_groups"],o.state_dict()["param_groups"])
                torch.testing.assert_close(initial["state"],o.state_dict()["state"],rtol=0,atol=0)

    def test_iteration(self):
        g=np.random.default_rng(0).normal(size=(12,6,6))
        self.assertGreater(fit(g,estimate=True)[0]["ratio"],.5)
        g=np.diag([1.,.51]+[.4]*14)
        self.assertLess(fit([g],estimate=True)[0]["ratio"],.5)

    @staticmethod
    def _replicate(diagonal, threshold, ridge, limit=12.):
        p=torch.nn.Parameter(torch.zeros((len(diagonal),)*2,dtype=torch.float64))
        o=TTShampoo([p],damping=ridge,fallback="muon",limit=limit,threshold=threshold)
        for step in range(1,10):
            p.grad=torch.diag(p.new_tensor(diagonal))
            o.step()
            if step in (1,9):
                yield step,o.state[p]

    def test_repeat_three(self):
        # The rank-one update leaves a direction at the repeated minimum pole.
        for h,ridge,above in ((.1,1e-17,True),(.21,1e-14,True),(.22,1e-17,False)):
            a,b=3/(2+h*h)+ridge,3*h*h/(2+h*h)+ridge
            s=9*(2/a**2+h*h/b**2)/(2+h*h)
            ref=s*a*a/(9+ridge)
            for step,state in self._replicate([1.,1.,h],.5,ridge):
                self.assertEqual(state['choice'],'muon' if above else 2)
                self.assertIs(state['info']['above'],above)
                window=np.repeat(np.diag([1.,1.,h])[None],min(step,8),axis=0)
                point=score_inflation(window,ridge,1.)['ratios'][0]
                self.assertAlmostEqual(point/ref,1.,places=10)
                if above and step==9:
                    self.assertAlmostEqual(state['info']['ratios'][0]/ref,1.,places=10)

    def test_repeat_seven(self):
        # Large root and determinant/large root of the two-dimensional block.
        for h in (.125,.375):
            ref=((6+h*h)/(1+6*h*h))**2  # tiny-ridge limit
            for threshold in (.5,.1):
                target='muon' if ref>12 else 2 if h>=threshold else 1
                for step,state in self._replicate([1.]+[h]*6,threshold,1e-17):
                    info=state['info']
                    self.assertFalse(info['screen'])
                    self.assertAlmostEqual(info['ratios'][0],ref,places=9)
                    self.assertIs(info['above'],bool(ref>12))
                    self.assertEqual(state['choice'],target)

    def test_dependent(self):
        # Distinct, signed and nearly collinear columns; never drop a small mode.
        for h in (.1,.22):
            for delta in (0.,1e-9,.003):
                x=np.array([h+delta,h-delta]*4)
                g=np.array([(-1)**i*np.diag([1.,1.,u]) for i,u in enumerate(x)])
                ridge=1e-17
                scale=9/(16+x@x)
                a,b=scale*8/3+ridge,scale*(x@x)/3+ridge
                # The bottom is ridge/a^2. Restrict the update to two coordinates;
                # adding the diagonal shifts the top by at most ridge/b^2.
                u=np.array([np.full(8,np.sqrt(2)/a),x/b])
                raw=np.array([np.full(8,np.sqrt(2)),x])
                top=ridge+scale*np.linalg.eigvalsh(raw@raw.T)[-1]
                ref=scale*np.linalg.eigvalsh(u@u.T)[-1]*a*a/top
                value=score_inflation(g,ridge,1.)['ratios'][0]
                self.assertAlmostEqual(value/ref,1.,places=10)
                self.assertIs(score_inflation(g,ridge,1.,limit=12.)['above'],bool(ref>12))
        long=score_inflation([np.diag([1.,.125])]*8,1e-17,1.,allow_long=True)
        self.assertAlmostEqual(long['raw']*1e-17,4.,places=10)

    def test_sign_recovery(self):
        from tt_shampoo.spectrum import _schur_count
        # One negative diagonal pivot. In binary64, the positive rank-one
        # contribution erases both I and the orthogonal negative direction.
        d=np.array([1.,3.,3.])
        y=np.array([[1.,-1.],[1.e9,1.e9],[0.,0.]])
        self.assertEqual(_schur_count(d,y,2.),1)
        y[0]*=.25
        self.assertEqual(_schur_count(d,y,2.),0)
        # Exact zero of the scalar Schur complement cannot be assigned a sign.
        self.assertRaisesRegex(ArithmeticError,'unresolved Schur',_schur_count,
                               d,np.array([[1.],[0.],[0.]]),2.)

    def test_count_guards(self):
        from unittest.mock import patch
        from tt_shampoo.spectrum import _edges
        d=np.ones(4)
        y=np.eye(4,2)
        with patch('tt_shampoo.spectrum._schur_count',return_value=5):
            self.assertRaisesRegex(ArithmeticError,'impossible inertia',_edges,d,y)
        calls=iter([1]+[0]*200)
        with patch('tt_shampoo.spectrum._schur_count',side_effect=lambda *args:next(calls)):
            self.assertRaisesRegex(ArithmeticError,'nonmonotone',_edges,d,y)

    def test_unresolved_refresh(self):
        p=torch.nn.Parameter(torch.zeros(7,7,dtype=torch.float64))
        o=TTShampoo([p],damping=1e-17,fallback='muon',limit=30.25)
        for step in range(8):
            p.grad=torch.eye(7,dtype=p.dtype) if not step else torch.diag(p.new_tensor([1.]+[.125]*6))
            o.step()
        before=p.detach().clone()
        saved=copy.deepcopy(o.state[p])
        self.assertRaisesRegex(ArithmeticError,'unresolved threshold',o.step)
        torch.testing.assert_close(before,p,rtol=0,atol=0)
        torch.testing.assert_close(saved,o.state[p],rtol=0,atol=0)

    def test_flag_priority(self):
        for above in (True,False):
            info={'above':above,'ratio':.7}
            self.assertEqual(route(info,'auto',.5,'muon',12.),'muon' if above else 2)

    def test_interior(self):
        for limit,expected in ((1.55,'muon'),(1.9,2)):
            _,s=next(self._replicate([1.,.75,.6],.5,.1,limit))
            self.assertFalse(s['info']['screen'])
            self.assertIs(s['info']['above'],expected=='muon')
            self.assertEqual(s['choice'],expected)

    def test_lazy(self):
        from unittest.mock import patch
        import tt_shampoo.optimizer as impl
        import tt_shampoo.diagnostics as diag
        for fallback,limit,threshold,target in (('muon',.1,.5,'muon'),('sgd',.1,.5,'sgd'),
                                                ('muon',12.,.9,1),(None,12.,.5,2)):
            p=torch.nn.Parameter(torch.zeros(3,3,dtype=torch.float64))
            p.grad=torch.diag(p.new_tensor([1.,.75,.6]))
            opt=TTShampoo([p],threshold=threshold,limit=limit,fallback=fallback)
            with patch.object(impl,'_ratio',wraps=impl._ratio) as ratio, \
                 patch.object(diag,'_component',wraps=diag._component) as comp, \
                 patch.object(impl,'fit',wraps=fit) as fitted:
                opt.step()
            self.assertEqual(opt.state[p]['choice'],target)
            self.assertEqual(ratio.call_count,int(target in (1,2)))
            self.assertEqual(fitted.call_count,int(target in (1,2)))
            self.assertEqual(comp.call_count,2 if target==2 else 0)
            opt.load_state_dict(copy.deepcopy(opt.state_dict()))

    def test_count_restore(self):
        for bond in (1,2):
            p=torch.nn.Parameter(torch.zeros(2,2))
            p.grad=torch.eye(2)
            o=TTShampoo([p],bond=bond)
            o.step()
            for t in (2,3,9):
                while o.state[p]['t']<t:
                    o.step()
                bad=copy.deepcopy(o.state_dict())
                counts=[0]*4
                counts[bond-1]=1
                counts[2-bond]=t-1
                bad['state'][0]['counts']=counts
                self.assertRaises(ValueError,o.load_state_dict,bad)
                self.assertEqual(o.state[p]['counts'][bond-1],t)

    def test_screen_restore(self):
        p=torch.nn.Parameter(torch.zeros(3,3))
        p.grad=torch.eye(3)
        o=TTShampoo([p],fallback='muon',limit=12.)
        o.step()
        before=copy.deepcopy(o.state_dict())
        bad=copy.deepcopy(before)
        s=bad['state'][0]
        self.assertTrue(s['info']['screen'])
        s.update(choice='muon',counts=[0,0,0,1],cache=[])
        s['info']['above']=True
        self.assertRaises(ValueError,o.load_state_dict,bad)
        self.assertEqual(before['param_groups'],o.state_dict()['param_groups'])
        torch.testing.assert_close(before['state'],o.state_dict()['state'],rtol=0,atol=0)

    def test_result_overflow(self):
        p=torch.nn.Parameter(torch.full((2,),-3e38,dtype=torch.float32))
        o=TTShampoo([p],lr=1.)
        p.grad=torch.full_like(p,1e38)
        saved=p.detach().clone()
        self.assertRaisesRegex(FloatingPointError,'parameter overflow',o.step)
        self.assertFalse(o.state)
        torch.testing.assert_close(p,saved,rtol=0,atol=0)

    def test_nonfinite_layout(self):
        from tt_shampoo.codec import layout
        for x in (float("inf"),float("-inf"),float("nan")):
            try:
                self.assertRaises(ValueError,layout,(1.,),x)
            except OverflowError:
                self.fail("nonfinite tolerance reached integer conversion")
            self.assertRaises(ValueError,layout,(1.,x),.25)

    def test_two_by_two_pivot(self):
        from fractions import Fraction
        from tt_shampoo.spectrum import _inertia, _guarded_count
        # H00 = -2^-94, so the positive k*n shift gives an exact
        # zero leading entry but the off-diagonal remains -1.
        y=np.array([[1.,1.],[2.**-47,0.]])
        self.assertEqual(_guarded_count(np.ones(2),y,2.),1)
        # Nonadjacent pivot; Schur complement of [[0,2],[2,1]] is -3.
        def count(a):
            return _inertia([list(map(Fraction,row)) for row in a])
        self.assertEqual(count([[0,0,2],[0,-3,4],[2,4,1]]),2)
        self.assertEqual(count([[0,2,1],[2,0,3],[1,3,2]]),2)
        self.assertRaisesRegex(ArithmeticError,"pivot",count,[[0,0],[0,1]])

    def test_scalar_boundary(self):
        # Orthogonal signed blocks and unequal scales, not just I.
        for g in (I,np.eye(3),np.eye(5),np.array([[3.,4.],[-4.,3.]])):
            for limit in (float(np.nextafter(1.,0.)),1.,float(np.nextafter(1.,2.))):
                for w in (1,8):
                    a=score_inflation(([g,-g]*w)[:w],.1,1.,limit=limit,allow_long=True)
                    self.assertIs(a['above'],limit<1.)
                    self.assertEqual(a['ratios'][0],1.)
                    self.assertEqual(a['bounds'],(1.,1.))
                p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(g)))
                o=TTShampoo([p],fallback='muon',limit=limit)
                for i in range(20):
                    p.grad=torch.from_numpy(g)
                    o.step()
                    self.assertEqual(o.state[p]['choice'],'muon' if limit<1. else 2)
                o.load_state_dict(copy.deepcopy(o.state_dict()))
        # The guard may reject a near tie, but cannot promote it to an exact tie.
        from tt_shampoo.normal import scalar_products
        self.assertFalse(scalar_products(np.diag([1.,np.nextafter(1.,2.)])[None]))

    def test_rotated_product(self):
        from fractions import Fraction
        rng=np.random.default_rng(930)
        cases=[np.outer([1.,11.,0.],[1.,18.,0.]),np.array([[1.,6.],[20.,120.]])]
        for m,n in ((3,5),(6,4),(4,4)):
            cases.append(np.outer(rng.integers(-30,31,m),rng.integers(-30,31,n)).astype(float))
        for g in cases:
            m,n=g.shape
            for ridge in (1e-17,1e-14):
                # Four simultaneous eigenspaces; multiplicities do not change the extremes.
                l=Fraction(ridge)
                vals=[(m*n+l)/((m+l)*(n+l)),1/(m+l),1/(n+l),1/l]
                expected=float(max(vals)/min(vals)*l/(m*n+l))
                streams=[]
                for refresh in (1,8):
                    p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(g)))
                    streams.append((p,TTShampoo([p],damping=ridge,fallback="muon",
                                                  refresh=refresh,limit=12.)))
                copies=[]
                for step in range(1,21):
                    copies.append(g if step%2 else -2*g)
                    d=score_inflation(copies,ridge,1.,allow_long=True)
                    self.assertAlmostEqual(d["ratios"][0]/expected,1.,places=10)
                    for p,o in streams:
                        before=p.detach().numpy().copy()
                        p.grad=torch.from_numpy(g)
                        o.step()
                        state=o.state[p]
                        self.assertEqual(state['counts'],[step,0,0,0])
                        self.assertEqual(state['info']['ratio'],0.)
                        np.testing.assert_allclose((before-p.detach().numpy())/.003,
                            np.sqrt(m*n)*g/np.linalg.norm(g),atol=3e-13,rtol=3e-13)
                        if step in (8,9,17):
                            o.load_state_dict(copy.deepcopy(o.state_dict()))

    def test_exact_cells(self):
        from tt_shampoo.codec import layout,encode,decode
        for radii,delta,target in (([.9,1.4],.3,((4,5),3,5)),
                                   ([.9,1.5],.3,((4,6),3,5)),
                                   ([1e-300],1e300,((1,),1,0)),
                                   ([1e308],5e307,((2,),2,1))):
            n,r,b=layout(radii,delta)
            self.assertEqual((n,r,b),target)
            for code in range(int(np.prod(n))):
                x=decode(code,radii,delta)
                self.assertEqual(encode(x,radii,delta,r,b),code)
            self.assertEqual(encode(radii,radii,delta,r,b),np.prod(n)-1)
        self.assertRaises(ValueError,layout,[1e300],1e-300)
        self.assertRaises(ValueError,encode,[float('nan')],[1.],1.,1,0)
        self.assertRaises(ValueError,decode,.5,[1.],.5)
        self.assertRaises(ValueError,encode,[0.,0.],[.9,1.4],.3,3,4)

    def test_guard_band(self):
        from tt_shampoo.normal import RESOLUTION,tiny_ridge,small_spectrum
        g=np.outer([1.,11.,0.],[1.,18.,0.])
        low=3*RESOLUTION
        high=low/(1-RESOLUTION)
        for d in (float(np.nextafter(low,np.inf)),float((low+high)/2)):
            self.assertTrue(tiny_ridge(d,3))
            self.assertTrue(small_spectrum((d,3+d)))
            self.assertRaisesRegex(ArithmeticError,"fitted anchor",fit,[g],d,kind="anchor")
            self.assertAlmostEqual(score_inflation([g],d,1.)['ratios'][0],(3+d)/(9+d),10)
            p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(g)))
            p.grad=torch.from_numpy(g)
            o=TTShampoo([p],damping=d,bond=1,storage="fp16")
            self.assertRaisesRegex(ArithmeticError,"cannot pack",o.step)
            self.assertFalse(o.state)
            self.assertFalse(p.any())
        self.assertFalse(tiny_ridge(1e-7,3))
        self.assertTrue(small_spectrum((RESOLUTION,1.)))

    @staticmethod
    def _restart(p,o):
        f=io.BytesIO()
        torch.save(o.state_dict(),f)
        f.seek(0)
        q=torch.nn.Parameter(p.detach().clone())
        other=TTShampoo([q])
        other.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
        return q,other

    def _same(self,x,y):
        if isinstance(x,dict):
            self.assertEqual(x.keys(),y.keys())
            for k in x:
                self._same(x[k],y[k])
        elif isinstance(x,(list,tuple)):
            self.assertEqual(len(x),len(y))
            for a,b in zip(x,y):
                self._same(a,b)
        elif torch.is_tensor(x):
            self.assertEqual(x.dtype,y.dtype)
            self.assertTrue(torch.equal(x,y))
        else:
            self.assertEqual(x,y)

    def _line(self,g,dtype,ridge,refresh,mu,scales,restart=False):
        from fractions import Fraction
        p=torch.nn.Parameter(torch.zeros(g.shape,dtype=dtype))
        o=TTShampoo([p],fallback="muon",limit=12.,momentum=mu,
                    refresh=refresh,damping=ridge)
        b=Fraction(0)
        target=g/np.linalg.norm(g)
        for t,a in enumerate(scales,1):
            b=Fraction(str(mu))*b+Fraction(a)
            p.grad=torch.tensor(a*g,dtype=dtype)
            before=p.detach().double().clone()
            o.step()
            state=o.state[p]
            self.assertEqual(state["choice"],1)
            self.assertEqual(state["rejects"],0)
            delta=(before-p.detach().double()).numpy()
            if b:
                self.assertGreater(np.linalg.norm(delta),0.)
                cosine=np.vdot(delta,target)/np.linalg.norm(delta)
                self.assertGreater(cosine*(1 if b>0 else -1),.999999,(dtype,ridge,refresh,t))
                self.assertAlmostEqual(np.linalg.norm(delta),.003*np.sqrt(g.size),6)
            else:
                self.assertTrue(np.array_equal(delta,np.zeros_like(g)),(dtype,ridge,refresh,t))
                self.assertFalse(state["buf"].any())
                if state["info"].get("exact_product"):
                    self.assertFalse(state["cache"][1].any())
            if restart:
                if t>1:
                    q.grad=p.grad
                    other.step()
                    self.assertTrue(torch.equal(p,q))
                    self._same(o.state_dict(),other.state_dict())
                q,other=self._restart(p,o)
                self._same(o.state_dict(),other.state_dict())

    def test_precision_grid(self):
        edge=3*float(np.sqrt(np.finfo(float).eps))
        ridges=(1e-17,1e-14,float(np.nextafter(edge,0)),edge,float(np.nextafter(edge,1)),
                1e-7,1e-6,1e-5,1e-4,1e-3,.1)
        g=np.outer([1.,11.,0.],[1.,18.,0.])
        h=np.outer([3.,-7.,11.],[19.,3.,-5.])/256
        for dtype in (torch.float32,torch.float64):
            for refresh in (1,8):
                for d in ridges:
                    for x,mu,seq in ((g,.75,[4,-3]+[0]*18),(g,.75,[4,-3]+[2.**-70]*18),
                                     (g,.9,[10,-9]+[0]*18),(h,.9,[1]*20),
                                     (h,.9,[1,-2,.5,4,-1]*4),(h,0.,[1,-1,0,2]*5)):
                        self._line(x,dtype,d,refresh,mu,seq,True)

    def test_cancellation(self):
        g=np.outer([1.,11.,0.],[1.,18.,0.])
        self._line(g,torch.float64,1e-17,8,.75,[4,-3]+[0]*18)
        self._line(g,torch.float64,1e-14,8,.9,[10,-9]+[0]*18)

    def test_tiny_tail(self):
        g=np.outer([1.,11.,0.],[1.,18.,0.])
        self._line(g,torch.float32,.1,1,.75,[4,-3]+[2.**-70]*18)
        # A nonzero term hidden under a large summand must survive later cancellation.
        self._line(g,torch.float64,1e-17,8,.5,[4,2.**-70,-1,0,0])

    def test_buffer_precision(self):
        h=np.outer([3.,-7.,11.],[19.,3.,-5.])/256
        for d in (1e-7,1e-6,1e-5,1e-4,1e-3,.1):
            self._line(h,torch.float32,d,8,.9,[1]*20)

    def test_exact_restart(self):
        g=np.outer([1.,11.,0.],[1.,18.,0.])
        self._line(g,torch.float32,1e-6,8,.5,[4,2.**-70,-1,0],True)
        p=torch.nn.Parameter(torch.zeros(g.shape,dtype=torch.float64))
        o=TTShampoo([p],bond=1)
        p.grad=torch.from_numpy(g)
        o.step()
        saved=copy.deepcopy(o.state_dict())
        for bad in (b"1/0",b"0/1 "*9,b"1/1",b"bad"):
            corrupt=copy.deepcopy(saved)
            corrupt["state"][0]["rhs"]=bad
            self.assertRaises(ValueError,o.load_state_dict,corrupt)
            self._same(saved,o.state_dict())
        # An ordinary, rounded prefix cannot certify a later rank-one RHS.
        o=TTShampoo([p],window=1,refresh=1,bond=1)
        p.grad=torch.eye(3,dtype=p.dtype)
        o.step()
        before=p.detach().clone()
        saved=copy.deepcopy(o.state_dict())
        p.grad=torch.from_numpy(g)
        self.assertRaisesRegex(ArithmeticError,"prior momentum",o.step)
        self.assertTrue(torch.equal(before,p))
        self._same(saved,o.state_dict())

    def test_cached_cancellation(self):
        g=np.outer([1.,20.],[1.,6.])
        h=np.outer([20.,-1.],[6.,-1.])
        for dtype in (torch.float32,torch.float64):
            for d in (1e-17,1e-6,.1):
                p=torch.nn.Parameter(torch.zeros(g.shape,dtype=dtype))
                o=TTShampoo([p],bond=1,momentum=.5,lr=1.,damping=d)
                # The double-null signal dominates, then cancels to expose the active part.
                for t,x in enumerate((g,2*h,-h,-g/8,2.**-70*h)):
                    before=p.detach().double().clone()
                    p.grad=torch.tensor(x,dtype=dtype)
                    o.step()
                    delta=(before-p.detach().double()).numpy()
                    y=(g/(2+d)**2, g/(2*(2+d)**2)+2*h/d**2, g/(4*(2+d)**2),
                       0*g,2.**-70*h/d**2)[t]
                    if y.any():
                        np.testing.assert_allclose(delta,2*y/np.linalg.norm(y),atol=4e-7)
                    else:
                        self.assertFalse(delta.any())
                    p,o=self._restart(p,o)
        p=torch.nn.Parameter(torch.zeros(g.shape,dtype=torch.float32))
        o=TTShampoo([p],bond=1,damping=1e-20,normalize=False)
        p.grad=torch.tensor(g,dtype=p.dtype)
        o.step()
        saved=copy.deepcopy(o.state_dict())
        before=p.detach().clone()
        p.grad=torch.tensor(h,dtype=p.dtype)
        self.assertRaises(FloatingPointError,o.step)
        self.assertTrue(torch.equal(p,before))
        self._same(saved,o.state_dict())

    def test_orthogonal_rhs(self):
        from tt_shampoo.normal import product_action
        u,v=np.array([1.,20.]),np.array([1.,6.])
        a,b=np.array([20.,-1.]),np.array([6.,-1.])
        for d in (1e-17,1e-6,.1):
            for left,l in ((u,2+d),(a,d)):
                for right,r in ((v,2+d),(b,d)):
                    x=np.outer(left,right)
                    np.testing.assert_allclose(product_action(np.outer(u,v),x,d),x/(l*r),
                                               rtol=1e-14,atol=0)
        g=np.array([[1.,6.],[20.,120.]])
        h=np.array([[120.,-20.],[-6.,1.]])
        for norm in (False,True):
            p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(g)))
            o=TTShampoo([p],damping=1e-17,lr=1.,fallback="muon",limit=12.,normalize=norm)
            for step in range(20):
                # Keep a common signed score until the last cached application.
                x=h if step==19 else (-1)**step*g
                before=p.detach().numpy().copy()
                p.grad=torch.from_numpy(x)
                o.step()
                y=(.9*y if step else 0)+(h/1e-34 if step==19 else x/4)
                ref=2*y/np.linalg.norm(y) if norm else y
                np.testing.assert_allclose(before-p.detach().numpy(),ref,rtol=1e-12,atol=1e-12)
                self.assertEqual(o.state[p]["choice"],1)

    def test_rotated_deficient(self):
        # Two equal nonzero singular values; integer rotations on both sides.
        rng=np.random.default_rng(241)
        for n in (3,4,6):
            def reflection():
                u=rng.integers(1,8,n)
                return (u@u)*np.eye(n)-2*np.outer(u,u)
            g=reflection()[:,:2]@reflection()[:2,:]
            for ridge in (1e-14,1e-17):
                a=n/2+ridge
                ref=a*a/(ridge*(n*n+ridge))
                p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(g)))
                o=TTShampoo([p],damping=ridge,limit=12.,fallback="muon",refresh=1)
                for t in range(1,21):
                    r=score_inflation([g]*t,ridge,1.,allow_long=True)
                    self.assertAlmostEqual(r['ratios'][0]/ref,1.,places=10)
                    p.grad=torch.from_numpy(g)
                    o.step()
                    self.assertEqual(o.state[p]['counts'],[0,0,0,t])
                    np.testing.assert_allclose(-p.detach().numpy()/(.003*t),
                                               n*g/np.linalg.norm(g),atol=1e-12)

    def test_ambiguous_basis(self):
        g=np.outer([1.,11.,0.],[1.,18.,0.])
        g2=g.copy()
        g2[1,1]=np.nextafter(g2[1,1],np.inf)
        self.assertRaisesRegex(ArithmeticError,'singular subspace',score_inflation,
                               [g2],1e-17,1.,limit=12.)
        self.assertRaisesRegex(ArithmeticError,'fitted anchor',fit,[g],1e-17,kind='anchor')
        self.assertRaises(ValueError,factorize,[(np.array([[1.,1.],[1.,1.+1e-14]]),I)])
        for mode in ('int8','fp16'):
            p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(g)))
            o=TTShampoo([p],bond=1,storage=mode,damping=1e-17)
            p.grad=torch.from_numpy(g)
            self.assertRaisesRegex(ArithmeticError,'cannot pack',o.step)
            self.assertFalse(o.state)
            self.assertFalse(p.any())
        for bond in ('auto',1,2):
            p=torch.nn.Parameter(torch.zeros_like(torch.from_numpy(g)))
            o=TTShampoo([p],bond=bond,damping=1e-17,limit=12.,fallback="muon")
            p.grad=torch.from_numpy(g)
            for _ in range(8):
                o.step()
            before=p.detach().clone()
            saved=copy.deepcopy(o.state_dict())
            p.grad=torch.from_numpy(g2)
            self.assertRaisesRegex(ArithmeticError,'unresolved',o.step)
            torch.testing.assert_close(p,before,rtol=0,atol=0)
            self.assertEqual(saved["param_groups"],o.state_dict()["param_groups"])
            torch.testing.assert_close(saved["state"],o.state_dict()["state"],rtol=0,atol=0)

    def test_distinct_subspace(self):
        # Common two-dimensional support, no common matrix. An uncertain
        # Gram cannot be rescued by treating distinct columns as copies.
        u=np.array([[1.,1.],[1.,-1.],[1.,0.],[0.,1.]])
        x=u@np.diag([3.,1.])@u.T
        y=u@np.array([[2.,1.],[-1.,4.]])@u.T
        for w in range(2,21):
            self.assertRaisesRegex(ArithmeticError,"unresolved marginal subspace",
                score_inflation,([x,y]*w)[:w],1e-17,1.,limit=12.,allow_long=True)
        # A changed basis with nonzero momentum cannot reuse the old
        # preconditioned accumulator even when each window is rank one.
        p=torch.nn.Parameter(torch.zeros((4,4),dtype=torch.float64))
        o=TTShampoo([p],window=1,refresh=1,bond=1,damping=1e-17)
        p.grad=torch.from_numpy(np.outer(*u.T))
        o.step()
        before=p.detach().clone()
        saved=copy.deepcopy(o.state[p])
        p.grad=p.grad.T.contiguous()
        self.assertRaisesRegex(ArithmeticError,"basis change",o.step)
        torch.testing.assert_close(p,before,atol=0,rtol=0)
        torch.testing.assert_close(o.state[p],saved,atol=0,rtol=0)
