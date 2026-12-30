"""Independent small oracles. No checkpoint, transformers, or writable cache."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if (HERE/"a06_layout.py").is_file():
    sys.path.insert(0,str(HERE))
    from a06_layout import ROOT
elif (ROOT/"tri_quant").is_dir():
    sys.path[:0]=[str(ROOT),str(ROOT/"code")]
import copy
import itertools
import math
from functools import partial
import numpy as np
import pytest
import torch
from torch import nn
from tri_quant import balance, balance_qkv, rotate, risk, align, encode_decode, hadamard
from tri_quant.gauge_3way import diagonal_chain
from tri_quant.dyadic_align import grid_search
from tri_quant.modules import quantize, fold_, QuantizedBlock, METHODS, FORMATS


def example():
    z = np.array([[16., 2.], [2., 1.]])
    j, d, e = np.diag([1., -1.]), np.diag([3., 1.]), np.diag([3., 2.])
    g = np.linalg.cholesky(j@np.linalg.inv(z)@j)
    h = np.linalg.cholesky(z)
    return (d@g, np.linalg.solve(g, e@h), np.linalg.solve(h, d)), (5/6, 4/3, 5/6)


def prod(fs):
    return fs[0]@fs[1]@fs[2]


def test_sign_enumeration():
    fs = (np.array([[1., 2.]]), np.array([[1., 4.], [2., 3.]]), np.array([[3.], [4.]]))
    vals = []
    for bits in itertools.product((-1, 1), repeat=8):
        ds = [s.reshape(f.shape) for s, f in zip(np.split(np.array(bits), [2, 6]), fs)]
        vals.append(np.sum((prod([f+s for f, s in zip(fs, ds)])-prod(fs))**2))
    assert np.mean(vals) == risk(fs, (1.,)*3)


@pytest.mark.parametrize("order", ["lr", "rl"])
def test_exact_sweep(order):
    fs, v = example()
    one = balance(fs, v, sweeps=1, order=order)
    joint = balance(fs, v, order=order)
    assert not one.converged and joint.converged
    assert 1.2507 < risk(one.factors, v)/(15025/27) < 1.2508
    assert abs(risk(joint.factors, v)-15025/27) < 1e-8
    np.testing.assert_allclose(prod(joint.factors), prod(fs), atol=1e-10)


def test_gauge_retrieval():
    fs, v = example()
    sol = balance(fs, v)
    g, h = sol.gauges
    np.testing.assert_allclose(sol.factors[1], np.linalg.solve(g, fs[1]@h), atol=1e-10)


def test_separated_gram():
    # Squaring A or B directly over/underflows. A two-cut result must remain finite.
    fs = [np.eye(2)*math.ldexp(1., i) for i in (550, -550, 0)]
    result = balance(fs)
    assert result.converged
    np.testing.assert_allclose(prod(result.factors), np.eye(2), atol=1e-8)


def test_singular():
    with pytest.raises(np.linalg.LinAlgError):
        balance([np.eye(2), np.diag([1., 0.]), np.eye(2)])


def test_zero_guard():
    with pytest.raises(np.linalg.LinAlgError):
        balance([np.zeros((1, 1))]*3)


def test_incompatible():
    with pytest.raises(ValueError):
        balance([np.eye(i) for i in range(1, 4)])


def test_bad_variance():
    with pytest.raises(ValueError):
        balance(example()[0], (1., -1., 1.))


def test_nonfinite():
    with pytest.raises(ValueError):
        balance([np.array([[np.nan]])]*3)


def test_had():
    fs, v = example()
    h = rotate(fs)
    assert risk(h, v) == pytest.approx(risk(fs, v))
    np.testing.assert_allclose(prod(h), prod(fs), atol=1e-10)


def test_bad_had():
    with pytest.raises(ValueError):
        hadamard(6)


def test_linear_attention():
    rng = np.random.default_rng(23)
    q, k, v = [rng.normal(size=s) for s in [(7, 3), (3, 3), (3, 6)]]
    sol = balance_qkv(q, k, v)
    assert sol.converged
    np.testing.assert_allclose(prod(sol.factors), q@k.T@v, atol=1e-9)


@pytest.mark.parametrize("method", ["lr", "rl", "joint"])
def test_projected_diagonal(method):
    fs = [np.diag(a) for a in ([3., 1.], [4., 7.], [2., 8.])]
    v = (1., 2., 3.)
    g, h = diagonal_chain(*fs, v, method)
    sol = balance(fs, v, order="rl" if method == "rl" else "lr",
                  sweeps=100 if method == "joint" else 1)
    for t, m in zip((g, h), sol.gauges):
        np.testing.assert_allclose(t, np.diag(m), rtol=1e-7)


def scalars(p=1.2):
    return [np.array([[p]])]*3


@pytest.mark.parametrize("groups,n,b", [(((0, 1, 2),), 1, 22),
    (((0, 2), (1,)), 2, 29), (((0,), (1,), (2,)), 3, 36)])
def test_header(groups, n, b):
    f = scalars()
    p = align(f, groups=groups)
    assert sum(p.exponents) == n and p.bits == b
    assert abs(sum(p.shifts)) < 1e-13
    stream, y = encode_decode(f, p, np.random.default_rng(12))
    assert len(stream) == b and np.isfinite(y).all()


def test_rational_carry():
    p = align([np.array([[x]]) for x in [2., np.nextafter(1., 2.), .5]])
    assert sum(p.exponents) == 1


def test_power_boundary():
    p = align(scalars(1.))
    assert p.bits == 22 and sum(p.exponents) == 0
    assert p.risk == pytest.approx((1+1/192)**3-1)


def test_no_headers():
    p = align(scalars(1.), limits=(0, 0))
    bits, _ = encode_decode(scalars(1.), p, np.random.default_rng(3))
    assert len(bits) == 12


def test_endpoint():
    with pytest.raises(OverflowError):
        align(scalars(), limits=(-4, 0))


def test_zero_template():
    with pytest.raises(ValueError):
        align(scalars(0.))


def test_partition():
    with pytest.raises(ValueError):
        align(scalars(), groups=((0, 1), (1, 2)))


def test_distortion_grid():
    f = [np.array([[1.2, -0.61]]), np.eye(2)*1.3, np.array([[.81], [.31]])]
    p = align(f, precision=(1, 2, 2))
    rem = sum(p.slack)
    v = np.array([(abs(x).max()/2**b)**2/12 for x, b in zip(f, p.precision)])
    assert p.kkt < 1e-9
    for i in range(11):
        for j in range(11-i):
            assert p.risk <= risk(f, v*4**(rem*np.array([i, j, 10-i-j])/10))+1e-12


@pytest.mark.parametrize("fmt", FORMATS)
def test_zero_format(fmt):
    assert torch.equal(quantize(torch.zeros(4, 32), fmt), torch.zeros(4, 32))


def test_mx_ties():
    t = torch.tensor([0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.]+[0.]*23)
    assert quantize(t)[:9].tolist() == [0., 0., 1., 1., 2., 2., 4., 4., 6.]
    assert torch.equal(quantize(-t), -quantize(t))


def test_levels():
    x = torch.arange(-16, 16).float()
    assert quantize(x, "int4").unique().numel() <= 15
    assert quantize(x, "asym4").unique().numel() <= 16
    assert quantize(x, "dyadic4").abs().max() == 16


def test_bad_width():
    with pytest.raises(ValueError):
        quantize(torch.zeros(3, 17))


def test_grid_dominance():
    w = [torch.linspace(-a, a, 320).reshape(10, 32) for a in (1., 3., 11.)]
    codec = partial(quantize, fmt="dyadic4")
    x, z, q = grid_search(w, codec)
    def cost(p):
        return sum(float((codec(a*2**s)-a*2**s).square().sum()/(a*2**s).square().sum())
                   for a, s in zip(w, p))
    assert q == 0 and cost((-x, z-x, -z)) <= cost((0., 0., 0.))+1e-7


class Toy(nn.Module):
    def __init__(self, att=False):
        super().__init__()
        self.att = att
        if att:
            self.head_dim = 16
            self.q_proj, self.o_proj = nn.Linear(32, 32), nn.Linear(32, 32)
            self.k_proj, self.v_proj = nn.Linear(32, 16), nn.Linear(32, 16)
        else:
            self.gate_proj, self.up_proj, self.down_proj = [nn.Linear(32, 32) for _ in range(3)]
            self.act_fn = nn.SiLU()
        rng = np.random.default_rng(99)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.tensor(rng.normal(size=p.shape)*.1))

    def forward(self, x):
        if not self.att:
            return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
        def rope(t):
            a, b = t.chunk(2, -1)
            p = torch.arange(len(x)).float()[:, None]/10
            return t*p.cos()+torch.cat([-b, a], -1)*p.sin()
        k = rope(self.k_proj(x))
        ys = [(rope(q)@k.T/4).softmax(-1)@self.v_proj(x) for q in self.q_proj(x).chunk(2, -1)]
        return self.o_proj(torch.cat(ys, -1))


def batch():
    return torch.from_numpy(np.random.default_rng(3).normal(size=(64, 32))).float()


@pytest.mark.parametrize("att", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_clean_norm_fold(att, method):
    block = Toy(att).eval()
    norm = nn.RMSNorm(32)
    x = batch()
    ref = block(norm(x))
    fold_(block, norm(x), norm=norm, method=method, fmt=None)
    torch.testing.assert_close(block(norm(x)), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("att", [False, True])
@pytest.mark.parametrize("fmt", FORMATS)
def test_wrapper_copy(att, fmt):
    m = Toy(att).eval()
    saved = copy.deepcopy(m.state_dict())
    q = QuantizedBlock(m, batch(), fmt=fmt)
    assert torch.isfinite(q(batch())).all()
    assert not torch.equal(q(batch()), m(batch()))
    assert all(torch.equal(v, saved[k]) for k, v in m.state_dict().items())


def test_invalid_training():
    with pytest.raises(ValueError):
        fold_(Toy(), batch())


@pytest.mark.parametrize("order",["lr","rl"])
@pytest.mark.parametrize("abc",[
    ([[1.,2.],[-3.,3.]],[[-1.,3.],[3.,-2.]],[[-4.,3.],[-4.,3.]]),
    ([[3.,-6.],[-3.,-2.]],[[-6.,-4.],[-3.,-1.]],[[2.,2.],[7.,7.]]),
    (np.eye(2),np.eye(2),np.diag([1.,1e-9])),
    (np.diag([1.,1e-9]),np.eye(2),np.eye(2))])
def test_unresolved_pass(order,abc):
    with pytest.raises(np.linalg.LinAlgError):
        balance(abc,order=order,sweeps=1,guard=0)


@pytest.mark.parametrize('method',['lr','rl','joint','reverse'])
def test_proxy_rank(method):
    from tri_quant.gauge_3way import attention_cuts
    rng=np.random.default_rng(559)
    q,k,v=[rng.normal(size=(32,8)) for _ in range(3)]
    v[:,-1]=v[:,0]
    with pytest.raises(np.linalg.LinAlgError):
        attention_cuts(q,k,v,q.T,[1.]*4,method)


def test_singular_token_cut():
    with pytest.raises(np.linalg.LinAlgError):
        balance_qkv(np.eye(5,2),np.eye(5,2),np.eye(5,7),sweeps=1)


@pytest.mark.parametrize('b',[0,2,30])
@pytest.mark.parametrize('sign',[-1,1])
def test_extreme_dither(b,sign):
    from tri_quant import decode
    class Endpoint:
        def random(self,shape):
            return np.full(shape,np.nextafter(1.,0.))
    f=scalars(float(sign))
    p=align(f,precision=(b,)*3)
    bits,result=encode_decode(f,p,Endpoint())
    u=[Endpoint().random((1,1))-.5]*3
    assert np.array_equal(result,decode(bits,p,[(1,1)]*3,u))
    assert result.item()==pytest.approx((sign-u[0].item()*2.**(-b))**3)
    with pytest.raises(ValueError):
        decode(bits[:-1],p,[(1,1)]*3,u)
    with pytest.raises(ValueError):
        decode('1'*len(bits),p,[(1,1)]*3,u)
    with pytest.raises(OverflowError):
        encode_decode(scalars(1.01),p,Endpoint())


def test_precision_30_regression():
    f=scalars(1.)
    rng=np.random.default_rng(0)
    rng.bit_generator.advance(789314)
    encode_decode(f,align(f,precision=(30,)*3),rng)


def test_external_norm_ownership():
    m=Toy().eval()
    n=nn.RMSNorm(32)
    old=n.weight.clone()
    with pytest.raises(ValueError):
        QuantizedBlock(m,n(batch()),norm=n,fmt=None,method='smooth')
    assert torch.equal(old,n.weight)


@pytest.mark.parametrize('sign',[-1.,1.])
@pytest.mark.parametrize('power',[-22,0,17])
def test_mx_signed_neighbourhood(sign,power):
    levels=np.array([0,.5,1,1.5,2,3,4,6])
    mid=(levels[1:]+levels[:-1])/2
    xs=np.array([v for m in mid for v in (np.nextafter(np.float32(m),np.float32(-np.inf)),
                  m,np.nextafter(np.float32(m),np.float32(np.inf)))]+[1.625,6]+[0.]*9)
    idx=[min(range(8),key=lambda i:(abs(levels[i]-x),i%2)) for x in xs]
    w=torch.tensor(xs,dtype=torch.float32)*sign*2.**power
    assert np.array_equal(quantize(w).numpy(),sign*levels[idx]*2.**power)


@pytest.mark.parametrize('power',[-35,0,19])
def test_peak_adjacent(power):
    peak=torch.tensor(6.*2.**power)
    w=torch.zeros(3,32)
    w[:,0]=torch.stack([peak.nextafter(torch.tensor(0.)),peak,peak.nextafter(torch.tensor(torch.inf))])
    w[:,1]=.5*2.**power
    assert quantize(w)[:,1].tolist()==[.5*2.**power,.5*2.**power,0.]


@pytest.mark.parametrize('n',[3,4])
def test_real_scale_zero_tie(n):
    g=torch.Generator().manual_seed(389)
    w=[torch.randn(128,32,generator=g) for _ in range(n)]
    assert grid_search(w,partial(quantize,fmt='int4'))==(0.,0.,0.)
    for a in w:
        torch.testing.assert_close(quantize(a*1.3,'int4')/1.3,quantize(a,'int4'),atol=1e-6,rtol=1e-5)


def test_alias_repaired():
    # Same residue obstruction as a projection with 28 blocks per row.
    w=torch.ones(256,28,32)
    w[:,::7]*=2**(-.25)
    info={}
    key=grid_search([w,torch.ones_like(w),torch.ones_like(w)],
                    partial(quantize,fmt='mxfp4'),diagnostics=info)
    assert info['full']['evaluated']<=info['zero']+1e-7
    assert info['stride']['evaluated']>info['full']['evaluated']+.001


@pytest.mark.parametrize('method',['joint','orient','safe','bounded','reverse','cap'])
def test_biased_gqa_forced_shift(method):
    torch.manual_seed(44)
    m=Toy(True).eval()
    m.q_proj=nn.Linear(32,64)
    m.k_proj=nn.Linear(32,32)
    m.v_proj=nn.Linear(32,32)
    m.o_proj=nn.Linear(64,32)
    n=nn.RMSNorm(32)
    def call():
        x=n(batch())
        def heads(p):
            return p(x).view(64,-1,16).transpose(0,1)
        def rotary(a):
            p=torch.arange(64).float()[:,None]*torch.linspace(.001,.07,8).repeat(2)
            l,r=a.chunk(2,dim=-1)
            return a*p.cos()+torch.cat([-r,l],-1)*p.sin()
        q=rotary(heads(m.q_proj))
        k=rotary(heads(m.k_proj)).repeat_interleave(2,0)
        v=heads(m.v_proj).repeat_interleave(2,0)
        y=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
        return m.o_proj(y.transpose(0,1).flatten(1))
    ref=call()
    s=fold_(m,n(batch()),norm=n,method=method,fmt=None,fixed=(-.375,.25,-.125))
    assert s==(-.375,.25,-.125)
    torch.testing.assert_close(call(),ref,rtol=1e-4,atol=2e-6)


def test_basis_and_orbit():
    from tri_quant import canonical_chain,value_basis
    f=example()[0]
    with pytest.raises(ValueError):
        canonical_chain(f)
    h=np.array([[2.,1.],[3.,-.3]])
    k=value_basis(h,'orient')
    np.testing.assert_allclose(h@h.T,k@k.T)
    f=(h,np.eye(2),np.linalg.inv(h))
    np.testing.assert_allclose(prod(canonical_chain(f)),prod(f))
    assert balance(f).backward<1e-8


@pytest.mark.parametrize('fault',['missing','digest','bad_shift','off_lattice','third_axis','extra','tuple_count','nan'])
def test_reducer_mutations(fault):
    if not (ROOT/'code/report.py').exists():
        pytest.skip('only the installed package is present')
    from report import read,real_summary
    r=read('real')
    clean=read('clean')
    real_summary(r,clean)
    if fault=='missing':
        del r['model']
    elif fault=='digest':
        r['train']['tokens']='0'*64
    elif fault=='bad_shift':
        r['rows'][0]['shifts'][0]=[.125,0.,0.]
    elif fault=='off_lattice':
        r['rows'][-1]['shifts'][0][0]=.01
    elif fault=='third_axis':
        r['rows'][-1]['shifts'][1][2]=.125
    elif fault=='extra':
        r['rows'][0]['unused']=0
    elif fault=='tuple_count':
        r['rows'][0]['shifts'].pop()
    else:
        r['rows'][0]['errors'][0][0][0]=float('nan')
    with pytest.raises(ValueError):
        real_summary(r,clean)


def test_affine_value_identity():
    rng=np.random.default_rng(458)
    x,w,o,h,v,e,j=[rng.normal(size=s) for s in
                    ((9,6),(6,4),(4,6),(4,4),(1,4),(6,4),(4,6))]
    h=h@h.T+np.eye(4)
    inv=np.linalg.inv(h)
    p=rng.random((9,9))
    p/=p.sum(1,keepdims=True)
    a=x@w+v
    delta=p@(x@(w@h+e)+v@h)@(inv@o+j)-p@a@o
    exact=p@(x@e@inv@o+a@h@j+x@e@j)
    np.testing.assert_allclose(exact,delta,atol=2e-12)
    assert np.linalg.norm(delta-(exact-p@(np.ones((9,1))@v)@h@j))>1e-3


def test_plane_quarter_extremes():
    from tri_quant.gauge_3way import _quarter, attention_cuts
    assert _quarter(.25,4096)==2.**1022
    assert _quarter(4.,-4300)==2.**-1073
    with pytest.raises(FloatingPointError):
        _quarter(1.,4096)
    eye=np.eye(4)
    for e in (550,-550):
        g,h=attention_cuts(np.ldexp(eye,e),np.ldexp(eye,-e),eye,eye,[1.]*4,'lr')
        np.testing.assert_allclose(np.ldexp(g,e),eye,atol=1e-12)
        np.testing.assert_allclose(h,eye,atol=1e-12)


def test_outer_zeros_are_not_cut_modes():
    eye=np.eye(3)
    a=np.vstack((eye,np.zeros(3)))
    x,z=diagonal_chain(a,eye,a.T,[1.]*3,'joint')
    assert np.isfinite([x,z]).all()
    for index,axis in [(0,1),(1,0),(1,1),(2,0)]:
        fs=[eye.copy() for _ in range(3)]
        fs[index].swapaxes(0,axis)[0]=0.
        with pytest.raises(np.linalg.LinAlgError):
            diagonal_chain(*fs,[1.]*3,'joint')


def test_exponent_and_endpoint_boundaries():
    from tri_quant.modules import block_scale
    k=torch.arange(-28,28,dtype=torch.float32)
    peak=6*torch.exp2(k)
    for side in (-1,0,1):
        m=peak if not side else peak.nextafter(torch.full_like(peak,side*torch.inf))
        e,step=block_scale(m)
        assert torch.equal(e,k+int(side>0))
        assert torch.equal(step,torch.exp2(e))
        w=torch.zeros(56,32)
        w[:,0]=m
        w[:,1]=.5*torch.exp2(k)
        out=quantize(w)
        assert torch.equal(out[:,0]==6*step,torch.full((56,),side<=0))
        assert torch.equal(out[:,1]==0,torch.full((56,),side>0))


@pytest.mark.parametrize('method',['safe','bounded'])
def test_cached_vs_direct(method):
    from tri_quant.modules import _mlp_maps,mlp_gains
    import hashlib
    direct=Toy().eval()
    cached=copy.deepcopy(direct)
    cache=[]
    with torch.no_grad():
        _mlp_maps(direct,batch(),'joint',cache=cache)
        gains=mlp_gains(cache,method)
        for v,raw in zip(gains,cache):
            assert torch.equal(v,torch.tensor(np.clip(raw**.25,.5,2.),dtype=torch.float32))
    fold_(direct,batch(),method=method)
    fold_(cached,batch(),method=method,maps=gains)
    def digest(m):
        return hashlib.sha256(b''.join(t.numpy().tobytes() for t in m.state_dict().values())).digest()
    assert digest(direct)==digest(cached)


@pytest.mark.parametrize('fault',['spectrum','plane','mlp','residual','cap','prefix','order'])
def test_diagnostic_mutations(fault):
    if not (ROOT/'code/report.py').exists():
        pytest.skip('requires archived observations')
    from reductions import read,validate_primary,ordered_digest
    if fault=='order':
        doc=read('confirm')['loss']['joint_vo'][0]
        before=ordered_digest(doc)
        mean=math.fsum(doc)
        doc[0],doc[1]=doc[1],doc[0]
        assert math.fsum(doc)==mean and before!=ordered_digest(doc)
        return
    p=read('primary')
    row=p['layers'][0]['rows']
    o=row['orient']['scales']
    if fault=='spectrum':
        o['heads'][0]['s'][0]*=2
    elif fault=='plane':
        o['heads'][0]['plane'][0]*=.99
    elif fault=='mlp':
        o['z'][2]*=1.001
    elif fault=='prefix':
        p['clean']['safe']['causal']=1.e-7
    else:
        for k in ('joint','joint_grid'):
            h=row[k]['solver']['head'][0]
            if fault=='cap':
                h.update(iterations=48,cap=True,residual=.2)
            else:
                h['residual']=1.
    with pytest.raises(ValueError):
        validate_primary(p)
