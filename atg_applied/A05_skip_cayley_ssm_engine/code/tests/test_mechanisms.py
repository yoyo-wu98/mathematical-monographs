"""Independent regression cases for the mechanism experiments."""
import math
import pytest
import torch
from skip_cayley_ssm import scan, SkipRouter
from skip_cayley_ssm.cayley_state import unit
from skip_cayley_ssm.diagnostics import frame_losses
from run_benchmarks import TinyLM, text_batch, rng, swap_first
from learned import PLAN, Binding, batch, chars
from horizon import predict
from interventions import precision, moment_score


@pytest.mark.parametrize("dtype,x", [(torch.float32,4e-23),(torch.float32,1e35),
                                     (torch.float64,1.e-240),(torch.float64,1.e240)])
def test_scale(dtype,x):
    k = torch.tensor([x,0],dtype=dtype)[None,None,None]
    assert unit(k).flatten().tolist()==[1.,0.]
    assert not unit(0*k).any()
    t = torch.ones_like(k[...,:1])
    h = torch.eye(2,dtype=dtype)[None,None]
    _,s = scan(k,k,k*0,k,t,t*2,t*0,h)
    torch.testing.assert_close(s,torch.diag(torch.tensor([-1.,1.],dtype=dtype))[None,None])


def test_scaled_product():
    rows = precision()
    for r in rows:
        ref = r["reference"]
        if r["kind"]=="delta":
            assert ref==pytest.approx(r["steps"]*math.log10(.45),abs=1.e-9)
        if r["chunk"]==1:
            assert abs(ref-r["panel"])<(1.e-5 if r["bits"]==32 else 1.e-10)
        if r["bits"]==64 and r["chunk"]==32:
            assert abs(ref-r["panel"]) < 2.e-4
    # Do not require the cancellation error to be identical on different BLAS builds.


def test_compatibility_is_matrix_level():
    k = torch.tensor([[.6,.8],[1.,0.],[.8,.6]],dtype=torch.double)
    hit = torch.tensor([False,True,False])
    g = 1250/161
    a,b = frame_losses(k,hit,gain=g)
    assert a-b == pytest.approx((g*21/125)**2)
    assert abs(g*63/625)>0


def test_last_pin_counterexample():
    k = torch.eye(2)[[0,1,0]][None,None]
    keep = SkipRouter(2,1,policy="prefix")(k,k)[1]
    one = torch.ones_like(k[...,:1])
    def run(mask):
        return scan(k,k,k,k,.9*one,0*one,0*one,skip=mask)[1]
    delta = run(None)-run(keep)
    torch.testing.assert_close(delta[0,0],torch.diag(torch.tensor([1.81,.9])))
    assert float(delta.norm())>.81


@pytest.mark.parametrize("arm",["GLA","GDN","AllD","AllC","SkipC","SkipD"])
def test_mix_and_swaps(arm):
    torch.random.default_generator.manual_seed(92)
    x,y,q = text_batch(8,128,rng(6))
    cf,old,new = swap_first(x,q)
    assert torch.equal(cf[:,25:],x[:,25:]) and torch.equal(old,y[:,q[0]])
    assert torch.equal(cf[:,2:25:3].sort().values,x[:,2:25:3].sort().values)
    net = TinyLM(arm).double()
    with torch.inference_mode():
        a = net(x)
        p = net.mixer.proj
        p.weight[50::51]=0.
        p.bias[50::51]=-3.
        diff = (a-net(x)).abs().max()
        assert diff<1.e-12 if arm in ("GLA","GDN") else diff>1.e-3


@pytest.mark.parametrize("arm",PLAN)
def test_binding(arm):
    ids,v,q,y,alt,y2,j = batch(5,16,64,rng(101))
    assert torch.equal(ids.gather(1,j),q)
    assert torch.equal(alt.gather(1,j),y2) and torch.equal(v.gather(1,j),y)
    assert torch.equal(v[:,16:],alt[:,16:])
    model = Binding(arm).double()
    h = None
    for i in range(ids.size(1)):
        h = model.write(ids[:,i:i+1],v[:,i:i+1],h,start=i)
    torch.testing.assert_close(model.query(q,h),model(ids,v,q))
    if arm!="Full":
        assert sum(t[0].numel()*t.element_size() for t in h if t is not None)<=2568
    if arm=="Local":
        assert torch.equal(model(ids,v,q),model(ids,alt,q))


def test_uniform_circle_quadrature():
    # Integrate the degree-four polynomial exactly by 16 equally spaced points.
    g = rng(32)
    s,m = torch.randn(2,3,4,2,generator=g,dtype=torch.double)
    k,y = torch.randn(3,6,2,generator=g,dtype=torch.double),torch.randn(3,6,4,generator=g,dtype=torch.double)
    h,t = k.mT @ k,y.mT @ k
    assert torch.allclose(predict(s,m,h,t,0),moment_score(s,m,h,t))
    diffs = []
    for i in range(16):
        z = math.pi*i/8
        e = torch.tensor([math.cos(z),math.sin(z)],dtype=s.dtype)
        p = .995*(torch.eye(2)-.75*e.outer(e))
        def loss(x):
            return ((x @ p @ k.mT-y.mT)**2).sum((1,2))
        diffs.append(loss(m)-loss(s))
    torch.testing.assert_close(predict(s,m,h,t,1),torch.stack(diffs).mean(0),atol=1e-12,rtol=1e-12)


def test_chapter_split():
    tr,te = chars()
    assert len(tr)>100000 and len(te)>20000
    assert max(int(tr.max()),int(te.max()))==26
