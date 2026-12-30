"""Independent codec, chronology, loss and byte-count checks."""
import code
import torch
import pytest
from skip_cayley_ssm import __version__
from run_benchmarks import unit,rng
from storage import bank,lookup,encode,decode,cell
from packed import append,pack,unpack,size,Live
from learned import Binding,batch
from horizon import predict,plugin


def test_package_and_debugger():
    assert __version__=="0.3.0" and code.InteractiveConsole


@pytest.mark.parametrize("policy",["fifo","prefix"])
@pytest.mark.parametrize("codec",["raw","index","q8"])
def test_real_lookup(policy,codec):
    k = torch.eye(16)[None,:11]
    v = unit(torch.eye(8)-1/8)[torch.arange(11)%8][None]
    state,x,y = bank(k,v,4,codec,policy)
    q = torch.eye(16)[None,[10,8,0,4,2,15]]
    hit,found = lookup(state,q,codec)
    ids = [10,8] if policy=="fifo" else [0,2]
    assert q[hit].argmax(-1).tolist()==ids
    assert not found[~hit].any()
    tol = .5/127+1e-7 if codec=="q8" else 0
    torch.testing.assert_close(found[hit],v[0,ids],atol=tol,rtol=0.)
    start = 0 if policy=="fifo" else 4
    assert torch.equal(x,k[:,start:start+7])
    torch.testing.assert_close(y,v[:,start:start+7],atol=tol,rtol=0.)
    assert sum(z.untyped_storage().nbytes() for z in state)==4*dict(raw=97,index=66,q8=73)[codec]
    # A different unseen address, not a position in the target block.
    q[0,0,10] -= 1.e-5
    assert not lookup(state,q,codec)[0][0,0]


def test_incomplete_and_distortion():
    x = unit(torch.randn(1,6,8,generator=rng(1)))
    v = decode(encode(x,"q8"),"q8")
    assert 0<(x-v).abs().max()<=.5/127+1.e-7
    state,_,_ = bank(torch.eye(16)[None,:6],x,17,"q8","fifo")
    assert not lookup(state,torch.zeros(1,1,16),"q8")[0].any()


def test_budget_sweep():
    rows = cell(611,16,0,"early","simplex")
    assert len(rows)==13 and all(r["bytes"]<=1288 for r in rows)
    assert [r["mse"] for r in rows if r["slots"]==19]==[0.,0.]


def test_immutable_overflow_and_domains():
    x = torch.tensor([[255,0]])
    c = torch.tensor([[7,1]])
    state = append(None,x[:,:1],c[:,:1],2)
    append(state,x[:,1:],c[:,1:],2)
    assert size(state)==6 and state[0].tolist()==[[[255,7],[0,1]]]
    for i,y in ((x,c),(x+1,c),(x,c+1),(-x,c)):
        with pytest.raises(ValueError):
            append(state if i is x and y is c else None,i,y,2)
    assert state[1].item()==2 and state[0].tolist()==[[[255,7],[0,1]]]


@pytest.mark.parametrize("arm",["Full","All","Mute","Decay","Freeze","KV13"])
@torch.inference_mode()
def test_same_weights_both_worlds(arm):
    net = Binding(arm)
    i,v,q,_,alt,*_ = batch(3,16,512,rng(218))
    for y in (v,alt):
        state = pack(net,i,y)
        assert size(state)=={"Full":994,"KV13":28}.get(arm,530)
        assert torch.equal(net(i,y,q),net.query(q,unpack(net,state)))
        if net.d:
            filled = pack(net,i,y,True)
            assert size(filled)==1288 and filled[-1].tolist()==[387]*3
            assert torch.equal(filled[0],state[0])
            assert torch.equal(filled[1][...,0].long(),i[:,:387])


@torch.inference_mode()
def test_profile_storage_aliases():
    x = torch.ones(21)
    with Live([x]) as stat:
        y = x.clone()
        z = y.view(3,7)
        assert stat.peak==84
        w = z+1
        assert stat.peak==168
    assert w.sum()==42


def test_mean_product_direct():
    g = rng(84)
    s,u = torch.randn(2,3,2,5,generator=g,dtype=torch.double)
    x = torch.randn(3,12,5,generator=g,dtype=s.dtype)
    y = torch.randn(3,12,2,generator=g,dtype=s.dtype)
    h,t = x.mT @ x,y.mT @ x
    for r in (0,4,12,24):
        f = (.995*(1-.75/5))**r
        def loss(a):
            return (f*(x @ a.mT)-y).square().sum((1,2))
        torch.testing.assert_close(plugin(s,u,h,t,r),loss(u)-loss(s))
        if not r:
            torch.testing.assert_close(predict(s,u,h,t,r),plugin(s,u,h,t,r))
