"""Independent floor, state-transition and charging oracles."""
from decimal import Decimal as D, localcontext
from itertools import product
import math
import warnings
import numpy as np
import pytest
from benchmarks import attribution as at
from lambert_rlvr import Rates, CollapseMonitor, log_failure_bound, bellman


def direct_floor(r,C,price):
    # High-precision stationary equation for the primal ratio, independent
    # of the KL tangent certificate. The tested roots exceed 1e-21.
    with localcontext() as ctx:
        ctx.prec = 115
        p,e,q,c,a = map(D,(r.p,r.e,r.q,C,price))
        d = (e*(e/p).ln()+(1-e)*((1-e)/(1-p)).ln())/a
        left,right = D(0),D(16)
        for _ in range(230):
            x = (left+right)/2
            w = (-x).exp()
            u = 1-q+q*w
            g = -u.ln()/q
            if (d+x)*w > u*g:
                left = x
            else:
                right = x
        assert 0 < x < 16
        return (1-q).ln()-q*g*(c*d+(1+c).ln())/(d+x)


@pytest.mark.parametrize("r,c,a",[(r,c,1) for r,c in at.rb.CELLS.values()]+[
    (Rates(.75,.25,.2),2*10**32,10**32),
    (Rates(.9,.15,.5),4*10**40,10**40),
    (Rates(2e-40,1e-40,.5),10**40+2,1)])
def test_floor_direction(r,c,a):
    ref = direct_floor(r,c,a)
    val = D(log_failure_bound(c,r,a))
    assert val <= ref and ref-val < D("1e-13")


def test_feasible_policies():
    r = Rates(.75,.25,.2)
    assert math.exp(log_failure_bound(2*10**32,r,10**32)) <= .72
    r = Rates(.9,.15,.5)
    assert math.exp(log_failure_bound(4*10**40,r,10**40)) <= 1-r.q-r.q*(1-r.q)*(r.p-r.e)
    k = 10**40
    r = Rates(2e-40,1e-40,.5)
    fail = .5-(math.exp(k*math.log1p(-r.e))-math.exp(k*math.log1p(-r.p)))/4
    assert math.exp(log_failure_bound(k+2,r)) <= fail < .442
    for r,_ in at.rb.CELLS.values():
        for c in range(1,6):
            assert math.exp(log_failure_bound(c,r)) <= bellman(c,r,resume=True)[0]


@pytest.mark.parametrize("typ",[int,np.uint16,np.uint32,np.int64,np.uint64])
@pytest.mark.parametrize("looks",[None,120])
def test_count_parity(typ,looks):
    a,b = [CollapseMonitor(.12,.65,.98,looks=looks,persistence=2) for _ in range(2)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        total = 0
        for n in (32767,32768,40000,60000,65535):
            for data in ((n,16000,9000),(n,n//2,n//3),(n,n//2)):
                want = a.observe(*data)
                got = b.observe(*map(typ,data))
                total += n*(len(data)-1)
                assert want == got and got.calls == n*(len(data)-1)
                assert type(got.calls) is int and type(b.calls) is int
                assert b.calls == total and vars(a)==vars(b)


def test_atomicity(monkeypatch):
    m = CollapseMonitor(.12,.65,.98,looks=2,persistence=2)
    data = (60000,30000,20000)
    m.observe(*data)
    before = vars(m).copy()
    for bad in [(True,0),(2,False),(3,2,0.),(3,1,2),(0,0),(-1,0),(2,3)]:
        with pytest.raises(ValueError):
            m.observe(*bad)
        assert vars(m)==before
    def fail(*args,**kw):
        raise ArithmeticError("snapshot failed")
    with monkeypatch.context() as patch:
        patch.setattr(CollapseMonitor,"snapshot",fail)
        with pytest.raises(ArithmeticError):
            m.observe(*data)
        assert vars(m)==before
    assert m.observe(*data).alarm
    assert (m.t,m.calls,m.streak)==(2,240000,2)
    with pytest.raises(RuntimeError):
        m.observe(*data)
    assert (m.t,m.calls,m.streak)==(2,240000,2)


def test_exhaustive_short_depths():
    # Three arms. Upper envelope counted independently from the final argmax.
    with at.engine() as run:
        for k in (1,2,3):
            bits = np.array(list(product([0,1],repeat=3*k))).reshape(-1,3,k)
            y = bits[:,:,0]
            # The shared kernel reserves cap/2 arms for possible serial rules.
            padded = np.pad(bits,((0,0),(0,3),(0,0)))
            out = run(padded[:,:,0],padded,[[3*(k+1),k,mode,0,0,0,0,0] for mode in range(3)])
            counts = bits.sum(axis=2)
            best = np.maximum.accumulate(counts,axis=1)
            prior = np.column_stack((np.full(len(bits),-1),best[:,:-1]))
            prefixes = np.concatenate((np.zeros((*y.shape,1)),bits.cumsum(2)[:,:,:-1]),axis=2)
            calls = (prefixes+k-np.arange(k)>prior[:,:,None]).sum(axis=(1,2))
            assert (out[:,:,3]==counts.argmax(axis=1)[:,None]).all()
            assert (out[:,2,1]==calls).all()
            assert (out[:,2,2]==calls+(prior<k).sum(axis=1)).all()


def test_menu_and_interval_gate():
    assert at.DEPTHS==(1,2,3,5,9,13,17,25,33)
    def classify(feasible=True,delta=0.,cost=0.):
        reps=[]
        for i in range(16):
            r={k:dict(p=.7,bits=3.,cost=5.,feasible=True) for k in at.PANEL}
            r["short"].update(p=.7+delta,cost=5.+cost,feasible=feasible or i>0)
            reps.append(r)
        return at.paired_short(reps)["liveD"]["comparableCost"]
    assert classify()=="unresolved"
    assert classify(False,cost=-1)=="unmatched"
    assert classify(delta=.03,cost=1)=="unmatched"
    assert classify(cost=1)=="higher" and classify(cost=-1)=="lower"
