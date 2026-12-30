"""Independent scalar oracles and regression cases for the follow-up."""
import math
import warnings
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import attribution as at, contrasts as ct, prefix, history
from benchmarks import run_benchmarks as rb
from lambert_rlvr import Rates, solve, lambert, LongitudinalProbe, TwoStageProbe, bellman


@pytest.mark.parametrize("q",[.1,.2])
def test_weak(q):
    r = Rates(.500000001,.5,q)
    exact = -.5*math.log1p(-4*(r.p-.5)**2)
    assert math.isclose(r.D,exact,rel_tol=1e-13,abs_tol=0)
    for rule in (solve(8,r),solve(10,r,error=.05)):
        assert 0 < rule.B < 3e-9 and rule.K>10**18
        assert 0<rule.efficiency.lower<=rule.efficiency.upper<=r.D
    for price in (1e17,5e17,1e40,1e200):
        b,i = lambert(price)
        assert math.isclose(b,math.sqrt(2/price),rel_tol=2e-9,abs_tol=0)
        assert math.isclose(i*price,1,rel_tol=5e-9,abs_tol=0)


@pytest.mark.parametrize("typ",[np.uint16,np.uint64])
def test_unsigned(typ):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a,b = [LongitudinalProbe(.12,.65,.98) for _ in range(2)]
        for args in [(512,100,100,25),(60000,50000,50000,40000)]:
            a.observe(*args)
            b.observe(*map(typ,args))
            assert a.calls==b.calls and a.log_e==b.log_e
        with pytest.raises(ValueError):
            b.observe(*map(typ,(512,500,500,20)))


def test_compiled_vs_scalar():
    rng = np.random.default_rng(84)
    C = 128
    tapes = [rb.Tape(rng,C,rb.CELLS["medium"][0]) for _ in range(35)]
    for tape in tapes:
        for i in range(C//2):
            tape.bit(i,C-1)
    y = [t.y for t in tapes]
    bits = [[s[:C] for s in t.stream] for t in tapes]
    policies = [rb.SerialPolicy(C,1,r) for r,_ in rb.CELLS.values()]
    with at.engine() as loop:
        for start in range(3):
            a,b = policies[start:start+2]
            rules = dict(at.options([2,8,16,64,128],a,b))
            data = loop(y,bits,list(rules.values()))
            for j,(key,rule) in enumerate(rules.items()):
                c,k,mode,u,d,A,B,K = rule
                if k:
                    out = [history.count(t,c,k,key[0]) for t in tapes]
                    assert np.array_equal(data[:,j,3],[t.sums[:c//(1+k),k-1].argmax() for t in tapes])
                else:
                    def dec(h,n):
                        z = h*u-(n-h)*d
                        f = 8e-15*(1+n*max(u,d))
                        return 1 if z>=A-f else -1 if z<=-B+f or n>=K else 0
                    pol = SimpleNamespace(up=u,down=d,decision=dec)
                    out = [rb.serial(t,c,pol) for t in tapes]
                    if mode:
                        out = [(w*int(v[4]),bits,cost) for (w,bits,cost),v in zip(out,data[:,j])]
                assert np.array_equal(data[:,j,:3],out),key
        assert loop([[1,1]],[[[1],[1]]],[[4,0,0,1,1,3,2,4]]) is None
        with pytest.raises(ValueError):
            loop([[1]],[[[0]]],[[6,0,0,1,1,2,1,9]])


def test_tiny_and_fixed_fallback():
    r = Rates(.75,.25,.2)
    assert at.tiny(r,2,"opt")==Fraction(1,5)
    for c in range(2,8):
        opt = at.tiny(r,c,"opt")
        assert opt<=1-bellman(c,r,resume=True)[0]
        assert opt>=at.tiny(r,c,"best")>=at.tiny(r,c,"abstain")
    assert at.choose([0,1],np.array([[.4,1,2],[.6,2,3]]))==(1,1,1.,False)
    assert at.choose([0,1],np.array([[.4,1,2],[1.,2,3]]))[2]==pytest.approx(.5)


def test_matched_wealth():
    y = ct.fresh(np.random.default_rng(33),"delayed",4)
    prod,bounded = ct.factors(y[:,:,2],y[:,:,3])
    wealth = ct.cross(prod)
    heavy = ct.cross(bounded,True)
    for i,row in enumerate(y):
        p = TwoStageProbe(ordered_joint=True)
        for j,(_,_,a,b,*_) in enumerate(row):
            p.observe(256,(int(a),)*3,None,(int(b),)*3)
            assert abs(p.log_e-wealth[i,j])<2e-10
            # Independent weighted suffix sum at early looks.
            if j<12:
                suffix = np.flip(bounded[i,:j+1],axis=0).cumsum(0)[::-1]
                total = sum(np.exp(s).mean()/((k+1)*(k+2)) for k,s in enumerate(suffix))
                assert math.isclose(math.log(total+1/(j+2)),heavy[i,j],abs_tol=1e-10)


def test_counts_and_tie():
    x = [[.6,.9],[.6,.3],[.2,.1]]
    assert prefix.decide(x,[2]*3,("zero","short",None),True)==(0,0,0,0,1)
    assert prefix.decide(x,[2]*3,("hybrid","gap",.2),True)[:4]==(0,3,2,0)
    assert prefix.decide(x,[2]*3,("raw","r",.6),True)[:4]==(0,1,0,1)
    assert prefix.decide(x,[2]*3,("fixed","fixed-half","half"),True)[0]==0


@pytest.mark.parametrize("local",[True,False])
def test_holdout_flip(local):
    fr = prefix.fr
    native = fr._load(rb.FIXTURE,fr.NATIVE_SHA)
    steps = fr._load(rb.FIXTURE.with_name("step_scores.jsonl"),fr.STEP_SHA)
    for d in ["math","code"]:
        original = prefix.panel(native,steps,d,local)
        flipped = {k:[[1-y,x] for y,x in rows] if fr.partition(k)=="test" else rows
                   for k,rows in native.items()}
        other = prefix.panel(flipped,steps,d,local)
        for key in ("chosen","pick","split","select"):
            assert original[key]==other[key]
        for name,v in original["test"]["rows"].items():
            z = other["test"]["rows"][name]
            for key in ("checks","wasted","exits","belowCap"):
                assert v[key]==z[key]
            assert all(x+y==original["test"]["n"] for x,y in zip(v["wins"],z["wins"]))
