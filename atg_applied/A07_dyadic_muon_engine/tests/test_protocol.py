"""Live controls complement the no-dependency replay."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import dyadic_muon as dm
import sys
# unittest discovery does not load pytest's conftest.
drivers = Path(__file__).resolve().parents[1]/"code"
if Path(__file__).resolve().parent.name=="tests":
    sys.path.insert(0,str(drivers))
import study as s
import probes as p
import benchmark as b

ROOT = Path(__file__).resolve().parent
if ROOT.name=="tests":
    ROOT = ROOT.parent
DATA = ROOT/"evidence" if (ROOT/"evidence").is_dir() else ROOT
OUT = DATA/"r2" if (DATA/"r2").is_dir() else DATA


def test_actual_factories():
    assert dm.__version__=="0.3.0"
    for arm in b.ARMS:
        g = b.make([torch.nn.Parameter(torch.ones(1))],arm,.01,1).param_groups[0]
        name = arm.split("-")[0]
        assert g["exponent_separation"]==(name in ("Scale","Dyadic"))
        assert g["error_feedback_bits"]==16*(name in ("EF","Dyadic"))
        assert g["stochastic_rounding"]==(name=="SR")
        assert g["accumulator_bits"]==(64 if name in ("Scale","Dyadic") else 32)
        if name=="Adam":
            assert g["adam"]  # does not call polar
            continue
        assert g["recovery"]==("all" if name=="Dyadic" else "none")
    design = json.loads((OUT/"design.json").read_text())
    for arm,c in design["controls"].items():
        g = s.factory([torch.nn.Parameter(torch.ones(2,2))],arm,.064,1).param_groups[0]
        assert {k:g[k] for k in c}==c


def test_digests_and_split_access():
    with patch.object(b,"DATA",DATA):
        offsets = json.loads((OUT/"offsets.json").read_text())
        for key,values in offsets.items():
            seed = int(key)
            name = "austen_train" if seed in (411,412,*range(511,516)) else "train"
            x = (DATA/(name+".txt")).read_bytes()
            ids = np.random.default_rng(10000+seed).integers(0,len(x)-48,(len(values),8))
            np.testing.assert_equal(ids,values)
        calls = []
        real = b.load
        def spy(name):
            calls.append(name)
            assert not name.endswith("test")
            return real(name)
        # Execute actual pilot entrypoints with real model, batch construction,
        # train and validation paths; skip update loops in the second driver.
        with patch.object(b,"load",spy):
            r = b.language("FP32",101,.064,True)
            assert calls==["train","val","val"] and "test" not in r
            old = DATA/"runs" if (DATA/"runs").is_dir() else DATA
            assert r["batches"]==next(t["batches"] for t in json.loads((old/"pilot.json").read_text()) if t["seed"]==101)
            for book,seed,prefix in [("Alice",401,""),("Austen",411,"austen_")]:
                calls.clear()
                with patch.object(s,"update",lambda net,opt,x:setattr(opt,"last",dict.fromkeys(s.COUNTERS,0))):
                    r = s.fit((book,"Full",seed,.064,True))
                assert calls==[prefix+k for k in ("train","val","val","val")]
                assert "test" not in r
                data = (DATA/(prefix+"train.txt")).read_bytes()
                h = hashlib.sha256()
                for row in offsets[str(seed)]:
                    for i in row:
                        h.update(np.frombuffer(data[i:i+49],np.uint8).astype("<i8").tobytes())
                assert r["batches"]==h.hexdigest()


def test_rare_strict_and_fast():
    class Draw:
        def __init__(self,n): self.n=n
        def random(self,shape): return np.full(shape,.375)
        def bytes(self,n): return self.n.to_bytes(n,"little")
    for n,expected in [(0,2.**126),(1,0.)]:
        assert dm.quantize([2.**-1074,2.**130],"MXFP4","SR",rng=Draw(n))[0]==expected
    assert dm.quantize(1.0625,"E4M3","SR",rng=Draw(0))==1.125


def test_cutoff_and_equal_rank_flip():
    for e,rank in [(-22,1),(-21,2)]:
        y,i = dm.polar(np.diag([1.,2.**e]),"E4M3",return_info=True)
        assert i["rank_in"]==rank and i["fallback"]==(rank==2)
        assert y[1,1]==rank-1
    x = [[1,17/16],[17/16,9/8]]
    y,i = dm.polar(x,"E4M3",return_info=True)
    assert i["rank_in"]==i["rank_candidate"]==2 and not i["fallback"]
    assert np.linalg.norm(y-dm.polar(x,"E4M3",schedule="wide"),2)>2


def test_recovery_work():
    for arm,calls in {"NoRank":[0,0],"Full":[3,3],"First":[3,0],"Later":[0,3],"Wide":[1,1]}.items():
        w = torch.nn.Parameter(torch.ones(2,2))
        o = s.factory([w],arm,.01,2)
        for count in calls:
            w.grad = torch.diag(torch.tensor([1.,2.**-14]))
            with patch.object(np.linalg,"svd",wraps=np.linalg.svd) as mock:
                o.step()
                assert mock.call_count==count


def test_precision_range_cross():
    for arm in ("BRaw","BScale","BRaw32","BScale32"):
        w = torch.nn.Parameter(torch.ones(1))
        o = s.factory([w],arm,.01,2)
        o.state[w]["moment"] = torch.ones(1)
        w.grad = torch.tensor([-.9])
        o.step()
        st = o.state[w]
        assert ("exponent" in st)==("Scale" in arm)
        assert np.ldexp(st["moment"].item(),st.get("exponent",0))==(0. if arm.endswith("32") else 1.6015625*2.**-26)


def test_first_null_axes_and_projection():
    with patch.object(b,"DATA",DATA):
        net,opt,x = s.init("Alice","NoRank",501,.064,1)
        blocks = []
        opt.observe = blocks.append
        s.update(net,opt,x[0])
        assert len(blocks)==26
        for j,g in enumerate(blocks):
            a = p.axis(j)
            assert g.shape[a]==16
            assert np.linalg.norm(g.mean(axis=a)) < 1.e-6*np.linalg.norm(g)
            z = dm.polar(g,"E4M3",recover=False)
            t = z-z.mean(axis=a,keepdims=True)
            assert np.linalg.norm(t.mean(axis=a))<1.e-12


def test_erasure_and_sr_boundary():
    assert dm.polar([[1.]],"E4M3",steps=1,guard=False,compensate=False,schedule="raw").item()==.6875
    assert dm.quantize(1+3*2.**-9,"BF16","SR",seed=4)==1
    assert dm.quantize(1+3*2.**-9,"BF16")==1+2.**-7


def test_rational_and_trajectory_lengths():
    witness = json.loads((DATA/"witness.json").read_text())
    for fmt,rows in witness.items():
        for key,seq in rows.items():
            if key.startswith("unit:"):
                assert len(seq)==12
                guard = key=="unit:True"
                for step,value in enumerate(seq,1):
                    assert dm.polar([[1.]],fmt,steps=step,guard=guard,
                        compensate=guard,exponent_separation=guard).item()==value
            elif key.startswith("cycle:"):
                assert len(seq)==41
            else:
                assert len(seq)==33


def test_pe_and_selection_are_independent():
    z = np.array([[1.,.33],[.21,.034]])
    y = dm.polar(z,"E4M3",schedule="pe",guard=False,compensate=False)
    ref = dm.quantize(z,"E4M3")
    ref = dm.quantize(ref/np.linalg.norm(ref),"E4M3")
    from dyadic_muon.polar_lowprec import PE
    for a,b0,c in PE:
        gram = ref@ref.T
        ref = dm.quantize(a*ref+(b0*gram+c*(gram@gram))@ref,"E4M3")
    np.testing.assert_equal(y,ref)
    for rule in ["mix","raw"]:
        finals = [dm.polar(z,"E4M3",schedule=rule,guard=g,compensate=False,
                           recover=False,return_info=True) for g in (False,True)]
        assert not any(log["fallback"] for _,log in finals)
        def score(x):
            return np.linalg.norm(x@x.T-np.eye(2))
        assert score(finals[1][0])<=score(finals[0][0])


def test_visibility_budget():
    for arm in ["Full","Cheap","First","Wide","Both","Master16","PE"]:
        w = torch.nn.Parameter(torch.ones(4,7))
        opt = s.factory([w],arm,.064,1)
        w.grad = torch.ones_like(w)
        opt.step()
        assert opt.memory()==dict(n=28,packed=114,decoded=336)
