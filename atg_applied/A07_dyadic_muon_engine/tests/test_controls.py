"""Protocol regressions for paired interventions and semantic evidence checks."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import dyadic_muon as dm

ROOT = Path(__file__).resolve().parent
if ROOT.name=="tests":
    ROOT = ROOT.parent
    sys.path.insert(0,str(ROOT/"code"))
DATA = ROOT/"evidence" if (ROOT/"evidence").is_dir() else ROOT
import controls
import audit_study as audit
import benchmark as b
import study as s


def data(name):
    return json.loads((DATA/name if DATA!=ROOT else ROOT/Path(name).name).read_bytes())


def test_mix_policy_and_work():
    rows = data("r3/mix.json")
    for arm in ("MixOff","MixOn","GSR"):
        opt = controls.mix_factory([torch.nn.Parameter(torch.ones(8,8))],arm+"-MXFP4",.004,201)
        g = opt.param_groups[0]
        assert g["schedule"]=="mix" and g["accumulator_bits"]==32
        assert g["guard"]==(arm!="MixOff") and g["recovery"]==("all" if arm=="GSR" else "none")
        assert g["stochastic_rounding"] and not g["exponent_separation"] and not g["compensate"]
        assert not g["master_bits"] and not g["error_feedback_bits"]
        r = controls.matrix_row("tied",10,201,arm)
        assert r in rows and r["svds"]==(101 if arm=="GSR" else 0)
    bad = controls.matrix_row("tied",1000,203,"MixOff")
    assert bad["loss"] is None and bad in rows


def test_linear_certificate_no_svd():
    rng = np.random.default_rng(313)
    for shape in ((7,11),(11,7),(9,9)):
        for axis in (0,1):
            g = rng.standard_normal(shape)
            g -= g.mean(axis=axis,keepdims=True)
            g[0,0] += 1.e-8
            y = dm.polar(g,"E4M3",recover=False)
            with patch.object(np.linalg,"svd",side_effect=AssertionError("SVD in bound")):
                r = controls.refined(g,y,axis)
            assert max(r["fro"],r["row"],r["col"])<=np.linalg.norm(g,2)+1.e-12
            q = dm.polar(g,schedule="wide")
            gain = np.linalg.norm(y-q)**2-np.linalg.norm(y-y.mean(axis=axis,keepdims=True)-q)**2
            assert gain+1.e-12>=r["lower"]>=controls.null_probe.certificate(g,y,axis)["lower"]


def test_identical_proposals_and_bounds():
    picks = data("r3/choices.json")
    bounds = data("r3/refinement.json")
    with patch.object(b,"DATA",DATA):
        net,opt,x = s.init("Alice","NoRank",502,.064,1)
        blocks = []
        opt.observe = blocks.append
        s.update(net,opt,x[0])
        for j,g in enumerate(blocks):
            for arm in ("Select","NoRank"):
                y,info = dm.polar(g,"E4M3",recover=False,compensate=arm=="NoRank",return_info=True)
                z = next(v for v in picks if (v["seed"],v["step"],v["block"],v["arm"])==(502,1,j,arm))
                assert z["selected"]==info["selected"]==5 and not info["escaped"]
            r = controls.refined(g,y,controls.p.axis(j))
            row = next(v for v in bounds if (v["seed"],v["block"])==(502,j))
            assert all(row[k]==v for k,v in r.items()) and r["lower"]>0


def test_tied_vocab_and_decoupled_decay():
    with patch.object(b,"DATA",DATA):
        net,_,x = s.init("Austen","Full",511,.064,1)
        assert torch.unique(x[0,:,:-1]).numel()==29
        net.double()
        net[-1].weight = net[0].weight
        b.ce(net,x[0]).backward()
        grad = net[0].weight.grad
        assert grad.sum(1).norm()<1.e-12*grad.norm()
    w = torch.nn.Parameter(torch.ones(2,2))
    opt = dm.DyadicMuon([w],lr=.25,weight_decay=.5)
    observed = []
    opt.observe = observed.append
    w.grad = torch.zeros_like(w)
    opt.step()
    np.testing.assert_equal(observed[0],np.zeros((2,2)))
    assert torch.equal(w,torch.full_like(w,.875))


def test_austen_token_support():
    with patch.object(b,"DATA",DATA):
        net,opt,x = s.init("Austen","Full",511,.064,1)
        blocks = []
        opt.observe = blocks.append
        s.update(net,opt,x[0])
        for j,expected in enumerate(((29,29),(29,32))):
            _,info = dm.polar(blocks[j],"E4M3",return_info=True)
            assert (info["rank_in"],info["rank_candidate"])==expected


def test_mutated_guard_rows():
    import pytest
    m = data("r2/stress.json")
    extra = data("r3/mix.json")
    old = {audit.matrix_key(r):r for r in data("runs/matrix.json")
           if r["fmt"]=="MXFP4" and r["arm"]=="SR"}
    g = next(r for r in m if r["arm"]=="GSR")
    for field,value in (("loss",g["initial"]),("bad_loss",True),("bad_grad",True),
                        ("bad_endpoint",True),("steps",47),("failure","x"),("failed_at",48),
                        ("initial",1.),("polar_calls",47),("fallbacks",4),("fallbacks",-1),
                        ("fallbacks",49),("fallbacks",5.0)):
        with patch.dict(g,{field:value}),pytest.raises(ValueError):
            audit.check_mix(m,extra,old)
    for r in m:
        if r["arm"]=="GSR":
            r["fallbacks"] = 0
    with pytest.raises(ValueError,match="GSR totals"):
        audit.check_mix(m,extra,old)


def test_mutated_direction_rows():
    import pytest
    g = data("r2/directions.json")
    picks = data("r3/choices.json")
    for step in (1,2,24,72,144):
        r = next(r for r in g if r["step"]==step and r["block"]==1)
        with patch.dict(r,rank=16 if step==1 else 15),pytest.raises(ValueError,match="rank by step"):
            audit.check_choices(g,picks)
    for arm in ("NoRank","Select"):
        with patch.dict(r["scores"],{arm:[0,0,0,0]}),pytest.raises(ValueError,match="score tie"):
            audit.check_choices(g,picks)
