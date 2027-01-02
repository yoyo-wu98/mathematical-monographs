"""Re-run the CPU ledger in memory; compare all trial fields except elapsed time."""
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
import run_benchmarks_c as bench


def replay():
    if not __debug__:
        raise RuntimeError("enable assertions")
    b = json.loads((ROOT/"evidence/benchmarks_c.json").read_bytes())
    assert b["dataset_sha256"]==bench.digest
    for task in ("factor","rosen","full","mini"):
        x,grad,loss,_,_,_ = bench.problem(task,1 if task in ("full","mini") else 100,101,"val",0)
        np = bench.np
        d = np.random.default_rng(42).standard_normal(x.shape)
        d /= np.linalg.norm(d)
        if task=="mini":
            stream = np.random.default_rng(np.random.SeedSequence(101).spawn(2)[1])
            ids = stream.choice(bench.train,64,replace=False)
            def loss(w):
                a = np.tanh(bench.Z[ids] @ w[:64]) @ w[64:].T
                return np.mean(np.log(np.exp(a).sum(1))-a[bench.Y[ids]>0])
        fd = (loss(x+1e-5*d)-loss(x-1e-5*d))/2e-5
        observed = np.sum(grad(x)*d)
        np.testing.assert_allclose(observed,fd,rtol=1e-6,atol=2e-8)
        print(task,"directional residual",abs(observed-fd),flush=True)
    with bench.threadpool_limits(limits=1):
        fresh = bench.experiment()
    assert len(fresh)==len(b["rows"])
    for i,(r,q) in enumerate(zip(fresh,b["rows"])):
        assert set(q)==set(r)
        for k in q:
            if k!="ms":
                assert r[k]==q[k],(i,k,r[k],q[k])
    print("MATCH",len(fresh),"rows excluding ms")
    with TemporaryDirectory() as d:
        try:
            bench.ROOT = Path(d)
            for folder in ("paper","benchmarks"):
                (bench.ROOT/folder).mkdir()
            bench.figures(bench.summary(fresh))
            for p in bench.ROOT.glob("*/*"):
                assert p.read_bytes()==(ROOT/p.relative_to(bench.ROOT)).read_bytes(),p.name
                print("MATCH",p.name)
            ET.parse(bench.ROOT/"benchmarks/varstep_chart.svg")
        finally:
            bench.ROOT = ROOT


if __name__=="__main__":
    replay()
