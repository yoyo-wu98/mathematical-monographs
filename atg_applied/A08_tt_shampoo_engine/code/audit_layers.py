"""Post-selection replay of every forced TT2 run; not used by the gate."""
import bench
import json
import hashlib
import numpy as np
from tt_shampoo.spectrum import score_inflation

def audit():
    test = json.loads((bench.PATH/"net_test.json").read_bytes())["records"]
    data = bench.corpus("test")
    out = []
    original = bench.diagnose
    def measure(g):
        a = np.asarray(g,dtype=float)
        # Exact small realignment SVD for evaluation only, not the fit/solve.
        _,m,n = a.shape
        realigned = np.einsum("tij,tkl->ikjl",a,a).reshape(m*m,n*n)
        s = np.linalg.svd(realigned,compute_uv=False)
        info, terms = original(g)
        full = score_inflation(a)
        rows.append(dict(exact=float(s[1]/s[0]),projected=info["ratio"],
                         proxy=info["proxy"],KT=full["ratios"][0]))
        return info,terms
    bench.diagnose = measure
    for r in test:
        if r["method"]!="TT2":
            continue
        rows = []
        z = bench.train(r["task"], r["seed"], "TT2", r["lr"], data)
        assert z["loss"] == r["loss"] and z["diag"] == r["diag"]
        names = (("qkv","out","up","down") if r["task"]=="attention"
                 else ("left","right","mix"))
        for k,v in zip(names,rows,strict=True):
            out.append(dict(task=r["task"],layer=k,seed=r["seed"],**v))
    p = bench.PATH/"layers.json"
    with p.open("x") as f:
        json.dump(out,f,allow_nan=False,sort_keys=True)
    print(p.name,len(p.read_bytes()),hashlib.sha256(p.read_bytes()).hexdigest(),p.read_bytes()[:32])
    for k in sorted(set(i["layer"] for i in out)):
        a = [i for i in out if i["layer"]==k]
        print(k,*(float(np.mean([i[z] for i in a])) for z in ("exact","projected","proxy","KT")))
    print("windows",len(out),"ratio gate disagreements",sum(
        (v["projected"]>=.5)!=(v["exact"]>=.5) for v in out),
        "inflation disagreements",sum((v["proxy"]>1.05)!=(v["KT"]>1.05) for v in out))


if __name__=="__main__":
    audit()
