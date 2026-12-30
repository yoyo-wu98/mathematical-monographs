"""CPU microbenchmarks, regression witnesses, and raw corpus preparation."""
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
from pathlib import Path
import hashlib
import sys
import json
import re
import statistics
from time import perf_counter
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tt_shampoo import apply, solve, diagnose, pack, unpack
from archive import Archived as TTShampoo, diagnose


def prepare(path):
    raw = Path(path).read_bytes()
    s = raw.decode("utf-8-sig")
    t = re.sub("[^a-z]+"," ",s[s.index("Alice was beginning"):s.rindex("THE END")].lower()).strip()
    data = bytes((" abcdefghijklmnopqrstuvwxyz").index(c) for c in t)
    assert hashlib.sha256(data).hexdigest() == "bd60ecebe17ac69c7915826f997144c7a5f5bc1a2894cbc76bc8b6ac92d67830"
    return data


def witness():
    cases = []
    for j in (np.diag([1.,-1.]), np.array([[0.,-1.],[1.,0.]])):
        g = np.array([[1.,2.],[3.,-4.]])
        terms = [(np.eye(2),np.eye(2)),(.8*j,j)]
        x = solve(terms,g)
        h = np.eye(4)+.8*np.kron(j,j)
        scores = np.linalg.cholesky(h).T.reshape(-1,2,2)
        diag, fitted = diagnose(scores)
        cases.append(dict(x=x.tolist(), info=diag,
                          fit=apply(fitted,g).tolist()))
    return cases


def probe(n):
    rng = np.random.default_rng(n+21)
    def mat():
        x = rng.normal(size=(n,n))
        return x@x.T/n+.5*np.eye(n)
    terms = [(mat(),mat()),(mat(),mat())]
    g = rng.normal(size=(n,n))
    scores = rng.normal(size=(8,n,n))
    def bench(f):
        f()
        times = []
        for _ in range(11):
            t = perf_counter()
            for _ in range(5):
                f()
            times.append((perf_counter()-t)*2e5)
        return statistics.median(times)
    result = dict(n=n, fit_us=bench(lambda: diagnose(scores)),
                  solve_us=bench(lambda: solve(terms,g)))
    for name in ("float64","fp16","int8"):
        if name == "float64":
            decoded = terms
            size = 32*n*n
        else:
            blocks = [pack(x,name) for pair in terms for x in pair]
            size = sum(q.nbytes+e.nbytes for q,e in blocks)
            a,b,c,d = map(unpack,blocks)
            decoded = [(a,b),(c,d)]
        x = solve(decoded,g)
        result[name] = dict(residual=float(np.linalg.norm(apply(terms,x)-g)/np.linalg.norm(g)),
                            bytes=size)
    return result


if __name__ == "__main__":
    if len(sys.argv) == 2:
        assert prepare(sys.argv[1]) == (ROOT/"data/alice.bin").read_bytes()
        print("Corpus tokens match")
    else:
        out = ROOT/"evidence/probes.json"
        with out.open("x") as f:
            json.dump(dict(cases=witness(), sweep=[probe(n) for n in (8,16,32,64)]),
                      f, sort_keys=True, indent=2, allow_nan=False)
        print(out.name,len(out.read_bytes()),out.read_text())
