"""Paired synthetic benchmark, one CPU thread, static indexes."""
import os
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
from pathlib import Path
import json
import math
import sys
from time import perf_counter_ns as now
from statistics import median
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultrametric_router.prefix_attention import UltrametricPrefixAttention, softmax

D, Q = 32, 24
METHODS = ("dense", "top", "window", "stride", "cluster", "lloyd",
           "prefix", "selected", "fixed", "median", "proxy")


def sample(seed, n, kind):
    rng = np.random.default_rng([seed, n])
    def field():
        if kind == "flat":
            return rng.normal(size=(n, D))
        y = np.zeros((n, D))
        for groups, var in ((4, .30), (16, .35), (64, .25), (n, .10)):
            nodes = rng.normal(size=(groups, D))
            y += math.sqrt(var) * np.repeat(nodes, n//groups, axis=0)
        return y
    keys, values = field(), field()
    queries = rng.normal(size=(Q, D)) * 2.5
    return keys, values, queries


def kmeans(x, groups):
    centers = x[np.linspace(0, len(x)-1, groups, dtype=int)].copy()
    for _ in range(10):
        labels = ((centers**2).sum(1) - 2*x@centers.T).argmin(1)
        bins = [np.flatnonzero(labels == i) for i in range(groups)]
        for i, ids in enumerate(bins):
            if len(ids):
                centers[i] = x[ids].mean(0)
    return centers, bins


def bench(seed, n, kind):
    x, y, qs = sample(seed, n, kind)
    depth = n.bit_length()-1
    mid = depth//2
    groups = 1 << mid
    start = now()
    index = UltrametricPrefixAttention(x, values=y)
    t1 = now()
    auto = UltrametricPrefixAttention(x, values=y, order="median")
    t2 = now()
    centers, bins = kmeans(x, groups)
    t3 = now()
    flat = x.reshape(groups, -1, D).mean(1)
    t4 = now()
    build = [(b-a)/1e6 for a, b in zip((start,t1,t2,t3), (t1,t2,t3,t4))]
    all_ids = np.arange(n)
    records = []
    for frac in (5, 10, 20):
        k = round(n*frac/100)
        def query(name, q):
            if name in ("prefix", "median", "selected", "fixed", "proxy"):
                obj = auto if name == "median" else index
                mode = {"selected": "selected", "proxy": "minimax"}.get(name, "ratio")
                z, p = obj.attend(q, None, k, return_plan=True, estimator=mode,
                                  cut=mid if name == "fixed" else None)
                return z, p["indices"], p["cut"]
            t = q / math.sqrt(D)
            if name == "dense":
                return softmax(x @ t) @ y, all_ids, 0
            if name == "top":
                s = x @ t
                idx = np.argpartition(-s, k-1)[:k]
                return softmax(s[idx]) @ y[idx], idx, 0
            if name == "window":
                idx = np.concatenate((all_ids[:4], all_ids[n-k+4:]))
            if name == "stride":
                idx = np.arange(k)*n//k
            if name == "cluster":
                order = np.argsort(-(flat @ t))
                idx = (order[:math.ceil(k*groups/n),None]*(n//groups)
                       + np.arange(n//groups)).ravel()[:k]
            if name == "lloyd":
                order = np.argsort(-(centers @ t))
                parts, left = [], k
                for i in order:
                    parts.append(bins[i][:left])
                    left -= len(parts[-1])
                    if not left:
                        break
                idx = np.concatenate(parts)
            return softmax(x[idx] @ t) @ y[idx], idx, 0

        for name in METHODS:
            query(name, qs[0])
        for j, q in enumerate(qs):
            w = softmax(x @ (q / math.sqrt(D)))
            truth, best = w @ y, int(w.argmax())
            for name in np.random.default_rng([seed, frac, j]).permutation(METHODS).tolist():
                elapsed = []
                for _ in range(3):
                    start = now()
                    z, ids, cut = query(name, q)
                    elapsed.append(now()-start)
                assert len(np.unique(ids)) == len(ids) == (n if name == "dense" else k)
                assert np.all((ids >= 0) & (ids < n))
                hit = int(best in ids)
                records.append([frac, j, name, float(np.mean((truth-z)**2)), hit,
                                float(w[best]), float(w[ids].sum()), median(elapsed), cut])
    return dict(kind=kind, n=n, seed=seed, build_ms=build, records=records)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rows = []
    for n in (1024, 4096):
        for kind in ("hier", "flat"):
            for seed in (701, 702, 703, 704, 705):
                rows.append(bench(seed, n, kind))
                print(n, kind, seed, len(rows[-1]["records"]), flush=True)
    with out.open("x") as f:
        json.dump(dict(numpy=np.__version__, rows=rows), f, allow_nan=False)
        f.write("\n")
