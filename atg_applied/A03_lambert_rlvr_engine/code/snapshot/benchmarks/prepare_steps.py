"""Optional CPU-only rebuild of local step scores from the two pinned sources."""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log1p, sqrt
from pathlib import Path
import re
import zlib

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

if __package__:
    from .prepare_replay import collect, read
else:
    from prepare_replay import SOURCES, collect, read

HERE = Path(__file__).resolve().parent


def partition(key):
    # Preserve the v1 outer split; the other 32 hash bits partition training.
    if int(key[-8:], 16) % 5:
        return "test"
    return "fit" if int(key[-16:-8], 16) % 5 < 3 else "calibrate"


def features(traces):
    """Sparse lexical step and running-prefix features. No future text."""
    rows, cols, values = [], [], []
    size = 8192
    i = 0
    for seq, _ in traces:
        history = Counter()
        for j, text in enumerate(seq):
            tokens = re.findall(r"\w+|[^\w\s]", text.lower())
            terms = tokens + [a+" "+b for a, b in zip(tokens, tokens[1:])]
            current = Counter(zlib.crc32(t.encode()) % size for t in terms)
            history.update(current)
            for offset, bag in [(0, current), (size, history)]:
                norm = sqrt(sum(v*v for v in bag.values())) or 1
                for k, v in bag.items():
                    rows.append(i)
                    cols.append(k+offset)
                    values.append(v/norm)
            rows.extend([i]*3)
            cols.extend([size*2, size*2+1, size*2+2])
            values.extend([1., .25*log1p(j), .25*log1p(len(text))])
            i += 1
    return csr_matrix((values, (rows, cols)), shape=(i, size*2+3))


def fit(X, y, weights):
    y, weights = np.array(y), np.array(weights)
    def objective(b):
        z = X @ b
        penalty = b.copy()
        penalty[-3] = 0  # intercept
        return (weights @ (np.logaddexp(0, z)-z*y) + .5*(penalty @ penalty),
                X.T @ (weights*(expit(z)-y)) + penalty)

    result = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def build(loader=read):
    traces = defaultdict(list)

    def capture(key, steps, labels):
        if not steps:
            raise ValueError("empty math trace")
        # Never expose an evaluation annotation to the scorer.
        traces[key].append((steps, labels if partition(key) == "fit" else None))

    rows, removed = collect(loader, capture)
    native = dict(map(json.loads, (HERE/"replay.jsonl").read_text().splitlines()))
    if rows != native:
        raise ValueError("candidate order, outcome or native score mismatch")
    output = {}
    for domain in ("math", "code"):
        keys = sorted(k for k in traces if k.startswith(domain))
        train, index, labels, weights = [], [], [], []
        cursor = 0
        for k in keys:
            if partition(k) != "fit":
                continue
            for (seq, human), (valid, _) in zip(traces[k], rows[k], strict=True):
                train.append((seq, None))
                if domain == "math":
                    # Exact text alignment; skip unrated, neutral and unseen suffixes.
                    for j, (text, step) in enumerate(zip(seq, human)):
                        rating = next((a["rating"] for a in step["completions"]
                                       if a["text"] == text), None)
                        if rating in (-1, 1):
                            index.append(cursor+j)
                            labels.append(int(rating == 1))
                            weights.append(1.)
                else:
                    # Weak prefix supervision from TRAINING grades only, not
                    # independent line-correctness labels or executed tests.
                    index.extend(range(cursor, cursor+len(seq)))
                    labels.extend([valid]*len(seq))
                    weights.extend([1/len(seq)]*len(seq))
                cursor += len(seq)
        b = fit(features(train)[index], labels, weights)
        print(domain, "fit traces", len(train), "labeled steps", len(index),
              "positives", sum(labels))
        for k in keys:
            scores = expit(features(traces[k]) @ b)
            output[k] = []
            i = 0
            for seq, _ in traces[k]:
                output[k].append(scores[i:i+len(seq)].round(8).tolist())
                i += len(seq)
            assert i == len(scores)
    return "".join(json.dumps([k, output[k]], separators=(",", ":"))+"\n"
                   for k in sorted(output)).encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=HERE/"step_scores.jsonl")
    args = cli.parse_args()
    args.output.write_bytes(build())
    data = args.output.read_bytes()
    print(args.output.resolve(), len(data), sha256(data).hexdigest(), data.splitlines()[0][:80])
