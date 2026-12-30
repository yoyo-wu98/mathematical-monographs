"""Retrospective depth controls, no timing or change to the primary lock."""
from pathlib import Path
import json
import math
import sys
import numpy as np
from study import context, D, BUDGETS, UltrametricPrefixAttention, mse, softmax


def snapshot(kind, seed, validation):
    x, v, qs = context(seed, 4096, kind)
    index = UltrametricPrefixAttention(x, values=v)
    # Trace profile uses keys alone, once per snapshot. The reducer
    # applies the same cut rule to these rises before selecting errors.
    rises = (np.trace(index.scatter, axis1=1, axis2=2) / D).tolist()
    records = []
    for f in ((10,) if validation else BUDGETS):
        k = round(4096*f/100)
        for i, q in enumerate(qs):
            truth = softmax(x @ (q/math.sqrt(D))) @ v
            errors = {}
            for allocator in (("proportional",) if validation else ("proportional","minimax")):
                errors[allocator] = [
                    mse(index(q, None, k, cut=d, allocator=allocator, offsets="balanced",
                              estimator="ratio"), truth) for d in (5, 6, 7)]
            records.append([f, i, errors])
    return dict(kind=kind, seed=seed, rises=rises, records=records)


def run():
    kinds = ("hier","mixed","irregular")
    validation = [snapshot(name, seed, True) for name in kinds for seed in range(601,606)]
    test = []
    for name in kinds:
        start = 701 if name == "hier" else 801
        test.extend(snapshot(name, seed, False) for seed in range(start,start+5))
    return dict(validation=validation, test=test)


if __name__ == "__main__":
    data = run()
    with Path(sys.argv[1]).open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",",":"))
    print("depth controls:",sum(len(c["records"]) for rows in data.values() for c in rows),
          "query-budget records")
