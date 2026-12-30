"""Fixed finite pools: every generation exactly once, no repeated-score retests."""
from hashlib import sha256
import json
from math import ceil, inf, log, sqrt

import numpy as np

from lambert_rlvr import ContinuousCalibration, ContinuousLLRScheduler, EmpiricalBayes, Rates
from lambert_rlvr.scheduler import SerialPolicy
if __package__:
    from .prepare_steps import partition
else:
    from prepare_steps import partition

NATIVE_SHA = "cb9eda055c668c650ba2225db3bd10a0ba76ed38840646a20bf5cf0868338673"
STEP_SHA = "239dff9bab4d000e6dcb5a58bfc175ca7252c115fa1384928e4411f64a65fa54"


def _load(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"changed input: {path}")
    rows = list(map(json.loads, data.splitlines()))
    if len(dict(rows)) != len(rows):
        raise ValueError("duplicate problem")
    return dict(rows)


def split(native, steps, domain, local):
    parts = {"fit": {}, "calibrate": {}, "test": {}}
    for k, rows in native.items():
        if not k.startswith(domain+"-"):
            continue
        group = partition(k)
        if not local and group == "fit":
            group = "calibrate"
        labels, raw = zip(*rows)
        streams = steps[k] if local else [[s] for s in raw]
        if len(streams) != len(rows) or not all(streams):
            raise ValueError("unaligned scores")
        # Precommit one score/label-blind ordering to break source-order ties.
        order = sorted(range(len(rows)), key=lambda i: sha256(f"R2:{k}:{i}".encode()).digest())
        parts[group][k] = ([labels[i] for i in order], [streams[i] for i in order])
    return parts


def binary(streams, policy, cut):
    """v1 kernel and fallback; move on at trace end, never synthesize extra bits."""
    best, winner, checks = -inf, None, 0
    for i, seq in enumerate(streams):
        h = 0
        for j, score in enumerate(seq, 1):
            checks += 1
            h += score >= cut
            decision = policy.decision(h, j)
            if decision:
                break
        if decision > 0:
            return i, checks, "accepted"
        evidence = h*policy.up - (j-h)*policy.down
        if evidence > best:
            best, winner = evidence, i
    return winner, checks, "fallback"


def raw(streams, product=False):
    def score(seq):
        return sum(log(max(s, 1e-300)) for s in seq) if product else sum(seq)/len(seq)
    return max(range(len(streams)), key=lambda i: score(streams[i])), sum(map(len, streams)), "rank"


class Grid:
    """Fit and lock all thresholds before any test labels are used."""
    def __init__(self, calibration, local):
        train = [(y, seq) for labels, streams in calibration.values()
                 for y, seq in zip(labels, streams, strict=True)]
        self.model = ContinuousCalibration(train, strength=len(train))
        self.local = local
        m = self.model
        scores = [x for _, seq in train for x in seq]
        self.cut = float(np.median(scores)) if local else .1
        # Binary-v1 surrogate only: all steps weight p,e (long traces
        # contribute more bits); use trace-level m.q, not eb.q. Unlike
        # production calibration these are NOT iid first-check audits.
        eb = EmpiricalBayes(strength=10)
        for y, seq in train:
            for s in seq:
                eb.observe(bool(y), bool(s >= self.cut))
        r = eb.estimate()
        self.policy = SerialPolicy(32, 1, Rates(r.p, r.e, m.q))
        # Quantiles of positive terminal evidence, not of test outcomes.
        evidence = [sum(m.llr(x, j) for j, x in enumerate(seq))/(1+(len(seq)-1)*m.rho)
                    for _, seq in train]
        positive = [x for x in evidence if x > 0]
        self.exits = {f"LLR-q{q}": float(np.quantile(positive, q/100)) if positive else inf
                      for q in (25, 50, 75, 90)}

    def decisions(self, streams):
        full = sum(map(len, streams))
        yield "raw-full", raw(streams)
        yield "binary-v1", binary(streams, self.policy, self.cut)
        if self.local:
            yield "raw-product", raw(streams, product=True)
            for n in (1, 2, 4):
                yield f"prefix-{n}", raw([s[:n] for s in streams])
        for fraction in (.25, .5, 2/3):
            if self.local:
                subset = [s[:ceil(len(s)*fraction)] for s in streams]
            else:
                subset = streams[:ceil(len(streams)*fraction)]
            suffix = f"{100*fraction:.0f}%"
            yield "fixed-"+suffix, raw(subset)
            out = ContinuousLLRScheduler(self.model, A=inf, B=inf).run(subset, full)
            yield "LLR-prefix-"+suffix, (out.index, out.checks, out.status)
        for name, a in {"LLR-all": inf, **self.exits}.items():
            out = ContinuousLLRScheduler(self.model, A=a, B=inf if name == "LLR-all" else .5
                                         ).run(streams, full)
            yield name, (out.index, out.checks, out.status)

    def evaluate(self, pools):
        records = {}
        for labels, streams in pools.values():
            for name, (i, checks, how) in self.decisions(streams):
                if i is None or not 0 < checks <= sum(map(len, streams)):
                    raise AssertionError("missing winner or invalid charge")
                records.setdefault(name, []).append((labels[i], checks, how == "fallback"))
        reference = np.array(records["raw-full"])
        n = len(reference)
        rows = {}
        for name, record in records.items():
            arr = np.array(record)
            wins, checks, fallbacks = map(int, arr.sum(axis=0))
            delta = arr[:, 0]-reference[:, 0]
            hw = 1.96*float(delta.std(ddof=1))/sqrt(n)
            rows[name] = dict(wins=wins, n=n, pass1=wins/n, checks=checks,
                              ratio=int(reference[:, 1].sum())/checks, fallbacks=fallbacks,
                              gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                              delta_ci=[float(delta.mean()-hw), float(delta.mean()+hw)])
        return rows


def nondominated(rows):
    return [k for k, a in rows.items() if not any(
        b["wins"] >= a["wins"] and b["checks"] <= a["checks"]
        and (b["wins"] > a["wins"] or b["checks"] < a["checks"]) for b in rows.values())]


def frontier(fixture):
    native = _load(fixture, NATIVE_SHA)
    steps = _load(fixture.with_name("step_scores.jsonl"), STEP_SHA)
    if native.keys() != steps.keys():
        raise ValueError("problem mismatch")
    result = {}
    for local in (False, True):
        for domain in ("math", "code"):
            name = domain + ("-local" if local else "-native")
            parts = split(native, steps, domain, local)
            grid = Grid(parts["calibrate"], local)
            cal = grid.evaluate(parts["calibrate"])
            # Preselect a single operating point on calibration only.
            eligible = [k for k, a in cal.items() if k.startswith("LLR-")
                        and 1.5 <= a["ratio"] <= 4]
            pick = max(eligible, key=lambda k: (cal[k]["wins"], -cal[k]["checks"]),
                       default=None)
            test = grid.evaluate(parts["test"])
            result[name] = dict(
                counts={k: [len(v), sum(len(y) for y, _ in v.values())] for k, v in parts.items()},
                split_sha={k: sha256("\n".join(sorted(v)).encode()).hexdigest()
                           for k, v in parts.items()},
                zero=sum(not any(y) for y, _ in parts["test"].values()),
                q=grid.model.q, rho=grid.model.rho, depth_fits=len(grid.model.by_step),
                binary_cut=grid.cut, exits=grid.exits, calibration=cal,
                selected=pick, test=test, pareto=nondominated(test))
    return result
