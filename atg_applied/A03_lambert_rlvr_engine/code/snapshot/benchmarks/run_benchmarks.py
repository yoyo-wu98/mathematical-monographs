"""Offline CPU benchmark. No provider inference; no generated program is executed."""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from heapq import heapify, heapreplace
import json
from math import exp, log, sqrt
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lambert_rlvr import (__version__, CollapseMonitor, EmpiricalBayes, Rates, SpectralEnvelope,
                          discrete_rate, log_failure_bound)
from lambert_rlvr.scheduler import SerialPolicy
from lambert_rlvr import LongitudinalProbe, ContinuousCalibration, ContinuousLLRScheduler
if __package__:
    from .frontier import frontier, NATIVE_SHA
    from .paired_stress import paired_stress
else:
    from frontier import frontier, NATIVE_SHA
    from paired_stress import paired_stress

SEED = 18092026
FIXTURE = Path(__file__).with_name("replay.jsonl")
CELLS = {
    "easy": (Rates(.95, .05, .5), 16),
    "medium": (Rates(.90, .15, .15), 64),
    "hard": (Rates(.85, .20, .03), 256),
    "tail": (Rates(.80, .30, .005), 2048),
}
DEPTHS = (3, 5, 9, 13, 17, 25, 33)
TARGET = .70


class Tape:
    """All policies see the same latent proposals and potential call bits."""
    def __init__(self, rng, cap, rates, corr=0., pool=None, native=False):
        n = cap//2
        if pool is None:
            y = rng.random(n) < rates.q
        else:
            self.indices = rng.integers(0, len(pool), n)
            draw = pool[self.indices]
            y = draw[:, 0].astype(bool)
        self.y = y.tolist()
        if native:
            self.scores = draw[:, 1]
            prob = self.scores
        else:
            prob = np.where(y, rates.p, rates.e)
            if corr:
                # With probability corr, a whole item's retests are locked.
                prob = np.where(rng.random(n) < corr, rng.random(n) < prob, prob)
            self.scores = None
        self.prob, self.rng = prob, rng
        self.bits = rng.random((n, 36)) < prob[:, None]
        self.stream = self.bits.tolist()
        self.sums = self.bits.cumsum(axis=1, dtype=np.uint8)

    def bit(self, i, j):
        row = self.stream[i]
        if j >= len(row):
            row.extend((self.rng.random(j+1-len(row)+32) < self.prob[i]).tolist())
        return row[j]


def fixed(tape, cap, k, strict=False):
    n = cap//(k+1)
    if not n:
        return (0, 0, 0)
    scores = tape.sums[:n, k-1]
    i = int(scores.argmax())
    # Majority uses strongest count, falling back to best count if none pass.
    win = tape.y[i] and (not strict or scores[i] == k)
    return int(win), n*k, n*(k+1)


def ucb(tape, cap):
    # UCB with predeclared horizon, one bit per arm then spend the remainder.
    n = max(1, cap//6)
    bonus = 2*log(cap)
    arms = [(-float(tape.stream[i][0])-sqrt(bonus), i, int(tape.stream[i][0]), 1)
            for i in range(n)]
    heapify(arms)
    for _ in range(cap-2*n):
        _, i, h, t = arms[0]
        h += tape.bit(i, t)
        t += 1
        heapreplace(arms, (-h/t-sqrt(bonus/t), i, h, t))
    _, i, _, _ = max(arms, key=lambda a: (a[3], a[2], -a[1]))
    return int(tape.y[i]), cap-n, cap


def serial(tape, cap, policy=None):
    """Unit-price fast path; same decision kernel and best-terminal fallback."""
    best, winner = -float("inf"), None
    up, down = (policy.up, policy.down) if policy else (1., 1.)
    i = calls = spent = 0
    while spent+2 <= cap:
        h = t = 0
        spent += 1
        while spent < cap:
            h += tape.bit(i, t)
            spent += 1
            calls += 1
            t += 1
            d = (policy.decision(h, t) if policy else
                 (1 if 2*h-t >= 3 else -1 if 2*h-t <= -2 else 0))
            if d:
                break
        score = h*up-(t-h)*down
        if d > 0:
            return int(tape.y[i]), calls, spent
        if score > best:
            best, winner = score, i
        i += 1
    return int(tape.y[winner]), calls, spent


def methods(tape, cap, oracle, online):
    out = {"BoN-1": fixed(tape, cap, 1), "naive": serial(tape, cap),
           "UCB": ucb(tape, cap), "oracle": serial(tape, cap, oracle),
           "online": serial(tape, cap, online)}
    for k in DEPTHS:
        if k+1 <= cap:
            out["majority-"+str(k)] = fixed(tape, cap, k)
            out["AND-"+str(k)] = fixed(tape, cap, k, True)
    return out


def summary(x):
    a = np.asarray(x, float)
    p, bits, cost = map(float, a.mean(axis=0))
    n = len(a)
    # For independent binary trials; use cluster intervals separately on replay.
    z = 1.96
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return dict(n=n, wins=int(a[:, 0].sum()), pass1=p, error=1-p,
                calls=bits, cost=cost, ci=[center-half, center+half])


def select(rows, split):
    """Tune depth and cap on prefix only, randomize between adjacent caps."""
    groups = defaultdict(list)
    for (c, name), data in rows.items():
        kind = name.split("-")[0] if name.startswith(("majority-", "AND-")) else name
        a = np.array(data, float)
        groups[kind].append((c, name, a[:split].mean(axis=0), a[split:]))
    return groups


def match(options, rng):
    # Lowest mean total cost on the tuning lower hull, including exact matches.
    feasible = []
    for a in options:
        if a[2][0] >= TARGET:
            feasible.append((a[2][2], 1., a, a))
        for b in options:
            if a[2][0] < TARGET < b[2][0]:
                w = (b[2][0]-TARGET)/(b[2][0]-a[2][0])
                feasible.append((a[2][2]*w+b[2][2]*(1-w), w, a, b))
    if not feasible:
        return None
    _, w, a, b = min(feasible, key=lambda x: x[0])
    draw = rng.random(len(a[3])) < w
    s = summary(np.where(draw[:, None], a[3], b[3]))
    s["plan"] = [[a[0], a[1], w], [b[0], b[1], 1-w]]
    return s


def suite1(n, rng):
    results = {}
    for cell, (r, fixed_cap) in CELLS.items():
        print("1", cell, flush=True)
        caps = sorted({max(2, fixed_cap//k) for k in (1, 2, 4, 8, 16)} | {2*fixed_cap})
        cap = max(caps)
        eb = EmpiricalBayes(Rates(.85, .2, .08), strength=16)
        oracle = SerialPolicy(cap, 1, r)
        rows = defaultdict(list)
        split = n//4
        for i in range(n):
            if i % 128 == 0:
                online = SerialPolicy(cap, 1, eb.estimate())
            tape = Tape(rng, cap, r)
            for c in caps:
                for key, val in methods(tape, c, oracle, online).items():
                    rows[c, key].append(val)
            eb.observe(tape.y[0], tape.stream[0][0])
        grouped = select(rows, split)
        fixed_out, matched, curves = {}, {}, {}
        for method, options in grouped.items():
            chosen = max((a for a in options if a[0] == fixed_cap), key=lambda a: a[2][0])
            fixed_out[method] = dict(summary(chosen[3]), rule=chosen[1])
            matched[method] = match(options, rng)
            for c, name, tune, test in options:
                curves[f"{name}@{c}"] = dict(summary(test), tune=tune.tolist())
        results[cell] = dict(rates=asdict(r), estimate=asdict(eb.estimate()),
                             cap=fixed_cap, risk_floor=exp(log_failure_bound(fixed_cap, r)),
                             J=asdict(discrete_rate(r.p, r.e)), fixed=fixed_out,
                             matched=matched, curves=curves)
    return results


def stress(n, rng):
    out = {}
    r, cap = CELLS["hard"]
    for corr in (0., .4, 1.):
        print("2", corr, flush=True)
        settings = {"nominal": r}
        for ip in (-1, 1):
            for ie in (-1, 1):
                settings[f"p{ip*10:+} e{ie*10:+}"] = Rates(
                    r.p*(1+.1*ip), r.e*(1+.1*ie), r.q)
        rules = {k: SerialPolicy(cap, 1, v) for k, v in settings.items()}
        eb = EmpiricalBayes(Rates(.935, .18, .10), strength=16)
        samples = defaultdict(list)
        for i in range(n):
            if i % 64 == 0:
                adaptive = SerialPolicy(cap, 1, eb.estimate())
            tape = Tape(rng, cap, r, corr)
            for name, policy in {**rules, "adaptive": adaptive}.items():
                samples[name].append(serial(tape, cap, policy))
            eb.observe(tape.y[0], tape.stream[0][0])
        out[str(corr)] = dict(estimate=asdict(eb.estimate()), rules={
            name: dict(full=summary(a), early=summary(a[:n//4]), late=summary(a[-n//4:]))
            for name, a in samples.items()})
    return out


def replay(rng, reps):
    if sha256(FIXTURE.read_bytes()).hexdigest() != NATIVE_SHA:
        raise ValueError("replay checksum mismatch")
    rows = [json.loads(s) for s in FIXTURE.read_text().splitlines()]
    results = {}
    for domain in ("math", "code"):
        for native in (True, False):
            # Question split, never random trace split.
            label = domain+("-native" if native else "-channel")
            print("replay", label, flush=True)
            train, test = [], []
            for key, data in rows:
                if key.startswith(domain):
                    (train if int(key[-8:], 16) % 5 == 0 else test).append((key, data))
            eb = EmpiricalBayes(strength=10)
            for _, data in train:
                for y, s in data:
                    bit = s >= .10 if native else rng.random() < (.9 if y else .15)
                    eb.observe(bool(y), bool(bit))
            learned = eb.estimate()
            cap = 32
            frozen = SerialPolicy(cap, 1, learned)
            if native:
                calibration = [(y, [s]) for _, pool in train for y, s in pool]
                model = ContinuousCalibration(calibration, strength=len(calibration))
                positive = [model.llr(s[0]) for _, s in calibration if model.llr(s[0]) > 0]
                full = ContinuousLLRScheduler(model, A=float("inf"))
                early = ContinuousLLRScheduler(model, A=float(np.median(positive)))
            # Training-only q even for the known-channel reference.
            rates = learned if native else Rates(.9, .15, learned.q)
            reference = SerialPolicy(cap, 1, rates)
            samples = defaultdict(list)
            bins = defaultdict(lambda: defaultdict(list))
            zeros = 0
            for key, data in test:
                a = np.array(data, float)
                q = float(a[:, 0].mean())
                bucket = key.split("-")[1] if domain == "code" else (
                    "none" if q == 0 else "low" if q < .5 else "high")
                zeros += q == 0
                if native:
                    # Repeated scores are identical; no new evidence.
                    a[:, 1] = a[:, 1] >= .10
                for _ in range(reps):
                    tape = Tape(rng, cap, rates, pool=a, native=native)
                    scores = methods(tape, cap, reference, frozen)
                    scores["binary-v1"] = scores.pop("online")
                    if native:
                        del scores["oracle"]
                    else:
                        scores["channel-ref"] = scores.pop("oracle")
                    if native:
                        # Stronger raw score comparator; match tape by regenerating
                        # only its chosen indices stored below.
                        raw = np.array(data)[tape.indices, 1]
                        scores["ranked"] = (int(tape.y[int(raw.argmax())]), cap//2, cap)
                        scores["prefix-8"] = (int(tape.y[int(raw[:8].argmax())]), 8, 16)
                        for method, engine in (("LLR-all", full), ("LLR-early", early)):
                            result = engine.run(([s] for s in raw), cap//2)
                            scores[method] = (int(tape.y[result.index]), result.checks, 2*result.checks)
                    for name, score in scores.items():
                        if name.startswith(("majority-", "AND-")) and not name.endswith("-5"):
                            continue
                        samples[name].append(score)
                        bins[bucket][name].append(score)

            def clustered(a):
                s = summary(a)
                cluster = np.asarray(a, float)[:, 0].reshape(-1, reps).mean(axis=1)
                hw = 1.96*float(cluster.std(ddof=1))/sqrt(len(cluster))
                s.update(ci=[max(0., s["pass1"]-hw), min(1., s["pass1"]+hw)])
                return s
            results[label] = dict(train=len(train), test=len(test), zeros=zeros,
                                  initial=asdict(learned), traces=sum(len(a) for _, a in test),
                                  methods={k: clustered(a) for k, a in samples.items()},
                                  buckets={k: {m: clustered(s) for m, s in v.items()}
                                           for k, v in bins.items()})
    return results


def rlvr(paths, rng):
    """Three-mode tilt, variable clock and Gaussian refits. No trained LLM."""
    W, V, H = .12, .65, .98
    rates = np.array([V, W, H])
    horizon = 120
    second_rng = np.random.default_rng(SEED+17)
    summary_rows = defaultdict(list)
    examples = []
    for drift in (False, True):
        print("3", drift, flush=True)
        for path in range(paths):
            probe_sizes = (512, 32768)
            monitors = {n: CollapseMonitor(W, V, H, looks=horizon, persistence=2)
                        for n in probe_sizes}
            streams = {n: LongitudinalProbe(W, V, H) for n in probe_sizes}
            alarms, accuracy = {}, []
            initial = rng.uniform(.24, .44)
            hack = rng.uniform(.001, .008) if drift else 0.
            masses = np.array([initial, 1-initial-hack, hack])
            speed = rng.uniform(.13, .21)
            cov = np.eye(2)
            spec = SpectralEnvelope(cov)
            for step in range(horizon):
                accuracy.append(float(masses[0]))
                m1, m2 = float(masses@rates), float(masses@(rates*rates))
                # Matched-cost dashboard: independent items, one call each.
                for size, monitor in monitors.items():
                    x11, x10, _ = rng.multinomial(size, [m2, m1-m2, 1-m1])
                    w = monitor.observe(size, x11+x10, x11)
                    # Complete the same paired table without changing the tapes
                    # of the original snapshot experiment: draw 01 conditional on 0*.
                    x01 = second_rng.binomial(size-x11-x10, (m1-m2)/(1-m1))
                    if streams[size].observe(size, x11+x10, x11+x01, x11):
                        alarms.setdefault(f"longitudinal-{size}", step)
                    if w.alarm:
                        alarms.setdefault(f"paired-{size}", step)
                    rate = rng.binomial(2*size, m1)/(2*size)
                    name = f"dashboard-{size}"
                    if step == 0:
                        alarms[name+"-max"] = rate
                    peak = max(alarms[name+"-max"], rate)
                    alarms[name+"-max"] = peak
                    if peak-rate >= .05:
                        alarms.setdefault(name, step)
                if not path and drift:
                    examples.append([step, *map(float, masses), m1])
                x = rng.standard_normal((16, 2)) @ np.linalg.cholesky(cov).T
                cov = x.T@x/16
                spectrum = spec.update(16, covariance=cov)
                if spectrum.concentrated:
                    alarms.setdefault("spectral", step)
                # Nonstationary tilt. Rates and their semantic order remain fixed.
                clock = speed*(.85+.3*rng.random())*(1+.18*np.sin(step/9))
                masses *= np.exp(rates*clock)
                masses /= masses.sum()
            peak = int(np.argmax(accuracy))
            collapse = next((i for i, v in enumerate(accuracy)
                             if max(accuracy[:i+1])-v >= .10), None)
            for name in ("dashboard-512", "paired-512", "dashboard-32768",
                         "paired-32768", "longitudinal-512", "longitudinal-32768", "spectral"):
                summary_rows[name].append((drift, alarms.get(name), peak, collapse))
    out = {}
    for name, rows in summary_rows.items():
        positives = [(a, p, c) for d, a, p, c in rows if c is not None]
        negatives = [a for d, a, p, c in rows if not d]
        leads = [c-a for a, p, c in positives if a is not None]
        out[name] = dict(events=len(positives), controls=len(negatives),
                         censored=paths-len(positives), alarms=len(leads),
                         before=sum(x > 0 for x in leads),
                         pre_peak=sum(a is not None and a < p for a, p, c in positives),
                         median_lead=float(np.median(leads)) if leads else None,
                         false=sum(a is not None for a in negatives))
    return dict(stats=out, example=examples, horizon=horizon)


def holdout(paths, *, robust=False):
    """Independent seed and clock; deliberately violate paired-probe assumptions."""
    rng = np.random.default_rng(31415926 if robust else 27182818)
    out = {}
    base = np.array([.65, .12, .98])
    for mode in ("clean", "drift", "shared-10%", "valid+3pp"):
        alarms, leads = 0, []
        events = early = 0
        probe_rates = base.copy()
        if mode == "valid+3pp":
            probe_rates[0] += .03
        for _ in range(paths):
            h = rng.uniform(.001, .008) if mode == "drift" else 0.
            v = rng.uniform(.24, .44)
            masses = np.array([v, 1-v-h, h])
            detector = LongitudinalProbe(.12, .65, .98, rate_slack=.03 if robust else 0.,
                                         correlation_cap=.1 if robust else 0.)
            peak, collapse = v, None
            for i in range(120):
                peak = max(peak, masses[0])
                if collapse is None and peak-masses[0] >= .10:
                    collapse = i
                if detector.first_alarm is None:
                    m, m2 = masses@probe_rates, masses@(probe_rates**2)
                    if mode == "shared-10%":
                        m2 = .9*m2+.1*m
                    a, b, c, _ = rng.multinomial(512, [m2, m-m2, m-m2, 1-2*m+m2])
                    detector.observe(512, a+b, a+c, a)
                masses *= np.exp(base*(.09 if i < 30 else .23))
                masses /= masses.sum()
            alarms += detector.first_alarm is not None
            if collapse is not None:
                events += 1
                if detector.first_alarm is not None:
                    leads.append(collapse-(detector.first_alarm-1))
                    early += leads[-1] > 0
        out[mode] = dict(paths=paths, events=events, alarms=alarms, early=early,
                         median=float(np.median(leads)) if leads else None)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"benchmarks"/"results.json")
    args = parser.parse_args()
    if args.quick and args.output == ROOT/"benchmarks"/"results.json":
        args.output = ROOT/"benchmarks"/"quick.json"
    n, paths, reps = (128, 4, 1) if args.quick else (2048, 128, 12)
    streams = [np.random.default_rng(x) for x in np.random.SeedSequence(SEED).spawn(4)]
    result = dict(version=__version__, seed=SEED, trials=n, paths=paths, reps=reps,
                  replay=replay(streams[0], reps), suite1=suite1(n, streams[1]),
                  suite2=stress(n, streams[2]), suite3=rlvr(paths, streams[3]),
                  holdout=holdout(paths), robust=holdout(paths, robust=True),
                  frontier=frontier(FIXTURE), paired=paired_stress(paths),
                  ordered=paired_stress(paths, ordered=True))
    from report import render
    for path, data in [(args.output, json.dumps(result, indent=2, allow_nan=False)+"\n"),
                       (args.output.with_suffix(".md") if args.quick or args.output != ROOT/"benchmarks"/"results.json"
                        else ROOT/"BENCHMARK_REPORT.md", render(result))]:
        path.write_text(data)
        b = path.read_bytes()
        print(path, len(b), sha256(b).hexdigest(), b.splitlines()[0])


if __name__ == "__main__":
    main()
