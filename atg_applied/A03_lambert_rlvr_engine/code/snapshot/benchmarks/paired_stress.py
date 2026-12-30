"""Fresh common paths and contemporaneous semantic holdouts, simulation only."""
import numpy as np
from scipy.stats import beta

from lambert_rlvr import LongitudinalProbe, TwoStageProbe

SEED = 49260117
ORDERED_SEED = 73014119
HORIZON = 120
WORLDS = ("clean", "shared-10%", "valid+3pp", "joint-switch", "drift", "drift-switch")


def law(x, corr):
    joint = x*x+corr*x*(1-x)
    return np.stack((joint, x-joint, x-joint, 1-2*x+joint), axis=-1)


def counts(x):
    a, b, c, _ = x
    return int(a+b), int(a+c), int(a)


def path(rng, world, ordered):
    """V,W,H laws; only the simulator and evaluation see latent masses."""
    base = np.array([.65, .12, .98])
    h = rng.uniform(.001, .008) if world.startswith("drift") else 0.
    v = rng.uniform(.24, .44)
    masses = np.array([v, 1-v-h, h])
    peak, collapse = v, None
    monitors = {
        "v1-composite": LongitudinalProbe(.12, .65, .98, rate_slack=.03, correlation_cap=.1),
    }
    if ordered:
        monitors["v2-ordered"] = TwoStageProbe(ordered_joint=True)
    else:
        monitors.update({"v2-170": TwoStageProbe(), "v2-512": TwoStageProbe()})
    # Generate all potential observations even after crossing, so different
    # stopping rules cannot change another world's random draws.
    for i in range(HORIZON):
        peak = max(peak, masses[0])
        if collapse is None and peak-masses[0] >= .10:
            collapse = i+1
        rates = base.copy()
        corr = .1 if world == "shared-10%" else 0.
        if world == "valid+3pp":
            rates[0] += .03
        if world.endswith("switch"):
            rates[:2] += (.03 if (i//9) % 2 else -.03)
            corr = .1 if i % 13 < 8 else 0.
        dist = law(rates, corr)
        small, large = [], []
        n = 256 if ordered else 170
        for probs in (masses @ dist, dist[1], dist[0]):
            first = rng.multinomial(n, probs)
            small.append(counts(first))
            large.append(counts(first+rng.multinomial(512-n, probs)))
        monitors["v1-composite"].observe(512, *large[0])
        if ordered:
            monitors["v2-ordered"].observe(256, small[0], None, small[2])
        else:
            monitors["v2-170"].observe(170, *small)
            monitors["v2-512"].observe(512, *large)
        masses *= np.exp(base*(.09 if i < 30 else .23))
        masses /= masses.sum()
    return collapse, monitors


def paired_stress(paths, *, ordered=False):
    root = ORDERED_SEED if ordered else SEED
    results = {}
    for world, seed in zip(WORLDS, np.random.SeedSequence(root).spawn(len(WORLDS))):
        print("matched probes", world, flush=True)
        rng = np.random.default_rng(seed)
        n = paths if world.startswith("drift") else 4*paths
        stats = {}
        for _ in range(n):
            collapse, monitors = path(rng, world, ordered)
            for name, m in monitors.items():
                row = stats.setdefault(name, dict(paths=n, calls=m.calls//HORIZON,
                    events=0, alarms=0, false=0, early=0, leads=[], watch=0))
                row["events"] += int(collapse is not None)
                row["watch"] += int(getattr(m, "first_watch", None) is not None)
                if m.first_alarm is not None:
                    row["alarms"] += 1
                    if collapse is not None:
                        row["leads"].append(collapse-m.first_alarm)
                        row["early"] += int(m.first_alarm < collapse)
                    elif not world.startswith("drift"):
                        row["false"] += 1
        for row in stats.values():
            leads = row.pop("leads")
            row["median"] = float(np.median(leads)) if leads else None
            if not world.startswith("drift"):
                k = row["false"]
                row["upper95"] = float(beta.ppf(.95, k+1, n-k)) if k < n else 1.
        results[world] = stats
    return dict(seed=root, horizon=HORIZON, worlds=results)
