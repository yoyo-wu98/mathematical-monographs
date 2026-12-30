"""Public experimental design and selection; standard library only."""
from statistics import fmean
from itertools import product
from pathlib import Path

# Resolve by release shape, never by cwd or the name of the parent.
HERE = Path(__file__).resolve().parent
OPEN = HERE if (HERE / "__init__.py").is_file() else HERE / "open"


DEV = (211, 223)
TEST = (307, 331, 353)
GRID = dict(A=(.002, .004), D=(.01, .04), E=(.04, .16, .64))
BASE = dict(A="Q1", D="Ref", E="Raw")
ATT = "Q1 Fold1 Q8 Clip Compress Cap Hard Fixed Matched Fold MidNone MidHard MidFold".split()
DEPTH = "Ref Muon P25 RMS P75 P100 Shrink Exact".split()
DAMP = "Raw SameFull SameGate CrossFull CrossGate".split()
FILES = ("alice.bin", "oz.bin", "DESIGN.md", "dev.jsonl", "selection.json", "test.jsonl")

def design(frozen=None):
    if frozen is None:
        for k in GRID:
            for rate, seed in product(GRID[k], DEV):
                yield k, BASE[k], rate, seed
        return
    for seed in TEST:
        for family, arms in (("A", ATT), ("D", DEPTH)):
            for arm in arms:
                yield family, arm, frozen[family], seed
        for rate in (frozen["E"], .64 if frozen["E"] != .64 else .16, 2.56):
            for arm in DAMP if rate != 2.56 else DAMP[1:3]:
                yield "E", arm, rate, seed

def select(rows):
    if sorted(tuple(r["spec"]) for r in rows) != sorted(design()):
        raise ValueError("incomplete development grid")
    ans = {}
    for k, rates in GRID.items():
        def scores(x):
            return [r["curve"][-1]["val"] for r in rows if r["status"]=="ok"
                    and r["spec"][0]==k and r["spec"][2]==x]
        ans[k] = min((fmean(scores(x)),x) for x in rates if len(scores(x))==len(DEV))[1]
    return ans

def eta_decay(spec):
    k, arm, lr, _ = spec
    power = dict(P25=.25, RMS=.5, P75=.75, P100=1., Shrink=.5, Exact=.5).get(arm, 0.)
    eta = lr * (0.5 ** power)
    return eta, (.01 * lr / eta if arm=="Shrink" else .01)
