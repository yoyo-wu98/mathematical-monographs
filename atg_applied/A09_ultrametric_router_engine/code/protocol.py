"""Fixed design shared by replay and the standard-library auditor."""
from hashlib import sha256
from random import Random
from statistics import mean
import math

METHODS = ("plain switch bias zero tree cap gain guard once clock "
           "treeBias guardBias guardSwitch").split()
# Extension is disjoint from the original pilot and its pooled objective.
MATCHED = ["bias", "guardBias", "onceBias", "gainBias", "linearBias", "flatTune"]
ETAS = (.003, .01, .03, .1, .3)
BIAS = ("bias", "treeBias", "guardBias", "onceBias", "gainBias", "linearBias", "flatTune")
PILOTS, SEEDS = [37, 73], [101, 202, 303, 404, 505]
PILOT, STEPS = 32, 192
GRID = [(lr, eta, gain) for i, lr in enumerate((.003, .006, .009, .012))
        for j, eta in enumerate((.003, .01)) for gain in [(.54, .72)[(i+j) % 2]]]
MARGIN = .03
SEVERE = .90
FACTORS = [1, 1.25, 1.5, 2]
SIZES = dict(train=4096, validation=128, test=1024)


def blocks(directory, final):
    seen, data, info = set(), {}, {}
    for name, size in SIZES.items():
        if name == 'test' and not final:
            continue
        raw = (directory / (name + '.txt')).read_bytes()
        chunks = [raw[i:i+65] for i in range(0, len(raw)-64, 65)]
        Random(1709).shuffle(chunks)
        selected = []
        for c in chunks:
            if c not in seen:
                seen.add(c)
                selected.append(c)
            if len(selected) == size:
                break
        if len(selected) != size:
            raise ValueError("insufficient unique blocks")
        stream = data[name] = b"".join(selected)
        info[name] = dict(stream=sha256(raw).hexdigest(),
                          blocks=sha256(stream).hexdigest(), count=size)
    return data, info


def select(rows):
    # One joint setting to keep every factorial contrast matched.
    scores = []
    for j in range(len(GRID)):
        group = [r for r in rows if r["config"] == j]
        cv = mean(math.sqrt(mean((8*x/sum(layer)-1)**2 for x in layer))
                  for r in group if r["method"] in BIAS for layer in r["load"])
        scores.append(mean(mean(r["losses"]) for r in group) + .05*cv)
    return scores.index(min(scores)), scores

def flat_choice(rows):
    scores = []
    for eta in ETAS:
        group = [r for r in rows if r["eta"] == eta]
        cv = mean(math.sqrt(mean((8*x/sum(layer)-1)**2 for x in layer))
                  for r in group for layer in r["load"])
        scores.append(mean(mean(r["losses"]) for r in group) + .05*cv)
    return ETAS[scores.index(min(scores))], scores
