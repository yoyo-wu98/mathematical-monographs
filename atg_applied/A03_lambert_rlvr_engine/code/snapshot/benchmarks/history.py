"""Recover the original randomized cap draws without perturbing tape extension."""
from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from . import run_benchmarks as rb


def count(tape, cap, k, mode):
    n = cap//(1+k)
    expected = int(tape.sums[:n,k-1].argmax())
    winner,best,calls = None,-1,0
    for i in range(n):
        h = 0
        for j in range(1,k+1):
            calls += 1
            h += tape.bit(i,j-1)
            if mode=="pruned" and h+k-j<=best:
                break
        if h>best:
            winner,best = i,h
        if mode!="eager" and best==k:
            break
    if winner != expected:
        raise AssertionError("first count maximizer changed")
    return int(tape.y[winner]),calls,calls+i+1


def recover():
    rng = np.random.default_rng(np.random.SeedSequence(rb.SEED).spawn(4)[1])
    for cell in ("easy","medium"):
        r,C = rb.CELLS[cell]
        caps = sorted({max(2,C//k) for k in (1,2,4,8,16)} | {2*C})
        eb = rb.EmpiricalBayes(rb.Rates(.85,.2,.08),strength=16)
        oracle = rb.SerialPolicy(2*C,1,r)
        rows = defaultdict(list)
        tapes = []
        for i in range(2048):
            if i%128==0:
                online = rb.SerialPolicy(2*C,1,eb.estimate())
            tape = rb.Tape(rng,2*C,r)
            for c in caps:
                for k,val in rb.methods(tape,c,oracle,online).items():
                    rows[c,k].append(val)
            eb.observe(tape.y[0],tape.stream[0][0])
            if cell=="medium" and i>=512:
                tapes.append(tape)
        plans = {}
        for k,opts in rb.select(rows,512).items():
            before = deepcopy(rng)
            s = rb.match(opts,rng)
            if k in ("majority","online"):
                a,b = s["plan"]
                plans[k] = [a if u<a[2] else b for u in before.random(1536)]
    items = defaultdict(list)
    walk = SimpleNamespace(up=1.,down=1.,decision=lambda h,t:
                           1 if 2*h-t>=3 else -1 if 2*h-t<=-1 else 0)
    for i,tape in enumerate(tapes):
        c,key,_ = plans["majority"][i]
        for mode in ("eager","perfect","pruned"):
            items[mode].append(count(tape,c,int(key.split("-")[1]),mode))
        c = plans["online"][i][0]
        items["online"].append(rows[c,"online"][512+i])
        items["walk"].append(rb.serial(tape,c,walk))
    return {k:dict(**rb.summary(v),peak=max(x[2] for x in v)) for k,v in items.items()}
