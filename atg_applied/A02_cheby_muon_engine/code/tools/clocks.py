"""Run serially after the sweeps. Dedicated warmed training-time blocks; no test LR tuning."""
import json
import random
import resource
import statistics as st
import subprocess
import sys
import time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.round2 import make, train, save, sha
from cheby_muon import chebyshev_mp


def memory(arm,rate):
    task = make("C-noisy",True,0,{},None,{})
    train(task,arm,15001,rate)
    # Whole-process high water mark in bytes, including runtime/framework.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)


def precision():
    samples = []
    for n in (128,512,2048):
        x = torch.zeros(32,n)
        for i in range(16):
            x[2*i:2*i+2,i] = 2**-.5
        for i in range(24):
            for bits in ([32,64] if i%2 else [64,32]):
                y = x.float() if bits==32 else x.double()
                start = time.perf_counter_ns()
                # Work-matched rectangular recurrence microkernel, no projection.
                op = (y@y.T-(1+32/n)*torch.eye(32,dtype=y.dtype))/(32/n)**.5
                a,b = torch.zeros_like(y),y
                for _ in range(13):
                    a,b = b,op@b-a
                dt = time.perf_counter_ns()-start
                if i>=4:
                    samples.append([n,bits,dt])
    return samples


def run(root):
    rng = random.Random(982)
    jobs = {}
    for name in ("C-noisy","C-clean","D"):
        fr = root/(name+"-0")/"freeze.json"
        rates = {k:v["lr"] for k,v in json.loads(fr.read_bytes())["chosen"].items()}
        task = make(name,False,0,{},None,{})
        # Warm-up excluded; common budget = median length of three pilot AdamW runs.
        train(task,"AdamW",15000,rates["AdamW"])
        cal = [train(task,"AdamW",i,rates["AdamW"])["ms"][-1] for i in range(15001,15004)]
        jobs[name] = dict(freeze=sha(fr),rates=rates,cal=cal,budget=st.median(cal))
    save(root/"clock-design.json",dict(jobs=jobs,target=.15,blocks=2,seeds=[15101,15102,15103]))
    with (root/"clock.jsonl").open("x") as f:
        for block in range(2):
            for name in jobs:
                task = make(name,True,0,{},None,{})
                rates = jobs[name]["rates"]
                order = list(rates)
                rng.shuffle(order)
                for a in order:
                    train(task,a,15010+block,rates[a],steps=20)
                for seed in (15101,15102,15103):
                    rng.shuffle(order)
                    for a in order:
                        r = train(task,a,seed,rates[a])
                        print(json.dumps(dict(r,name=name,block=block),allow_nan=False),file=f,flush=True)
                print("clock",block,name,flush=True)
    save(root/"precision.json",precision())
    peaks = {}
    for a,r in jobs["C-noisy"]["rates"].items():
        cmd = [sys.executable,"-B",str(Path(__file__).resolve()),"--rss",a,str(r)]
        res = subprocess.run(cmd,capture_output=True,text=True)
        print(cmd,res.returncode,res.stdout,res.stderr,flush=True)
        res.check_returncode()
        peaks[a] = int(res.stdout)
    save(root/"rss.json",peaks)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1]=="--rss":
        print(memory(sys.argv[2],float(sys.argv[3])))
    else:
        run(Path(sys.argv[1]))
