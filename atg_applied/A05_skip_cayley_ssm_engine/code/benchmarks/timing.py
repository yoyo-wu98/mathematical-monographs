"""Randomized within-checkpoint CPU measurements. No checkpoint I/O in timers."""
import hashlib
import platform
import random
import subprocess
import time
import torch


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def fingerprint(net):
    h = hashlib.sha256()
    for name, p in net.state_dict().items():
        h.update(name.encode())
        h.update(bytes(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()


@torch.inference_mode()
def measure(seed, models, tasks, count, repeats=7):
    """tasks maps mode to a prebound callable taking the model; count = events/pass."""
    checks = {k: fingerprint(m) for k,m in models.items()}
    g = random.Random(60100 + seed)
    rows = []
    for rep in range(-2, repeats):
        order = [(mode,n) for mode in tasks for n in models]
        g.shuffle(order)
        for index,(mode,n) in enumerate(order):
            run, model = tasks[mode], models[n]
            start = time.perf_counter_ns()
            run(model)
            ns = time.perf_counter_ns()-start
            if rep >= 0:
                rows.append(dict(seed=seed, arm=n, rep=rep, mode=mode, order=index,
                                 ns=ns, events=count[mode], checkpoint=checks[n]))
    assert checks == {k: fingerprint(m) for k,m in models.items()}
    return rows
