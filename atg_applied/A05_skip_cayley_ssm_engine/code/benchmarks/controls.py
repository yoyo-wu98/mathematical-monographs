"""Paired fixed-prefix control and an interleaved CPU timing replication."""
from pathlib import Path
import json
import statistics
import time

from run_benchmarks import (ARMS, DESIGNS, ROOT, SEEDS, SkipRouter, TinyLM, digest,
                            episodes, gates, rng, scan, sources, text_batch, torch)


@torch.inference_mode()
def prefix_control(raw):
    """Recompute unit-gain losses with a supplied prefix and identical test inputs."""
    result = []
    reference = {(r["design"], r["seed"], r["arm"]): r for r in raw["A"]}
    for design in DESIGNS:
        for seed in SEEDS:
            inputs = episodes(design, seed, 96)
            k, v, u, q, y = [x[32:] for x in inputs[:5]]
            prefix = (torch.arange(k.size(2)) < 8).expand(64, -1)
            for mode, mask in (("known", prefix), ("coherence", None)):
                cache, keep, _, _ = SkipRouter(8, policy=mode)(k, v, pin_mask=mask)
                for arm in ("AllC", "SkipC"):
                    _, state = scan(k, k, v, u, *gates(k, "cayley"),
                                    skip=keep if arm == "SkipC" else None)
                    pred, hit = cache.lookup(q, q @ state.mT)
                    mse = float((pred - y).square().sum(-1).double().mean())
                    if mode == "coherence":
                        ref = reference[design, seed, arm]
                        assert int(hit.sum()) == ref["hits"]
                        assert abs(mse - ref["raw_mse"]) < 1.e-6
                    result.append(dict(design=design, seed=seed, arm=arm, route=mode,
                                       hits=int(hit.sum()), n=hit.numel(), mse=mse))
    return result


@torch.inference_mode()
def interleave():
    """Identical fresh parameter draws, not trained checkpoints. Rotate run order."""
    results = []
    for seed in SEEDS[:3]:
        x, _, _ = text_batch(1, 128, rng(seed+50000))
        tokens = x.unbind(1)
        first = torch.zeros_like(tokens[0])
        models = {}
        for arm in ARMS:
            torch.random.default_generator.manual_seed(seed)
            models[arm] = TinyLM(arm).cpu().eval()
        order = list(models)
        timings = {n: [] for n in order}
        for i in range(-1, len(order)):
            for n in order[i:]+order[:i]:
                model = models[n]
                state, prev = None, first
                start = time.perf_counter_ns()
                for tok in tokens:
                    _, state = model.step(tok, prev, state)
                    prev = tok
                elapsed = (time.perf_counter_ns() - start)/128e6
                if i >= 0:
                    timings[n].append(elapsed)
        for n, times in timings.items():
            results.append(dict(seed=seed, arm=n, timings=times, ms=statistics.median(times)))
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="explicitly replace controls.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = ROOT / "benchmarks/results.json"
    raw = json.loads(path.read_text())
    assert raw["sources"] == sources()
    controls = dict(source=digest(Path(__file__)), parent=digest(path),
                    masks=prefix_control(raw), timing=interleave())
    if not args.write:
        print(json.dumps(controls, allow_nan=False))
        raise SystemExit(0)
    out = ROOT / "benchmarks/controls.json"
    out.write_text(json.dumps(controls, indent=2, allow_nan=False)+"\n")
    print(out, out.stat().st_size, digest(out), out.read_text().splitlines()[0])
    print("masks", len(controls["masks"]), "timing", len(controls["timing"]))
