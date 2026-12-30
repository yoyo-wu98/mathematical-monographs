"""Audit every selected run and render results without re-tuning."""
import argparse
import hashlib
import itertools
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.run_benchmarks import (BATCH, METHODS, PILOT, TEST, STEPS,
                                       INTERVAL, reached, source_hashes, grid, ROOT)


def mean_se(values, places=5):
    values = list(values)
    if not values:
        return "—"
    m = st.mean(values)
    se = st.stdev(values)/math.sqrt(len(values)) if len(values) > 1 else None
    return f"{m:.{places}f} ± " + (f"{se:.{places}f}" if se is not None else "n/a")


def permutation_p(delta):
    """Exact two-sided sign-flip p, conditional on exchangeability of pairs."""
    obs = abs(math.fsum(delta))
    count = sum(abs(math.fsum(d*s for d, s in zip(delta, signs))) >= obs
                for signs in itertools.product((-1, 1), repeat=len(delta)))
    return count / 2**len(delta)


def holm(pvalues):
    out, lower = {}, 0.
    for i, key in enumerate(sorted(pvalues, key=pvalues.get)):
        lower = max(lower, min(1., (len(pvalues) - i) * pvalues[key]))
        out[key] = lower
    return out


def read(root):
    protocol, choices, kernels = (json.loads((root / f"{f}.json").read_bytes())
                                  for f in ("protocol", "selection", "kernels"))
    assert protocol["selection_sha256"] == hashlib.sha256((root / "selection.json").read_bytes()).hexdigest()
    assert protocol["pilot_sha256"] == hashlib.sha256((root/"pilot.jsonl").read_bytes()).hexdigest()
    design = json.loads((root / "design.json").read_bytes())
    assert all(protocol[k] == v for k, v in design.items() if k != "corpus")
    assert design["corpus"].items() <= protocol["corpus"].items()
    assert protocol["device"] == "cpu" and protocol["cuda_visible"] == "" and protocol["omp"] == "1"
    assert protocol["grid"] == grid("Cheby") and protocol["comparison_family"] == 18
    assert protocol["task_batches"] == BATCH and protocol["methods"] == list(METHODS)
    assert protocol["near_band"] == [.75, 1.25] and protocol["probe_steps"] == [0, 75, 150]
    # Immutable legacy records cannot bind to a later optimizer's sources.
    assert hashlib.sha256((root/"protocol.json").read_bytes()).hexdigest() == "768f80be8957e66411a1aafe44ab559f66d933ba1872a772e93a495780a9e85c"
    assert not protocol["smoke"] and protocol["steps"] == STEPS and protocol["interval"] == INTERVAL
    assert protocol["pilot"] == list(PILOT) and protocol["test"] == list(TEST)
    assert not set(PILOT).intersection(TEST) and protocol["threads"] == 1
    pilot, held = ([json.loads(line) for line in (root/f"{f}.jsonl").read_text().splitlines()]
                   for f in ("pilot", "heldout"))
    pr = {(r["task"], r["method"], r["lr"], r["seed"]): r for r in pilot}
    hr = {(r["task"], r["method"], r["seed"]): r for r in held}
    assert len(pr) == len(pilot)
    assert len(hr) == len(held) == len(BATCH)*len(METHODS)*len(TEST)
    expected = set()
    for name in BATCH:
        c = choices[name]
        starts = {}
        best = []
        for m in METHODS:
            s = c["selected"][m]
            candidates = []
            assert grid(m) == s["tried"]
            for lr in s["tried"]:
                rows = []
                for seed in PILOT:
                    key = name, m, lr, seed
                    expected.add(key)
                    r = pr[key]
                    assert starts.setdefault(seed, r["curve"][0]) == r["curve"][0]
                    rows.append(r)
                if not any(r["failed"] for r in rows):
                    candidates.append((st.mean(r["final"] for r in rows), lr))
            val, lr = min(candidates)
            assert (val, lr) == (s["mean"], s["lr"])
            assert s["boundary"] == (lr in (min(s["tried"]), max(s["tried"])))
            best.append(val)
            for seed in TEST:
                r = hr[name, m, seed]
                assert r["lr"] == lr and starts.setdefault(seed, r["curve"][0]) == r["curve"][0]
                assert r["hit"] == reached(r, c["target"])
                if not r["failed"]:
                    assert r["hit_ms"] == (None if r["hit"] is None else r["elapsed_ms"][r["hit"]//INTERVAL])
        assert c["initial"] == st.mean(starts[s] for s in PILOT)
        assert c["target"] == .2 * c["initial"] + .8 * min(best)
    assert set(pr) == expected
    for r in pilot + held:
        if not r["failed"]:
            assert len(r["curve"]) == STEPS//INTERVAL+1 == len(r["elapsed_ms"])
            assert r["final"] == r["curve"][-1] and all(map(math.isfinite, r["curve"]))
            assert math.isclose(r["elapsed_ms"][-1], r["ms"] * STEPS)
            assert r["ms"] >= r["opt_ms"] > 0
            if r["method"] == "Cheby":
                layers = {"A": 9, "B": 8, "C": 3}[r["task"][0]]
                assert r["matrices"] == sum(r["routes"].values()) == layers * STEPS
                assert r["mp_steps"] == sum(r["routes"].get(k, 0) for k in ("mp","soft_mp"))
                assert r["raw_steps"] == r["routes"].get("raw", 0)
                assert r["mp_rate"] == r["mp_steps"]/r["matrices"]
                assert 0 <= r["mp_weight"] <= r["mp_rate"]
                if r["seed"] in TEST and r["task"] in ("A-low","B-noisy"):
                    assert len(r["probes"]) == layers * 3
                    for step in protocol["probe_steps"]:
                        layers_at_step = {s["layer"] for s in r["probes"] if s["step"] == step}
                        assert len(layers_at_step) == layers
                    for prb in r["probes"]:
                        assert prb["draws"] == protocol["probe_draws_per_half"]
                        assert (prb["ratio"] is None) == (prb["nu"] == 0.)
    assert len(kernels["router"]) == 192 and len(kernels["clean"]) == 2
    assert len(kernels["spikes"]) == 96 and len(kernels["timing"]) == 4
    return protocol, choices, kernels, pilot, held, hr


def legacy():
    file = ROOT / "results/v0.1.0/heldout.jsonl"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == (
        "cb2daf2cf6c0f9e4b217c2c917f65fb1b2b846289657a067dd2edd88e511f9d3")
    return [json.loads(line) for line in file.read_text().splitlines()]


def render(root):
    meta, sel, kernels, pilot, held, hr = read(root)
    out = []
    p = out.append
    def table(headers):
        p("| " + " | ".join(headers) + " |")
        p("|" + "---|" * len(headers))
    def row(*values):
        p("| " + " | ".join(map(str, values)) + " |")
    def runs(name, m):
        return [hr[name, m, seed] for seed in TEST]
    def good(name, m):
        return not any(r["failed"] for r in runs(name, m))
    def avg(name, m, key):
        return st.mean(r[key] for r in runs(name, m))
    def overhead(name):
        if not all(good(name, m) for m in ("Cheby", "Raw")):
            return "—"
        return f"{100*(avg(name,'Cheby','ms') / avg(name,'Raw','ms') - 1):+.1f}%"
    deltas, pv = {}, {}
    for name in BATCH:
        for m in METHODS[:-1]:
            key = name, m
            if good(name, m) and good(name, "Cheby"):
                d = [hr[name, "Cheby", seed]["final"] - hr[name, m, seed]["final"] for seed in TEST]
                deltas[key] = d
                pv[key] = permutation_p(d)
            else:
                pv[key] = 1.
    adj = holm(pv)
    def decision(key):
        if key not in deltas:
            return "incomplete"
        if adj[key] >= .05:
            return "unresolved"
        return "Cheby lower" if st.mean(deltas[key]) < 0 else "Cheby higher"
    strict = [n for n in BATCH if all(decision((n, m)) == "Cheby lower" for m in METHODS[:-1])]
    p("# Historical 0.2.0 CPU benchmark — not the 0.4.0 result\n")
    p("**Strict wins against all three baselines: " + (", ".join(strict) if strict else "none") +
      ".** A win requires lower held-out loss in each paired comparison after Holm correction. "
      "Timing is a separate outcome. Lower loss is better throughout.\n")
    table(["Task", "Lowest mean loss", "Fastest mean step", "Cheby vs Raw time", "Cheby lower vs", "Cheby higher vs"])
    for name in BATCH:
        def best(key):
            if not all(good(name, m) for m in METHODS):
                return "incomplete"
            low = min(avg(name,m,key) for m in METHODS)
            return ", ".join(m for m in METHODS if avg(name,m,key) == low)
        def verdict(v):
            return ", ".join(m for m in METHODS[:-1] if decision((name, m)) == v) or "—"
        row(name, best("final"), best("ms"), overhead(name), verdict("Cheby lower"), verdict("Cheby higher"))
    p("\nRaw = Nesterov Muon with Jordan NS-5; Soft = shifted cubic NS-5; Cheby = adaptive optimizer. "
      "The lowest sample mean alone is not evidence of superiority. Unresolved does not mean equivalent. Tied means are listed jointly.\n")
    p("## v0.1.0 → v0.2.0: what changed\n")
    old = legacy()
    table(["Task", "Cheby loss v0.1 → v0.2", "Raw loss v0.1 → v0.2",
           "Cheby MP calls % v0.1 → v0.2", "Cheby ms/step v0.1 → v0.2"])
    for name in BATCH:
        def compare(method, key, digits, factor=1):
            prev = [r[key]*factor for r in old if r["task"] == name and r["method"] == method]
            left = f"{st.mean(prev):.{digits}f}" if prev else "new"
            right = f"{avg(name,method,key)*factor:.{digits}f}" if good(name,method) else "incomplete"
            return left+" → "+right
        row(name, compare("Cheby","final",6), compare("Raw","final",6),
            compare("Cheby","mp_rate",2,100), compare("Cheby","ms",3))
    p("\nHistorical means are from the [archived seed records](results/v0.1.0/heldout.jsonl). "
      "Different seeds, LR grids, stochastic microbatch execution and host load: these are descriptive, "
      "not paired version effects. New tasks have no v0.1.0 comparator.\n")
    if good("C-clean","Cheby") and good("C-clean","Raw"):
        clean = runs("C-clean", "Cheby")
        mp = sum(r["mp_steps"] for r in clean)
        raw = sum(r["raw_steps"] for r in clean)
        den = sum(r["matrices"] for r in clean)
        equal = sum(r["curve"] == hr["C-clean","Raw",r["seed"]]["curve"] for r in clean)
        p(f"**Clean full batch: {mp}/{den} MP calls; {raw}/{den} pure NS-5 updates.** "
          f"Identical logged loss curves to Raw: {equal}/{len(TEST)}. "
          "This used automatic two-moment estimation with no split or deterministic override. "
          "A general deterministic dense gradient can have the same spectrum as a white draw. "
          "Use `noise_estimator='full_batch'` when determinism is known.\n")
    p("Relative final loss, Cheby vs Raw (negative favors Cheby): " + "; ".join(
        f"{n} {100*(avg(n,'Cheby','final')/avg(n,'Raw','final')-1):+.3f}%"
        for n in BATCH if good(n,"Cheby") and good(n,"Raw")) + ". "
        "Use the paired comparisons for inference; timing is descriptive.\n")
    if all(good(n, m) for n in BATCH for m in METHODS):
        slower = sum(avg(n,"Cheby","ms") > avg(n,"Raw","ms") for n in BATCH)
        p(f"**Speed:** adaptive mean step time exceeded Raw in {slower}/{len(BATCH)} tasks. "
          "Matching the clean loss does not establish speed parity or Pareto dominance. "
          "For a known clean task, raw mode skips the trace fit and telemetry.\n")
    p("## Held-out validation and training cost\n")
    p(f"Seed means ± sample SE over {len(TEST)} paired runs per cell. A/B and variants: nats per byte. C: clean-response MSE. "
      "Step time includes batch sampling, zeroing, schedule, forward, backward and optimizer; opt time includes assembling the Cheby split mapping and step(). "
      "All stochastic arms use identical two-half forward/backward work; this does not measure overhead vs unsplit baselines. Pretraining, data probes, model construction, validation and logging are excluded. No validation early stopping.\n")
    table(["Task", "Method", "LR", "Final loss", "ms/step", "opt ms", "Hits", "Step if hit", "ms if hit"])
    for name in BATCH:
        for m in METHODS:
            rr = runs(name, m)
            hits = [r for r in rr if r["hit"] is not None]
            def col(rs, key, dec):
                return mean_se((r[key] for r in rs), dec) if good(name, m) else "incomplete"
            row(name, m, f"{sel[name]['selected'][m]['lr']:g}", col(rr, "final", 6),
                col(rr, "ms", 3), col(rr, "opt_ms", 3), f"{len(hits)}/{len(rr)}",
                col(hits, "hit", 1), col(hits, "hit_ms", 1))
    p("\nTargets are common within each task: 80% of the improvement from mean initial pilot loss to "
      "the best mean final pilot loss. First validation ≤ target on the 0,10,…,150 grid. Misses are "
      "right-censored, not set to 150. Conditional hit times cannot be ranked without hit counts. "
      "A step-0 hit reflects a split shift or an initially easy target, not a training speedup.\n")
    table(["Task", "Pilot initial", "Frozen target", "MP calls %", "Mean MP weight %", "Nonzero % of MP", "K on MP", "Bulk estimate %"])
    for name in BATCH:
        rr = runs(name, "Cheby")
        def metric(key, scale=1):
            return mean_se((scale*r[key] for r in rr), 2) if good(name,"Cheby") else "incomplete"
        row(name, f"{sel[name]['initial']:.6f}", f"{sel[name]['target']:.6f}",
            metric("mp_rate",100), metric("mp_weight",100),
            metric("calibrated",100) if any(r.get("mp_steps") for r in rr) else "—",
            metric("degree") if any(r.get("mp_steps") for r in rr) else "—", metric("bulk",100))
    p("\nMP calls include any positive weight, including blends. Nonzero counts positive calibrated "
      "amplitude, not residual updates. K includes misses and degree zero. Telemetry averages matrix "
      "steps then seeds; clipped bulk energy is not a count of modes.\n")
    p("### Did continued training improve the checkpoint?\n")
    table(["Task", "Step-0 loss", *[m+" Δ vs step 0" for m in METHODS]])
    for name in ("A-low", "B", "B-noisy"):
        row(name, f"{st.mean(r['curve'][0] for r in runs(name,'Raw')):.6f}", *(
            mean_se((r["final"]-r["curve"][0] for r in runs(name, m)), 6)
            if good(name,m) else "incomplete" for m in METHODS))
    p("\nDescriptive only; negative means improvement vs the unchanged checkpoint. "
      "In B-noisy even the best final pilot mean exceeded initial pilot loss. Its target is "
      "**worse** than initialization. A target hit there is not evidence of learning. "
      "The shared grid was not extended on endpoint selections.\n")
    p("## Measured low-SNR coverage\n")
    p("A-low continues full-model training on Python code from the shared checkpoint. "
      "B-noisy trains rank-4 LoRA on email code with 15% input-byte replacement and clean targets. "
      "Both use four sequences per step. No synthetic matrix noise is added. "
      "At fixed checkpoints of the held-out Cheby runs, use 32 fresh training batches to fit a "
      "leading pair u,v by 12 power iterations, then 32 independent training batches for the signed "
      "projection uᵀ mean(G) v and ν² = sum of sample entry variances / m. "
      "ρ = projection / (ν γ^¼). Near means 0.75 ≤ ρ ≤ 1.25, fixed before pilots.\n")
    table(["Task", "Step", "Median ρ", "Near / measured", "Below", "Above", "Undefined"])
    lo, hi = meta["near_band"]
    for name in ("A-low", "B-noisy"):
        for j in meta["probe_steps"]:
            probes = [s for r in runs(name, "Cheby") for s in r.get("probes",[]) if s["step"] == j]
            ratios = [s["ratio"] for s in probes if s["ratio"] is not None]
            row(name, j, f"{st.median(ratios):.3f}" if ratios else "—",
                f"{sum(lo <= x <= hi for x in ratios)}/{len(ratios)}",
                sum(x < lo for x in ratios), sum(x > hi for x in ratios), len(probes)-len(ratios))
    p("\nThese are layer × seed counts, not independent replicates. Zero-gradient LoRA down "
      "matrices at initialization have undefined ratios. Projection error can lower the estimate. "
      "The measurements use raw stochastic gradients, not momentum; correlated, multispike gradients "
      "need not obey white MP theory. Proximity to its reference is not evidence of a BBP phase transition.\n")
    for name in ("A-low", "B-noisy"):
        ratios = [s["ratio"] for r in runs(name, "Cheby") for s in r.get("probes", [])
                  if s["ratio"] is not None]
        if ratios:
            near = sum(lo <= x <= hi for x in ratios)
            p(f"**{name}:** {near}/{len(ratios)} ({100*near/len(ratios):.1f}%) measurable "
              "probes in band across the three checkpoints.\n")
    p("## Paired comparisons\n")
    p("Final-loss difference = Cheby minus baseline. Two-sided exact paired sign flips "
      "(1,024 assignments, exchangeability under the null), Holm family across all 18 contrasts, "
      "adjusted p < .05. Conditional on this corpus, split, backbone, rate selection and recipe; "
      "no pilot-selection or population-level uncertainty is included.\n")
    table(["Task", "Baseline", "Δ mean ± SE", "p", "Holm p", "Result"])
    for key, raw in pv.items():
        row(*key, mean_se(deltas.get(key, []), 6), f"{raw:.4f}", f"{adj[key]:.4f}", decision(key))
    p("\n## Selection and denominators\n")
    p(f"Pilots {meta['pilot']}; evaluation {meta['test']}. Pilot runs: {len(pilot)} "
      f"({sum(bool(r['failed']) for r in pilot)} failed); held-out runs: {len(held)} "
      f"({sum(bool(r['failed']) for r in held)} failed). Selected only among rates with all three pilots valid. "
      "Minimum final mean, ties to smaller LR. An endpoint remains a tuning limitation.\n")
    table(["Task", "Method", "Tried LRs", "Selected", "Pilot mean ± SE", "Endpoint"])
    for name in BATCH:
        for m in METHODS:
            v = sel[name]["selected"][m]
            scores = [r["final"] for r in pilot if r["task"] == name and r["method"] == m and r["lr"] == v["lr"]]
            row(name, m, ", ".join(f"{z:g}" for z in v["tried"]), f"{v['lr']:g}",
                mean_se(scores, 6), "yes" if v["boundary"] else "no")
    p("\n## Controlled filter check (not a training win)\n")
    p("Independent CPU draws, seeds 8201–8232, Y = x e₁e₁ᵀ + N(0,1/256) in 128×256. "
      "The hard passage filter is supplied ν=1 and the full cap. BBP reference ≈0.841. "
      "Shown: signed Frobenius cosine with e₁e₁ᵀ (zero on abstention); x=0 has no true direction. "
      "No optimizer residual, momentum or tuning. Nonzero responses at x=0 expose finite-sample false activations.\n")
    table(["x", "Input", "Raw", "Soft", "MP", "MP crossing", "Nonzero", "K"])
    for x in (0., .6, 1.6):
        rr = [r for r in kernels["spikes"] if r["x"] == x]
        assert len(rr) == 32
        row(x, *(mean_se((r[k] for r in rr), 4) for k in ("Input", "Raw", "Soft", "MP")),
            f"{sum(r['crossed'] for r in rr)}/32", f"{sum(r['nonzero'] for r in rr)}/32",
            mean_se((r["degree"] for r in rr), 2))
    p("\n### Actual auto router, not the oracle\n")
    p("Independent half means, variance 2/256 each, same geometry, seeds 8301–8332. "
      "No oracle noise passed. Single update, momentum and decay zero, residual on. "
      "Cosine includes the optimizer residual; at x=0 it is only a null coordinate.\n")
    table(["Source", "x", "Mean entry variance", "MP calls", "Mean K", "Crossing", "Nonzero", "Update cosine"])
    for source in ("split", "bulk"):
        for x in (0., .5**.25, 1.6):
            rr = [r for r in kernels["router"] if r["x"] == x and r["source"] == source]
            assert {r["seed"] for r in rr} == set(range(8301,8333))
            row(source, f"{x:.3f}", mean_se((r["entry_variance"] for r in rr), 7),
                f"{sum(r['weight'] > 0 for r in rr)}/32", mean_se((r["degree"] for r in rr), 2),
                f"{sum(r['crossed'] for r in rr)}/32", f"{sum(r['amplitude']>0 for r in rr)}/32",
                mean_se((r["cosine"] for r in rr),4))
    p("\n### Cost of detecting clean gradients\n")
    p("Median µs for three rank-4 gradients per step, 16 warmups and 80 timed samples, "
      "rotated order. Declared uses full_batch; Auto computes moments. All use the same raw NS-5 kernel.\n")
    table(["Shape","Raw","Declared","Auto","Auto vs Raw"])
    for r in kernels["clean"]:
        med = r["median"]
        row("×".join(map(str,r["shape"])), *(f"{med[k]:.1f}" for k in ("Raw","Declared","Auto")),
            f"{100*(med['Auto']/med['Raw']-1):+.1f}%")
    p("\n## Batched GEMM check\n")
    p("Median µs per optimizer step on eight same-shaped matrices, 80 timed repetitions per setting "
      "after 16 warm-ups. Identical fresh Gaussian gradients, no momentum, LR 0. "
      "The default bucket also limits total stacked elements; it need not be faster at every size.\n")
    table(["Matrix", "One at a time", "Default bucket", "Serial / default"])
    for r in kernels["timing"]:
        row("×".join(map(str,r["shape"])), f"{r['unbatched']:.1f}", f"{r['batched']:.1f}",
            f"{r['unbatched']/r['batched']:.2f}×")
    p("\n## Seed-level final losses\n")
    table(["Task", "Seed", *METHODS])
    for name in BATCH:
        for seed in TEST:
            values = [hr[name, m, seed] for m in METHODS]
            row(name, seed, *(r["failed"] or f"{r['final']:.6f}" for r in values))
    p("\n## Reproduction and limits\n")
    p(f"{meta['platform']}; Python {meta['version'].split()[0]}, PyTorch {meta['torch']}, "
      f"{meta['threads']} CPU thread. B, A-low and B-noisy use one shared {meta['pretrain']}-step pretrain, "
      f"first and last training CE {meta['pretrain_first_last'][0]:.3f} → {meta['pretrain_first_last'][1]:.3f}. "
      "Order is randomized within pilot stages and held-out seed blocks. This is a shared host, "
      "not an isolated timing rig; wall clocks can vary independently of loss. The models are small. "
      "No large-scale throughput, asymptotic BBP transition, cusp elimination or deployment claim follows.\n")
    p("The live library implements v0.4.0. The v0.2.0 protocol digests identify earlier sources, "
      "not a v0.4.0 replay. See Appendix C for the new study. Render historical records with "
      "`python tools/report.py results --output historical.md`.\n")
    p("Raw records: [design](results/design.json), [pilots](results/pilot.jsonl), [frozen choices](results/selection.json), "
      "[evaluation](results/heldout.jsonl), [hashes and environment](results/protocol.json), "
      "[kernel draws](results/kernels.json). The renderer verifies seed coverage, selection, "
      "the historical protocol digest, initialization pairing, checkpoints, and hit calculations before printing.")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = render(args.root)
    with args.output.open("x") as fp:
        fp.write(result)
    assert args.output.read_text() == result
    print(args.output, len(result.encode()), result.splitlines()[0])
    print("\n".join(result.splitlines()[2:10]))
