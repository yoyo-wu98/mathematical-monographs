"""Selection and uncertainty checks without reading the held-out data."""
import random
from types import SimpleNamespace

import pytest

from benchmarks import run_benchmarks as bench
from tools.report import holm, mean_se, permutation_p


def test_minimum_on_complete_seeds_and_deterministic_ties(monkeypatch):
    seeds = [3, 4, 5]
    records = []

    def fake(task, method, seed, lr, steps):
        index = bench.grid(method).index(lr)
        return dict(seed=seed, method=method, lr=lr,
                    failed="diverged" if index == 1 and seed == seeds[-1] else None,
                    final=[7., .1, 3., 3., 5., 6., 7., 8.][index], curve=[10.])

    monkeypatch.setattr(bench, "run", fake)
    result = bench.tune(SimpleNamespace(name="fixture"), 10, seeds,
                        records.append, random.Random(99), False)
    assert len(records) == len(seeds) * len(bench.METHODS) * len(bench.GRID)
    for m in bench.METHODS:
        assert result["selected"][m]["lr"] == bench.grid(m)[2]
        assert not result["selected"][m]["boundary"]
    assert result["target"] == pytest.approx(4.4)


def test_identical_fixed_grid_no_endpoint_extensions(monkeypatch):
    def fake(task, method, seed, lr, steps):
        return dict(seed=seed, method=method, lr=lr, failed=None,
                    final=lr if method == "Raw" else 1-lr, curve=[2.])

    monkeypatch.setattr(bench, "run", fake)
    logs = []
    result = bench.tune(SimpleNamespace(name="fixture"), 10, [0, 1],
                        logs.append, random.Random(99), False)
    assert len(logs) == 2 * len(bench.METHODS) * len(bench.GRID)
    for m in bench.METHODS:
        rates = bench.grid(m)
        assert rates == list(bench.GRID)
        target = min(rates) if m == "Raw" else max(rates)
        assert result["selected"][m]["lr"] == target
        assert result["selected"][m]["boundary"]


def test_sign_flip_holm_and_sample_se():
    assert permutation_p([1.] * 10) == 2/1024
    assert permutation_p([0.] * 10) == 1.
    assert permutation_p([1., -1.]) == 1.
    assert holm({"a": .01, "b": .011, "c": .8}) == {"a": .03, "b": .03, "c": .8}
    assert mean_se([1., 3.], 1) == "2.0 ± 1.0"
    assert mean_se([], 2) == "—"


def test_full_artifact_integrity_if_present():
    from tools.report import read
    root = bench.ROOT / "results"
    if not (root / "kernels.json").is_file():
        pytest.skip("benchmark evidence not generated")
    _, _, _, pilot, held, _ = read(root)
    assert len(pilot) == 576 and len(held) == 240
    clean = [r for r in held if r["task"] == "C-clean" and r["method"] == "Cheby"]
    assert sum(r["mp_steps"] for r in clean) == 0
    assert sum(r["raw_steps"] for r in clean) == 4500
    assert set(bench.TEST).isdisjoint(range(7101, 7111))


def test_stochastic_half_gradients_match_unsplit_objective():
    import torch
    from benchmarks.workloads import LM, Task, corpus
    base = LM().state_dict()
    data = {f"{task}-{s}": corpus(f"{task}-{s}", {})
            for task in ("A","B") for s in ("train","pilot")}
    for name in ("A", "B", "A-low", "B-noisy", "C-noisy"):
        task = Task(name, False, data, base)
        model, split, _ = task.instance(41)
        ref, direct, _ = task.instance(41)
        params = [p for p in model.parameters() if p.requires_grad]
        for _ in range(2):
            left, right = split(halves=True)
            loss = direct()
            torch.testing.assert_close((left + right)/2, loss)
            a = torch.autograd.grad(left, params)
            b = torch.autograd.grad(right, params)
            whole = torch.autograd.grad(loss, [p for p in ref.parameters() if p.requires_grad])
            for x, y, z in zip(a, b, whole):
                torch.testing.assert_close((x+y)/2, z, atol=1e-6, rtol=1e-5)


def test_train_probes_do_not_consume_training_stream_or_update_model():
    import torch
    from benchmarks.probes import probe
    from benchmarks.workloads import LM, Task, corpus
    task = Task("B-noisy", False, {k: corpus(k,{}) for k in ("B-train","B-pilot")},
                LM().state_dict())
    model, first, _ = task.instance(42)
    ref, second, _ = task.instance(42)
    probe(model, first, 42, 0, draws=3)
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(first(), second())
    for p,q in zip(model.parameters(), ref.parameters()):
        assert torch.equal(p, q)
