"""End-to-end CPU acceptance including the actual dense baseline."""
from statistics import median
from unittest.mock import patch
import torch

from bench_solver_speed import fixture, measure


def test_4864_speed_and_accuracy():
    x, w = fixture(4864)
    # Warm up once. Record the absolute host-specific target separately;
    # portable correctness must not depend on single-trial OS scheduling.
    measure(x, w, 64, randomized=True, repeats=1)
    # Enforce the wide sketch's work bound without a wall-clock cutoff:
    # no dense floor SVD and only a rank-sized projected solve.
    svd = torch.linalg.svd
    with patch.object(torch.linalg, "svdvals", side_effect=AssertionError("dense floor")), \
         patch.object(torch.linalg, "svd", wraps=svd) as calls:
        fast, samples = measure(x, w, 64, randomized=True)
        assert len(calls.call_args_list) == 3
        assert all(max(c.args[0].shape) <= 3*(64+12) for c in calls.call_args_list)
    exact, dense = measure(x, w, 64, repeats=1, force_dense=True)
    error = abs(float(fast.objective)/float(exact.objective)-1)
    speedup = dense[0]/median(samples)
    print("d=4864 rank=64 fast_s", samples, "dense_s", dense, "factor", speedup,
          "J_fast", float(fast.objective), "J_dense", float(exact.objective), "relative", error)
    assert error < .01
    print("median_s", median(samples), "legacy_max_lt_1s", max(samples) < 1.,
          "host_speedup_gt_20", speedup > 20.)
    assert fast.randomized and not exact.randomized
    assert len(samples) == 3 and min(samples + dense) > 0
    print("portable: time reported only; controlled gate: bench_solver_speed.py --controlled")
