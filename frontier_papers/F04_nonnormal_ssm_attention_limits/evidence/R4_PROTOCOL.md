# R4 | Known-mask diagnostic and replay
Post-review analysis on previously seen designs, not a prospective holdout.
R3_PROTOCOL.md remains byte-for-byte the historical plan. Reuse every
original split, optimizer, search grid, gain rule and test denominator.
For M=24, m=8: Frame and Sphere at stale=0,2; Token at stale=0.
Ten original seeds per cell, 32 fit episodes and 64 evaluation episodes.
Cache the first eight supplied IDs. No search or mask inference.
Stream writes every event. Skip-Shared suppresses the entire update on
hits with identical transition and training-miss gain to Stream.
Skip-Stream keeps that transition but refits the gain on skipped training
streams. Skip-Stream-Retuned repeats the original Perp grid (24 settings,
first argmin) on training misses with the writes suppressed on hits.
Also compare unit delta, gain one, skipping prefix versus skipping suffix
IDs 17..24 on Frame. Only this comparison changes the mask.
Keep seed/episode losses, train grids, gains and token counts. For zero
stale passes also integrate out values on each actual key path and record
the suffix-row lower bound. Report paired seed reductions and sample
SD/sqrt(10); no claim of independent design tests or universal improvement.

## Reproduction
From the archive root with assertions enabled and Python 3.13.5, NumPy
2.5.5, SymPy 1.14.0 on arm64, in a writable copy:
    export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    python -B code/bench_ssm_frontiers.py
    python -B code/verify_ssm_theory.py
    python -B code/render_ssm_tables.py --check
Compare files with the supplied originals saved separately. Default replay
is exact for stored training grids, traces, weights and tensor bytes on
the reference stack. Same versions alone do not guarantee matching BLAS,
QR signs or optimizer trajectories. To check only numerical routing
identities on a different stack, use the original supplied files and
    python -B code/verify_ssm_theory.py --portable
This does not issue a certificate or retrain. It uses the archived training
tensors, exact ID reconstruction and independent dense transitions;
absolute tolerance 1e-10, relative 1e-9 for floating predictions and
summaries. Test inputs must reproduce to verify test summaries; QR sign
changes can fail this check. Do not substitute it for exact reference
replay. The scripts default unset CPU thread limits to one and never
load accelerator libraries. No wall-clock measurements.
