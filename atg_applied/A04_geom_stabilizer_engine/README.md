# Anonymous review: geom_stabilizer 0.3.0 (revised snapshot)

Use a fresh extraction. No downloads, private paths or accelerator are
required. Reference: CPython 3.13.5, torch 2.16.0 (CPU, Muon available),
numpy 2.5.5, pytest 9.2.0. Single-thread per process, deterministic
algorithms, FP32 except BF16 polynomial updates and FP64 diagnostics.

    export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
    export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    python -B code/verify_a04.py --check
    python -B code/verify_a04.py --check-numeric
    python -B -m pytest -p no:cacheprovider -q code/tests

The first command after exports uses only the standard library. It binds
the anonymous TeX/PDF, all inputs, grids, logs, source, wheel and tests
via evidence/a04_certificate.json. It rebuilds the printed table/figure
blocks and checks routing, budgets, controller recurrence, clocks, and
paired endpoints. Numeric mode adds 112 tests, 13 executable mutation
oracles, historical initializations/gains, all open initial states,
training windows, probe and split digests, and two training updates per
family. It does not retrain the full grid. If flattened by unique basename,
omit code/ in verifier commands and run pytest on test_geom_stabilizer.py.
Both training drivers also run directly from either flat layout (including
a directory literally named code): omit code/benchmarks/ below. The scripts
resolve the package and inputs beside themselves, independent of the working
directory. Use a new output path outside the extraction. The optional pure
Python wheel contains the library, not training data, drivers or tests.
All five modules match source bytes; the verifier checks timestamps, extras,
comments, metadata and RECORD. Checks prove consistency, not authenticity.

## Two different evidence levels

* Legacy benchmarks/r2 under code/: 666 archived training records.
  The three source manuscripts and checkpoints are unavailable. This is
  trace replay, not a claim that the original training can be recovered.
  The stress re-split overlaps 4095 ordinary evaluation targets per text.
* New code/benchmarks/open/: the byte streams are included. DESIGN.md
  gives sources, split, estimands and budgets. Refit from scratch, into
  a fresh output directory, and compare with archived numerical results:

      python -B code/benchmarks/replay_open.py --output fresh --jobs 4 --compare

  Use --first with a separate output directory for one complete 512-step
  development fit; --dev-only stops after rate selection. Use --resume
  only for an intact ordered prefix from this version and environment.
  The full command spawns one process per fit, in deterministic shuffled
  order with bounded concurrency. The dev grid is checked before selection;
  test workers see frozen rates. Recreate inputs using the local generator
  at seed + 10101 (probe: add 98765 first). Each draw samples a document
  index then a legal 65-byte window start. Hash tensor buffers in contiguous
  host order (little-endian int64 windows, FP32 parameters).
  Outputs dev.jsonl, selection.json and test.jsonl never overwrite the
  release. JSONL spec = family, arm, base rate, seed; curve/probe every
  64 steps, controller = same, cross, EMA, applied tau per update;
  transport = sum of squared effects and squared norm of their sum,
  each divided by output size. train_gate is potential smooth occupancy
  for visible counts 2..64, sampled at checkpoints. gates is final
  monitored occupancy without chunk replication. Times in seconds except
  rss_mib; cumulative excludes evaluation. RSS high water is process-wide
  on macOS. Wall spans data loading through the last evaluation. CPU costs
  are measurements under contention and will change on rerun.
  --compare excludes cost, uses absolute/relative tolerance 1e-6 for
  floats, exact discrete fields and exact digests, including final weights.
  Numerical reproducibility is stack-specific. No checkpoints are required.

To repeat the separate, post-hoc timing panel (Table 14), sequentially:

    python -B code/benchmarks/serial_cost.py --output serial-review.jsonl

Add --first for one complete serial fit. The full command replays 30
existing held-out fits, checks every non-cost field, and
records new timings. No additional independent samples are claimed.
The release uses the original under-load measurements for Tables 11-13
and independently measured serial caps for Table 14. Neither time cap
is selected using a test loss. A missing affordable checkpoint is not
imputed. The certificate includes per-seed scores and matched endpoints.

## Interpretation and arithmetic limits

* The loaded grid has 20/96 runs without an affordable checkpoint. This
  leaves 15/32 eligible Budget rows incomplete; Ref is excluded. Do not rank
  speed from those clocks. Only the ten-arm serial subset has full coverage
  under its own caps. All clocks are local to small CPU models, not forecasts.
* Fixed now uses the smooth score at .95. The prior switch was saturated
  on the released nonsingleton trajectory. Clip registers twelve gains but
  their task gradients are zero here; decay alone never exits saturation.
* Gain must remain finite after conversion to score precision. The forward
  cosine promotion does not change the dtype of leaf gradients. FP16
  backpropagation near zero is unsupported; keep the gradient path in FP32
  or wider. No gradient clipping or floor change was used in the fits.
* Extreme finite SVD values and damping are scaled together before hypot.
  The BF16 polynomial keeps reference Muon arithmetic: norm overflow may
  still zero the direction. Neither path promises arbitrary-range training.
