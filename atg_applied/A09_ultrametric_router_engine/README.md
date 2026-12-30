# ultrametric_router 0.4.0

Static CPU attention and a differentiable binary expert gate. Python >=3.10.
Study A replaces the last 16 causal attention outputs of one layer in
fresh longer byte models. Its next-byte NLL measures the intervention.
The separate controller studies, including Study B, use dense attention.

## Offline verification

In a structured extraction, run:

    python -B -I -S code/verify_a09.py --check
    python -B -I -S code/verify_a09.py --check-numeric

The checker is standard-library only. For a flat extraction use verify_a09.py
in that directory, even when it is itself named code. Keep the wheel intact.
The byte manifest, raw corpus and deduplicated sampled block hashes,
load sums, trace checks, exact integer ID grids, depth controls, selection, paired contrasts,
observation reductions, TeX rows, nested
wheel RECORD and 27 mutation probes are checked in both modes. Strict compares
nine-decimal results. Numeric allows relative/absolute tolerance 1e-7 on
certificate floats, never changed input bytes. This verifies internal
consistency, not authorship, chronology or fresh training. Authenticate the
archive hash independently before executing code.

## Install and test

No network, model weights, Arrow data or accelerator required. Start with
NumPy and CPU PyTorch available (reference: Python 3.13.5, NumPy 2.5.5,
PyTorch 2.16.0, pytest 9.2.0). Use this environment for all commands:

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
    export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    python -B -m pytest -q -p no:cacheprovider tests

For a flat extraction give pytest the test filename; it uses the archived
wheel. The history test covers both orders on 2,880 study queries/budgets.
With NumPy 2 weak scalar promotion it also undoes the conversion on one
warm-up per snapshot: the mutant must change 182 supports, the release zero.
The standard-library checker uses a separate scalar arithmetic mutant.
Optional install in a separate environment:

    python -m pip install --no-deps --no-index dist/ultrametric_router-0.4.0-py3-none-any.whl

## API

    import numpy as np
    import torch
    from ultrametric_router import (UltrametricPrefixAttention, StratifiedAttention,
                                    UltrametricMoERouter)
    r = np.random.default_rng(93)
    x,v,q = r.normal(size=(1024,32)), r.normal(size=(1024,16)), r.normal(size=32)
    index = UltrametricPrefixAttention(x)
    y, plan = index(q,v,102,return_plan=True)
    assert len(set(plan["indices"])) == 102
    adaptive = StratifiedAttention(x,v,64,detect=True,thresholds=(.65,.8),residual_limit=.5)
    z, sparse = adaptive(q,102,return_route=True)
    assert sparse or np.array_equal(z,adaptive(q,102,exact=True))
    gate = UltrametricMoERouter(48,8)
    ids, weights = gate(torch.randn(2,64,48),bias=torch.zeros(8))

Index visible rows only. The prefix index takes a power of two N >= 4, using
supplied order or order="median"; values stay in original input order. It
detaches real CPU keys and queries. Numeric real NumPy data and real CPU
tensors (including bfloat16) route in binary64; input quantization is not
reversible. Complex, Boolean and object arrays are outside the contract. Floating CPU tensor values retain gradients
on selected rows. External values are checked for finiteness across all N
rows per call. For k online reads use a detached static snapshot, as in
the benchmarks: index = UltrametricPrefixAttention(x, values=v), then
index(q, None, k). The build now charges the copy and full validation;
rebuild if either array changes. Booleans are not integer budgets.
Float options exclude Python and NumPy booleans. All paths into the
conductance cache first validate and convert individual resistances to
Python floats. Supply finite normalized nonnegative masses to both scalar
allocation helpers. Finite inputs must also give representable FP64 moments,
logits and priorities; overflow at these routing boundaries raises ValueError.
Ratio centers selected scores before adding the log expansion and again
at softmax. PAV compares exact sums in binary64 subnormal units, then uses
a scaled square root for clocks. Only zero rise gets infinite threshold.
Ratio is the default; selected removes the correction;
minimax reconstructs the linear proxy on balanced offsets. For an explicit
cut no profile is evaluated. The FP64 proxy uses resistances in [1e-40,1e40],
stable increments and deterministic ties; exact optimality is a real-arithmetic
theorem. Tiny masses can underflow. The vector planner uses O(N) scratch.

StratifiedAttention snapshots **both** matrices (NumPy output, no gradients).
Pass a Python or NumPy integer divisor group count or a list partition of row IDs. The direct path
uses highest averages, first offsets and sampling correction. Optional
detection needs equal groups, two key covariance matrices and a static
scan of every value. Detector fractions use common reference-centered
residuals; unresolved between or total dispersion and zero scores force dense fallback even
at zero thresholds. Fractions are clipped to [0,1] after null checks. Rebuild on any KV change. Rejection reads every key
and value. Only explicit exact=True guarantees dense equality on arbitrary
inputs. The separate strict-access comparison in study.py uses ranked
Lloyd on rejection and never assumes exactness. Thresholds are workload
choices, not universal defaults.

Router inputs, contrasts, path scores and detached ranking biases must be
finite. A nonfinite score or ranking raises ValueError before top-k.
Bias must be a floating tensor on the same device; it changes only ranks.
Expert ties use torch.topk, not attention slot order. Contraction and soft
floors are real-arithmetic results: guarded checks that the stored gain
times feedback is strictly between zero and one in binary64 and again
for recurrent updates in the working tensor dtype. This cannot bound intermediate rounding,
gradients at all inputs, hard loads, or probability underflow. The separate
capped flag defaults to guarded. guarded=True with capped=False is the
gain-only control, with no soft probability floor or bounded-increment
interpretation. With steps=1 the reset eliminates recurrent feedback. Use log_probs for normalized pre-selection
scores. The cap and gain bound neither hard load nor biased rankings.
See bench_lm.Block for a training-only centered count update and evaluation
freeze. The direct controller is the reference, not an optional weak baseline.

## Regenerate from the structured archive

Write into a fresh directory. The first two training commands replay
the original pilot and final fits. matched.py runs the separate flat scale
validation, writes its choice before opening test, then refits six paired
arms. It uses the distributed pilot and final records for the original lock
and two non-time reference checks. replay.py compares all four sets. The training drivers default
to a single worker. Add --jobs 4 to pilot, final and symmetric for four independent CPU
workers, each using one tensor thread as in the recorded run. Run the
attention timings separately, after training. The frozen-head diagnostic
refits one plain model and checks its non-time records before extraction.

    mkdir replay
    python -B code/bench_lm.py pilot corpus replay
    python -B code/bench_lm.py final corpus replay
    python -B code/matched.py replay
    python -B code/replay.py replay
    python -B code/bench_attention.py replay/attention.json
    python -B code/ablate.py replay/controls.json
    python -B code/study.py replay/study.json
    python -B code/depth_control.py replay/depth.json
    python -B code/heads.py replay/heads.json
    python -B code/veto.py replay/veto.json
    python -B code/symmetric.py replay --jobs 4
    python -B code/learned.py replay

The last two commands reproduce the preregistered studies. Run sequentially,
not during other benchmarks. The long models train afresh on raw contiguous
chunks at each length. No GPU, downloaded weights, or network access.
The recorded wall and process CPU timings are observations; the manifest
binds the distributed measurements, not future timing samples.

For a shorter end-to-end check use python -B code/replay.py --refit
(paired 192-update onceBias and guardBias fits at seed 101), or python -B code/bench_lm.py smoke corpus replay
(three updates per method, not evidence of predictive quality).
Training compares all non-time fields exactly on the reference stack.
Library or hardware differences can change discrete ranks; do not change
the reference files to make a replay match.

## Reading the evidence

- DESIGN.md and protocol.py define the design, shared validation objective
  and paired decision rule. The text source is identified in SOURCES.md.
- attention.json rows: percent, query, method, MSE, hit, top weight, retained
  mass, elapsed ns, cut. controls.json: minimax, highest averages, equal.
- study.json: calibration rows are [seed, regime, depth, K, V, one-cut MSE,
  top MSE, query ID] per size. Context records contain time in ns,
  MSE, gate decisions, full cut x allocation x offset x readout grid.
  Build pairs are ns and NumPy payload bytes. heads.json rows: block,
  head, k, key/value fractions, acceptance, error/time maps, build ns.
- depth.json: 4,096-key validation and test snapshots with trace rises and
  [budget percent, query ID, MSE by allocator at depths 5/6/7]. Compare with
  the matched hull rows of study.json. This retrospective control leaves the
  original design unchanged.
- veto.json records a post-diagnostic extension on separate 1001-1005 contexts.
- pilot.json and final.json include per-batch loss, layer-by-expert loads,
  batch counts, snapshot changes, run configuration and initial/order
  digests. No externally supplied checkpoint is needed.
- flat_validation.json: five step sizes x two validation seeds, full length.
  matched.json: bias, guardBias, onceBias, gainBias, linearBias, flatTune
  x five seeds. The original training grid is unchanged. Refit duplicates
  check reproducibility and are not additional independent observations.
- scale_shared.json preserves earlier shared-host probe samples. heads.json
  includes the new serial, interleaved scale probe; wall times are not replay
  invariants. The original timing records predate the added 0.4.0 validation
  work. They are not latency promises for the patched paths. Serial does not mean exclusive access to physical cores.

## Decision experiments

- PREREG.md is hashed by both drivers. Its chronology is locally recorded,
  not independently timestamped. These are new fits, not new books.
- learned.json stores fit/split fingerprints, 192 ordered layer-chunk cases,
  per-head trace/query rises and detector fractions, per-token NLL, cut,
  decision, prefix-only and combined MSE. Head-major order, 16 queries
  per head. In each path build/calls/full are elapsed and process CPU ns
  per chunk, with 4 builds and 64 calls. The dense comparator uses the
  same FP64 interface; native uses the original tensor operation. Only
  strict policies meet the k-row prefix cap regardless of gate rejection.
- controller_lock.json includes the 40 validation records and winners.
  controllers.json binds that lock and contains 80 test fits at 20 new
  paired seeds, including per-batch loads. All four policies search five
  strengths. B times include a redundant one-step dtype check removed
  after collection and are not release latency baselines. Switch varies its auxiliary coefficient instead of a rank step.
- decision.py reduces the case data. The certificate stores all paired
  controller differences, decision flags, head coverage and amortization;
  report the full uncertainty, not only the sign. Use mean error and
  coverage to screen before comparing costs. Benchmark native dense as
  well as a matched reference before any production choice.
