# Lambert-RLVR: serial search, prefix ranking and reference alarms

Release 0.3.0. Start at the extracted root. The anonymous paper is blind/paper.pdf.
Offline CPU only. Reference stack: Python 3.13.5, NumPy 2.5.5, SciPy
1.18.1, pytest 9.2.0 and a C99 compiler (cc, used by full regeneration
and the compiled-loop test). No accelerator, model or network is needed.

    export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    python code/verify_a03.py --check
    python code/verify_a03.py --check-numeric
    python code/verify_a03.py --mutations
    (cd code/snapshot && python -m pytest -q -p no:cacheprovider tests)
    python code/verify_a03.py --rerun-all
    python code/verify_a03.py --profile

--check binds README, snapshot, verifier, TeX, PDF and rendered tables to
evidence/a03_certificate.json. It checks the original report, theory
witnesses, action-matched regret, trajectory aggregation, paired ledgers
and mutation sensitivity. This is internal consistency, not a signature.
--check-numeric also regenerates the shortcuts, all monitor contrasts,
multi-order locks and the original finite and replacement panels.
It also independently rebuilds the three pruned hulls in all 32 medium
streams with vectorized first maxima and prefix charges. It does not
redraw all other simulation streams.
--rerun-all additionally regenerates every simulation including the original 64
tune/test streams, their nested count fits and 64 fresh streams; expect a long run. The C99 replay loop is built in a
temporary directory, uses no external library beyond the C runtime and
math library, and is tested against scalar decisions. Only run code you
trust. Numeric tolerance is absolute 2e-10 or relative 2e-9 for stored
floats, with separate relative tests for weak signals. Counts are exact.
Use the reference versions for discrepancies; never reissue the certificate
to mask a failure. Build PDFs from copies since their metadata affects hashes.

Paths resolve from the script, independent of the invoking directory.
For a flat distribution put the two public scripts, README.md, paper.tex,
paper.pdf and a03_certificate.json beside snapshot/ (or its contents).
Keep the benchmark, library and tests subdirectories intact. Use
python verify_a03.py in that layout and run pytest from the snapshot root.

## Results map (code/snapshot/benchmarks)

- results.json and ../BENCHMARK_REPORT.md: historical positive-query grid,
  eager count comparator, synthetic paths and replay. Historical version
  numbers in the report do not reconstruct older executables.
- shortcut.json: winner-preserving stopping on the original medium tapes.
- search.json: exact serial regret, cap plans, wins as rates, costs and
  audit break-even prices by stream. @ means substituted at source caps;
  feasibility on those rows belongs to the source plan. D = discrete,
  W = relaxation, B = 0.5. Wide grids double the upper levels.
- design.md and menus.json: depth menu protocol and paired results. Reuse
  is a sensitivity analysis; fresh is the prospectively specified simulation
  replication. The new medium Short-minus-D cost interval crosses zero.
  Short, Sign and Walk need tuning labels but no continuing rate audits.
  Compare costs using both tuning feasibility and paired accuracy. A
  positive shortMinus value means higher cost or higher pass for Short.
  See Tables 19a-b. No superiority claim follows from the historical menu.
- monitor.json: equal-information P/H and six individual bets, including
  bet2 = .05. Suffix -heavy uses telescoping starts, -05 uses risk .05.
  Stale is outside the conditional matching theorem. Times are in looks.
- prefix.json: separate policy fit and selection, five orders, all test
  and mixed wins, zero-query controls, checks, exits, discarded work,
  paired intervals and conditional forecasts. These are score queries on
  pre-generated traces, not decoding costs. The coupled comparison is
  retrospective, not an implementable early-exit policy.

--profile measures controller CPU time only; units with suffix per_pool
are complete decisions on already available pools. No inference, training,
queue, label or cancellation latency is measured. The two pinned fixtures
contain scores only. prepare_replay.py and prepare_steps.py describe raw
sources and lexical fitting; neither is run for offline checks. No candidate
program is executed. No fresh native sequential channel is claimed.

The optional pure-Python wheel beside BENCHMARK_REPORT.md contains only
the library and distribution metadata. The verifier checks RECORD and
source equality; it runs against the unpacked sources. No install needed.
For a flat extraction move the wheel with the snapshot contents. Python
3.11+ is required. Use SOURCE_DATE_EPOCH=315532800 TZ=UTC with Tectonic
for an epoch-dated build. The certificate binds the distributed PDF bytes.
