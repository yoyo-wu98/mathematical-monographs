# tt_shampoo 0.3.3

Offline CPU research release. Use Python 3.10+, NumPy and PyTorch;
pytest for the tests and psutil for RSS samples in the training study.
All verification commands below start at a structured extraction:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
    export CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
    export PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
    unset PYTHONPATH
    python -B -I -S code/verify.py --check
    python -B -I -S code/verify.py --check-numeric
    python -B -m pytest -q -p no:cacheprovider tests
    python -B code/mutate.py

For a fully flattened extraction (including a directory named code) use
verify.py instead of code/verify.py. The verifier needs only stdlib and is
independent of cwd. In a fresh flat root use `python -B -m pytest -q -p
no:cacheprovider` and `python -B mutate.py`: these use the local wheel
for imports. Keep conftest.py and pyproject.toml with the tests. For a
structured installation use the source or offline installation below.
The immutable certificate covers the listed files,
selection, instrumented curves, clock/cap cutoffs, table text and wheel
records. Numeric mode checks saved systems, analytic first passages and
seven scalar mutations, and matched/phase negative-screen faults. Reissue with --write on a trusted copy without a
certificate also runs numeric mode. Neither mode trains or authenticates.

## Wheel isolation

Use a fresh target, outside the source tree. Do not run this import check
from the checkout. In a flat extraction use *.whl and copy test_*.py into
a new tests subfolder of the target instead.

    D=$(mktemp -d)
    python -B -m pip --isolated --disable-pip-version-check install --no-index --no-deps --no-cache-dir --no-compile --target "$D" dist/*.whl
    cp -R tests "$D"/
    ( cd "$D" && python -B -c 'from pathlib import Path; import tt_shampoo as t; print(t.__file__); assert Path(t.__file__).resolve().parent == Path.cwd()/"tt_shampoo"' && python -B -m pytest -q -p no:cacheprovider tests )

## API

    import torch
    from tt_shampoo import TTShampoo
    layer = torch.nn.Linear(8, 4, device="cpu")
    opt = TTShampoo(layer.parameters(), lr=.003, bond="auto", fallback="muon", limit=12.)
    opt.zero_grad()
    layer(torch.ones(2, 8)).square().mean().backward()
    opt.step()

Real dense CPU float32/64 gradients only. Matrices use up to eight scores
and refresh at 1,9,... by default. Other shapes use momentum SGD.
Forced bond 1 skips sketches; bond 2 fits both sectors. In auto mode
an enabled fallback tests **product** K/T at power 1 first. If above the
limit it skips both the ratio sketch and fit (no ratio or fit metadata).
Otherwise the eight-probe ratio estimate selects bond 2 at or above
the threshold (.5 by default); only that branch fits a correction.
The API limit defaults to 1.05; the
fixed study explicitly uses 12. This is a feature, not protection of the
actual clipped metric. A threshold can collapse to a constant action.
diagnose now returns ratio and inflation (power 1 by default), not proxy.
score_inflation in tt_shampoo.spectrum defaults to a quarter power; with
limit set, decisive bounds can omit point estimates. No population claims.

solve accepts [(A,B),(C,D)] and a row-major matrix RHS. The anchor and
combined metric must be positive definite. Nonzero correction factors
must be both symmetric or both skew. Uncompressed congruences are cached;
storage="int8" or "fp16" stores blocks instead and refactors per use.
Packed rejection selects SGD until refresh. Always check state rejects.
Resume valid same-version, same-dtype CPU checkpoints with fixed routing,
refresh and storage settings. Restore checks option ranges, current route,
screen bounds or point decision, count totals, allowed actions and
refresh-period counts in the absence of packing rejections, plus tensor
shapes and dtypes. These are necessary checks, not reconstruction of
past actions or authentication of tensor values. A failed step leaves
the failing parameter and its optimizer state unchanged. Earlier
parameters may already have advanced; restore a full checkpoint before
retrying a whole group. The staged buffer/ring are transient storage.

The inflation calculation uses geometric splits and relative edge
brackets. All columns enter ordinary Schur recovery: scale roundoff
before cancellation, retry accurate summation for large problems, then
bound integer sums and compare rational inertias at opposite shifts
(width at most 16). An exact zero diagonal can pivot with a nonzero
neighbor. Impossible counts, singular pivots, unresolved signs or
straddled final comparisons raise ArithmeticError. Endpoint divisions
have a rounding margin. For scalar marginals verified by exact integer
Gram matrices the ratio is one, with strict comparison even one float
away. These are not interval proofs for floating eigensystems.

Before screening, check the ridge floor and flag mixed bases whose
smallest eigenvalue is at most sqrt(machine epsilon) times the largest.
For exactly proportional scores, normalization cancels the copy weights.
Check proportionality and nullity on the original dyadic entries; rotate
one representative to its singular values (nontrivial rank recovery up to
64 per side; reject unresolved nonzero modes). No tolerance-based rank
truncation. A structurally diagonal Gram needs no mixed-basis rotation.
A rounded outer product need not be rank one. Unsupported histories,
fits and singular subspaces fail closed. The public fit cannot return a
dense product if the anchor would lose its ridge.

At every damping, check for an exactly proportional rank-one window on
the original scores, before using a rounded buffer. Track the raw momentum
as a matrix of fractions, including arbitrary off-axis cached right sides
and continuation through zero windows. The gradients are the supplied
binary numbers; on this path the momentum hyperparameter is interpreted
as its shortest round-tripping decimal (so .9 is 9/10). Checkpoints
store these fractions as hexadecimal numerator/denominator pairs in a
byte string, not pickled Python objects. The dtype buffer and double
action cache are rounded views, never inputs to this recurrence.

On the unpacked product path the second term vanishes. Apply
(I - d uu' / ((d+ridge) u'u)) / ridge on both sides of the exact
accumulator and round only the result. By linearity this is transformed
momentum without summand rounding. The common line simply divides by
(m+ridge)(n+ridge); orthogonal components are retained, not inferred
from the parameter buffer. No small-vector cutoff is used to declare zero.
A normalized zero gives no update apart from weight decay. Reject a
missing exact prior, unresolved tiny-ridge basis switch, unrepresentable
action or a packed request at the unresolved product boundary before
commit. Other packed solves still approximate the factors. A general
nonproportional fit ends exact tracking; restart from such a prefix into
a common line with positive momentum can require explicit rejection.
Rational work and the growing integer payload (one pair per entry)
are outside the study budgets. General solves still require resolvable
anchors, pivots and representable intermediate values.

The separate sign-box codec takes ceilings and cell indices using exact
ratios of represented inputs. It supports 1 through 2**52 cells per axis,
checks decoded midpoint membership and rejects unsupported layouts.

## Reproducing the measurements

Use a separate structured copy with an EMPTY evidence directory. Commands
do not overwrite measurements. The early studies are historical:
archive.py preserves the prior cast order, small sketch and proxy but
calls the current solver. The projected-kernel tables are canonical for
reproduction; the old pre-projection solver is not shipped. Sections 11 and 19 report archived skew rows
from before Hermitian projection ahead of eigh. Recomputing can change
the chosen rate, not just the last bits. On the reference platform:

| Skew statistic | Archived | Projected kernel |
|---|---:|---:|
| Window pilot winner | .05 | .02 |
| Window mean test, .05 | .02523150 | .01418676 |
| Window mean test, reselected | .02523150 | .00737687 |
| Fit median K at step 9 | 108.45938 | 96.68292 |
| FitRMS mean test, .02 | .00434962 | .00556820 |

Each listed test arm still has 0/10 hits. Keep the projected solver.
Historical wide, cap and matched clocks predate 0.3.0. The recorded
Shuffle originally fit both terms even for polar. The phase experiment
uses an eager instrumented Gate and Paid; the 0.3.3 optimizer shortcut
does not retroactively change their costs. No elapsed-time comparison
follows across revisions. In a structured copy with original evidence,
use these read-only checks before attempting fresh generation:

    python -B code/replay_windows.py
    python -B code/replay_controls.py policy
    python -B code/replay_controls.py skew

These check 280 online windows (including independent dense labels),
scheduled fit bypasses, the pilot schedule, endpoint actions/losses and
payload peaks, and print the skew sensitivity above. The audit scores the ratio even on
91 polar windows. Against Better, the 189 remaining windows give
TP/FP/FN/TN 107/58/20/4: 78 errors versus 62 always selecting two.
These are clustered diagnostic labels, not loss comparisons.
Reported reference platform: macOS arm64,
Python 3.13.5, NumPy 2.5.5, PyTorch 2.16.0. Clock fields and the pilot
deadline will change; replay loss equality is environment-specific.

    python code/bench.py quad pilot
    python code/bench.py quad test
    python code/bench.py net pilot
    python code/bench.py net test
    python code/probes.py
    python code/audit_layers.py
    python code/report.py
    python code/cross.py pilot
    python code/cross.py test
    python code/study.py pilot
    python code/study.py test
    python code/capped.py plan
    python code/capped.py test
    python code/matched.py pilot
    python code/matched.py test
    python code/decisions.py
    python code/attention.py
    python code/rates.py pilot
    python code/rates.py test
    python code/phase.py pilot
    python code/phase.py test
    python code/scale_probe.py
    python -c 'import sys; sys.path.insert(0,"code"); import report,verify; print(report.upgrade(verify.load),report.interventions(verify.load))'

The first study test is seed-paired; the follow-up cap plan is exploratory
and uses disjoint seeds. Clocks omit evaluation and telemetry. Peak state
means the maximum live tensor/array payload at refresh, not allocator peak.
RSS samples include the interpreter and prior allocations. Raw checkpoints
use [step, training seconds, validation nats, test nats or null].

## Intervention records

The rates study tests both pilot objectives on starts 411-420; coincident
selections share rows. Final loss is null at failure. The phase plan uses
only validation positions and inherits thresholds from matched_pilot.
For exact test replay keep that plan and remove only phase_test.json
in a disposable copy. Re-running the pilot changes deadline budgets.
Use an otherwise idle host to study wall time; the supplied host was
shared. No assumption of exclusive scheduling enters the results.

phase_test records cumulative [wall, calling-thread CPU] seconds as two
arrays from step 0 to 160 at stride 4. The field first records one step.
cuts indexes eligible steps, losses maps those steps plus 160 to test
nats, load is host busy percent before each timed block. Repeats are
averaged within a book and seed. Tail and Sort are order controls only.
scale_probe is a fixed-gradient stress test, not another training trial.
Snapshots, logs, and work arrays lie outside persistent payload.

## Data

US public-domain texts, Project Gutenberg. Numeric alphabet space, a-z
in that order; lowercase, collapse nonletters to spaces, strip. No download
needed. Alice's Adventures in Wonderland by Lewis Carroll, eBook 11:
https://www.gutenberg.org/ebooks/11 (crop in code/probes.py), source SHA256
01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e.

The new books use the first 240000 normalized symbols starting at the
specified literal opening, excluding headers and the end marker. Source
URLs are https://www.gutenberg.org/cache/epub/N/pgN.txt with N below.

- 1342 Jane Austen, Pride and Prejudice, "It is a truth universally";
  db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883
- 1661 Arthur Conan Doyle, The Adventures of Sherlock Holmes,
  "To Sherlock Holmes she";
  922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0

For both, train [0,200000), validation [200000,208704), test
[220000,237408); pilot does not construct or score test batches.
