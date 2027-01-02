# Epoch-frozen spectral metrics · varstep_geo_opt 0.2.17

Shuang Wu · Bank of China · yoyo-wu98

The research package runs on the CPU and uses NumPy. It accepts a real 2-D initial parameter,
a matrix-valued gradient callback and, optionally, a scalar objective callback. No device backend is used.

```sh
python -m pip install dist/varstep_geo_opt-0.2.17-py3-none-any.whl
varstep-geo-opt schedule hj 4
varstep-geo-opt schedule nacc 8
varstep-geo-opt audit evidence/benchmarks_c.json
```

```python
import numpy as np
from varstep_geo_opt import EpochSpectralHJ, EpochSpectralNACC
x0 = np.full((2, 3), 0.4)
def grad(x):
    return x - 2*np.sin(x)

# Euclidean Hessian norm <= 3, Hessian Lipschitz constant <= 2.
# Clamp the metric to [1/2,1], so common transformed bounds are 6 and 2*2**1.5.
hj = EpochSpectralHJ(L=6, rho=6, eps=1e-6)
na = EpochSpectralNACC(L=6, rho=6, eps=1e-6, hold_contractions=True)
for method in (hj, na):
    out = method.minimize(grad, x0, budget=1000)
    print(out.status, out.evaluations, out.solves, np.linalg.norm(grad(out.x)))
```

## Numerical & Ledger-Audit Scope Contract

### Finite-precision solver

The paper's theorems concern the mathematical algorithms in exact arithmetic.
The CPU solver uses IEEE-754 binary64, round to nearest, ties to even,
with gradual underflow. It assumes the normal floating-point environment.
It does **not** promise an infinitely precise trajectory, exact singular
vectors, or bitwise agreement across BLAS implementations.

- For ordinary nonzero sources, the fast update rounds the quotient
  `h/L`, the product with the direction, then the subtraction. Here
  `L` is the binary64 update parameter, not the rational degree input.
  The solver checks **each** component near its source cell, including
  on shortened steps and retries. For a nonzero direction at a zero
  source or a fast displacement of magnitude at most `2^-51 |x|`, it
  rounds `x - h d/L` once from the supplied coefficient, update parameter
  and selected direction (including any shared binary exponent).
  This handles a source midpoint even if a companion moves freely.
  Away from these guards, separately rounded operations can differ
  from rounding the mathematical endpoint once.
- Range checks use binary scaling or rational arithmetic. A displacement
  no larger in magnitude than half the smallest subnormal rounds to
  zero, including ties. Losing some but not all nonzero components is
  a refusal, not permission to sample a partial update. With all
  components absorbed, the proposal is unpaid; a guard can try a
  separately checked unit. The range/refinement path normally rounds
  the joint displacement before subtraction and rechecks near-source
  or nonfinite endpoints from the unrounded displacement.
- Structural zeros do not establish motion. Spectral screening separates
  movement, absorption and unresolved source boundaries using the gap
  **in the direction of travel**. The inverse, work and stopping checks
  below have different precision requirements. A guard compares the
  scores it actually receives, not an exact objective reconstructed from
  the gradient. A radius test is on the computed candidate.

### What `varstep-geo-opt audit FILE` certifies

This is a fast polynomial-time **structural and documented accounting-invariant
validator**, not a complete SAT or replay-equivalence verifier. Exit 0
means the following checks passed on the supplied data. It does not prove
that any trajectory produced a hand-edited JSON file.

| Scope | Checks |
| --- | --- |
| Envelope and coverage | Positive budget, unique disjoint nonnegative-integer validation/evaluation seed lists, unique positive finite grid matched by exact numeric value, nonempty rows. Within each supplied `(task,k,method,sigma,policy)` group: each validation seed × rate once and each evaluation seed once at a grid rate. |
| Row schema and bounds | Recognized labels, counts, call budget, hit position, positive initial loss, finite nonnegative timing/noise, peak in [1, 10¹⁰⁰], outcome nulls on operational failure, loss/ratio consistency (relative tolerance 10⁻¹²) and task-specific accuracy or trace fields. |
| Work | Method-specific bounds on attempts, configured singles, gates, degree capacity, clips and short clips, persistent HJ halvings, failed tests, rejections, retries, endpoint scores and solves. A nonfailed rejection omitting its retry at budget still needs its endpoint score. |
| Terminal and trace constraints | Completed HJ histories constrain accepted retries, repeated units, forced restoration tails and possible first hits/peaks. Deterministic unit failures repeat; a fresh mini-batch cross need not. Last-call tolerance needs a retained endpoint. Guarded matrix progress concerns the scored loss, not held-out digits. A last hit must agree with the final matrix loss when the last point must be retained. Discarded trials can hit. |
| Numerical refusal | A partial attempt precedes the budget limit and adds no gradient, endpoint score, clip, failed test or retry for the refused proposal. Raw polar counts its SVD even mid-table. PolarMuon counts a nonzero last buffer; earlier zero buffers may skip a solve. Fixed identity methods use zero solves. Only refreshed spectral methods infer accepted retries from chart counts. |
| Chart accounting | Historical HJ may refactor every attempt. Cached HJ reuses a restored sample, not a fresh observation at the same point. The checks distinguish these counts at completion and at radius/stall exits, allow a possible earlier entry check, and bound partial work at numerical refusal. |

Counts are aggregate constraints, not an event log. The auditor does not
recompute gradients, verify provenance, enforce every combination of
fields, require all research groups, check tuning winners or validate
the summary and figures. Extra fields are not a provenance check.
Use `code/verify_theory_c.py --tables` for the research design, selection
and summaries, and the historical replay below for trajectory comparison.

## Interpretation

- For a fixed SPD operator pass `metric=KroneckerMetric(A,B)` to HeJiangGD or NACCGD.
  Supply real symmetric positive definite factors. Every entry, including
  integers and exact rationals, must be exactly representable in IEEE-754
  binary64. For example, `2**60` is accepted; `2**54-1` and `Fraction(1,3)`
  raise ValueError before factorization. The check sees the values submitted;
  rounding performed before the call cannot be undone. Matrix validation
  checks original list and tuple members, including nested NumPy rows,
  object-array elements and zero-dimensional boxes. Time, Boolean, complex,
  string, byte and structured dtypes cannot become numeric weights.
  Supply transformed smoothness bounds, not raw Euclidean constants. Fixed methods target
  the dual norm. A Kronecker chart keeps the normalized eigenproducts and
  their common binary exponent separate through the norm and both actions.
  The public binary64 weights are for display. Possible exits use rational
  elimination on those same factors. Public `M.inverse(g)` and
  `M.prepare(g)[1]()` are numerical binary64 actions for both built-in
  charts. A rounded zero there is not a displacement certificate.
  Optimizer proposals solve `A X B = G` over exact rationals, skipping
  empty structural blocks and using direct division for diagonal factors.
  This includes both sides of the underflow boundary, cancellations and
  ill-conditioned solves. Even an ordinary-scale eigensolve error estimate
  can exceed 0.01 subnormal units. Dense rational solves can be expensive.
  With `u = 2**-1074`, exact zeros are harmless. Nonzero displacements at
  or below `u/2` round to zero, including ties. If all vanish, the proposal
  stalls without sampling or payment. Mixed loss refuses the proposal
  before the next query, even if a surviving step is absorbed at the source.
  This raises OverflowError by default; see the bounded result below.
  Both nonidentity metrics carry the inverse exponent through the public
  inner product and symmetrize the two operand orders.
- The spectral chart uses ordered **orthogonal** singular spaces of the
  reference matrix and the computed, clamped binary64 weights. At the reference
  the dual square is the sum of squared singular values divided by the matching
  diagonal weights. Elsewhere it is the sum of weighted squared projections.
  For proposals the solver screens every inverse component, keeping the
  shared exponent separate. It scales the error radius with the sample
  norm, inverse weights, conditioning and SVD residual. Even without
  a resolvable singular gap, two orthogonal inverse charts with the same
  weights differ by at most 1/w_min − 1/w_max in operator norm. This
  bounds only the rotation error; rounding and reconstruction costs remain.
  Active magnitudes at or below 10⁻¹⁰ times the peak or within
  256 scaled subnormal units trigger refinement, as can a larger
  reconstruction uncertainty. A first source-cell boundary inside
  an active enclosure requires refinement even if another entry
  clearly moves. On a fully active chart a wholly absorbed,
  well-separated action can stall without rational Gram roots.
  Mixed supports retain a conservative exact-action check when no
  coupled coordinate proves motion. Inactive Gram blocks cannot
  authorize a step on their own. Ordinary floating-point reconstruction
  can retain small SVD residuals when a coupled move is established.
  Flat null axes use g/w to screen threatened
  components independently. A threatened midpoint can require
  refinement of the whole action. Purely scalar inputs need no
  unrelated projectors. Unresolved active cancellations or unavailable
  rational projectors can refuse an otherwise representable proposal.
  Source and range checks apply after shortening and on retry. A refined
  inverse determines charge, shortening, signed cross and unit retry.
  The stopping certificate uses Frobenius bounds,
  then a residual enclosure or root isolation and polynomial projectors on
  exact Gram matrices. It never assumes rounded singular vectors are exactly
  orthogonal. Dense boundary cases can be expensive; an unresolved comparison
  raises OverflowError. For refreshed spectral methods both the dual bound `eps²/Lambda` and the physical
  Frobenius bound `eps²` must pass. Display and scheduling norms are separate.
  Frozen spectral charts reuse only their basis certificate and invariant
  data. Each new comparison projects the current samples; ambiguous cases
  still require the polynomial test. Construct a new chart to change its basis.
  A custom metric must supply an accurate norm. Subclasses use public
  `prepare(g)` (norm and deferred inverse). Metrics without `prepare`
  use `norm(g)` and `inverse(g)`. For either protocol, integer and rational
  norms are rebuilt with Python-integer numerators and denominators before
  comparison or squaring. This includes NumPy integer components inside
  a Fraction. Stopping, contraction and the saved unit cost keep those
  values exact. A rounded magnitude used for a floating schedule never
  replaces the exact norm. Ordinary binary64 norms keep binary64 payments.
  A nonfinite, negative or nonnumeric norm, or zero for a nonzero sample,
  raises ValueError. Boolean, complex, string, byte, void and time scalars
  are not valid norms or real solver parameters.
  When the inverse is needed, the solver
  checks that it is a finite real matrix of the gradient's shape and
  saves a binary64 copy before computing a proposal, retry or HJ cross.
  Invalid directions (including Boolean, complex or nonfinite entries)
  raise ValueError before the next gradient call. Numerical inner products
  widen both operands before multiplication. This does not recover
  precision lost inside a callback. Built-in scaled and rational actions
  stay separate. Inherited `inner` uses the public inverse; inherited `dual_leq` and `contracts` use the public norm. An
  explicit override delegating via `super()` requests the parent geometry
  without reapplying the subclass scaling. IdentityMetric compares exact
  sums of squares in both public predicates, including integer samples.
  All three built-in metrics convert public squared bounds and contraction
  thresholds to unbounded rationals before arithmetic, including NumPy
  integers, NumPy-backed Fractions and the exact binary value of floats.
  Both predicates require nonnegative thresholds and finite real nonempty
  matrices conforming to the chart (and each other for contraction).
  Invalid samples, booleans and negative multipliers raise ValueError
  before any shortcut or inherited reduction.
  Every gradient call including a rejected trial counts.
  The most recent iterate on budget exhaustion can be an unfinished prefix; only
  `status == "tolerance"` indicates a stopping test. A noisy test is not a stationarity certificate.
- The absolute HJ degree and cap use the same squared target (spectral:
  `eps²/Lambda`). The dyadic decision compares `m⁸ rho² eps²/Lambda` to
  `L⁴` without rounding a transformed tolerance. Ordinary cap arithmetic
  retains binary64 square and payment rounding. The HJ cap multiplier persists.
  The helper `schedules.hj_degree` and the optimizer share the exact threshold
  conversion for all three inputs (L, rho, eps), including Python and
  NumPy integers, Fractions, other `numbers.Rational` values (such as
  SymPy rationals) and the exact binary values of floats. NACC uses
  the same conversion for L, rho and its scheduling norm. For example,
  `hj_degree(16, Fraction(1, 5), 5)` is 4 at equality, while the
  slightly larger binary64 value `0.2` gives 2. Assigning L, rho or eps updates both
  the binary64 parameter and its exact decision input. Other real solver
  parameters, including radius, use Python floats when set. The HJ
  multiplier beta is local to each run. Adaptation doubles the exact decision
  inputs separately from the binary64 parameters used for updates.
  For the lazy refreshed NACC theorem set `hold_contractions=True`.
  Do not impose a fixed degree cap or enable heuristics when invoking the theoretical rates.
  The same in-chart comparison, 400 times endpoint energy ≤ 361 times entry
  energy, controls both early termination and lazy holding. Exhaustion takes priority.
  Fixed HJ retains failed endpoints by default; spectral HJ rejects them.
  Set `reject_failed=True` for the matched identity control. Both halve beta on
  a failed test, including under the experimental relative cap.
- Inputs are finite real matrices; Boolean/complex values are not real-valued
  inputs to this API. Dimensional time scalars are not counts or real parameters.
  A budget is a positive integer. Momentum is in [0,1).
  Integer gradients and rational thresholds retain their supplied precision
  for stopping at entry, ordinary endpoints and accepted retries. Mixed containers
  with lossy integer promotion are rejected. Iterates remain binary64.
  A nonfinite gradient is not convergence. No default iterate radius is imposed;
  `radius=...` opts into bounded operational results. A proposal outside
  that radius can return `radius`; the initial point is not screened. An unresolved spectral inverse or mixed
  erasure during endpoint construction returns `numerical_unresolved` in this mode. This records the partial
  attempt, all actual gradients, guard calls and factorizations; the
  refused proposal adds no gradient, charge, clip, score or retry.
  If unit recertification fails after a guard rejection, the result
  retains the restored base and the rejected trial's actual work.
  In this case both retry flags are false: no certified retry was sent.
  Unrelated exceptions, including oracle errors, still propagate.
  If an intended displacement cannot move any binary64 entry, the solver
  does not sample or charge that proposal, latch a clip or declare exhaustion.
  A certified stall normally returns `stalled`. A guard can attempt recovery. Internally, inverse
  directions carry a binary exponent into the displacement and signed cross
  term. Other errors, including unrepresentable chart inputs, can still
  raise OverflowError before a gradient query.
- Raw polar steps carry the Frobenius, nuclear or spectral scale through
  division by L. Before multiplying the computed partial isometry by
  the split scale, the solver bounds the smallest nonzero product and
  displacement, including h/L. If normal range is not assured, it uses
  rational products of the computed binary64 operands through the
  componentwise half-subnormal test. This protects against rounding
  up as well as rounding to zero; it does not refine the SVD.
  PolarMuon stores each momentum component with an IEEE-754
  binary64 mantissa and extended binary exponent for scale-invariant directions.
  The multiply and add still round separately: this is not arbitrary-precision
  symbolic cancellation across iterations. A zero buffer intentionally samples
  in place with zero charge and no SVD.
- The SVD threshold for the partial isometry uses the unit-scale spectrum.
  Damping uses the computed singular values, including possible numerical
  remnants near rank loss. Very small damping may amplify these remnants.
  No relative accuracy is claimed for arbitrary mixed scales. Use positive
  finite clamps to bound the spectrum. A nonrepresentable metric or action
  can raise OverflowError; extreme energies and inner products may be Fractions. Tables beyond degree 65536 fail before
  allocation. Explicitly choosing a smaller maximum changes the method.
- `practical=True` uses 0.75 times the entry norm for the HJ cap and degree.
  `guard=True` requires `value=...`; it compares the difference between supplied
  finite scores with the charge using exact rational differences. Python integers,
  rationals, NumPy integers, binary floating scalars and zero-dimensional arrays
  of these numeric types are accepted. Rational numerators and denominators
  are widened to Python integers before subtraction or margin multiplication. Arrays with axes and Boolean, complex or
  time scores are not. Precision already lost in the oracle cannot be recovered.
  A rejected trial restores the start and, if a gradient call remains, tries
  one unit step. HJ saves the first direction and its unit charge together;
  an identical retry uses the same charge. A restored sample retains its
  built-in chart and prepared action.
  A new observation at the same point does not inherit that cache. `noise=...` sets
  a supplied RMS bound for the explicit degree-one gate. `adapt=True` with
  a guard doubles nominal L and rho upon rejection except on terminal numerical refusal. These are experimental.
- The schedule diagnostic reports max_prefix_squared for NACC and
  max_prefix_squared_plus_energy for HJ on a grid.
- The full measured ledger includes tuning, held-out rows, elapsed milliseconds, first
  recorded 90% reduction in matrix loss (hit), failures and guard counts. A hit can
  be a trial point, not an accepted endpoint. The MLP tables report test metrics.
  See paper/paper.pdf for proofs, hypotheses, data split, formulas and limitations.

## Reproduce

Use Python 3.13, Tectonic and Poppler. Install `python -m pip install '.[research]'`
in an isolated environment, or on this checkout run the supplied interpreter with
`export PYTHONPATH="$PWD/evidence/.deps"` for the locally staged benchmark/build dependencies.
No project requirement was installed into the supplied shared interpreter.

```sh
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest tests/
python code/verify_theory_c.py --check
python code/check_release.py --install
# Offline alternative with the supplied interpreter and staged dependencies:
python code/check_release.py --target
python code/check_round5_costs.py
```

The theory check reads the published evidence. With `--target` or `--install`, the release check also tests the wheel
in a disposable environment outside the checkout. The cost probe runs 13 HJ
evaluation cases and three NACC chart controls with and without certificate
reuse. It prints JSON; elapsed times are not reproducible constants.
For a clean wheel build use `python -m build --wheel --no-isolation` in a disposable
copy of the sources, with a fresh output directory.

**Historical replay:** the paper, figures, certificate and ledger belong to 0.2.0.
Its SVD counts and timings do not describe the 0.2.17 cache. For a full historical
comparison, restore that version with `python code/rollback.py --round2 --to NEW_DIRECTORY`
and run `python code/replay_c.py` **inside that restored tree** using the same research
environment. The script compares all fields except time and regenerates the figures
in temporary storage. Do not compare a patched execution to historical costs.

For a **new experiment** run in a disposable copy with the research
dependencies. The original driver consumes bounded results: an unresolved
trial has null loss, ratio and accuracy, earns the same 1e100 validation
penalty as other failures and contributes +∞ to the evaluation median.
It is never counted as a radius stop. Validation only selects rates and
prints boundary choices. The full command replaces the copy's ledger and
figures; `--tables` checks the design, selection and summaries before printing.
The published `--check` also verifies specific historical narrative and
table claims, so it is not a certificate for a newly measured experiment.

```sh
python benchmarks/run_benchmarks_c.py --validation-only
python benchmarks/run_benchmarks_c.py
python code/verify_theory_c.py --tables > evidence/new-tables.tex
```

The continuous finite-degree interval checks and the symbolic checks are evidence, not
a formal proof of the cited Euclidean lemmas. Reference PDF digests are in SUMMARY.md. Run `python code/rollback.py` for the
release core, or `python code/rollback.py --round1` for the pre-revision tree.
Add `--to NEW_DIRECTORY` to retain the restored copy. The historical clip-only
comparison is separate: `python code/check_round1_clips.py` uses the pinned
original snapshot. No project license grant was supplied; the wheel records
LicenseRef-Unspecified.

## Round 19 checks and published evidence

The [Round-18 response](review/round18_response.md) covers two CLI trace-accounting
bounds: two-call matrix hits and retained endpoints now bound `peak` directly, and
forced repeated single-call suffixes after a clipped or deterministic multi-call
prefix cap the latest possible first hit at `1 + 2 * clips` (and
`1 + surplus + min(surplus, prefix)`). The [16 regressions](tests/test_round19.py)
test all two-call peak cases, the three-call control, all eight clipped-prefix
groups and the three-clip controls. The solver, schedules, metrics, paper and
published grid are unchanged. Restore 0.2.16 with its wheel, reports and records
using `python code/rollback.py --round18 --to NEW_DIRECTORY`.

### Round 18

The [Round-17 response](review/round17_response.md) covers one CLI trace-predicate
defect: completed HJ hit qualification now uses the driver's matrix-loss
predicate (`loss <= 0.1 * initial`) uniformly across all branches instead of
comparing the separately rounded `ratio` against `0.1`. The
[15 regressions](tests/test_round18.py) verify all validation and evaluation
boundary witnesses, ULP brackets, tail-branch controls and negative rejections.
The solver, schedules, metrics, paper and published grid are unchanged. Restore
0.2.15 with its wheel, reports and records using
`python code/rollback.py --round17 --to NEW_DIRECTORY`.

### Round 17

The [Round-16 response](review/round16_response.md) covers two CLI envelope
defects: exact numeric rate-label matching across grid and rows (including
non-binary64-exact integers such as `10**24` and `2**54 + 1`) and nonnegative
integer seed identifiers (including seed `0`). The [55 regressions](tests/test_round17.py)
test unedited driver groups, exact controls, duplicate/mismatch rejections and
invalid seed/budget negatives. The solver, schedules, metrics, paper and
published grid are unchanged. Restore 0.2.14 with its wheel, reports and
records using `python code/rollback.py --round16 --to NEW_DIRECTORY`.

### Round 16

The [Round-15 response](review/round15_response.md) covers one CLI defect.
The [regressions](tests/test_round16.py) generate complete full- and mini-batch
digits groups at 1e-307 and 2.5e-306, their 1e-300 and 2.5e-305 stall controls,
and factorization groups at κ = 10¹⁶ and 10²⁰. They also check malformed
work and outcomes. The solver and the published grid are unchanged.
Restore 0.2.13 with its wheel, reports and records using
`python code/rollback.py --round15 --to NEW_DIRECTORY`.

### Round 15

The [Round-14 response](review/round14_response.md) covers three fixes:
raw polar range checks, exact schedule thresholds and nested factor dtypes.
The [601 regressions](tests/test_round15.py) include both radius modes,
gradient, score, charge and SVD accounting, the normal-output control,
HJ ties, NACC boundaries and both sides of the Kronecker operator.
Restore 0.2.12, its wheel, records and all three reports with
`python code/rollback.py --round14 --to NEW_DIRECTORY`.

### Previous checks

The [Round-13 response](review/round13_response.md) covers the shared
custom-norm defect. The [regressions](tests/test_round14.py) cover all
three fixed methods and both public routes, including inherited predicates,
ordinary endpoints and accepted unit retries. At L = 4 the int16-backed
norm 212 pays 44,944 for an HJ unit to 159. At tolerance 2⁵⁴, the integer
norm 2⁵⁴ + 1 must not stop, even with only one gradient available.
Restore 0.2.11, its wheel, records and three reports in a new directory:
`python code/rollback.py --round13 --to NEW_DIRECTORY`.

The [Round-12 response](review/round12_response.md) covers the shared
public-direction defect. [Regression tests](tests/test_round13.py)
compare queries, retained points, guard calls and complete attempt logs
against IdentityMetric, including integer crosses and half/single-precision
directions at a radius boundary. The offline release check runs these
tests in its isolated wheel install. Restore 0.2.10, including its wheel,
records and all three referee reports, with
`python code/rollback.py --round12 --to NEW_DIRECTORY`.

The [Round-11 response](review/round11_response.md) maps both reports
to [the regressions](tests/test_round12.py). The offline release check
covers 171 distinct publication edits and 23 regenerated edits, each on
a full and standalone ledger (388 negative CLI invocations). It also
checks the 86 published groups, four real short-budget groups and the
258-evaluation refresh. Restore the pre-patch 0.2.9 files, including
the previous wheel and reports, with
`python code/rollback.py --round11 --to NEW_DIRECTORY`.

The [Round-10 response](review/round10_response.md) maps the three reports
to [the tests](tests/test_round11.py). The 0.2.9 release checker ran the 139
prior edits and 28 distinct new edits (23 published, five regenerated)
on full and standalone ledgers: 334 negative CLI checks. It also checked
all 86 published groups, four short budgets and the evaluation refresh.
Restore 0.2.8 source, reports, wheel and records with
`python code/rollback.py --round10 --to NEW_DIRECTORY`.

The [Round-9 response](review/round9_response.md) maps all three reports
to [the regressions](tests/test_round10.py). The 0.2.8 offline check
tested 121 edits of published rows and 18 edits of regenerated rows, each
in a standalone group and the full ledger. It also checked the four
short-budget controls and replayed all 258 evaluations at published rates.
Use `python code/rollback.py --round9 --to NEW_DIRECTORY` for the
0.2.7 source, wheel, reports and records. Older rollback archives remain
separately pinned in SUMMARY.md.

The [Round-8 response](review/round8_response.md) maps the three reports
to [the tests](tests/test_round9.py). Release checks include 105 distinct
edits at both ledger sizes, real cached mini-batch trials, 258 fresh
evaluations at the published rates, and off-tree table regeneration.
The historical benchmark driver and verifier remain unchanged. Restore
0.2.6 with `python code/rollback.py --round8 --to NEW_DIRECTORY`.
The compact rollback excludes older, unchanged rollback ZIPs.

The [Round-7 response](review/round7_response.md) maps all three reports to
[the regressions](tests/test_round8.py). The external check covers 85
distinct edits at both ledger sizes, all 86 complete groups, and genuine
discarded hits at budgets 7 and 13 with fixed and reselected rates.
See [0.2.6 cost probes](evidence/round8-costs.json). To restore 0.2.5,
including its wheel and records, run
`python code/rollback.py --round7 --to NEW_DIRECTORY`.

The [Round-6 response](review/round6_response.md) maps all three reports to
`tests/test_round7.py`. The 0.2.5 release tested 52 distinct mutations at
both ledger sizes, all 86 standalone groups and fresh 37-row discarded-hit
controls at budgets 7 and 13. See `evidence/round7-costs.json` for the
0.2.5 probes. Restore 0.2.4, including its wheel and records, with
`python code/rollback.py --round6 --to NEW_DIRECTORY`.

The [Round-5 response](review/round5_response.md) maps the three reports to
`tests/test_round6.py`. The 0.2.4 release checked 30 mutations at both sizes. Its measurements
are in `evidence/round6-costs.json`. To restore 0.2.3, including its original
wheel and records, use `python code/rollback.py --round5 --to NEW_DIRECTORY`.

The [Round-4 response](review/round4_response.md) maps the three reports to
`tests/test_round5.py` and the corrected fractional oracle in `tests/test_round3.py`.
Use `python code/rollback.py --round4 --to NEW_DIRECTORY` for the 0.2.2
baseline. The 0.2.3 measurements are separate in `evidence/round5-costs.json`.

Version 0.2.2 adds 259 cases in `tests/test_round3.py` for the three Round-3
reviews. See [the response](review/round3_response.md). That suite had
704 cases. `python code/rollback.py --round3 --to NEW_DIRECTORY` restores the
0.2.1 baseline, including its wheel and audit records, without changing this tree.

The 240 Round-2 regression cases are in `tests/test_round2.py`. On evaluation
rows 2942 and 3170–3181 (zero-based), version 0.2.1 used 476 instead of 747 SVDs
for the same 747 attempts and 1,053 gradient calls. No other non-timing field
changed in these 13 probes. These are selected restore cases, not a new grid run
or a timing comparison. See `review/round2_response.md` for the individual findings.

The published 0.2.0 grid of 17 rates crosses absolute and relative HJ with identity and frozen
geometry. For each noise RMS, both policies use a common rate selected on
validation seeds only. Of 3,182 trials, 305/2,924 validation runs and 1/258
evaluation runs hit the harness radius. The failed evaluation is retained
in the ratio median as positive infinity. See SUMMARY.md for all release
digests including the wheel, whose metadata embeds this README.

```text
bc51a89f97edb69575587925ded1f32a179f3a59a4c9fccc143e17e2f9440794     47159  paper/paper.tex
eea702bd9199d1803370390c878eb91eda0a3910c850744cc99e565960ce57d3    188824  paper/paper.pdf
bd7198c76ca2115a9494661164da9025ed30772bfcb470fe0e128e51a249f4a5   2064458  evidence/benchmarks_c.json
4cded0a1f382966d7e53762a3cd3ddd7f48a6e899ce1be8c636cf597e842a986      8014  evidence/theory_c.json
cb348d655e41d6c40bc7c519900955e60af397dc91180159f05c44ce9f9d1a81      4947  evidence/round3-costs.json
60eff4943ff0f9ae123f830912638331ca997fd52c03f55fb2d9ec969fc28805     16326  tests/test_round2.py
f2db60c6c364fb63f372b2bd17f06c6b603d8bef031a3f725d84aebd8c8b84ab     12664  tests/test_round3.py
7a6587ed6b0a0b438475cded195025d1fcff2854be89562311401eea059c4124     30301  varstep_geo_opt/metrics.py
19ac059bd86fd22ddae3f22cad3c43bd0e23ea5c6895e23f792f00fd515a9aaa      9456  varstep_geo_opt/_spectral.py
f8b2e5e6c3b89668158530464b0bd3209b5375c7c33282412dad92fceb47a5ae     30119  varstep_geo_opt/optimizers.py
5e70d31738427c68908f715ca729f29879d638132bab042b457b53d77b19846b      5258  varstep_geo_opt/schedules.py
9e8c9301cf82ae0ef3bd6cf04060d72600c2d655dc7b3e64fba41cecd026e095     27593  varstep_geo_opt/cli.py
99f7bd6943020688cd528498c26e88d2a3e5866017461bd8b9d153b59b3e6ff8       708  pyproject.toml
4237ba6b7a4894e2287c26c8c12c9592aa4107f1b23d2b26ead1f196c33a9b9f     13129  tests/test_round5.py
cc41488f765766b5e877bfb75485675e61fb0da90f62fe1db79a95aba3a5ce61     12406  tests/test_round6.py
44e88c416269803bffaeb6d8fa929eb5ec05e3b2760363525b7461a8ff8502e0     13216  tests/test_round7.py
4d86ad59b6943a7414935d5531c1828b50ba006c78287b93c9f5136c9f016f27      9576  tests/test_round8.py
5b8ee909e32fc47a778e84df1d6b31f424d8375068556f9aa4ab323b2418adba       367  varstep_geo_opt/__init__.py
e18200408248a4bc1d57fafdc651bdbdd7ca344ba20053ee6177ccaaf141e862     12269  tests/test_round9.py
7e06e54da52a9ebcc41eb61d205c67c82092dc978d4275e443ed59e92669654d     11600  benchmarks/run_benchmarks_c.py
3d64f5b9e5177fafe26294d32b3768734cec74947ec07d8ac078bd3c3ea8e94d     20666  code/verify_theory_c.py
708c6536f3bf4af62a2d045e4b170b7bc9f7e15ce02de39b1617f5785a6ec4ca     13280  code/check_release.py
b7677b273fcbd84251319b63ebc6d6a3790b6b76d373e1970b4ed2599fb80d51      6757  code/rollback.py
26c7ced34afda80477fc2c4c3dfcaba8bbb81c6122e09c438bbcf0ec095521c2     11242  tests/test_round10.py
40d0be0b3e43fdfed23ebc76b4f27bef47e3a809d7edcbf13ce600d1f9dfb866      2992  code/check_round5_costs.py
196459eb8cd840bbcb248100e93643940c670c231695532decf254d579decf3b   2002083  evidence/round9-original.zip
65baa6a4ef55aa4b3ddcd2e986935fa837abd4c9b9dff122b75abaaa5b1b0981     12213  tests/test_round11.py
7dbb09c0655a0cc383f238612cc6378192a5a3a8cc68fccb6f5b3aae67a53698   2104476  evidence/round10-original.zip
8701e071ae0c589c97709a8cdd60900259b2956e9c4df055bdd7a000b4430b9e     10824  tests/test_round12.py
5a2ccd362d1ebbf245c5f8ee98a10a71f052110912399ce84d61e26b1ade3038   2149737  evidence/round11-original.zip
9ed458a9980c25e556f26b854f2c52b5005ffb88e25308fb8dc3736f420cf417      9580  tests/test_round13.py
e4c8d0be0db0b05708f91c20d8f30418ee42175fe09d52a5103b5f619ff4312b   2174928  evidence/round12-original.zip
aa14d6bce5d8470fb19feb747105564bbd9233f74f44d1b7b307693a1166f83c     11300  tests/test_round14.py
d5b811c9b4fb99e00d520dd39e65fe4d1aedc8834bf9331914af507cd63f32d4   2350472  evidence/round13-original.zip
6941cd3b5c13a9b60cdb3db7dde3034ddcb4d4e246a29cd5613d7ff2e1266733      9225  tests/test_round15.py
bba206d315b3b89c666d101e89cca5fa72e6e3e8bff791edc01910224f1c7632   2319851  evidence/round14-original.zip
e0fad21d7d40eb5771e00005fd9fd3169430d151d166ba4a3ea8a57e26c1c3da      5743  tests/test_round16.py
5db6af3e62746e130305a62d63b0b39792b063bb958d38c858d5408246305840   2385065  evidence/round15-original.zip
c0e6922a985a8c798de86325d41f734784c6a7a69eae7fd2cb240c7148a11c78      8624  tests/test_round17.py
3e72ff5a22c2e934d8fe1172d2731807578a17d743f074360e8cb1a177271b0f   2577904  evidence/round16-original.zip
c168eed8f84fb331f113d51ef36ac3a64d33090ee16a4abfa719ddc194c490ee      8214  tests/test_round18.py
7d58734693c6d528365fd2522626ad981464bf6f856b954891510a0c99cb97d1   2285975  evidence/round17-original.zip
6754de3d9a600cd3f6f28ea832a9bb0e9e889271da07d77d9083eca38984c242      6582  tests/test_round19.py
d7014c847f35e723d0d55041a94bc8d50d3ec03d9c1b3d22d7ff07fc431af1cf   2354292  evidence/round18-original.zip
```
