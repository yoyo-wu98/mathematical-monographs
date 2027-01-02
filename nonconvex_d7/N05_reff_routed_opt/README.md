# reff-geo-opt 0.2.11

CPU-only matrix optimizers and spectral diagnostics for Python 3.10+.
Install with `python -m pip install .` or install the wheel in dist/.
NumPy is required. Install the torch extra for dense CPU tensors, the research
extra for the experiments. Code is MIT; this does not license external data.

```python
import numpy as np
from reff_geo_opt import ReffRoutedOptimizer, audit
w = np.eye(4)
opt = ReffRoutedOptimizer([w], lr=0.01, tau=1.25)
print(audit(w))
opt.step([w.copy()])
print(opt.telemetry())
```

For PyTorch pass model.parameters(), call zero_grad(), loss.backward(), then
step(). This small in-place adapter is not a torch.optim.Optimizer subclass.
Use distinct writable float32 or float64 matrices/vectors, dense gradients,
CPU only. No closures, complex data, sparse storage or state serialization.
Parameter identity, shape and dtype are fixed at construction, even
when a missing gradient skips an update. Recreate the optimizer after
resizing. Each step checks storage, cached shapes and gradients, then
stages all directions, casts, state and telemetry before writing. CPU
tensor destinations use DLPack aliases and gradient reads use private
copies. Neither export changes the caller's storage resizability. Version
counters advance only after successful copies. Input and computation failures leave the whole
batch unchanged. Use nonoverlapping storage and no concurrent writers.
Inference tensors are not mutable parameters.

For a writable 2-D matrix with element-aligned strides, nonoverlap is
checked exactly. Let m,n be the dimensions, r,c the absolute byte strides
divided by itemsize. A zero stride on a nonsingleton dimension overlaps.
Otherwise a singleton dimension is safe. For m,n > 1, let g = gcd(r,c):
there is a collision exactly when c/g < m **and** r/g < n. The signs
do not affect the test. This admits interleaved (3,2) and (4,2) views
with strides (2,3), transposes and NumPy reversals. Vectors and strides
not divisible by itemsize retain conservative byte-span checks. Distinct
parameters may share a buffer but must not share bytes, including skipped
blocks. Empty offsets never collide; the optimizer still requires nonempty
inputs. All ready BW caches are checked before any trial, even for None
gradients.

## Finite-Precision Numerical Contract & Documented Scope

`reff_geo_opt` is a CPU reference optimizer for IEEE-754 binary64
(round to nearest, ties to even). NumPy and CPU PyTorch share the
numerical implementation. A float32 destination receives a final cast
from binary64, not direct rounding of a real-valued result.

- **Polar.** The target is the requested five or six finite quintic
  sweeps, not a limiting SVD factor. Flat spectra and independent
  scalar channels have exact-arithmetic paths. Dense sweeps use a
  bounded dyadic grid; the well-separated path normalizes the computed
  binary64 sweep. Cancellation-sensitive proposals retain the grid
  through RMS and subtraction under the rule below.
- **BW.** Exact scalar actions and verified two-level active spans
  admit algebraic comparisons. Connected blocks of width 3–12 use
  extended-precision Jacobi for required numerical contractions, capped
  at **4,000 decimal digits**. Literal 2×2 factors have a separate
  determinant formula capped at 10,000 digits. Wider blocks get a
  binary64 seed and bounded corrections, not a larger Jacobi solve.
- **Limits.** Outside the exact paths and specified refinements,
  ordinary binary64 arithmetic applies. There is no general algebraic
  rounding oracle for higher-rank rotated subnormal or radical
  cancellations. A required BW decision still uncertain after the
  applicable budget and exact tests fails closed; repeated numerical
  agreement is not a tie proof. An unresolved Polar grid, uncertified
  BW contraction or out-of-range update raises before commit. Failed
  steps preserve parameters, state, routes, counters and telemetry.
  These guarantees do not imply bitwise equivariance of rounded arrays
  under arbitrary basis changes, or stationarity of every floating-point
  loss measurement. The separate skip certificate covers its returned
  displacement, not subsequent parameter arithmetic.

### Moments and Polar updates

One-dimensional blocks use Adam without decay. Matrix updates use decoupled weight decay. PurePolarMuon uses momentum
and five or six monotone quintic Newton--Schulz iterations; this is a variant,
not the reference training recipe. By default nonzero non-Adam matrix directions
are RMS-normalized before final rounding. Set normalize=False for unrescaled directions.
Both backends use the same elementwise momentum and Adam recurrences.
For fixed beta, the internal first moment is S = beta * S + g. Each
coordinate has two float64 limbs with independent int64 exponents.
Error-free products and sums retain their residuals. Overlapping opposite
terms and excess limbs are reduced as exact dyadics; any remaining bits
are stored separately. This can increase memory and CPU cost with history
length. Adam uses the same representation for squared gradients and unit
weights. The common (1 - beta) cancels before bias correction. Adam rounds a representable
rate-scaled displacement before subtraction (otherwise it carries
the unrounded expression into the affine proposal); its first observation uses the original
gradient and its exact magnitude. Irrational roots are bracketed until the
rounding is determined.

For momentum matrices, state[i]["m"] is the physical pair (.man, .exp),
projected once from (1 - beta) * S. The bounded state[i]["v"] frame
used by power iteration never feeds back into the history. Gate reductions
lift the physical pairs to integers and sparsity counts use their nonzero
significands. Adam uses state[i]["v"] for its physical second moment.
Normalized GD uses the unweighted sum. All Polar paths use the same
Frobenius initialization G/‖G‖F, including raw polar_ns. Exact integer
dot products identify orthogonal rows or columns of the physical input.
For squared channel energies Sᵢ, start the squared quintic at Sᵢ/ΣSⱼ.
Outward dyadic bounds enclose each sweep, within-channel direction and
RMS through the affine update; a rational recurrence resolves ties.
Since x ≤ p(x) ≤ 1 on [0,1], the sum of squared channels stays ≥ 1.
For x > 0 in this interval, p(x) < 15x/8 gives a strict upper bound
even at a half-subnormal rounding threshold.

For any nonzero flat spectrum, the integer lift X satisfies XXᵀX = cX
with c > 0, including the zero entries. The rank is exactly q = ‖X‖F²/c.
A nonzero column screens the identity in integers before the full check.
Equal orthogonal energies and rank one give the same identity directly.
The common physical exponent cancels in X/√c. Raw Polar and polar_ns
apply sₖ X/√c, with s₀ = 1/√q and sⱼ₊₁ = (15sⱼ−10sⱼ³+3sⱼ⁵)/8.
Only q = 1 starts at the fixed point. Decimal grid endpoints enclose
the finite level through subtraction; exact rational squared sweeps
resolve ties. The optimizer never subtracts a rounded public direction.
Normalized Polar cancels the common level and uses X√(mn/‖X‖F²).

For nonflat dense inputs, split the exact bipartite support, omitting
empty axes. Within each connected block split further at orthogonal
row or column groups, recomputing inner products after each split.
This is valid because a block-diagonal Gram stays block diagonal under
every sweep. All blocks start from the **same full** ‖G‖F, and share
one final RMS. In a block with smaller-side Gram A, an entry missing
from A^k X for k = 0,…,dim(A)−1 vanishes in every odd sweep by
Cayley–Hamilton. Other input zeros may fill in. No tolerance defines
support, even for overlapping nonflat levels.

Dense sweeps use integer products on a common dyadic grid. One rounding
per sweep costs at most √(mn) grid units in Frobenius norm. While the
input error is below one in real units, the exact and approximate
operator norms are at most one and two. Telescoping the quintic then
amplifies the preceding error by less than 47.

When all summands have rank one, use their exact squared energies
as channels, preserving their internal proportions through subtraction.
For the remaining normalized dense cases, retain the full grid when
a nonzero affine base meets multiple summands or incomplete polynomial
support, or when a potentially live raw entry is at or below the
smallest normal binary64 magnitude.

Otherwise let D be one coordinate of the rate-scaled displacement
obtained from the binary64 sweep and its exact squared RMS, and let
B be the decayed parameter. For normal raw entries, projection changes
each magnitude and the norm by at most u = 2⁻⁵³ relatively. Thus the
unprojected displacement differs from D by at most 2u|D|/(1−u).
Use the computed sweep only if every nonzero D satisfies
**|B−D| > |D|/16**, limiting amplification of this error to 16 relative
to the computed residual before final rounding. For like signs, compare
squares exactly; otherwise the test is automatic. If any coordinate
fails, refine the whole matrix with a single unprojected RMS. No
gradient or small residual is clipped.

For grid normalization, the reverse triangle
inequality then gives a factor of at most two in units of the computed
norm. Refine from 160 through 5,120 bits until both endpoints round
alike; otherwise raise before commit.
This is a CPU reference path. Exact support checks, dense products and
refinements can be expensive. A final float32 cast can lose precision.

### BW factors and midpoint decisions

BWState.apply returns the raw transport action by default. L, R and
damping use scale-squared units. The physical Grams and shifts are
exact. Each Gram splits at exact zero connections. On each nonzero
component pair G with damped blocks A, B, test AG = aG and GB = bG
independently. Each proved side contributes its own inverse square
root scalar: right multiplication preserves the left identity and
vice versa. A joint AGB = cG gives G/√c even if neither side alone
acts by a scalar. All three tests use exact physical operands.

Basis requirements are the union of the unsolved sides of active
pairs, on refresh and frozen reuse. An inactive or scalar side may
defer an unavailable root at any width. Its zero marker is never a
factor. Preflight checks the marker and metadata. Exact history, a
damping lower bound and trace upper bound survive deferral. A later
required unavailable root fails before commit; streaming updates
recompute the requirements from the new history. After these guards,
AG = GB permits the rational solve A⁻¹G = GB⁻¹ for the two-root action.

All remaining active small factors are checked, even for ordinary
inputs or single-term products. Disconnected widths do not gate this
check. Pairs use the exact determinant and a Decimal inverse root.
For connected sizes 3–12 let b and s be the binary exponent gaps from
the largest damped diagonal to the smallest nonzero coupling and the
smallest positive spacing of distinct damped entry magnitudes (including
zero), respectively. Compute both before conversion. Jacobi starts with
at least max(280, 200 + ceil(0.35 max((k−1)b, s))) digits plus any
additional damping requirement. The relative rotation cutoff is 10^(8−p)
at precision p. No small entries or gradients are clipped.

For A² = tA − dI the inverse root is ((t+√d)I−A)/√(d(t+2√d)).
A reusable factor requires the full identity and rational √d. For a
disputed adjacent binary64 midpoint it suffices to prove
**A²G = tAG − dG** and the analogous identity for B acting on Gᵀ,
unless a side already acts by a scalar. Two independent entries of
(G, AG) determine t,d. Verify the identity on every entry in rational
arithmetic. This excludes precisely dormant spectral modes without
discarding any nonzero coupling. The relation survives multiplication
on the opposite side; it is never cached as a whole-block identity.
This covers two-dimensional active planes, including rotations into
larger connected blocks, subject to the same factor availability and
precision checks. The numerator has form a+b√d+c√e+h√(de) for the
two quadratic constant terms d,e.
Check its sign first; then compare squares, including the exact RMS.
Each sign reduces to rational comparisons by squaring only opposite
terms. Equality rounds to nearest even; the same test resolves raw
half-subnormal survival. Approximate agreement never proves equality.

Each ordinary connected block wider than 12 uses its own squared unit
(the binade of its largest damped diagonal). Recompute that unit from
the physical cache at application. The axis minima ld_sq and rd_sq
remain diagnostics, never the divisors of these blocks. The binary64
eigensolve is only a seed. Use four residual corrections in its approximate
eigenbasis at 64 decimal digits; this does not extend Jacobi to wider
matrices. Check the result against the **exact** locally scaled input.

For every numerical factor, check the candidate X is positive
definite and compute r = ‖XAX−I‖∞ exactly. For r ≤ 1/2, conjugation
and inverse-square-root order reversal bound the true inverse root
between X/√(1+r) and X/√(1−r). Hence each entry error is at most
r maxᵢ Xᵢᵢ. Propagate both errors and their product through the active
contraction. One squared RMS sums rational energies over all active pairs and
divides by the full matrix size.
If endpoints disagree after rate, decay and binary64 rounding and
the exact test cannot decide, refine within the available budget. An unresolved required
solve raises FloatingPointError before commit. Caps remain 4,000
Jacobi digits (widths 3–12) and 10,000 for pairs. A wide factor has
no further refinement budget. When an interval includes zero, absence
from every A^k G B^l for k < dim(A), l < dim(B) proves an exact zero
by Cayley–Hamilton (shifts do not affect the spans). A small nonzero
is never silently treated as symmetry. The local 1e14 condition guard
alone cannot certify a contraction. Prefer streaming damping.

Unscaled rational contractions preserve the squared divisor or RMS
until the affine update (1 - lr * decay) * p - lr * u. Isolated pairs
use exact energies. Exact storage and solves can increase CPU and memory
cost with dimension and history. Diagnostics beyond binary64 range use
decimal.Decimal (test with .is_finite()). An out-of-range destination
or complete binary64 underflow of a nonzero rate-scaled raw BW action raises; a normalized direction
need not form the raw action.

### spectral_gate / certified inputs

Formal integer widths `k` in `peak(k)`, `gain_interval(k, ...)` and `minimax_scalar(k, ...)` accept any exact positive integer (including `k > 2^53`); real endpoints, thresholds, smoothness constants, matrices and vectors must be finite real values losslessly convertible to binary64.
The peak uses an exact integer input and a high-precision Decimal root.
Its rank is capped at the binary64 predecessor of 2. A height or upper
gain bound outside binary64 range can be positive infinity.
For real-valued inputs, exactly representable integers and float32
values are accepted. Lossy conversions of integers or wider floats, bools, complex,
Decimal and object arrays are rejected before reduction. Python sequences
are checked before promotion.
No API can recover precision already lost in caller-side conversion.
CSV and --tau numbers use binary64 literal syntax (underscores only
between digits). Use typed NPY for exact source data.

Run `reff-geo-opt path/to/file.npy --tau 1.25` (or comma-delimited text).
audit uses one SVD for nonzero input; power_iteration and the gate use none. Zero input has
sentinel ranks zero, gains None. Routing tests the momentum matrix, then
uses the current gradient on BW calls; BW factors advance only on those
calls. The default interval gate uses a deterministic induced-norm cap.
rel_error, if set, must be a **known** relative singular-value error bound.
mode="estimate" is a heuristic ablation with no certificate. The interval path
lifts the original binary64 entries and computed right vector to integers
with common binary exponents, includes the actual squared vector norm,
and rounds rank endpoints and the gain bound outward. The external
accuracy assertion must hold for the returned vector normalized exactly;
omit it unless independently justified. The SVD audit is approximate.
The extra Python integer work was slower than five polar sweeps at all
four measured widths. No throughput advantage is claimed.
The minimax scalar is strictly below twice the lower rank endpoint,
including at extreme formal widths. The guarantee concerns model-optimal steps on a current gradient, not
fixed-rate momentum trajectories. model_step provides the theoretical
displacement (subtract it). Pairing and final scaling use integer/rational
arithmetic. Operator geometry uses exact squared norms for rank-one and
orthogonal-row/column directions, including at the range limits of small
entries. Other directions use a numerical spectral norm; an unresolved
range boundary can still raise FloatingPointError.
Only the dedicated certified_skip interface certifies the rounded array.

## Reproduce

From this checkout, using the Python interpreter with the research extra:

```sh
export OMP_NUM_THREADS=1
python -m pip wheel . --no-build-isolation --no-deps -w dist
python -m pytest tests/
python code/verify_theory_e.py --check
target=$(mktemp -d)
python -m pip install --no-index --no-deps --target "$target" dist/reff_geo_opt-0.2.11-py3-none-any.whl
PYTHONPATH="$target" python code/check_certificates.py
PYTHONPATH="$target" python evidence/round13/installed_audit.py
```

The benchmark JSON and its seven measured sources are unchanged from
0.2.0. The checker verifies those files inside evidence/timed-source.zip
and checks the live sources separately against evidence/verification_e.json.
To reproduce the historical implementation, extract the timed sources in
a separate copy. Use a separate checkout for retiming:
`python benchmarks/run_benchmarks_e.py` replaces the evidence JSON;
wall times and matched-clock prefixes vary. The verifier checks the frozen
manuscript, so a retimed run is expected to require new table rows (print
with --rows), refreshed figures and editorial review before checking.
For a new measurement, also archive the exact files listed under source
in the new JSON as evidence/timed-source.zip, using relative paths. Run
`python code/verify_theory_e.py --write --check` after updating the paper.
The checker validates metadata, rows and headers against the recorded run,
not a new corpus replay. Use standard Python (without -O).
The benchmark reads the three local Arrow IPC streams wikitext-{train,
validation,test}.arrow in WIKITEXT2_DIR or the datasets cache for
Salesforce/wikitext, wikitext-2-raw-v1, revision
b08601e04326c79dfdd32d625aee71d232d685c3. To populate an empty cache,
use datasets.load_dataset with that repository, configuration and revision;
point WIKITEXT2_DIR at the resulting Arrow files. The dataset is not bundled.
See the paper for attribution, experimental scope and corrections to the
naive envelope, power-iteration and scale-equivariance claims.

For the theorem-backed skip use
`from reff_geo_opt.certified import certified_skip` and
`d = certified_skip(current_gradient, smoothness=L_op, tau=1.25)`.
Subtract d.displacement if it is not None, otherwise abstain and use a
separately justified direction. Pass d.vector as vector on the next call.
This robust scalar does not need the true spectral norm. The bound also
accounts for final rounding via the exact projection of L times the
returned array onto the gradient and a residual norm bound. It excludes
rounding in a subsequent parameter subtraction. Zero input returns a zero array. For nonzero input the skip abstains
if the displacement vanishes or loses the threshold, and raises on
displacement overflow. Do not normalize
the resulting displacement. For tight thresholds in SpectralGate explicitly
set hysteresis between zero and tau minus one.

## Round 2 measurements

The original sparse stress grid broke FrozenBW on 3/3 held-out seeds.
A separate post-review three-rate grid selected 5e-6 on seed 101 and
finished 3/3 (MSE 0.487208, weighted MSE 0.122566). This beats Stream
and GD on MSE but loses to both on weighted MSE. Adam wins both.
On WikiText-2, Routed lost to Polar on all three paired seeds by both
step count and retrospective wall budget. These are short, noisy CPU
measurements. See SUMMARY.md for the wheel hash and complete manifest,
and review/round12_response.md for the Round-13 patch crosswalk.

### Snapshot SHA-256

The wheel embeds this README. Its digest is in SUMMARY.md; dist/SHA256SUMS
covers the wheel, summary and release ZIP without self-references.

- `paper/paper.tex`: `1197e11754f62cdcee5783251d36782a22b01a89d8af7477b7e82a13a39deed9` (42009 bytes)
- `paper/paper.pdf`: `52e341a8c5ef64cc0a9881040141f4ec27e4405fdce40747e56a6b4f1c89bfb8` (342945 bytes)
- `evidence/benchmarks_e.json`: `6fb7a27f0aee26808bc3546be7ad24985a6abe73e15c6c037aff6f3e81cf8606` (269358 bytes)
- `evidence/timed-source.zip`: `bdf392c24f0e7a3013dd04305f69f46725db41703f28986918395935d7e39fc1` (15536 bytes)
- `evidence/verification_e.json`: `5d24ad1075037a86ed409c011abca1e6241b418aca8e1c38d8c678d780f35bc0` (1453 bytes)
- `code/verify_theory_e.py`: `8f4db6f32e343a29ddbedfd6703187505fc46b2a55ec1b3b5ee9dfa18e2823de` (16372 bytes)
- `pyproject.toml`: `aece7dbd900fb0eb83d099ee7a084d7c62593b17b78132d05d3ba1199def9c92` (733 bytes)
- `reff_geo_opt/__init__.py`: `2b7cea288ad9135555dfab4ed791201083a7a62451b3fb10e517b3edd606aad2` (410 bytes)
- `reff_geo_opt/_exact.py`: `a23298654d2d02c3e22f535bc8ebebe99e0a907876858ce4c454bb187ac742c1` (3134 bytes)
- `reff_geo_opt/certified.py`: `3a79958c3a9394917d72fbeea61ce54c3156ad7d2b9b4ec47bf745dea0de75ff` (2434 bytes)
- `reff_geo_opt/cli.py`: `4ee331fa725301e5b534896264801d2748ab5f833c46624f17dd5a206068c839` (2114 bytes)
- `reff_geo_opt/optimizers.py`: `ba4254ffd615091c2f3fb697f838df14c7a77153de1269850fc1c875753a71d9` (72411 bytes)
- `reff_geo_opt/spectral_gate.py`: `541cf8a3e11bd6269f67f948994c514235f5b1ea008f736509ca81aa1fa710f7` (8705 bytes)
- `code/check_certificates.py`: `a8042f09cd9dde5994a2874d64b733cfac5c3393ee784dc49a429824da20241c` (3118 bytes)
- `tests/test_round4.py`: `6d41475dfd376974b393a621c658288393b31920ee156f0d0c4767bc40bd1205` (12865 bytes)
- `tests/test_round5.py`: `73d19333c0498e68473ce686813c7750655331322bdecaa6d9f5dfac354e415c` (14967 bytes)
- `tests/test_round6.py`: `0393d3ed331003443bf243c79da06535ec66cf724b1f8878193914bdbf3e6943` (13677 bytes)
- `tests/test_round7.py`: `1d30f65c64e00f85a09cb1f3b4c98a14fac7e5d4e43bf096d3b1e97a05c5dace` (15863 bytes)
- `tests/test_round8.py`: `80c1a018d3d417c9973dd35e8f41af17d2fc9ef9921b92a83045b512ae06ad3d` (11532 bytes)
- `tests/test_round9.py`: `7817d4d53cf8e82de77e5d21dce02f010167c124c5ba012f8433e5231ea4f394` (13954 bytes)
- `tests/test_round10.py`: `5dfe0923078b8cf645ee17f2ed95f23cababcae12c65e7bf67fb066b06ebb22e` (15412 bytes)
- `evidence/round13/installed_audit.py`: `6a064f1fca953c273f4a53878ce783bbcffc74d7d199e91edaa4398103d64bd8` (12261 bytes)
- `code/rollback.py`: `c93ae2c9bd6831cb1ff005c56ef78220e3426bed58c1a963c96bf0f32b16f803` (7922 bytes)
- `tests/test_reff_geo_opt.py`: `9ff53983d3ea02794f03d73270d880f32f99016f199420b694e007dcd565c769` (26121 bytes)
- `tests/test_round11.py`: `779d37491034b85dc01da87a6c640c76af2c08cfbeb95ca0ea432a3d941272a5` (13118 bytes)
- `tests/test_round12.py`: `7764f178a7d59d077d0762c50d4e1951be1b84abdf64bd720abca9e0a57a7ed5` (12110 bytes)
- `tests/test_round13.py`: `597a3e903c4c616f2b86527763fa66671a6a33b1f2ce1b55ee45e3a5203816e1` (8625 bytes)
