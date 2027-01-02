# geo_minimax_opt 0.2.14

NumPy reference optimizers, spectral descent certificates and directed rounding
thresholds. [Paper B](paper/paper.pdf) · [Measurements](benchmarks/RESULTS.md)
· [Reproduction](SUMMARY.md). Python 3.10+ and NumPy 1.23+; no Torch dependency
in the wheel.

![FP32 exits, first drops, held NLL and separate update and BF16 write timings](benchmarks/geo_opt_chart.svg)

## Finite-Precision Numerical Contract & Scope

`geo_minimax_opt` is a **CPU reference implementation** of Paper B's
optimizers. It uses IEEE-754 binary64, round-to-nearest/ties-to-even and
gradual underflow. The paper's real-arithmetic identities are not claims
of exact floating-point evaluation.

- **Transactional steps.** With finite inputs and valid hyperparameters,
  the binary64 optimizers check the proposal before committing state.
  AdamWRef and PolarMuon reject nonfinite inputs, unrepresentable updates
  and overflow of the final parameter. The operation is a rounded
  displacement followed by a rounded subtraction from the signed base
  (after binary64 decay for AdamW). The overflow midpoint is
  2^1024 − 2^970. A small outward step can overflow a large base.
  Ambiguous range checks trigger available repair or a
  `FloatingPointError`; failure leaves the inputs and optimizer state
  unchanged. A finite subtraction can still round back to the base.
  Optional lower-precision writes occur **after** this transaction.
- **Bounded history.** Exact rational history replay is restricted to
  `size <= 32, t <= 64`, including the pending step. Here size counts
  tensor entries; t counts AdamW steps or PolarMuon steps since the
  latest reset/anchor. PolarMuon also needs an exact starting anchor.
  Replay repairs sums, not every subsequent floating-point operation.
  Outside the window the recurrence uses two scaled binary64 limbs and
  an outward error bound. Local dyadic operations, closed forms and
  range checks do not require or extend a gradient log.
- **Numerical scope.** Standard binary64 rounding applies outside that
  window and to ordinary dense LAPACK SVD and Newton–Schulz (NS) sweeps
  even inside it. Relative perturbations of order O(eps_mach) at the
  working scale (eps_mach = 2^−52) can change rank, signs of tiny
  components or midpoint decisions. At the subnormal floor the error
  scale is absolute (spacing 2^−1074), not a uniform relative bound.
  Conditioning, dimension and iteration depth matter. Row/column
  permutations and zero padding need not give bitwise-identical results;
  padding can also change the specified SVD cutoff. No correctly rounded
  decomposition, exact-rank oracle or componentwise relative guarantee
  is implied. These limits do not permit committing nonfinite parameters.

## Install from this directory

Use an interpreter with NumPy. Both commands below run outside the checkout.
The temporary installation is removed when the subshell exits.

```sh
(
  set -eu
  whl="$PWD/dist/geo_minimax_opt-0.2.14-py3-none-any.whl"
  dest=$(mktemp -d)
  trap 'rm -rf "$dest"' EXIT
  python -m pip install --no-index --no-deps --target "$dest/pkg" "$whl"
  cd "$dest"
  export PYTHONPATH="$dest/pkg"
  python -c 'from pathlib import Path; import geo_minimax_opt as m; assert Path(m.__file__).resolve().is_relative_to(Path("pkg").resolve()) and m.__version__=="0.2.14"'
  python -m geo_minimax_opt benchmark --rank 8 --steps 4
  python -m geo_minimax_opt audit --fmt bf16 --x -1 --lr 1
)
```

## Python example

```python
import numpy as np
from geo_minimax_opt import (EuclideanGD, AdamWRef, PolarMuon, BWPrecondGD,
                             LowPrecisionAdapter, audit, stall_threshold)

x = np.eye(8)
g = x / 8                           # gradient of ||x||_F^2 / 16
print(audit(g, L=1))                # certificate ratio 8, best-ray ratio 1
y = PolarMuon(L=1).step(x, g)       # SVD and ||g||_* / L; near zero
assert np.allclose(y, EuclideanGD(8).step(x, g))
print(stall_threshold(1.5, .001, "bf16"))
q = LowPrecisionAdapter("bf16", gradients=True)
z = np.array([1.5, 0.])
grad = np.array([.5, 0.])
assert np.array_equal(q.step(EuclideanGD(.001), z, grad), z)
assert np.array_equal(q.step(BWPrecondGD(metric=[1, 1000]), z, grad), [1, 0])
```

## Optimizer semantics

Use one optimizer per tensor and store the array returned by `step`.
There are no master weights. Use nonempty finite real data; booleans,
complex inputs and masked arrays are unsupported. A caller-side conversion
to a real dtype cannot be undone. The step checks apply to the converted
binary64 inputs. Neither a rounded public snapshot nor a rounded
parameter difference is the hidden recurrence.

### Changing hyperparameters between steps

Construction and assignment use the same checks. All four optimizers
store a positive finite `lr` as a Python `float` before any arithmetic,
including when a schedule supplies a NumPy scalar. Conversion preserves
the value supplied, not precision already lost in the source dtype.
Real scalar fields accept non-boolean Python real numbers (including
`Fraction`), `Decimal`, and NumPy integer, unsigned or floating scalars
and zero-dimensional arrays. A zero-dimensional object array must hold
a real number itself. Convert tensor schedules explicitly, e.g. with
`.item()`. Text, raw bytes, structured values, durations, complex numbers
and masked or higher-dimensional arrays are invalid. Invalid assignments
raise `ValueError` or `TypeError` without changing state or clearing history.

- AdamWRef: `eps > 0`, `wd >= 0` (alias `weight_decay`), and `b1`, `b2`
  (aliases `beta1`, `beta2`) in [0,1).
- PolarMuon: `L` is positive or `None`; `momentum` (alias `beta`) is in
  [0,1). These real parameters also use finite Python floats. The method
  is `svd` or `ns`; `iterations` stays a positive Python integer.
- BWPrecondGD applies damping when constructing the frozen factors.

### AdamWRef

For each step k the numerator and weight advance as S ← b1ₖ S + g and
W ← b1ₖ W + 1. The square sum and its weight use b2ₖ and g². Division
uses S/W and the square root of the analogous corrected square sum.
The signed base is (1 − lr·weight_decay)x. Beta changes affect future
recurrences only. Each beta must be in [0,1)
both before and after conversion to a Python float.
Public m and v project the sums using the current complements; v is the
uncorrected **root**, not the square.

Both sums use two significands with independent int64 exponents.
Within the window, pending sums are repaired when compression loses
bits. Retained exact values feed the next update, **including step 65**;
the transition then compresses with an outward error instead of growing
the log. Recorded betas determine the replay weights. Outside the window,
directed weight bounds and moment radii enclose risky ratios. Constant
signed inputs, constant magnitudes for the square and even alternating
pairs at fixed b1 allow closed-form cancellations. At range boundaries
the ratio is compared against rational midpoints; the decayed base
participates in the screen. An uncertain outward endpoint must also fit
after displacement rounding. These are range checks, not a promise to
round every ordinary ratio exactly.

### PolarMuon

A vector is treated as one row and retains its shape. Without L, lr
multiplies the factor. With L, also multiply by the nuclear norm divided
by L (SVD) or the nonnegative pairing divided by L (NS). With momentum,
both length and direction refer to the EMA; check current-gradient
alignment separately. Starting from zero, S ← βS + g and the physical
moment is (1−β)S. Repeated identical inputs from this start supply the
original direction ray until a different input commits. A successful
zero-momentum step stores the gradient and replaces prior history.

The m property is a rounded snapshot. Assigning an array sets a physical
anchor; assigning None resets the recurrence. Changing momentum preserves
the physical state with the old coefficient, then resets the log. A
constant stream through step 64 allows a closed-form geometric anchor
even on larger tensors. An uncertain anchor cannot support exact replay.
The accumulator tracks dropped bits and decayed uncertainty separately
from numerical decomposition error. Cancellation, insufficient magnitude
separation or an unresolved spectral screen can require whole-tensor
replay. The dense screen checks the values-only SVD and retries an invalid
spectrum with a reduced SVD. If both fail, the screen requires replay.
If required replay is unavailable the step rejects before committing.
The sparse NS shortcuts do not acquire an SVD call.

- **SVD.** Keep singular values strictly above
  max(shape)·eps_mach·σ_max. Omitted modes still contribute to nuclear
  length. The ordinary factor is the product of the retained orthonormal
  bases. Sensitive disjoint rank-one blocks use squared norm comparisons.
  For mixed scales, separate disconnected supports with a common cutoff.
  A two-axis block can use its Gram square root or dominant projector;
  this avoids splicing individually reconstructed rows into a basis.
  Other dense blocks use numerical LAPACK factors.
  Each reduced SVD, including a live block or a new factorization after
  replay, is checked before computing a mask or length. Singular values
  must be finite, nonnegative, nonincreasing and correctly sized, with
  a positive leading value for nonzero input. Both vector factors must
  have the reduced shapes and finite entries. An unusable final
  decomposition raises `FloatingPointError` before the step commits.
  An exactly zero matrix still has a zero polar factor.
- **NS.** Start from Frobenius normalization and iterate the cubic at
  the requested finite depth. Small modes can remain unresolved; extra
  sweeps may amplify null-space noise. Ordinary sparse sweeps can use
  an exponent boost for fill and fading history. Extreme scales or
  depths above 12 on matrices can select wider decimal arithmetic.
  The polynomial itself needs neither SVD nor a library norm call;
  a separate uncertainty screen may use singular values.
- **Range.** A scalar length may exceed binary64 range if its final
  components fit. Sensitive paired rows use lr times the physical
  entries divided by L. Risky unpaired rows bound each normalized
  quotient using opposite extrema for that lane and its companions.
  At the upper boundary, proven rank-one identities avoid unnecessary
  decomposition. If direction uncertainty could affect overflow, a
  conservative bound may require replay or rejection even for a
  mathematically finite answer. For computed matrix factors, near-range
  pairing uses the physical entries; general SVD length bounds use a
  dual pairing and reconstruction residual. These bounds address
  accumulation error, not all errors of a numerical factor.
- **Loss to zero.** AdamWRef and PolarMuon reject complete loss of a
  nonzero displacement and guard wholly lost fresh subnormal first-moment
  inputs. For NS, a nonzero computed product on a live, currently active
  lane must survive final scaling, independent of boosting and replay.
  Generated fill and inactive history may vanish beside a surviving
  update. One exception is a well-scaled, history-free paired row:
  its direct gradient scaling permits partial subnormal rounding.
  A weak live entry (scaled magnitude ≤ 2^−40) or momentum enables
  the active-lane check on that shortcut too.

### Other APIs

- BWPrecondGD(metric=M) solves the flattened SPD system. For bw=A, factor and
  tangent must be symmetric to Frobenius skew tolerance 1e-12 times max(1,norm);
  accepted roundoff is symmetrized. The inverse action is 2(AG+GA). Rectangular
  bw_kron=(A,B) gives 2(AG+GB); kron=(A,B) solves A D B = G. A vector denotes
  a diagonal. Damping shifts each factor before positive definiteness is tested.
  Dense factors through order 64 use exact rational LDLᵀ on the stored
  damped binary64 entries. Larger factors need an integer-verified residual
  below a positive spectral lower bound; otherwise the same LDLᵀ decides
  positivity. A failed or suspect Cholesky retains exact factors for solves.
  All four modes check strict descent on the returned binary64 direction
  or the actual rate-scaled binary64 displacement before subtraction.
  Cancellation, underflow risk and nonfinite dot products trigger an exact
  rational sign check. A failed floating action retries the full operator
  in rational arithmetic; if its narrowed result still pairs nonpositively
  with a nonzero gradient, the call raises FloatingPointError. BW modes multiply
  by the supplied factors; only metric and kron invert them.
  The library freezes factors and does not project iterates onto the SPD cone.
  Extreme inputs or suspect dense solves trigger a slower rational evaluation
  on the stored binary64 data, including the rate before final conversion.
  In the BW rational fallback, a nonzero final component rounding to zero
  or infinity raises FloatingPointError.
  A step may fit even if a unit-rate direction
  does not. These range safeguards do not certify conditioning or prevent
  rounding in the final parameter subtraction.
- LowPrecisionAdapter supports fp32, fp16, bf16 and E4M3FN. Round the initial
  state explicitly. Writes default to nearest-even, with optional stochastic
  rounding between adjacent levels. E4M3FN saturates by default; the
  other formats default to overflow to infinity. gradients=True also
  rounds the gradient. A lower-precision write can overflow even after
  a finite binary64 step; it does not roll back the underlying optimizer.
- stall_threshold(x,lr,fmt,direction) returns the binary64 approximation of
  half the directed spacing divided by lr at represented x (default direction
  −1). Both signed zeros use half the smallest subnormal divided by lr.
  Parity applies to exact displacement, not equality to a rounded quotient;
  binary64 subtraction may itself land on a tie. Infinity is reserved for no
  finite neighbor (outward at ±top); interpret this as a missing spacing.
  If any finite-neighbor quotient rounds to zero or infinity, the API raises
  FloatingPointError. The CLI reports each direction separately: "underflow"
  or "overflow" for those range errors, "infinite" for a missing neighbor.
- audit computes gradient, not Hessian, statistics. Zero gradient has effective
  rank zero and undefined ratios (null). Condition is the raw scaled-SVD
  estimate without the polar support cutoff. A computed zero minimum or
  ratio overflow gives infinity; duplicate rows can still give a large finite
  estimate. This is not a test of exact rank. Absolute certificates can round
  to zero or infinity (CLI "infinite"). Ratios use the scaled spectrum directly.
  `audit`, `effective_rank`, `condition_number` and CLI audit use the same checked
  SVD as the dense screen. A failed retry raises `FloatingPointError` before
  computing statistics or encoding JSON.

## Measured examples

These CPU measurements used geo_minimax_opt 0.2.1. The 0.2.14 replay is a correctness check, not the source of these timings.

At κ=1000 FP32 GD exited after 2999 updates versus 3001 in real arithmetic;
BF16 and E4M3 fixed GD immediately at that κ. At κ=10 BF16 exited at 25
before stalling. At flat rank 64 the first-drop ratio was 64, with 193 versus
4 updates to exit; an instance-aware scalar can match polar on this spectrum.

WikiText-2 byte LM, 120 updates. Four validation rates per method and write
format, one tuning seed; three different paired evaluation seeds. Held and SD
are mean and sample SD in nats/byte. Train is a final panel, online is the
training stream. Update ms includes FP32-to-FP64 conversion and allocation
for parameters and gradients, state updates, decay and factor refresh. It
excludes graph work, final copy-back, BF16 emulation and probes.
NS6+EMA denotes PolarMuon; BW-frozen is the batch-zero negative control.

<!-- measured:start -->
| Write | Matrix rule | LR | Validation | Train | Online | Held | SD | Update ms |
|---|---|---|---|---|---|---|---|---|
| fp32 | SGD-M | 0.5 | 2.7449 | 2.7251 | 3.1855 | 2.6695 | 0.0091 | 1.589 |
| fp32 | AdamW | 0.012 | 2.5779 | 2.5803 | 2.7985 | 2.5315 | 0.0162 | 2.154 |
| fp32 | NS6+EMA | 0.04 | 2.6126 | 2.6231 | 3.1574 | 2.5748 | 0.0139 | 5.763 |
| fp32 | BW-stream | 0.5 | 2.7797 | 2.7818 | 3.3533 | 2.7225 | 0.0054 | 4.387 |
| fp32 | BW-frozen | 0.5 | 2.7568 | 2.7655 | 3.3265 | 2.7083 | 0.0075 | 2.391 |
| bf16 | SGD-M | 0.5 | 2.7605 | 2.7429 | 3.1974 | 2.6869 | 0.0102 | 1.426 |
| bf16 | AdamW | 0.012 | 2.5803 | 2.5804 | 2.7999 | 2.5312 | 0.0170 | 2.666 |
| bf16 | NS6+EMA | 0.04 | 2.6177 | 2.6280 | 3.1679 | 2.5777 | 0.0145 | 5.200 |
| bf16 | BW-stream | 0.5 | 2.8072 | 2.8071 | 3.3685 | 2.7481 | 0.0065 | 4.269 |
| bf16 | BW-frozen | 0.5 | 2.7742 | 2.7882 | 3.3405 | 2.7306 | 0.0087 | 1.897 |
<!-- measured:end -->

AdamW had the lowest mean held NLL in both formats. Both BW recipes trailed
momentum SGD; all three selected their highest candidate rate. These short
runs use a training-file suffix, not the official test set. See the results
ledger for the validation sweep, dispersion and time-budget comparisons.

<!-- hashes:start -->
## Release SHA-256

~~~text
490c335c2b5003f42157eed8fa55e65bd1d3218c037f6f080d04d9adaa8a68a3  paper/paper.tex
2aade0aee98a6df8f903570005f23e83a8506739f01424dd5bb06b26361b31ab  paper/paper.pdf
6eb0ac4bb5f16fc7197fcbadb8875f2917010e70ab4797337cb3fa413447da8a  paper/fig1_separation.pdf
3b949cd9fa9d2b28b3ea554cd94ac50d5a78986bdef922f4e7121b92d362b5e3  paper/fig2_neural_bit.pdf
7b0e53dc0dbf690cf0cff193d9a0c1ecad300ba570215044be1ced81ac28fca8  benchmarks/results.json
9276564089a814c7c383e3acf65e60479feae3745afc93d2ba083a2172413c7f  benchmarks/geo_opt_chart.svg
996de1bac857b499be0d3a604cda9813ba68f1ca2eab248dd046109229315152  evidence/certificate_b.json
7ab23305eea858e692ad42b5a1b81a09e114ecf30db50f666ff14ef1ac1e384e  geo_minimax_opt/optimizers.py
~~~

Wheel digest: [release guide](SUMMARY.md#release-sha-256).
<!-- hashes:end -->
