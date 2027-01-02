# lattice_opt 0.2.9

A NumPy CPU reference for finite weight storage, stochastic rounding, error
feedback and partial-polar updates. Python 3.10+; optional CPU PyTorch
parameters. The MIT license covers the software, not the WikiText corpus.

```sh
python -m pip install dist/lattice_opt-0.2.9-py3-none-any.whl
lattice-opt verify
lattice-opt audit --step -1e-3
```

```python
import numpy as np
from lattice_opt import LatticeSGD

w = np.r_[6., np.zeros(31)]
opt = LatticeSGD([w], lr=0.125, fmt="mxfp4", mode="ef")
for _ in range(3):
    opt.step([-np.eye(32)[1]])
assert w[1] == 0.5
```

The audit command accepts negative exponents in both the signed step and
the input vector (a multiple of 32 values), including -2.5e-4. Specify
`--step` at most once. Every numeric token must be finite. Repeated options,
invalid flags and invalid numbers or block norms exit 2 without JSON.
`verify` runs fixed examples only. It rejects `--step` and vector arguments
with exit 2, a message on stderr and empty stdout.

## Contracts

- Finite real inputs, interpreted in binary64. Scalar grids: bf16 and fp8
  (E4M3FN). Block grids require the last dimension to be a positive multiple
  of 32 for mxfp4 or 16 for nvfp4. The latter is a **local 480-max variant**
  without a global multiplier. This is not a vendor codec or packed kernel.

### Numeric input whitelist (0.2.9)

Array arguments accept only the following, including at nested positions:

1. Exact `numpy.ndarray` with dtype kind `i`, `u` or `f`. Rank zero is valid.
2. Strided CPU `torch.Tensor` or `torch.nn.Parameter` with a single real value
   per element: signed/unsigned 8–64-bit integers, FP16/BF16/FP32/FP64 or
   supported scalar float8. Packed multi-value dtypes such as
   `float4_e2m1fn_x2`, sparse, Boolean, complex, quantized, nested, meta and
   non-CPU tensors are excluded. Reads export detached copies,
   preserving the caller's storage resizability. Sparse inputs are never
   densified, including codes, scales and explicit or implicit gradients.
3. A `memoryview` with exactly one format code from `b B h H i I l L q Q e f d`,
   optionally preceded by one of `< > = ! @`. Masked and nonnumeric NumPy
   array or scalar owners are excluded even when viewed as bytes.
4. Exact `list` or `tuple`, recursively containing only entries on this list.
   Each leaf is checked before common-dtype promotion.
5. Exact Python `int` or `float`, or concrete NumPy integer or floating
   scalars. Scalar fields such as learning rate, epsilon, weight decay,
   momentum, betas and eta accept this last category only.

Other input types raise **TypeError**. This includes bool, complex, masked,
object, structured, string, datetime and duration storage, custom subclasses,
iterators and all custom indexing or array-export proxies. We do not probe
those protocols. For labeled data, select the intended order and resolve
masks explicitly before passing an ordinary numeric array. Wrap a compatible
buffer in `memoryview` explicitly. Invalid shapes, nonfinite values and
out-of-range numbers raise **ValueError**. Widths require positive integer
scalars; invalid EF indices raise **KeyError**.

`diagnostics.compare(x, step)` takes one fresh, read-only float64 snapshot
of each distinct argument before evaluating any grid. All four audits use
those same arrays, without changing the caller’s write flags.

### Random streams

- Optimizer `seed`: `None`, an exact nonnegative Python or NumPy integer
  scalar, an exact initialized `numpy.random.Generator`, or an exact
  initialized bit generator. Only `PCG64`, `PCG64DXSM`, `MT19937`, `Philox`
  and `SFC64` are supported, including inside a Generator.
- Codec `rng`: `None` or the same initialized NumPy streams. For an integer
  seed use `rng=np.random.default_rng(42)`. Both RTN and SR validate the
  stream without drawing. Only SR consumes random values.
- Classes, subclasses, uninitialized instances, the BitGenerator base,
  RandomState, SeedSequence, arrays, callables and bound or unbound adapters
  raise **TypeError**. This includes bare allocations and engines left
  uninitialized after a failed constructor. On CPython, validation checks
  the native capsule and matches each Generator’s cached stream, engine
  and lock before use. After reinitializing an engine, construct a fresh
  Generator. Direct-key Philox and jumped streams are supported.
  Negative integer seeds raise **ValueError**. Stochastic steps stage only
  the engine's numeric state, including cached bits. They do not copy seed
  metadata or advance the caller's stream on skipped or failed updates.

### Grids and optimizers

- Walsh widths are 16 and 32. Ordinary blocks retain the dense product. For
  extreme blocks an integer butterfly in units of 2^-1074 preserves cancellation
  and rounds the normalized result once. Crest uses maximum scaling. The audit
  uses a multi-argument norm with exact squared errors at range extremes. If
  a final coefficient or norm rounds beyond finite binary64, it raises ValueError.
  Walsh coefficient overflow is also a FloatingPointError. Only the bounded
  Walsh and partial-polar matrix products ignore spurious BLAS flags; both
  operands and the result must be finite.
  Small nonzero values below the rounding threshold can still round to zero.
- `encode` returns element codes and shared bytes (None on scalar grids);
  `decode` and `formats.gaps` accept only finite cells. Integer codes and
  scale bytes may mix signed and unsigned rows, including int64 with uint64.
  Each leaf is range-checked before conversion to int64. Real inputs may
  promote mixed int64/uint64 to float64, but codes never pass through float.
  Floating-point (even 1.0), reserved and out-of-range codes raise ValueError;
  Boolean codes raise TypeError. NV scale 0 is a singleton;
  MX scale 0 means 2^-127. Scale bytes broadcast to (..., last/G).
- `quantize(x, fmt, adjacent=True, weights=..., previous=...)` uses nearest-even
  within cover and valid neighbors, including clipping. Cover sees every
  entry. Score normalization ignores zero weights; close comparisons use
  exact dyadic arithmetic. Ties prefer previous if eligible, then cover,
  predecessor, successor. Hints require unpinned adjacent RTN.
  Covering RTN is not generally idempotent on NV. The CLI verify command
  checks small examples only. Pass stored scales for pinned diagnostics.
- Pass an exact list or tuple of distinct, non-overlapping carriers.
  NumPy carriers must be writable, exact FP32/64 ndarrays; write-back
  preserves native or swapped byte order. Mutable Torch carriers must be
  strided, non-inference, writable CPU `float32`/`float64` tensors or
  Parameters. Writable negative-bit views such as `base.conj().imag` update
  the original storage. Inference tensors are readable but cannot be carriers,
  even inside inference mode. Active carriers must retain their initialized
  shape. A shape change raises ValueError before any proposal or write, even
  when the gradient matches the new shape. Skipped slots are not checked.
- Explicit gradients use lists or tuples (None skips one). For Torch,
  zero_grad, backward and step work without an explicit gradient batch.
  Gradients are converted to FP32; magnitudes above its maximum, invalid
  lengths, shapes and nonfinite values are rejected before committing.
- AdamW `betas` must be an exact list or tuple of two real scalars, or an
  exact real numeric ndarray of shape `(2,)`. Both coefficients must be
  finite, in `[0, 1)` and exactly representable in binary64. Storage, length
  and values are checked before initializing any carrier. The optimizer
  keeps an independent pair; beta memoryviews and iterators are not accepted.
  AdamW accumulates in binary64 and stores FP32 first moment and **square
  root** of the second moment (8 B/weight). Polar uses a 4-byte EMA and
  requires matrices. Eager statistics measure payload, not peak memory.
- `stats()` reports bytes per initialized weight (from the original shapes): `state_B` counts moments and residuals;
  `array_B` adds codes, scales and current live carrier bytes. All-skipped steps remain no-ops and stats stay readable even after resizing carriers to zero.
- Modes: fp32, rtn, sr, ef, ef_hadamard, sr_hadamard. Block EF defaults to
  adjacent selection only with rotation; set adjacent explicitly to toggle
  it. Feedback types: fp32, bf16, fp8. residual(i) returns a decoded copy in
  the stored basis; non-EF raises ValueError, invalid EF index raises KeyError.
- FP32 compute limit F = (2−2^-23)·2^127. FP32 baseline values and FP32
  remainders saturate to ±F before casting. On FP32 carriers unrotated MX
  clamps magnitude **codes** to the largest level on that byte not exceeding
  F. If inverse rotation overflows F, halve only the affected stored block
  (decrement MX byte; re-encode halved BF16 values) until it fits. Feedback
  uses the repaired codes; the carrier is their inverse image rounded to
  FP32. Standalone quantization and FP64 low-bit carriers retain the full
  grid. A guarded or clipped SR step need not be unbiased. Arithmetic beyond
  binary64 range can raise FloatingPointError before commit.

See SUMMARY.md for the CPU protocol, comparisons, checks and release hashes.

## Release integrity (SHA-256)

The 1,282-fit ledger is unchanged from 0.2.0. Check the wheel and this README
against `evidence/payload.sha256`; the wheel embeds this README.

- `paper/paper.pdf`: `1755a8644e2cb441ecae03c1c4c852e77cc7519869a4699e8a50a6d58b623cab`
- `paper/fig1_deadzone_cliff_theory.pdf`: `6fb326fd1a24a1e34a06232c855c097409d19e03a9b116567c0726d001ef29a6`
- `paper/fig1_deadzone_cliff_theory.svg`: `a839fceba300d1b38d25d3d9c9a5d369aff8969ade7b3a6c0e65a0ccab0edf24`
- `evidence/benchmarks_d.json`: `2bd45232cdd5f6c3c201c3f9706a826b9f46517e5b3add2c531160f4486b82b7`
- `lattice_opt/formats.py`: `bab8489d1815a858b9f8a74ddcc686fed8322746b78a96760a9efabce03b9b81`
- `lattice_opt/diagnostics.py`: `0f236d6f94e8b76f896811096b039ae816cde423825c1c4ff4b6540dafe5b97f`
- `lattice_opt/optimizers.py`: `6c74ea1509bb4341042a20079219c5cc50e9cf643bd20200844e4ad2fc52573e`
- `lattice_opt/cli.py`: `b30b4225d75ebc9b84e0c92b41454ccbddc67d470dc7cd38ce0a449a0e17e4a6`
