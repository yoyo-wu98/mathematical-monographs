# dyadic_muon 0.3.0

CPU reference simulator for finite saturating RN/SR stores, partial polar
directions and persistent low-precision optimizer state. Python >=3.10;
install with NumPy and CPU PyTorch available:

    python -m pip install .
    python -m unittest discover -s tests

In the structured tree, unittest runs the 47 core tests. Use pytest
for all 65 tests, including the protocol and mutation controls (18).

```python
import torch
from dyadic_muon import DyadicMuon, quantize, polar
model = torch.nn.Linear(8, 4, bias=False, device="cpu")
opt = DyadicMuon(model.parameters(), fmt="E4M3", lr=.004, seed=5)
opt.zero_grad(set_to_none=True)
model(torch.eye(8)).square().mean().backward()
opt.step()
print(opt.last, opt.memory())
print(quantize([1.0625, 1.25], "FP8-E4M3", "SR", seed=23))
print(polar([[1., 0.], [0., 1.e-4]], "E4M3", return_info=True))
```

A visible parameter is a dense CPU float32 carrier and is quantized in
place at optimizer construction. Construct before the first forward pass.
Use a single configuration across parameter groups. Clear gradients as
usual. Store both model and optimizer state for resume; construct first,
then load model and optimizer. Rank guards may invoke a full-precision
truncated SVD. Momentum is beta times the previous decoded moment plus
the gradient; matrices use the polar direction without shape gain;
higher-rank arrays flatten after axis 0. Scalars/vectors use sign momentum.
No Nesterov, fused kernels, gradient scaling, GPU or packed allocations.

* Formats: BF16, FP16, E4M3 (finite, 448), E5M2, E2M1 and MXFP4 (32
  row-major values per E8M0 scale, partial block padded). Decoded
  quantizer output is binary64. Signed zero is preserved; NaN and
  infinity inputs are rejected. RN ties go to even. SR uses exact
  dyadic probabilities with pseudorandom bits. Pass rng= for an
  advancing NumPy generator, or seed= for a reproducible single call.
* Defaults: RN, exponent separation on, guarded five-step polynomial,
  working residual and BF16 weight feedback. Set error_feedback_bits=0
  to disable weight feedback or 32 for FP32. A master_bits choice
  of 16 (BF16), 32 or 64 replaces feedback. stochastic_rounding=True
  disables default weight feedback. RawBF16Muon, RawFP8Muon, SRBF16Muon,
  SRFP8Muon, BF16AdamW and FP32ReferenceMuon are controls.
* memory() reports persistent tensor bytes and an ideal packed payload,
  not peak memory. MXFP4 scales are charged per block; separate moment
  exponents cost two logical bytes each. Parameters, buffers and states
  are decoded for computation; intermediate arithmetic is wider. Actual
  allocations can exceed packed counts. No hardware speedup is implied.

## Reproduction from a structured source bundle

    python code/verify_a07.py --check
    python code/verify_a07.py --check-numeric
    python code/witness.py new-witness.json
    python code/benchmark.py new-run

Only the first two commands are dependency-free (Python standard library).
The verifier also works with all files extracted by basename into one
directory. Rebuild or retrain in a structured tree. A fresh output
directory is required for training. CPU time and numerical paths can
vary by BLAS, PyTorch, NumPy and platform. Benchmarks use no downloads.

Text: Lewis Carroll, Alice's Adventures in Wonderland (1865), public-domain
book text from https://www.gutenberg.org/ebooks/11 (plain text, June 2025
revision). Chapters I-IX, X, XI-XII; no front matter or end matter.
Curly quotes and long dash mapped to ASCII, lowercased, nonprintable
characters other than LF removed, whitespace collapsed, final LF added.

## Controlled study and independent diagnostics

    python code/study.py fresh-study --workers 1
    python code/probes.py fresh-study offsets project bank stress timed
    python code/null_probe.py fresh-study
    python code/controls.py fresh-controls
    python -m pytest -q -p no:cacheprovider

Use a new directory, no downloads. The first driver saves its design before
training, then validation rows and frozen choices before any confirmation.
The distributed run used 8 separate one-thread CPU workers for this driver.
The serial clock experiment uses warmed, interleaved training, stopping
at the first completed step at or above two seconds per method. Rerun
timings and the resulting step counts and CE are host-dependent. The
fixed-step table is the primary comparison. No accelerator is used.

For second-study names see study.config and design.json. Polar controls
expose accumulator_bits=32/64 independently of exponent_separation.
schedule="raw", "mix", "pe", "wide" selects five quintics, a cubic
finish, a five-step Polar Express schedule, or direct truncated SVD.
The PE coefficients are from https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py
(polar_express_coeffs); we compare only that schedule under our own
stores, not the original end-to-end optimizer. guard controls selection
and escape, compensate the inner return, recovery="none"/"first"/"later"/"all"
the two checks and replacement. For legacy calls omitted arguments retain
the earlier settings. First means first gradient for each matrix.
profile=True counts elapsed nanoseconds inside state-update and SVD
regions. The six confirmation trace columns are checked matrices, rank
inflation, rank loss, d-1 to d inflation, escape and replacement; clock
vectors contain wall, thread CPU, state path, checks, replacement,
direct SVD (nanoseconds), then replacement count. Direction scores:
relative Frobenius error, cosine, null-axis leakage, replacement flag.
The null probe certifies a local squared-error reduction in exact
arithmetic. Center is an untuned first-step intervention only.

Austen: Pride and Prejudice (1813), public-domain text of Project
Gutenberg #1342, https://www.gutenberg.org/cache/epub/1342/pg1342.txt
(raw SHA-256 db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883).
Use zero-based half-open splitlines ranges [705,3852), [3852,4543),
[4543,4939); retain illustration captions, lowercase, fold curly quotes
and long dashes, NFKD, omit non-ASCII, collapse whitespace and add LF.
The archived split bytes govern replay. Histories in evidence/runs/
are the original fixed-grid study; evidence/r2/ contains the unchanged
second study. The verifier maps only the version label and checkpoint
compatibility block back to that design's recorded source before hashing.
The checkpoint loader opts into preserving state dtypes when available;
older PyTorch retains the explicit FP64 master restoration.

The additive controls driver reuses the distributed reference rows and
requires a nonexistent output directory. Compare its four files with
evidence/r3/. mix.json has two new 60-fit arms and a paired 60-fit GSR
replay, not 180 new instances. Optimizer SVD counts exclude target setup.
choices.json records selected iterates on the 650 fixed inputs for each
of Select and NoRank. refinement.json stores the Frobenius norm divided
by sqrt(k), maximum row/column norms and the sharpened test per first
proposal. austen_ranks.json contains input support and [input, candidate]
rank pairs in parameter order. These are post hoc diagnostics; Center
was not retrained or gated by either certificate.

In a structured extraction run pytest from the root, or from code/
with ../tests as the target.
In a basename-flat extraction pytest imports the supplied wheel.
