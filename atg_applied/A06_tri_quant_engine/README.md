# tri_quant 0.2.1 | CPU research package

This is a weight-only simulator, not a packed inference implementation.
The fixed-metric intervention is an experimental control. It is not a default
recommendation for language models. Use an unchanged extraction for audit;
use another copy for regeneration. No automatic network access.

## Check the distribution

Use CPython with NumPy, torch, pytest and Poppler utilities (pdfinfo, pdftotext).
The benchmark environment versions are in requirements.lock. From the root:

```sh
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -I -B code/verify_a06.py --check
python -I -B code/verify_a06.py --check-numeric
python -B -m pytest -q -p no:cacheprovider tests/test_tri_quant.py
```

The first command verifies files, nested RECORD, input pins, schema and
denominators, shifts, transfer, all new per-target reductions and table bodies
in TeX and rendered PDF. Numeric mode replays witnesses, original seeded
controls (tiny INT4 tie differences allowed), stress and crossed suites plus
seven AST mutations. Neither reruns inference nor authenticates provenance.
Check the archive digest separately. Keep new files and cache directories
outside the extraction. Schema 3 binds ordered loss vectors (including the
tail), solver counts and extrema, invariant plane/MLP summaries and paired
spectra. Headline prose and parity figures are also checked; remaining prose
is covered by the file digest. This verifies consistency, not provenance.

For an intact extraction with cwd code/, use verify_a06.py and
../tests/test_tri_quant.py instead. For a basename-only extraction (unzip -j)
use verify_a06.py and test_tri_quant.py directly, with the same flags.
There are no basename collisions. The flat audit restores the fixed layout
in a temporary directory and discards it on exit. Do not install or regenerate
benchmarks from a flat copy. Run pytest with -p no:cacheprovider and -B.

## Library

Install from dist/tri_quant-0.2.1-py3-none-any.whl with pip --no-index --no-deps
in an environment with dependencies already available.

```python
import numpy as np
from tri_quant import balance, align, encode_decode
abc = [np.diag(t) for t in ([3., 1.], [3., 2.], [3., 1.])]
s = balance(abc, (5/6, 4/3, 5/6))
assert s.converged and s.backward < 1e-8
plan = align(s.factors)
bits, product = encode_decode(s.factors, plan, np.random.default_rng(0))
assert len(bits) == 58
```

balance(..., order="lr" or "rl", sweeps=1) gives a guarded pass. Inspect
residual, sweeps, converged and maximum congruence backward error. Both
Grams and the inner spectrum must be numerically resolved. Tall K,V can
make the free token cut of balance_qkv deficient. Fixed-noise risk and
slack optimization assume normal-range float64. decode takes a binary
string, layout plan, three shapes and centered shared dither arrays;
it does not need the input values. For equal variances on a square
orthogonal-product orbit, canonical_chain returns the identity-factor
representative. It rejects other products. Do not apply it to a decoder.

```python
from tri_quant.modules import QuantizedBlock, fold_
sim = QuantizedBlock(block.eval(), cal, method="safe", fmt="mxfp4")
shifts = fold_(fresh_block.eval(), cal, norm=fresh_private_rmsnorm,
               method="orient", search=True, fmt="mxfp4")
```

cal is finite CPU float32 [batch,tokens,hidden] after the original norm.
For split-half rotary Qwen2-style contiguous GQA or gated SiLU; no shared
norm, live cache, post-projection normalization, training or fused layers.
Standalone wrappers reject an external norm. fold_ changes a disposable
pair once; discard it on failure. Without a norm, undo the input change
in decoded weights. fixed=(x,z,t) replays actual shifts even with fmt=None;
rounded selects projections, leaving their paired maps in place. Use
search=True for all-group scoring. For Had the offline inverse can leave
off-grid weights. Methods: rtn, smooth, norm, had, lr, rl, joint, reverse,
aligned (joint plus full grid), identity, polar, diagonal, orient, cap,
shrink, ridge, bounded, safe. Last-axis groups of 32; mxfp4, int4, dyadic4,
asym4 or None. Method names do not imply full third-party pipelines.

## Offline reconstruction

Obtain the following public snapshots independently. Copy files to
an offline machine, keep their names, and set environment variables:

* QWEN_DIR: Qwen/Qwen2.5-0.5B revision 060db6499f32faf8b98477b0a26969ef7d8b9987.
* SMOL_DIR: HuggingFaceTB/SmolLM2-135M revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2.
  For each use config.json, model.safetensors, tokenizer.json and tokenizer_config.json.
* WIKI_DIR: snapshots parent containing the directory
  b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/
  with train, test and validation Parquet shards from Salesforce/wikitext.

On a connected staging machine, paths under the model repository are
available as https://huggingface.co/OWNER/NAME/resolve/REVISION/FILENAME
(use datasets/OWNER/NAME for data). Compare SHA-256 before loading against
evidence/inputs.json and evidence/transfer.json. Do not run remote code.
No checkpoint, tokenizer, corpus text or token IDs are bundled. The split
manifest supplies row boundaries and SHA-256 of little-endian signed int32
token sequences. Use only a clean copy for each regeneration:

```sh
python -m benchmarks.corpus inputs
python -m benchmarks.cross
python -m benchmarks.intervene discovery
python -m benchmarks.intervene primary
python -m benchmarks.intervene sensitivity
python -m benchmarks.confirm
python -m benchmarks.paired
python -m benchmarks.independent
python -m benchmarks.transfer
for m in fp smooth safe; do python -m benchmarks.corpus "$m"; done
```

Optional acceleration used for primary, sensitivity, confirm, paired, independent
and transfer only: compile benchmarks/mx.c with cc -O3 -fno-math-errno
-ffp-contract=off -shared -o mx.so outside the audit tree and set MX_CPU_LIB
to that locally built library's absolute path. It checks 340,000 normal-range
groups against the torch oracle before use. Leave unset for pure torch.
The tokenizer may warn about length when hashing the full string. No forward
uses that whole sequence: evaluation contexts are 128 or 512, calibration
prefixes up to 1,024. Timing includes host contention. Batched layer replay
and a chunked vocabulary head can differ from single-window inference.
Use evidence/protocol.md, extension.md and confirmation.md for the estimands.

Discovery retains the original real.json, controlled.json and clean.json.
The historical search used stride sampling without the tie rule. Do not
overwrite those records with benchmarks.real or benchmarks.clean and then
claim an exact historical rerun. Current discovery.json reruns unsearched
arms and diagnostic masks. primary.json contains full-grid experiments and
validation selection. sensitivity.json is the ten-fit matrix. confirm.json
contains the independent-article mask experiment. The original protocol is unchanged:
despite the "unsearched" grouping there, Reconstruct used the 512/64-tuple
search on projection error. It never entered the fallback pool. independent.json contains
channel reconstruction and the full-matrix inverse check. transfer.json is
the second model. full_*.jsonl records consecutive offsets and one NLL per
target including the tail. Observations in a06_certificate.json are derived,
including paired per-article means, not new model samples.

## Follow-up controls

Run benchmarks.paired on a clean copy of the supplied evidence. It scores
the 12 fixed test articles with dense Joint, its full pullback without repairs,
and all five V/O repairs; paired differences use the latter unmodified
pullback as reference. It also records direct and cached layer digests for
Safe and Bounded on identical calibration inputs, and an additional 12
validation articles for Safe, Smooth and RTN under the same eligibility and
32-gram exclusion rules. This post hoc check does not select a policy.

Archived short-window Qwen fits took MLP quarter powers after conversion
to FP32. Full-test Qwen and transfer took them before conversion. All paths
now apply powers in float64 and cast once. The two current short test scores
are in paired.json; the original observations and timings are retained, not
silently regenerated. For a historical short fit only, the old operation
on each already-cast MLP gain was s.pow(.25).clamp(.5,2). The weight log
now uses the codec's corrected exponent; paired.json includes the corrected
Joint diagnostics. Historical exponent/endpoint summaries are not a codec
oracle. Neither correction changes the stored historical target records.
