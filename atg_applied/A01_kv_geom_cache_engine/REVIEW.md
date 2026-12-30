# CPU cache study | offline review

Start with blind/paper.pdf. Run from the archive root with assertions enabled:

    export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
    export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
    python -B code/verify_a01.py --check
    python -B code/verify_a01.py --check-numeric
    python -B -m pytest -q -p no:cacheprovider

For a basename-flat extraction (even inside a directory named code), omit
code/ from the verifier paths. Keep pytest.ini with the flattened files:
it selects importlib collection to avoid the standard-library code module.
The plain pytest command above works unchanged. Python 3.13.5, torch 2.16.0,
numpy 2.5.5, Transformers 5.27.1, pytest 9.2.0, Apple Silicon and cc with
C11 _Float16. No installation, model, remote data or device discovery is
needed for the checks.

## Optional offline wheel check

From a structured extraction with those dependencies already installed,
use a fresh temporary directory. The wheel includes C source, not a binary.
Only the unmodified test file accompanies the installed package; the batched
teacher-forcing test uses kv_geom_cache.batch directly. No cohort or study
driver is needed for pytest. The two verifier calls still read the archive
records and use its page replay driver in a temporary directory.

    (
      set -eu
      dest=$(mktemp -d)
      trap 'rm -rf "$dest"' EXIT
      python -B code/make_wheel.py "$dest"
      cmp code/kv_geom_cache-0.4.0-py3-none-any.whl "$dest"/kv_geom_cache-0.4.0-py3-none-any.whl
      python -B -I -m pip --isolated --disable-pip-version-check install --no-index --no-deps --no-compile --no-cache-dir --target "$dest/site" "$dest"/*.whl
      python -B code/verify_a01.py --wheel-target "$dest/site" --check
      python -B code/verify_a01.py --wheel-target "$dest/site" --check-numeric
      mkdir "$dest/tests"
      cp code/tests/test_kv_geom_cache.py "$dest/tests/"
      cd "$dest/tests"
      PYTHONPATH="$dest/site" python -B -m pytest -q -p no:cacheprovider
    )

## Audit boundary

The standard-library check reconstructs table rows and verifies certificate,
asset digests, wheel RECORD and source parity, the layer census, component bytes,
per-label losses, mask persistence and splits. It also recomputes the window
win counts from strict comparisons of unrounded layer means, the factorial
summary and the byte-versus-row MSE contrast. Numeric mode rejects four
prose mutations independently of the asset seal.

The original 14-file design.sha256 remains unchanged. For the two paths
refactored since collection, code/design_v03.json contains the exact frozen
cohort and package initializer. The verifier checks the original hashes and
compares the moved batch logic and driver against these sources. The current
release, including batch.py and the new version, is bound by the certificate.

Batch.sizes() and sweep bytes are dynamic KV cache tensors, including any
policy state. A cache owns its internal codec maps; it does not own the
external gauges. Batch.gauge_bytes() deduplicates external storage across
settings and layers; layer=i restricts the count to one layer. The runner
prints this fixed bank once, outside per-request records. It is not RSS.

Digests identify records; the
certificate is neither an external signature nor proof of experimental order.
Numeric mode adds 12 executable output mutants, six semantic record corruptions,
tests, and replay of all 68 offline comparisons (times and RSS excluded).
The macro study takes a checkpoint; label losses cannot reconstruct logits.
The identity of the input is bound by hashes of actual assets and token streams.
Do not execute untrusted code or load libraries from an untrusted source.

## Evidence map and historical erratum

- model and layers are the earlier frontier; pilot_model and pilot_layers
  have frontier off. All 120 rows per layer file including Mixed, HybridH,
  RawOwn4 and KIVI2 are included in the census. These are not extra replicates.
- holdout and failed_r2_validation share the adverse numerical trace.
  Offset not explicit. Their common three methods count once. Geom4 loses
  at 8192. failed_r2_test is the earlier test attempt. Failed model and
  timing records use different arithmetic. protocols contains three earlier
  sources; no claim of executable recovery of the unknown validation offset.
- r2_base plus r2_folded equals r2_model. Count once. K+CPU has no generation.
  r2_paired and failed_r2_paired are distinct runs, not a pooled sample.
  r2_test and r2_validation are the two final historical traces. diagnostics_a01
  contains the ordered ladder and eight-bit pre-question masks: one nibble per
  copy, physical heads in layer order. All historical JSON data are preserved.
- Erratum: the old report's opening 448 label applies to 512 only. New 1024
  cases used 896. The editorial copy corrects this, removes internal references
  and fixes links. Warm fold maximum means last position, vocabulary axis.
- selection and failed_selection are different objectives, not independent
  preregistrations. runners is archived evaluation code with local input
  locators. legacy_source is the archived final engine with two comment edits.
  Replay compares the lock excluding the locator and those two source hashes.
  The package in code is the revised engine, not the old selection source.
- windows: each cell is split, refinement, key (identity/gain/phase/both),
  V (identity/Hadamard/balance/selected). All queries and layers are retained.
  cohort: each method has 256 label losses per passage and ten masks per
  secret. Quest stores all prompt rows; resident is not read.
- probe.bin: headerless little-endian FP16, Q/K/V head counts 14/2/2, each
  head 2176 by 64. No executable serialization. probe.json binds the trace.
  pages: actual per-query data. Regimes row and byte are common INT4 row and
  byte caps; low and low2 are 75 percent ceilings. No INT4 Quest at low,
  no INT2 Safe. Stream pins sinks then most recent; Snap uses causal suffix
  mass and max pooling. All comparators are local controls.
- serial: separate launches on a shared host, no samples dropped. Values
  include OS delays; no idle-host or model inference speed claim.

## Recompute in a structured extraction

Use a new directory DEST for output. Do not write over certified results.

    python -B code/page_bench.py evidence/records DEST/pages.json
    cp evidence/records/probe.bin DEST/
    python -B code/serial.py DEST

The timing script additionally needs psutil. Set QWEN_DIR to the local
Qwen2.5-0.5B snapshot (config, generation config, tokenizer, tokenizer config
and model.safetensors), WIKI_DIR to a directory containing wikitext-2-raw-v1
Parquet files. Install pyarrow for these optional, slow CPU tasks:

    python -B code/study.py DEST/windows.json
    python -B code/cohort.py DEST/cohort.json
    python -B code/page_bench.py DEST --extract
    python -B code/serial.py DEST --model
    python -B code/verify_a01.py --replay-cpu

The final command runs the historical selection, final quality and diagnostics
using archived engine sources. The --model timing mode is a separate experiment;
do not infer its times by multiplying a layer time. Compare results on the same
versions; speed, fit time and memory high-water marks are observations, not
equality targets. Sources are ASCII TeX with embedded references. Build with
SOURCE_DATE_EPOCH=315532800 TZ=UTC tectonic --keep-logs blind/paper.tex.
