Skip-Cayley-SSM | anonymous CPU replication package | 0.3.0

From the extracted root, Python 3.10+:
  python -I -S -B code/verify_a05.py --check
  python -I -S -B code/verify_a05.py --check-numeric --mutations
These commands need no site packages, writable cache, model downloads or
network. They verify the source/measurement map, file inventory, paired grids,
arithmetic, rational witness, direct-product diagnostics, all table rows and
chart points. The verifier locates data relative to itself. For a flattened
archive use verify_a05.py in place of code/verify_a05.py. Do not mix layouts.
Checks reject extra files, links and directories in a clean extraction.
Keep logs and caches outside that tree. Flat pytest (including in a folder
named code): python -B -m pytest -q -p no:cacheprovider .
In a full development checkout, editorial material is separate and only
the certificate in the evidence directory belongs to the distribution.

Full replay, from a structured extraction:
  export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
  export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
  python -B -m pytest -q -p no:cacheprovider code/tests
  python -B code/verify_a05.py --replay
Recorded python 3.13.5, CPU torch 2.16.0 and pytest 9.2.0. Training and floating
point results may be stack-specific (relative and absolute tolerance 2e-12).
Replay trains the models from seeds and verifies losses and held-out results.
Clock samples are reaggregated, not presumed reproducible. The trained timing
data are in results.json and learned.json under inter. For a non-writing
fresh-weight timing control (not used to rank checkpoints):
  python -B code/benchmarks/controls.py
The benchmark writers are for new measurements in a separate working copy
only. Running run_benchmarks.py without --smoke replaces results.json;
controls.py, interventions.py, horizon.py, storage.py, packed.py and learned.py require --write to
replace their outputs. Any replacement invalidates release hashes.

Inventory
  blind/paper.tex and paper.pdf: standalone ASCII source and anonymous PDF.
  code/skip_cayley_ssm: reference layer, causal router and diagnostics.
  code/dist: installable pure Python wheel (torch required). For example:
    python -m pip install --no-deps code/dist/*.whl
  code/tests: production regressions and protocol checks.
  code/verify_a05.py and both reduce modules: stdlib verification and reduction.
  code/benchmarks: generators, raw JSON and protocol. A/B/C, prefix and fresh
  timing are new measurements with exact source digests, not historical
  timings. provenance.json maps every raw measurement to release inputs.
  interventions: Mute/Decay, nearest-operation and allocation controls, myopic
  forecast and precision. horizon: subsequent conditional forecast on new
  seeds. learned: structured D and real-text E. D has no feedback. Its slot
  schedule is fixed by event position. Expanded FP32 Full exceeds the cap;
  packed Full fits through 496 writes, including all test streams. packed.py
  measures both-world logits, expanded read sets, timing and live tensor
  peaks. storage.py compares prefix and FIFO with dense FP32 pairs, public
  simplex value indices and fixed-scale signed bytes on continuous payloads.
  Certificate storage keys: P/F = prefix/FIFO, R/C = raw/compact, trailing
  number = recurrent width (0 for KV). D40 has no slots. Profiles give
  inclusive quartiles in microseconds per block; peaks are tensor bytes.
  Horizon includes a mean-product control; a uniform mixture uses forecasts
  only, never the held-out outcomes.
  evidence/a05_certificate.json: archive hashes (except itself), derived
  statistics including per-cell paired contrasts, and exhibit index.
  The certificate binds this release, not independent time or authorship.

Text snapshot: Lewis Carroll, Alice's Adventures in Wonderland (1865),
https://www.gutenberg.org/ebooks/11 (public domain in the United States).
Source https://www.gutenberg.org/cache/epub/11/pg11.txt
SHA-256 01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e
Read as UTF-8 with universal newlines. Cut before "*** END OF THE PROJECT";
split on standalone CHAPTER [IVX]+. lines, discard the front matter. Lowercase
each chapter, replace each maximal non-[a-z] run with one space, strip, store
one line per chapter in alice.txt. Join I-IX with spaces to fit, skip X, join
XI-XII to test. No corpus upload, model download or test fitting is required.
