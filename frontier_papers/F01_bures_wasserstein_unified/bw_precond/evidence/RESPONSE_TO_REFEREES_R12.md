# Round 12 → Round 13 | bw_precond 3.10.0

This CPU release addresses the two unique majors and four unique minors from the three Round-12 reviews. Both duplicate findings are mapped below. These are engineering results; the Round-13 referee decisions and scores remain independent.

## Closure ledger

| Referee labels | Change | Acceptance evidence (R12 test_ prefix omitted) |
|---|---|---|
| Codex M1, Codex2 M1 | layers._preflight builds the delivered activation buffers and weight partner once per check, without sample weights or QDQ. It checks casts, both thin-QR DLR cores, full and Kron factors, balanced Tx consistency, factored basis images, and both transposed tiled directions above width 2048. Construction consumes this same checked pair. | ratio_standard, ratio_fisher, reciprocal_standard, reciprocal_fisher, core_preflight, wide_preflight |
| Same M1: planner boundary | predict_layer excludes failed deliveries before Option creation, ranking and Fisher pricing. Option.validate and cached-menu admission recheck them. Integrity, calibration, cost, widened score and floor gates remain separate. A failed delivery never enters the frontier, even with allow_uncertified=True. See row["rejected"] and plan["rejected"][layer] for the reason and the score-side residual. The compute thresholds remain 2e−5 FP32 and 2e−10 FP64. | cached_menu, both objectives and both diagnostic policies; no calibration or score substitution |
| Codex2 M2 | _dlr_family keeps source and fit shifted roots separate. Fit roots feed _project, source roots plus their own measured remainders feed _factored_score for every rank. Reuse requires equality. A common binary lift for two subnormal FP32 Grams protects the sketch products; energies retain original units. Unresolved source roots fail closed. | narrow_activation, narrow_weight, dense_boundary, distinct_roots; both public APIs, both vectors, J and E_block |
| Codex m1, Codex2 m1 | DLR.__doc__, _factored_score, certification_note and SUMMARY_C_V3.md identify the formal factor residual: a Frobenius estimate assuming ideal reciprocal cancellation. No bound on rounded public maps or runtime products. Dense scores still use a widened entrywise maximum. | formal_residual: nonunit D in both orders at ranks 0 and 1; nontrivial rank-2 scaling; R11 norm_and_mp retains its numerical contraction test |
| Antigravity m1 | The R10 quantized child prepends its root using os.pathsep and preserves inherited PYTHONPATH. | subprocess_path plus actual subprocesses from a separate wheel harness with only the install target on PYTHONPATH |
| Antigravity m2 | Shared.__post_init__ checks aggregate, optional penalty_ratio, gl_bound and all tensor-valued fields using the dense floating layout gate, including replacement. | shared_layout: sparse COO/CSR, meta, nested and quantized substitutions; normal and zero-aggregate controls |
| Antigravity m3 | ScaleAudit.update documents raw, unmasked e == −127 and e < −127 predicates, which can coincide with zero/nonfinite events. No counter behavior was changed. | raw_exponents checks the docstring and exact counts |

## Reproductions

On the pinned 3.9.0 ZIP all six failing decisions below selected DLR, then failed the constructor before weight QDQ. With 3.10.0 each uses **cs_diag**, costs 32 extra FLOPs, and replays successfully. The six smaller controls keep DLR. The checks run with the actual Cholesky-derived weights on extracted source and off-line installed wheels.

| FP32 pair, single rank menu | Budget | E_block winner | Fisher winner | Widened rejected DLR residual |
|---|---:|---|---|---:|
| R=4096, c=7/8, d=32, rank 1 | .20 | CS 1024 | CS 1.53125 | 4.3416585e−6 |
| Same, rank 2 | .20 | CS 1024 | CS 1.53125 | 9.6301576e−8 |
| R=64 control, ranks 1 and 2 separately | .20 | DLR 1 and 2 | DLR 1 and 2 | — |
| A00=2^−20, B00=2^20, d=32, rank 1 | .10 | CS 1024 | CS 0.564 | 1.5681335e−5 |
| Same leading block, d=64 | .05 | DLR 1 | DLR 1 | — |

The activation/weight noise pairs are (1/16, 1/32) and (.01, .025), respectively. A score-side pass alone did not establish runtime feasibility. Weight-specific range, QDQ and bias validation remain replay checks.

For d=2112, FP64 inputs and FP32 fit, 11·2^−152 narrows to 2^−149. The old energy ratio was 8/11. The following source contractions agree with the corrected rank-0 and rank-1 results in either operand order. The regressions compare all 66 entries of each block vector and both totals with zero absolute tolerance. The separate d=2048 boundary is also tested. Wide standalone scores remain uncertified.

| Other diagonal | Old J | Source J | Old E_block | Source E_block |
|---|---:|---:|---:|---:|
| 2^120 | 0.008308410358479741 | 0.011424064242909645 | 0.00012588500543151123 | 0.00017309188246832793 |
| 1 | 6.25055324205204e−39 | 8.594510707821556e−39 | 9.470535215230364e−41 | 1.302198592094175e−40 |

## Two independent CPU extractions

Each fresh /tmp root received a new extraction. A normalized rebuild compared both artifacts byte for byte. Offline pip used --no-index --no-deps --no-compile --no-cache-dir --target. Installed tests ran outside both the source and install directories. Imports and six module payloads matched; all four pytest runs passed the same 450 distinct node IDs, no skips. Both roots were removed. Python 3.13.5, torch 2.16.0, one CPU thread per process.

| Pass | Source pytest | Wheel pytest | Directed kills | Engine-only | Rebuild |
|---|---:|---:|---:|---:|---|
| 1 | 450/450 (620.48 s) | 450/450 (619.53 s) | 280/280 | 533/533 | identical ZIP and wheel |
| 2 | 450/450 (619.76 s) | 450/450 (619.41 s) | 280/280 | 533/533 | identical ZIP and wheel |

R3 through R12 per pass: **13, 20, 34, 31, 28, 41, 24, 29, 35, 25**. All 255 prior mutants remain. R10's trust_cast now substitutes a fit root; R11's norm mutation targets the corrected terminology. The R3 loader permits the R10 helper module to be mutated before pytest rewriting. Every child was checked for exit 1, the declared failure node and an assertion or missed expected exception. Collection failures, crashes and survivors do not count.

The verifier checks 35 ZIP members, 10 wheel members, wheel RECORD, normalized ordering, modes, dates, source parity and 38 SHA-256 pins. The 533 checks comprise 403 R5 range calls plus 28/19/22/13/18/15/15 R6–R12 functions (142 groups). These overlap pytest; denominators are not additive.

### Portable timing

These overlapping CPU runs test projected work and relative J error below 1%. The timing flags are observations, not idle-host performance acceptance or inference speedups.

```text
1 source d=4864 rank=64 fast_s [6.869741667, 7.08136525, 6.782593208] dense_s [321.170180375] factor 46.751420350753044 J_fast 54069590.88377804 J_dense 54069563.06428853 relative 5.14512933813549e-07
1 source median_s 6.869741667 legacy_max_lt_1s False host_speedup_gt_20 True
1 wheel d=4864 rank=64 fast_s [6.874068792, 7.366944084, 6.717484459] dense_s [320.718533125] factor 46.656287975798314 J_fast 54069590.88377804 J_dense 54069563.06428853 relative 5.14512933813549e-07
1 wheel median_s 6.874068792 legacy_max_lt_1s False host_speedup_gt_20 True
2 source d=4864 rank=64 fast_s [7.000501, 7.4021585, 6.535028792] dense_s [321.35296775] factor 45.9042813864322 J_fast 54069590.88377804 J_dense 54069563.06428853 relative 5.14512933813549e-07
2 source median_s 7.000501 legacy_max_lt_1s False host_speedup_gt_20 True
2 wheel d=4864 rank=64 fast_s [7.065052625, 7.189123667, 6.4313155] dense_s [320.465840458] factor 45.35929984781961 J_fast 54069590.88377804 J_dense 54069563.06428853 relative 5.14512933813549e-07
2 wheel median_s 7.065052625 legacy_max_lt_1s False host_speedup_gt_20 True
```

### Development findings, distinct from release replays

* Initial R12 tests: 14/15. With **both** operands subnormal, the projected FP32 Gram vanished before scoring. The common binary lift fixed this additional case; both narrowed and uncast roots are checked, including the measured remainders.
* Initial R12 mutation dry run: 23/25. The raw-mask anchor matched twice and pytest rewriting bypassed an injected helper. The runner correctly declined credit. The anchor was made unique and the helper loaded before rewriting. A preliminary wrapper also expected only one of pytest's two assertion formats; the corrected smoke accepted both existing driver formats and verified both intended failures. Neither failed attempt contributes to the final counts.
* Two concurrent log writers emitted adjacent JSON objects before their newlines. Line-oriented inspection failed. The complete JSON stream was decoded object by object, verified byte-for-byte with original separators and re-emitted as JSONL. The replay helper now serializes whole lines under a lock (100/100 concurrent large records tested). Only the wrapper output framing changed, not the package, commands, test criteria, verifier or certificate. The record preserves the original wrapper SHA and all raw separators.
* Build notices about disabled bytecode and the PyTorch quantized-factory deprecation warning are preserved. No new independent review scores, controlled speed gate, trained-model measurements or accelerator results are claimed.

## Reproduction and rollback

From the project root:

```sh
PY='/Users/yoyow/Documents/New project 3/industry_projects/.venv/bin/python'
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
"$PY" -B evidence/build_r12.py
"$PY" -B evidence/verify_r12.py --engine-only
"$PY" -B evidence/replay_r12.py
"$PY" -B evidence/rollback_r12.py --test
```

The patch recreated 35/35 members. Isolated rollback restored all 33 original member hashes and removed the four additions. Replace --test with --restore only to undo the release in Track C; evidence and prior archives remain. The active checkout was not rolled back.

## SHA-256 manifest

Paths are relative to the project root. [VERIFICATION_R12.jsonl](VERIFICATION_R12.jsonl) contains the command streams, exits, mutation diagnostics, rollback comparisons and read-backs, including this ledger. Its final digest is reported separately to avoid circular hashes. The certificate covers the full unchanged and changed source inventory.

| Deliverable or changed member | Bytes | SHA-256 |
|---|---:|---|
| `track_c_engine/bw_precond-3.10.0.zip` | 164062 | `72e98335b7170b9eeaa6020b40d0d1db93900ab94ee9dd130f897c513b745868` |
| `track_c_engine/bw_precond-3.10.0-py3-none-any.whl` | 62139 | `733c7f8167c0c966c98d179766a0a7fc26f96e7f2628af4b1c06e4a185cd29dc` |
| `evidence/engine_certificate_r12.json` | 22129 | `e0e5f54f1a4c8fbee398fbd2afcce252396defc3304d41b55e7164083cf073d8` |
| `evidence/verify_r12.py` | 9572 | `12f169f66ec462838ed291394b0a77e3663a8bb2c48b76f454f0f5eeb28a78c2` |
| `evidence/build_r12.py` | 2903 | `a218807189f5f6aa824ac70acd44d3d48b53c0d2730aaa353fea42b53d93a50b` |
| `evidence/replay_r12.py` | 6708 | `b62ec84805ca03d7a9638d3ec2da7e1bd1f0d3636e925336c4c0808d61e6635e` |
| `evidence/R12_to_3.10.0.diff` | 45720 | `6067f14d6c4df58894e9f23014d51f563cbe9d29b33c7d6a74db0cdfb7bdbe5e` |
| `evidence/rollback_r12.py` | 3779 | `d3e256b054be1137479c0ee321b5c2da6fc54f23ab02dc9191dc28a2a21605b8` |
| `track_c_engine/SUMMARY_C_V3.md` | 30395 | `87f7a0c96068a30faf0e7e57c00ded464f99e3a4b856b73e2a8f7874445600ae` |
| `track_c_engine/bw_precond/__init__.py` | 1181 | `bacccba27da5b05c144d40ff6aae0d4e01c8f80a411fba483aa4d20c53bd70ef` |
| `track_c_engine/bw_precond/layers.py` | 41902 | `ff9593ec0baa3d88f7459c98c4ba9cf7196c48fe6bae8b4720883e5c914e42e3` |
| `track_c_engine/bw_precond/predictor.py` | 52933 | `6e4222663de40f0fd95ec43ecaba54c40ce2d91da98f977d60f1ee82e2d9c80e` |
| `track_c_engine/bw_precond/quant.py` | 23188 | `e45b1086a7d8b8eaeba3687750f302ce897e6afc29ddc8317ae6aec1fbf6722d` |
| `track_c_engine/bw_precond/solvers.py` | 47256 | `bcb23c276b0a3408f9c49cda7e07129ffc51b57528d4bea8bc17ce802f470d8b` |
| `track_c_engine/pyproject.toml` | 424 | `bf8d65c6dec4862a9482eff09739a0eebb09740a67339cf577d63468c3914222` |
| `track_c_engine/tests/mutate_r10.py` | 4498 | `cd786bf9452a8e194f3bc5ca84bacce868b2e0e21a0480ff31ea26ca72a2be1b` |
| `track_c_engine/tests/mutate_r11.py` | 4330 | `6f6b62ef04d093ac16713f9db01f2e913cef779b5ecfe4707bf884a1efb1e0ef` |
| `track_c_engine/tests/mutate_r12.py` | 3413 | `4c630ef934680c81c3fc133917b3dffe4a607cb3b98101aa1494d12a456612c7` |
| `track_c_engine/tests/mutate_r3.py` | 5192 | `20de2170579c7d54e7d85df297f765ff83430c2493e752f70c5cca9d8457fc1a` |
| `track_c_engine/tests/test_audit_r10_regressions.py` | 18920 | `6948c7a808c5d9b9255fdbea357842514c13dc21590ab0d9e79ccb22cfc05b01` |
| `track_c_engine/tests/test_audit_r11_regressions.py` | 15053 | `ed1507c7ec9bd52d3c1efaecce120e98c5aa59b6aba4e1a6bff77c961fbb8527` |
| `track_c_engine/tests/test_audit_r12_regressions.py` | 9875 | `aa27487abeea9ee431465ece42b907a8d66973b8f7215607e9fca62f6fe98eac` |

| Read-only parent and reviews | Bytes | SHA-256 |
|---|---:|---|
| `track_c_engine/bw_precond-3.9.0.zip` | 157352 | `ef6b7c956ed83d4b6640c4fa870c4c0021c6cc986b30cb4b3963c760e805d5a9` |
| `track_c_engine/bw_precond-3.9.0-py3-none-any.whl` | 61051 | `30d196d9502afa1e018100dc781fc0f00e60a499a5e5d28c197be19415ff786c` |
| `evidence/audit_r12_antigravity.md` | 17825 | `f8e0d1344c7100c8df767eee5b287ccc3bda06f0b3f1e012500b79beac896ff6` |
| `evidence/audit_r12_codex.md` | 19025 | `5b5ada4b9eac25a21323e6aad025aaac0b2087127f0f37264a53196a7bc55293` |
| `evidence/audit_r12_codex2.md` | 24563 | `14cda96416b8b39512370e93f0f05eb9c33a0093f0de1117ee5bd70117df0a6e` |
