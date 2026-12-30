# Response to the Round 4 referees: Frontier #1, R4b

All four minor findings are closed in the 27-page R4b manuscript and verifier. The companion remains **bw_precond v3.10.0**. R4b changes no theorem, displayed probability bound, numerical proof ball or historical row. T and V refer to one-based lines in `paper/unified_flagship.tex` and `paper/verify_unified.py`. The two reports reuse finding IDs, so each ID below includes its reviewer.

## Codex #1

### R4-m1 — Signed Haar tilt

[Report, line 19](../evidence/audit_monograph_r4_codex.md#L19). R4 T913–914, 932–935 → **R4b T923–924, 942–948** (p. 12).

The confidence exponent remains positive. The signed MGF argument is λ_q = (q−p)/(2q(1−q)). For q < p, both λ_q and (1−q)A−qB on the lower-tail event are negative. Their product is positive, so the exponential exceeds one and Markov's inequality applies. Both signs reverse on the upper tail. At p = 1/32 and δ = 1/2, rational arithmetic gives −32/63 and 32/183 respectively. All 49 display blocks match R4 byte for byte.

### R4-m2 — Which quantities must be contained?

[Report, line 21](../evidence/audit_monograph_r4_codex.md#L21). R4 T1815–1818, V1948–1959 → **R4b T1357–1376, 1829–1838; V1568–1577, 1975–1980, 1994–2011, 2118** (pp. 18, 26).

The engine test measures absolute error relative to `float(arb_ball.mid())`, the certified midpoint converted to binary64. It does not require the engine value to be in the proof ball. The console and `engine.B3_comparison` in the certificate state the distinction.

| Target | Passed | Criterion | Largest observed absolute error |
|---|---:|---|---:|
| MX and both NV coefficients | 3/3 | < 4e-14 | 2.7533531010703882e-14 |
| Moment/loss entries (8 MX, 12 NV) | 20/20 | < 2e-15 | 2.5153490401663703e-16 |
| Table 1 printed cells | 8/8 | Full outward ball strictly inside printed endpoints | Not a midpoint test |

The native table grammar, delimited TeX and probability data match R4. In particular, the printed half-width is still `1e-21`; no mathematical interval was enlarged.

## Codex #2

### R4-m1 — Exact four-place OLS consistency

[Report, lines 19–23](../evidence/audit_monograph_r4_codex2.md#L19). R4 T1701–1719, V1684–1704 → **R4b T1713–1734; V1622–1636, 1683–1720, 1738–1739** (pp. 22–23).

The same row reader runs in `summaries()` and `--self-test`. It parses each four-place field as a rational, clips its closed ±1/20000 interval to [−1, 1] for r or [0, 1] for OLS, and rejects empty domains. Squaring uses zero as the minimum when the interval contains zero. The squared interval and the fitted OLS interval must overlap. The raw prediction has no refit and is excluded.

| Format/split | r | OLS R² | Exact intersection | Raw R² (excluded) |
|---|---:|---:|---|---:|
| MX/EN | .9320 | .8686 | [0.8685500000, 0.8686500000] | -.2174 |
| MX/PY | .8817 | .7773 | [0.7773067225, 0.7773500000] | -2.264 |
| NV/EN | .9778 | .9562 | [0.9561500000, 0.9561906225] | .9019 |
| NV/PY | .9128 | .8331 | [0.8331125625, 0.8331500000] | -.1348 |

For MX/EN, .93205² = .8687172025 < .86875, the minimum for the edited .8688. The in-memory change therefore fails at the arithmetic predicate independently of source hashes:

> REJECT MX/EN OLS .8686 -> .8688 at r=.9320: MX/EN: disjoint rounded r^2 and OLS intervals

Additional checks covered signed values, clipping, zero and impossible domains (11 cases), five malformed strings and an independent raw-column edit. This tests printed consistency, not a reconstruction of historical observations.

### R4-m2 — Direct product-error precedent

[Report, lines 25–29](../evidence/audit_monograph_r4_codex2.md#L25). R4 T128, 132, 680–702, 1485–1516 → **R4b T128–130, 683–719, 1497–1528, 1563–1573, 1917–1919** (delta p. 2, comparison p. 9, reference p. 27).

The new [S] row and reference credit [Sao et al., *Contraction-Gauge Preconditioning for Quantized Matrix Multiplication*, §§3.2–3.4](https://arxiv.org/pdf/2607.18745#page=7). In their independent centered entry-error model, summing variances along the free indices gives diagonal K_E and K_D. Theorem 3.3 then yields the three traces on the left of (13). Corollary 3.4 handles weighted outputs; §3.3 discusses gauge sharing. A5 permits full conditional second-moment matrices within operands, retains conditional independence between operands, and specifies the isotropic reduction and contraction axes. B4 qualifies grouped metric attainment and the loss budget. The cited overlap does not establish A2's equality classification, A4's robust saddle or B3's interval certificates.

## Verification

CPU only: `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, `PYTHONDONTWRITEBYTECODE=1`. BLAS, Accelerate, NumExpr, Torch and Arb used one thread. Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, mpmath 1.3.0, python-flint 0.9.0, Torch 2.16.0. The verifier uses the checkout's flint fallback for full runs. Commands, output streams, status codes, artifact read-backs and diagnostic history are in [R4b_verification.jsonl](R4b_verification.jsonl).

### Builds

Both engines used only ASCII TeX and the two included figures in scratch. Each of the four final invocations exited 0 with **27 pages, 0 errors, 0 warnings, 0 overfull and 0 underfull boxes**. No warning suppression was added.

| Tool | Command and result |
|---|---|
| Tectonic 0.16.9 | `SOURCE_DATE_EPOCH=946684800 TZ=UTC tectonic --keep-logs unified_flagship.tex` in two fresh directories. Both: 378763 bytes, SHA-256 `1bdc7bdea00102a2519f7a5bb5dc836207af8c9696bebbe45651a61ad1ce734a`. Both compared equal with `cmp`; build 2 is the delivered PDF. |
| pdfTeX 1.40.29, TeX Live 2026 | Local `track_a_geometry/.tl` tree; `pdflatex -no-shell-escape -interaction=batchmode -halt-on-error -file-line-error unified_flagship.tex` twice, same fresh working directory. Both: 551631 bytes, SHA-256 `bd43a1ab3d37bb6c8d5852cc59334d5a199c3369f6d838ea48f25eb10dc6de75`. |

Both PDFs show the release identity. The pdfTeX text extractor separates “bw” and “precond”; a rendered check of p. 26 confirmed the visible underscore. The Tectonic PDF extracts the literal package name. The initial **preview** failed in pdfLaTeX because the section symbol requested the absent TS1 metric `tcrm1000`. Spelling out “sections” removed the dependency before the clean builds.

### Replay and recovery

From the project root, set `P='/Users/yoyow/Documents/New project 3/industry_projects/.venv/bin/python'`. All commands below used `"$P" -B`; both stdout and stderr were captured. The direct full total is 2,103 mathematical checks in 208 groups plus 464 engine checks in 76 groups. The eight cells and self-test controls are separate. Historical R12 suite totals were not rerun or added.

| Invocation | Exit | Observed result |
|---|---:|---|
| `paper/verify_unified.py --regenerate` | 0 | REGENERATED, 145661 bytes; PASS full 2567 checks, 284 groups, 55 hashes, 8 cells |
| `paper/verify_unified.py --check` | 0 | READ-ONLY MATCH; PASS full 2567 checks, 284 groups, 55 hashes, 8 cells |
| `paper/verify_unified.py` | 0 | READ-ONLY MATCH; PASS full 2567 checks, 284 groups, 55 hashes, 8 cells |
| `paper/verify_unified.py --self-test` | 0 | PASS: 13 invalid native TeX edits, one escaping ball and one OLS edit rejected; native controls and all 4 genuine OLS rows passed |
| `verify_unified.py --numerical-core` (isolated) | 0 | READ-ONLY MATCH; PASS numerical-core 2103 checks, 208 groups, 2 hashes, 8 cells |
| `paper/rollback_r4b.py --test` | 0 | PASS: four byte-identical restorations |

For **each** of explicit check and default, the raw certificate bytes matched before and after: 145661 → 145661 bytes, mtime_ns 1798643583938353268 → 1798643583938353268, SHA-256 `1270ae4c508e2a2804812522220c6ac310fc1028131d883216656ff1bd3d6476` at both ends. The self-test and rollback test also left all four live files intact.

The isolated directory held only the following three regular files before and after. Only the copied flint package was supplied via a sibling `PYTHONPATH`. No engine, empirical data, figures or PDF were present.

| File | Bytes before = after | mtime_ns before = after | Raw bytes / SHA-256 |
|---|---:|---:|---|
| `verify_unified.py` | 105816 | 1798643499344662808 | unchanged |
| `unified_flagship.tex` | 96574 | 1798643499340539020 | unchanged |
| `unified_certificate.json` | 145661 | 1798643583938353268 | unchanged |

### SHA-256 manifest

Paths are relative to the project root. R4b changes three of 55 source digests (TeX, verifier and PDF). The remaining 52 match R4. All 39 pre-existing audit files checked against the baseline are unchanged. The only other certificate changes are the three revision fields and the description of the B3 comparison. The response and command ledger are outside the manuscript binding to avoid circular digests.

| R4b delivery and recovery | Bytes | SHA-256 |
|---|---:|---|
| `paper/unified_flagship.tex` | 96574 | `1090549f2190d5644fb38c583797f09984cd6a533c867cfda4a7338877a03f2c` |
| `paper/verify_unified.py` | 105816 | `170125cc50afde7865314d1a0d8db09b110e404bfe70eb63049e5e3f8faa0bdd` |
| `paper/unified_certificate.json` | 145661 | `1270ae4c508e2a2804812522220c6ac310fc1028131d883216656ff1bd3d6476` |
| `paper/unified_flagship.pdf` | 378763 | `1bdc7bdea00102a2519f7a5bb5dc836207af8c9696bebbe45651a61ad1ce734a` |
| `paper/R4b_originals.zip` | 467784 | `e9f795e302c7ecb7e16da625d6dccd6d6cc3358e6181f9c23af16658ea1a1f23` |
| `paper/rollback_r4b.py` | 2156 | `81a98ff477d7af6db36d2d6f829135a676558246ef09dbe397bff91cc21a031e` |
| `paper/R4b.diff` | 432512 | `aef8b9246d8bd0ea09e4b81aeeaa063903136ce4e8fabc7eeda68d343f58a86d` |

| Locked inputs (read-only) | Bytes | SHA-256 |
|---|---:|---|
| `evidence/RESPONSE_TO_REFEREES_R12.md` | 13784 | `7aa717f4f0399a9ce3c03bbd50e0690b23596246ec25b21fced967f33a8fff41` |
| `evidence/engine_certificate_r12.json` | 22129 | `e0e5f54f1a4c8fbee398fbd2afcce252396defc3304d41b55e7164083cf073d8` |
| `track_c_engine/bw_precond-3.10.0-py3-none-any.whl` | 62139 | `733c7f8167c0c966c98d179766a0a7fc26f96e7f2628af4b1c06e4a185cd29dc` |
| `track_c_engine/bw_precond-3.10.0.zip` | 164062 | `72e98335b7170b9eeaa6020b40d0d1db93900ab94ee9dd130f897c513b745868` |

The archive was pinned and checked against live R4 before editing. The test deliberately altered disposable copies and restored the following exact bytes and digests. Only `"$P" -B paper/rollback_r4b.py --restore` requests a live rollback; it was **not** run. The binary-inclusive diff passed forward and reverse application on a second disposable set.

| Archived R4 = restored R4 | Bytes | SHA-256 |
|---|---:|---|
| `paper/unified_flagship.tex` | 94816 | `807b20374973dcf37fdd2ec727d7d28dc71c00953a12b154c0ea2b91c409e421` |
| `paper/verify_unified.py` | 103491 | `47d2c84cb888126563a4780e3667fb967f15f065c22552869153cc830fdf23f9` |
| `paper/unified_certificate.json` | 145428 | `6506d9c2f801405177b6da4ad9a762fb999456d9b35cb3c6f344d4b6f21cbb22` |
| `paper/unified_flagship.pdf` | 376586 | `4a1dfbf2bf8b05383ac10731726589e1df619bbb36513d8a882b2d69052f41cf` |

**Outstanding R4 items:** none. This pass did not re-evaluate the independent referee scores or run new model, device or release benchmarks.
