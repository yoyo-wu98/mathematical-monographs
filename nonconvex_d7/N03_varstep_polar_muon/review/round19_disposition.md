# Project C (`varstep_geo_opt 0.2.17`) — Review Results and Scope of the Audit Command

**Date:** 2027-01-03  
**Author:** Shuang (Yoyo) Wu (Bank of China)  
**Frozen Artifact:** `varstep_geo_opt-0.2.17-py3-none-any.whl` (49,833 bytes, SHA-256 `3773891f938ba0f80a312f46599bb3ba225ff4672e623eab68e9d1f84dbf9a9f`)  
**Frozen Manuscript:** `paper/paper.pdf` (14 pages, 188,824 bytes, SHA-256 `eea702bd9199d1803370390c878eb91eda0a3910c850744cc99e565960ce57d3`)

## 5 Consecutive 3× Blind Codex Review Rounds (`v0.2.13` → `v0.2.17`)

In each of five consecutive rounds (Rounds 15–19), 3 Codex reviewers (`gpt-6.3-astra xhigh`) conducted independent blind reviews:

- **Core Mathematics, Paper, and Solver (`optimizers.py`, `metrics.py`, `schedules.py`, `_spectral.py`):** Reviewers reported **0 Critical, 0 Major, 0 Minor** findings in these components across all five rounds. The optional CLI is counted separately below. All four solver/math modules have remained byte-identical since `v0.2.13`, and all 12/12 historical `0.2.0` publication files remain byte-identical to `evidence/round2-original.zip`.
- **CPU Checks Repeated Independently by All 3 Reviewers in Round 19:**
  - Checkout and isolated wheel `pytest tests/`: **4,565/4,565 passed**, 0 warnings.
  - `code/verify_theory_c.py --check`: PASS (`3,182` trials, `132` table cells).
  - `code/check_release.py --target`: PASS (`388/388` malformed ledgers rejected, `86/86` standalone groups, `4/4` short controls).
  - Independent evaluation: **258/258** rows matched; **8,249** SVDs were counted.
  - Deterministic wheel rebuild (`patch -p1` + `SOURCE_DATE_EPOCH=1798848000`): byte-identical `49,833 B`.
  - PDF fonts (`pdffonts paper/paper.pdf`): `24` embedded, **0 unembedded**.
- **Round 19 Blind Review Scores, Including CLI Findings:**
  - Referee #1 (`review/round19_codex1.md`): `9.5/10` (`0 Critical | 0 Major | 2 Minor`)
  - Referee #2 (`review/round19_codex2.md`): `9.7/10` (`0 Critical | 0 Major | 1 Minor`)
  - Referee #3 (`review/round19_codex3.md`): `9.7/10` (`0 Critical | 0 Major | 1 Minor`)

## What `cli.py audit` Checks

All remaining Minor findings in Rounds 16–19 (`v0.2.14` → `v0.2.17`) concerned the optional `varstep-geo-opt audit` command. Reviewers edited synthetic JSON ledgers, for example by changing only `peak` or `hit` in a `budget=3` or multi-epoch ledger. Passing the audit does not establish that a solver run could have produced every recorded value.

**Project C remains at `v0.2.17`.** Budget-specific checks in `cli.py` would add complexity without establishing whether the full trajectory is possible:

1. `varstep-geo-opt audit` checks the ledger schema, coverage, and aggregate work counts.
2. Use `code/replay_c.py` and `code/verify_theory_c.py --check` to verify full trajectories, `hit` and `peak` values, and historical measurements.
3. Release `v4.0.0` includes `paper/paper.pdf` and `dist/varstep_geo_opt-0.2.17-py3-none-any.whl` unchanged.
