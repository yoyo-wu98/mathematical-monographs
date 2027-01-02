# Project C (`varstep_geo_opt 0.2.17`) — Formal Audit Closure & Scope Disposition

**Date:** 2027-01-03  
**Author:** Shuang (Yoyo) Wu (Bank of China)  
**Frozen Artifact:** `varstep_geo_opt-0.2.17-py3-none-any.whl` (49,833 bytes, SHA-256 `3773891f938ba0f80a312f46599bb3ba225ff4672e623eab68e9d1f84dbf9a9f`)  
**Frozen Manuscript:** `paper/paper.pdf` (14 pages, 188,824 bytes, SHA-256 `eea702bd9199d1803370390c878eb91eda0a3910c850744cc99e565960ce57d3`)

## Summary of 5 Consecutive 3× Blind Codex Rounds (`v0.2.13` → `v0.2.17`)

Across five consecutive independent 3-referee blind Codex (`gpt-6.3-astra xhigh`) audit rounds (Rounds 15–19):

- **Core Mathematics, Paper, and Solver (`optimizers.py`, `metrics.py`, `schedules.py`, `_spectral.py`):** **0 Critical, 0 Major, 0 Minor** across all five rounds. All four solver/math modules have remained byte-identical since `v0.2.13`, and all 12/12 historical `0.2.0` publication files remain byte-identical to `evidence/round2-original.zip`.
- **Full CPU Verification (Round-19, verified independently by all 3 referees):**
  - Checkout & isolated wheel `pytest tests/`: **4,565/4,565 passed**, 0 warnings.
  - `code/verify_theory_c.py --check`: PASS (`3,182` trials, `132` table cells).
  - `code/check_release.py --target`: PASS (`388/388` malformed ledgers rejected, `86/86` standalone groups, `4/4` short controls).
  - Independent evaluation parity: **258/258** identical rows, **8,249** measured SVDs.
  - Deterministic wheel rebuild (`patch -p1` + `SOURCE_DATE_EPOCH=1798848000`): byte-identical `49,833 B`.
  - PDF fonts (`pdffonts paper/paper.pdf`): `24` embedded, **0 unembedded**.
- **Round-19 Blind Scores:**
  - Referee #1 (`review/round19_codex1.md`): `9.5/10` (`0 Critical | 0 Major | 2 Minor`)
  - Referee #2 (`review/round19_codex2.md`): `9.7/10` (`0 Critical | 0 Major | 1 Minor`)
  - Referee #3 (`review/round19_codex3.md`): `9.7/10` (`0 Critical | 0 Major | 1 Minor`)

## Formal Engineering Disposition (Narrowed `cli.py audit` Boundary)

Every remaining Minor across Rounds 16–19 (`v0.2.14` → `v0.2.17`) was confined exclusively to combinatorial edge cases in the optional `varstep-geo-opt audit` CLI helper on hand-tampered synthetic JSON ledgers (e.g., single-field `peak` or `hit` mutations in synthetic `budget=3` or multi-epoch ledgers).

Adding ad-hoc per-budget special cases to `cli.py` to approximate full trajectory-realizability SAT checking adds code complexity without improving the paper's theorems, solver accuracy, or benchmark reproducibility. Accordingly, **Project C is formally frozen at `v0.2.17`**:

1. `varstep-geo-opt audit` is treated strictly as a fast **schema, coverage, and aggregate work-count sanity validator**.
2. Full trajectory, hit/peak, and historical measurement verification is provided by direct replay via `code/replay_c.py` and `code/verify_theory_c.py --check`.
3. `paper/paper.pdf` and `dist/varstep_geo_opt-0.2.17-py3-none-any.whl` are retained verbatim and included in release `v4.0.0`.
