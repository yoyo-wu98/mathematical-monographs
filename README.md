# Mathematical Monographs & Deterministic Verification Kits

**Author:** Shuang (Yoyo) Wu (吴双), Bank of China (中国银行)

Six standalone, single-topic mathematical manuscripts accompanied by clean LaTeX sources, zero-warning compiled PDFs, arXiv source bundles, and reproducible verification certificates.

- **Personal Homepage (Interactive ASCII Field):** https://yoyo-wu98.github.io

## Manuscripts

| # | Directory & PDF | Interactive showcase | Pages | Verification Scope |
|---|---|---|---:|---|
| 01 | [`papers/01_volume_rank_profiles/volume_rank_profiles.pdf`](papers/01_volume_rank_profiles/volume_rank_profiles.pdf) | [Paper 01](https://yoyo-wu98.github.io/papers/paper01.html) | 53 | 513 C++ jobs (12,931,320 leaves, 0 unresolved), 180-dps `mpmath.iv` 43-digit ratio enclosures, 19 Lean 4 modules (740 axiom checks); full kit in `zenodo_paper1_certificates.zip` |
| 02 | [`papers/02_fixed_step_minimax_recovery/fixed_step_minimax_recovery.pdf`](papers/02_fixed_step_minimax_recovery/fixed_step_minimax_recovery.pdf) | [Paper 02](https://yoyo-wu98.github.io/papers/paper02.html) | 25 | Unconditional asymptotic window `[0.5317, 0.53691]`, chain `2..201`; 32.3 MB 5-file rational certificate bundle in `zenodo_paper2_certificates.zip` |
| 03 | [`papers/03_gaussian_selection_sos/gaussian_selection_sos.pdf`](papers/03_gaussian_selection_sos/gaussian_selection_sos.pdf) | [Paper 03](https://yoyo-wu98.github.io/papers/paper03.html) | 20 | Exact F_3^4 `W(3,3)` degree-14 SoS plateau, 3,276 schedules, 160-dps checks (`anc/verify_paper3.py`) |
| 04 | [`papers/04_gaussian_logistic_deferral/gaussian_logistic_deferral.pdf`](papers/04_gaussian_logistic_deferral/gaussian_logistic_deferral.pdf) | [Paper 04](https://yoyo-wu98.github.io/papers/paper04.html) | 12 | Non-parametric Gaussian characterization without symmetry or finite variance (`anc/verify_paper4.py`) |
| 05 | [`papers/05_posterior_covariance_persuasion/posterior_covariance_persuasion.pdf`](papers/05_posterior_covariance_persuasion/posterior_covariance_persuasion.pdf) | [Paper 05](https://yoyo-wu98.github.io/papers/paper05.html) | 12 | Joint posterior covariance ranges, sharp `2n - 2` support cost, noisy-flag contextuality (`anc/verify_paper5.py`) |
| 06 | [`papers/06_affine_thin_shell_variance/affine_thin_shell_variance.pdf`](papers/06_affine_thin_shell_variance/affine_thin_shell_variance.pdf) | [Paper 06](https://yoyo-wu98.github.io/papers/paper06.html) | 21 | Live `<7s` zero-data-file reconstruction (`150+1`, `53+2`, `100+3` polygon leaves, `28,561` integer Hessians, Steiner counterexample, Platonic/l_p & simplex cuts) in `anc/verify_paper6.py` |

## Quick Local Verification

```sh
python3 -B papers/06_affine_thin_shell_variance/anc/verify_paper6.py
```

## License

Verification scripts and code: MIT License. Manuscripts and PDFs: CC BY 4.0.
