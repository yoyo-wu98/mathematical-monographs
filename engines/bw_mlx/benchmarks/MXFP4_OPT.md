# MXFP4 • Qwen2.5 / Apple M4 Pro

Matched v0.2.0 measurements, including all controls. Lower PPL is better.
Weights = safetensors including header, decimal GB. Metal = decode peak. Build excludes source load and export.
Max GB covers source load, build, reload, decode and PPL. BF16 is reloaded from source. All rows use one last-position full-vocabulary reload probe.
Gap % = 100 × (default PPL − row PPL) / (default PPL − BF16 PPL), separately for each domain. Negative means worse.

![Ablation](mxfp4_opt_chart.svg)

## 0.5B

CPU before packing: BF16 max |Δ| **2.73046875**; FP32 control 0.000392436981. The 0.02 BF16 gate failed. Both rotated rows are experimental.

| Method | Weights GB | Metal GB | Max GB | tok/s | Build s | WT2 | Python | Gap % WT2 / Py | Max κ | Reload Δ | Storage |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| bf16 | 0.988097824 | 1.002022 | 1.696484 | 43.51144 | 0.00000 | 22.450300 | 3.130126 | — | 1.00000 | 0.0 | source disk |
| mlx_default | 0.262610015 | 0.305335 | 0.996071 | 42.07906 | 0.08245 | 36.316992 | 5.088588 | 0.0000 / 0.0000 | 1.00000 | 0.0 | disk |
| sq_fold | 0.262610015 | 0.305335 | 1.106646 | 42.16270 | 0.90483 | 128.778321 | 11.083044 | -666.7872 / -306.0798 | 413.59881 | 0.0 | disk |
| sq_cap4 | 0.262610015 | 0.305335 | 1.106646 | 59.68245 | 0.89719 | 41.435611 | 6.108478 | -36.9131 / -52.0761 | 4.00000 | 0.0 | disk |
| bw_fold | 0.262610015 | 0.305335 | 1.113789 | 49.16079 | 7.46999 | 37.148297 | 5.115359 | -5.9950 / -1.3669 | 32.00000 | 0.0 | disk |
| mxfp4_rot | 0.334932135 | 0.377670 | 1.553943 | 53.76699 | 1.15984 | 34.130221 | 5.320484 | 15.7700 / -11.8407 | 1.00000 | 0.0 | disk |
| mxfp4_e8m0_clip | 0.262610015 | 0.305335 | 0.996634 | 42.04529 | 1.00411 | 31.261056 | 4.391699 | 36.4610 / 35.5835 | 1.00000 | 0.0 | disk |
| mxfp4_e8m0 | 0.262610015 | 0.305335 | 1.152053 | 57.80041 | 2.74966 | 31.420827 | 4.487803 | 35.3088 / 30.6764 | 1.00000 | 0.0 | disk |
| bw_mxfp4_opt | 0.334932135 | 0.377670 | 1.546603 | 42.34996 | 5.43562 | 29.786808 | 4.402380 | 47.0926 / 35.0381 | 4.00000 | 0.0 | disk |

### E8M0 selections and accepted feedback

| Method | Blocks | e | e−1 | e−2 | e+1 | Feedback wins |
|:---|---:|---:|---:|---:|---:|---:|
| mxfp4_e8m0_clip | 15436288 | 12555122 | 125466 | 6770 | 2748930 | 0 |
| mxfp4_e8m0 | 15436288 | 12657130 | 72612 | 276 | 2706270 | 13807915 |
| bw_mxfp4_opt | 15436288 | 12019687 | 14140 | 2 | 3402459 | 14010714 |

### Paired stability against bw_fold

Wins count windows with lower NLL. A reversal means that removing just one window makes the method worse than bw_fold. These are sensitivity checks, not independent samples or formal population guarantees.

| Method | Domain | Δ PPL | Window wins | Leave-one-out reversals |
|:---|:---|---:|---:|---:|
| mxfp4_e8m0_clip | wt2 | -5.887240 | 8/8 | 0/8 |
| mxfp4_e8m0_clip | python | -0.723660 | 8/8 | 0/8 |
| mxfp4_e8m0 | wt2 | -5.727469 | 8/8 | 0/8 |
| mxfp4_e8m0 | python | -0.627556 | 8/8 | 0/8 |
| bw_mxfp4_opt | wt2 | -7.361488 | 8/8 | 0/8 |
| bw_mxfp4_opt | python | -0.712978 | 7/8 | 0/8 |

## 3B

CPU before packing: BF16 max |Δ| **1.375**; FP32 control 0.002191782. The 0.02 BF16 gate failed. Both rotated rows are experimental.

| Method | Weights GB | Metal GB | Max GB | tok/s | Build s | WT2 | Python | Gap % WT2 / Py | Max κ | Reload Δ | Storage |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| bf16 | 6.171926992 | 6.185875 | 6.817123 | 15.32167 | 0.00000 | 13.714095 | 2.310444 | — | 1.00000 | 0.0 | source disk |
| mlx_default | 1.639836589 | 1.709186 | 6.212830 | 23.55343 | 1.50940 | 17.041437 | 2.866876 | 0.0000 / 0.0000 | 1.00000 | 0.0 | disk |
| sq_fold | 1.639836589 | 1.709186 | 6.777851 | 22.09935 | 4.29580 | 16021.961636 | 40400.823202 | -481012.2702 / -7260182.2053 | 27733.26966 | 0.0 | disk |
| sq_cap4 | 1.639836589 | 1.709186 | 6.777851 | 29.22842 | 4.89411 | 42.455125 | 6.052670 | -763.7836 / -572.5400 | 4.00000 | 0.0 | memory |
| bw_fold | 1.639836589 | 1.709186 | 6.799535 | 23.85514 | 43.19187 | 16.839066 | 2.821865 | 6.0820 / 8.0893 | 4096.00000 | 0.0 | disk |
| mxfp4_rot | 1.805142130 | 1.874501 | 7.448536 | 22.07994 | 6.86040 | 19.324849 | 3.142732 | -68.6257 / -49.5758 | 1.00000 | 0.0 | memory |
| mxfp4_e8m0_clip | 1.639836589 | 1.709186 | 6.189254 | 29.05976 | 5.40240 | 16.100674 | 2.655842 | 28.2737 / 37.9264 | 1.00000 | 0.0 | memory |
| mxfp4_e8m0 | 1.639836589 | 1.709186 | 6.341570 | 25.05822 | 15.67106 | 16.093211 | 2.736621 | 28.4980 / 23.4090 | 1.00000 | 0.0 | disk |
| bw_mxfp4_opt | 1.805142130 | 1.874501 | 7.448536 | 30.22123 | 31.17073 | 16.775398 | 2.816453 | 7.9955 / 9.0618 | 4.00000 | 0.0 | memory |

### E8M0 selections and accepted feedback

| Method | Blocks | e | e−1 | e−2 | e+1 | Feedback wins |
|:---|---:|---:|---:|---:|---:|---:|
| mxfp4_e8m0_clip | 96428032 | 72151803 | 686985 | 18440 | 23570804 | 0 |
| mxfp4_e8m0 | 96428032 | 72792306 | 448241 | 70 | 23187415 | 85440571 |
| bw_mxfp4_opt | 96428032 | 74972569 | 230430 | 440 | 21224593 | 86113331 |

### Paired stability against bw_fold

Wins count windows with lower NLL. A reversal means that removing just one window makes the method worse than bw_fold. These are sensitivity checks, not independent samples or formal population guarantees.

| Method | Domain | Δ PPL | Window wins | Leave-one-out reversals |
|:---|:---|---:|---:|---:|
| mxfp4_e8m0_clip | wt2 | -0.738392 | 7/8 | 0/8 |
| mxfp4_e8m0_clip | python | -0.166023 | 8/8 | 0/8 |
| mxfp4_e8m0 | wt2 | -0.745855 | 6/8 | 0/8 |
| mxfp4_e8m0 | python | -0.085244 | 6/8 | 0/8 |
| bw_mxfp4_opt | wt2 | -0.063668 | 5/8 | 2/8 |
| bw_mxfp4_opt | python | -0.005411 | 4/8 | 2/8 |

## Interpretation

The full stack improves 0.5B WT2 most. For 3B, the unrotated exponent screen is the practical choice: feedback yields slightly better WT2 but worse Python and takes longer. The full stack beats bw_fold on the two 3B point estimates; both signs are sensitive to window choice. No rotated demo was promoted, since the CPU BF16 check failed and neither 3B advantage is stable.

The cap alone leaves 3B at 42.46 WT2. Layer index 1 shows a large packed local error under sq_fold (28.67 times the norm of the dense output). With only the cap changed this falls to 1.09. The previous bw_fold reaches κ = 4096 at another site without catastrophic PPL. Conditioning is a risk factor, not a sufficient explanation of quality.

The original v0.1.0 3B affine bw_fold scored 15.064906 WT2 on this split. Even the best MXFP4 score remains about 1.03 points higher. Affine was not retimed here.

## Scope

Eight windows × 255 targets per domain; the two 64-token calibration prefixes are unchanged. Decode = median of three synchronous greedy traces, 63 post-prefill steps. Fixed ordering and machine load affect timings.
The matched cap intervention is sq_fold → sq_cap4; bw_fold also changes the search, direction and clipping. κ is for each inserted diagonal change of coordinates, not model weights or the complete decoder. The signed Walsh–Hadamard has κ = 1 in exact arithmetic. Neither bound certifies end-to-end PPL.
Storage identifies the original timing run. The four memory rows were rebuilt separately and reloaded from disk. The weights column uses actual file sizes from those checks; these can differ from buffer sizes. For the two rotated 3B checks, ten sequential shards were written, materialized and released one by one to protect free space. Their listed bytes sum the ten physical files, not a simultaneous directory export. The timing runs and complete per-window NLL comparisons are preserved in JSON.

[Raw data](mxfp4_opt_results.json) · [Block drift](mxfp4_fold_diagnostic.json)
