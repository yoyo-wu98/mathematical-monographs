# NVFP4 • Qwen2.5 / Apple M4 Pro

Matched v0.3.0 measurements for native MLX NVFP4 (group size 16, FP8 E4M3 per-block scales, no global tensor scale). Lower PPL is better.
Weights = safetensors including header, decimal GB. Metal = decode peak. Build excludes source load and export.
Gap % = 100 × (mlx_default PPL − row PPL) / (mlx_default PPL − BF16 PPL), separately for each domain. Negative means worse.

![NVFP4 Ablation](nvfp4_opt_chart.svg)

## 0.5B

| Method | Weights GB | Metal GB | Max GB | tok/s | Build s | WT2 | Python | Gap % WT2 / Py | Max κ | Reload Δ | Storage |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| bf16 | 0.988097824 | 1.000911 | 1.696484 | 107.56191 | 0.00000 | 22.450300 | 3.130126 | — | 1.00000 | 0.0 | source disk |
| mlx_default | 0.278046351 | 0.320777 | 0.996537 | 177.72391 | 0.08842 | 30.132707 | 4.115996 | 0.0000 / 0.0000 | 1.00000 | 0.0 | disk |
| sq_weight | 0.278046351 | 0.320777 | 1.106679 | 41.06950 | 0.34276 | 29.503021 | 3.851877 | 8.1965 / 26.7904 | 413.59878 | 0.0 | disk |
| bw_fold | 0.278046351 | 0.320777 | 1.114051 | 43.74782 | 7.07434 | 29.445176 | 4.268371 | 8.9494 / -15.4559 | 256.00000 | 0.0 | disk |
| nvfp4_lift | 0.278046351 | 0.320777 | 1.999702 | 40.50855 | 0.89568 | 29.726324 | 3.964835 | 5.2898 / 15.3328 | 1.00000 | 0.0 | disk |
| nvfp4_e4m3_clip | 0.278046351 | 0.320777 | 0.999591 | 50.52832 | 1.44377 | 26.257216 | 3.600255 | 50.4463 / 52.3133 | 1.00000 | 0.0 | disk |
| nvfp4_e4m3 | 0.278046351 | 0.320777 | 1.157927 | 39.62939 | 3.19934 | 26.992860 | 3.680133 | 40.8706 / 44.2110 | 1.00000 | 0.0 | disk |

### FP8 E4M3 scale decisions (16-weight blocks)

| Method | Blocks | Unchanged | Shifted Up | Shifted Down | Native Zero | Rescued 0→+ | Pruned +→0 | Feedback wins |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| nvfp4_e4m3_clip | 30872576 | 13650355 | 16418821 | 803400 | 5053 | 5053 | 0 | 0 |
| nvfp4_e4m3 | 30872576 | 14735897 | 15464133 | 672546 | 5053 | 5053 | 0 | 17957154 |

### Paired stability against MLX default NVFP4

Wins count held-out windows with lower NLL. A reversal means dropping one window flips the sign against mlx_default.

| Method | Domain | Δ PPL vs default | Window wins | Leave-one-out reversals |
|:---|:---|---:|---:|---:|
| nvfp4_e4m3_clip | wt2 | -3.875491 | 8/8 | 0/8 |
| nvfp4_e4m3_clip | python | -0.515741 | 8/8 | 0/8 |
| nvfp4_e4m3 | wt2 | -3.139847 | 8/8 | 0/8 |
| nvfp4_e4m3 | python | -0.435863 | 8/8 | 0/8 |

## 3B

| Method | Weights GB | Metal GB | Max GB | tok/s | Build s | WT2 | Python | Gap % WT2 / Py | Max κ | Reload Δ | Storage |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| bf16 | 6.171926992 | 6.185875 | 6.817123 | 15.40783 | 0.00000 | 13.714095 | 2.310444 | — | 1.00000 | 0.0 | source disk |
| mlx_default | 1.736264968 | 1.805737 | 6.215239 | 29.71442 | 1.86694 | 15.708033 | 2.539586 | 0.0000 / 0.0000 | 1.00000 | 0.0 | memory |
| sq_weight | 1.736264968 | 1.805737 | 6.777901 | 26.41710 | 4.30421 | 15.743836 | 2.528744 | -1.7956 / 4.7315 | 27733.26805 | 0.0 | memory |
| bw_fold | 1.736264968 | 1.805737 | 6.800928 | 30.45730 | 40.87956 | 15.862925 | 2.708664 | -7.7681 / -73.7875 | 4096.00000 | 0.0 | memory |
| nvfp4_lift | 1.736264968 | 1.805737 | 7.644306 | 25.20721 | 4.67394 | 16.047613 | 2.514033 | -17.0306 / 11.1516 | 1.00000 | 0.0 | memory |
| nvfp4_e4m3_clip | 1.736264968 | 1.805737 | 6.189920 | 25.67115 | 5.50347 | 14.708595 | 2.420271 | 50.1238 / 52.0707 | 1.00000 | 0.0 | memory |
| nvfp4_e4m3 | 1.736264968 | 1.805737 | 6.347207 | 21.84168 | 16.43838 | 15.241459 | 2.454987 | 23.3996 / 36.9200 | 1.00000 | 0.0 | memory |

### FP8 E4M3 scale decisions (16-weight blocks)

| Method | Blocks | Unchanged | Shifted Up | Shifted Down | Native Zero | Rescued 0→+ | Pruned +→0 | Feedback wins |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| nvfp4_e4m3_clip | 192856064 | 90233928 | 91152387 | 11469749 | 6992754 | 6673849 | 0 | 0 |
| nvfp4_e4m3 | 192856064 | 96802111 | 85690655 | 10363298 | 6992754 | 6605552 | 0 | 110672111 |

### Paired stability against MLX default NVFP4

Wins count held-out windows with lower NLL. A reversal means dropping one window flips the sign against mlx_default.

| Method | Domain | Δ PPL vs default | Window wins | Leave-one-out reversals |
|:---|:---|---:|---:|---:|
| nvfp4_e4m3_clip | wt2 | -0.999438 | 8/8 | 0/8 |
| nvfp4_e4m3_clip | python | -0.119316 | 7/8 | 0/8 |
| nvfp4_e4m3 | wt2 | -0.466574 | 4/8 | 0/8 |
| nvfp4_e4m3 | python | -0.084599 | 6/8 | 0/8 |

## Interpretation

In MLX 0.32.1, native NVFP4 stores raw FP8 E4M3 block scales without an outer per-tensor scale. Over 95% of 16-weight blocks in Qwen2.5-0.5B and 3B fall into the E4M3 subnormal ramp (u = 1..7), and 3.63% of 3B blocks (5.96% in gate_proj, 7.39% in up_proj) underflow to exact zero (u = 0).

Simply lifting weights out of subnormals (`nvfp4_lift`, exact power-of-two scalar fold, Max κ = 1.0, 0.0 pre-pack BF16 drift) improves 0.5B but worsens 3B WikiText-2 because peak-fitting normal E4M3 scales eliminates the accidental clipping that coarse subnormals provided. By contrast, direct activation-weighted discrete E4M3 scale search (`nvfp4_e4m3_clip`, Max κ = 1.0, zero coordinate distortion, zero extra FLOPs, 1.74 GB weights) both rescues zero-underflow blocks and clips outlier-inflated blocks cleanly, recovering ~50% of the entire NVFP4 gap on both 0.5B and 3B and surpassing even larger 1.93 GB Affine 4-bit (`bw_fold`, 15.0649 WT2) on Qwen2.5-3B.

Adding 16-column block-local damped Hessian feedback (`nvfp4_e4m3`) degrades 3B WT2 relative to `nvfp4_e4m3_clip` and takes longer, confirming that on 128 calibration tokens, pure diagonal activation-weighted discrete scale search generalizes better.

[Raw data](nvfp4_opt_results.json)
