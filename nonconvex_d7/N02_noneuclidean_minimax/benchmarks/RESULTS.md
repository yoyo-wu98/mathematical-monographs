# CPU measurements · geo_minimax_opt 0.2.1

The 0.2.14 wheel ships separately. These measurements are from the 0.2.1 run.

Apple M4 Pro · accelerate · NumPy 2.5.5 · PyTorch 2.16.0 ·
6 concurrent CPU workers, one compute thread each. The recorded
suite took 44.10 s before serialization. Timing varies with load.

The byte task uses WikiText-2 raw v1 training bytes, SHA-256
aee724fa58bfbdeb3fc6803297fb6bab27b203d7c40b39ddef9b9770e5d52fe5. See [reconstruction](../SUMMARY.md).
Byte cuts [8790623, 9889451] separate training, validation and held windows.
Every matrix recipe receives four full 120-update validation trials on
seed 740. Lowest validation NLL wins; ties favor smaller LR.
Final means and sample SDs use paired seeds [741, 742, 743]; validation is a single
tuning observation. Train and held are final fixed panels (4096
predictions each), online averages 30720 pre-update training targets.
Units: nats/byte. Overlapping windows are not independent replicates.

SGD-M uses a 0.9 EMA. NS6+EMA is PolarMuon, a fixed coefficient on six cubic
Newton–Schulz passes on this EMA. BW-stream refreshes damped inverse RMS factors
each batch; BW-frozen is the batch-zero negative control, with only a fixed
0.001 stabilizer. Unseen rows can dominate the mean reciprocal and attenuate
active steps; refresh and damping change together. Both use a Kronecker sum
on the EMA. Matrix-only decay 0.01; vectors use identical SGD-M at 0.1.
The SGD-M and BW optima touch the upper grid boundary. These finite grids
compare recipes, not their best achievable losses.

## 1. Stretched valley

| κ | Write | Rule | Real exit | Exit | Checks | Final error | Stop |
|---|---|---|---|---|---|---|---|
| 1 | fp32 | GD | 4 | 4 | 5 | 0.000000 | hit |
| 1 | fp32 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 1 | bf16 | GD | 4 | 4 | 5 | 0.000000 | hit |
| 1 | bf16 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 1 | e4m3 | GD | 4 | 4 | 5 | 0.000000 | hit |
| 1 | e4m3 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 10 | fp32 | GD | 31 | 30 | 64 | 0.003863 | hit |
| 10 | fp32 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 10 | bf16 | GD | 31 | 25 | 36 | 0.031250 | fixed |
| 10 | bf16 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 10 | e4m3 | GD | 31 | -- | 1 | 0.500000 | fixed |
| 10 | e4m3 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 100 | fp32 | GD | 301 | 300 | 646 | 0.003900 | hit |
| 100 | fp32 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 100 | bf16 | GD | 301 | -- | 1 | 0.500000 | fixed |
| 100 | bf16 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 100 | e4m3 | GD | 301 | -- | 1 | 0.500000 | fixed |
| 100 | e4m3 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 1000 | fp32 | GD | 3001 | 2999 | 6464 | 0.003906 | hit |
| 1000 | fp32 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 1000 | bf16 | GD | 3001 | -- | 1 | 0.500000 | fixed |
| 1000 | bf16 | metric | 4 | 4 | 5 | 0.000000 | hit |
| 1000 | e4m3 | GD | 3001 | -- | 1 | 0.500000 | fixed |
| 1000 | e4m3 | metric | 4 | 4 | 5 | 0.000000 | hit |

## 2. Directed recovery

| n | k | Effective rank | GD exit | Polar exit | GD drop | Polar drop | Ratio |
|---|---|---|---|---|---|---|---|
| 64 | 1 | 1 | 4 | 4 | 0.015625000 | 0.015625000 | 1 |
| 64 | 8 | 8 | 25 | 4 | 0.001953125 | 0.015625000 | 8 |
| 64 | 32 | 32 | 97 | 4 | 0.000488281 | 0.015625000 | 32 |
| 64 | 64 | 64 | 193 | 4 | 0.000244141 | 0.015625000 | 64 |
| 128 | 1 | 1 | 4 | 4 | 0.015625000 | 0.015625000 | 1 |
| 128 | 8 | 8 | 25 | 4 | 0.001953125 | 0.015625000 | 8 |
| 128 | 32 | 32 | 97 | 4 | 0.000488281 | 0.015625000 | 32 |
| 128 | 64 | 64 | 193 | 4 | 0.000244141 | 0.015625000 | 64 |
| 128 | 128 | 128 | 385 | 4 | 0.000122070 | 0.015625000 | 128 |

## 3. Bilinear control

| n | k | Initial rank | GD error | Polar error |
|---|---|---|---|---|
| 64 | 1 | 1.0000 | 0.0005464 | 0.0005464 |
| 64 | 8 | 5.3594 | 0.2407956 | 0.0252298 |
| 64 | 32 | 21.2101 | 0.1455614 | 0.0239640 |
| 64 | 64 | 41.8079 | 0.1075678 | 0.0186620 |
| 128 | 1 | 1.0000 | 0.0005285 | 0.0005285 |
| 128 | 8 | 5.2720 | 0.1999574 | 0.0296706 |
| 128 | 32 | 21.1329 | 0.1743148 | 0.0233991 |
| 128 | 64 | 42.1581 | 0.1313357 | 0.0213829 |

## 4. Byte LM

| Write | Matrix rule | LR | Validation | Train | Online | Held | SD | Update ms |
|---|---|---|---|---|---|---|---|---|
| fp32 | SGD-M | 0.5 | 2.7449 | 2.7251 | 3.1855 | 2.6695 | 0.0091 | 1.589 |
| fp32 | AdamW | 0.012 | 2.5779 | 2.5803 | 2.7985 | 2.5315 | 0.0162 | 2.154 |
| fp32 | NS6+EMA | 0.04 | 2.6126 | 2.6231 | 3.1574 | 2.5748 | 0.0139 | 5.763 |
| fp32 | BW-stream | 0.5 | 2.7797 | 2.7818 | 3.3533 | 2.7225 | 0.0054 | 4.387 |
| fp32 | BW-frozen | 0.5 | 2.7568 | 2.7655 | 3.3265 | 2.7083 | 0.0075 | 2.391 |
| bf16 | SGD-M | 0.5 | 2.7605 | 2.7429 | 3.1974 | 2.6869 | 0.0102 | 1.426 |
| bf16 | AdamW | 0.012 | 2.5803 | 2.5804 | 2.7999 | 2.5312 | 0.0170 | 2.666 |
| bf16 | NS6+EMA | 0.04 | 2.6177 | 2.6280 | 3.1679 | 2.5777 | 0.0145 | 5.200 |
| bf16 | BW-stream | 0.5 | 2.8072 | 2.8071 | 3.3685 | 2.7481 | 0.0065 | 4.269 |
| bf16 | BW-frozen | 0.5 | 2.7742 | 2.7882 | 3.3405 | 2.7306 | 0.0087 | 1.897 |

## 5. Last pre-update effective ranks

| Layer | fp32 SGD-M | fp32 AdamW | fp32 NS6+EMA | fp32 BW-stream | fp32 BW-frozen | bf16 SGD-M | bf16 AdamW | bf16 NS6+EMA | bf16 BW-stream | bf16 BW-frozen |
|---|---|---|---|---|---|---|---|---|---|---|
| Position | 10.34 | 15.43 | 14.64 | 10.46 | 10.56 | 10.25 | 15.37 | 14.87 | 10.19 | 10.33 |
| Byte | 8.73 | 14.45 | 13.84 | 8.98 | 8.96 | 8.66 | 14.38 | 13.98 | 8.81 | 8.81 |
| QKV 1 | 6.98 | 14.55 | 12.34 | 7.38 | 7.12 | 7.06 | 14.63 | 12.58 | 7.24 | 6.93 |
| Mix 1 | 5.32 | 9.63 | 8.04 | 5.97 | 5.66 | 5.35 | 9.40 | 8.32 | 5.88 | 5.51 |
| Up 1 | 7.81 | 16.20 | 15.10 | 8.80 | 8.41 | 7.95 | 16.15 | 15.20 | 8.72 | 8.31 |
| Down 1 | 7.43 | 9.83 | 8.48 | 8.00 | 7.80 | 7.48 | 9.95 | 8.69 | 7.90 | 7.67 |
| QKV 2 | 4.39 | 8.64 | 4.74 | 4.67 | 4.32 | 4.39 | 8.79 | 4.83 | 4.65 | 4.28 |
| Mix 2 | 3.41 | 6.20 | 2.66 | 3.22 | 3.14 | 3.44 | 6.32 | 2.78 | 3.19 | 3.06 |
| Up 2 | 6.72 | 8.53 | 5.83 | 7.44 | 7.16 | 6.88 | 8.81 | 5.93 | 7.38 | 7.07 |
| Down 2 | 7.07 | 6.98 | 5.10 | 6.82 | 6.82 | 7.19 | 7.16 | 5.32 | 6.76 | 6.70 |
| Head | 8.48 | 7.00 | 4.32 | 6.97 | 7.02 | 8.32 | 7.02 | 4.41 | 6.93 | 6.94 |

## 6. Theory checks

| Result | Check or statistic | Value |
|---|---|---|
| T1 | scale inequalities | 5 |
| T1 | matrix shapes | 86 |
| T1 | BW Lyapunov solves | 32 |
| T2 | flat recovery rows | 9 |
| T3 | e4m3 intervals | 126 |
| T3 | bf16 intervals | 32639 |
| T3 | fp16 intervals | 31743 |
| T3 | fp32 intervals | 2139095039 |
| T3 | rational trajectories | 24 |
| T4 | median K90 at 0.2 | 2.0 |
| T4 | median K90 at 1.4 | 69.0 |

## Tuning ledger (seed 740)

| Write | Matrix rule | LR | Validation | Failure |
|---|---|---|---|---|
| fp32 | SGD-M | 0.0625 | 3.147354 | none |
| fp32 | SGD-M | 0.125 | 2.982488 | none |
| fp32 | SGD-M | 0.25 | 2.825619 | none |
| fp32 | SGD-M | 0.5 | 2.744929 | none |
| fp32 | AdamW | 0.003 | 2.644088 | none |
| fp32 | AdamW | 0.006 | 2.579489 | none |
| fp32 | AdamW | 0.012 | 2.577920 | none |
| fp32 | AdamW | 0.024 | 2.635565 | none |
| fp32 | PolarMuon | 0.02 | 2.674232 | none |
| fp32 | PolarMuon | 0.04 | 2.612609 | none |
| fp32 | PolarMuon | 0.08 | 2.646798 | none |
| fp32 | PolarMuon | 0.16 | 2.778841 | none |
| fp32 | BW-stream | 0.0625 | 3.318085 | none |
| fp32 | BW-stream | 0.125 | 3.097803 | none |
| fp32 | BW-stream | 0.25 | 2.908714 | none |
| fp32 | BW-stream | 0.5 | 2.779705 | none |
| fp32 | BW-frozen | 0.0625 | 3.229377 | none |
| fp32 | BW-frozen | 0.125 | 3.052799 | none |
| fp32 | BW-frozen | 0.25 | 2.876567 | none |
| fp32 | BW-frozen | 0.5 | 2.756754 | none |
| bf16 | SGD-M | 0.0625 | 3.216950 | none |
| bf16 | SGD-M | 0.125 | 3.041960 | none |
| bf16 | SGD-M | 0.25 | 2.839218 | none |
| bf16 | SGD-M | 0.5 | 2.760457 | none |
| bf16 | AdamW | 0.003 | 2.662278 | none |
| bf16 | AdamW | 0.006 | 2.585417 | none |
| bf16 | AdamW | 0.012 | 2.580349 | none |
| bf16 | AdamW | 0.024 | 2.631897 | none |
| bf16 | PolarMuon | 0.02 | 2.701115 | none |
| bf16 | PolarMuon | 0.04 | 2.617720 | none |
| bf16 | PolarMuon | 0.08 | 2.642298 | none |
| bf16 | PolarMuon | 0.16 | 2.754956 | none |
| bf16 | BW-stream | 0.0625 | 3.444782 | none |
| bf16 | BW-stream | 0.125 | 3.157538 | none |
| bf16 | BW-stream | 0.25 | 2.929728 | none |
| bf16 | BW-stream | 0.5 | 2.807159 | none |
| bf16 | BW-frozen | 0.0625 | 3.308323 | none |
| bf16 | BW-frozen | 0.125 | 3.105551 | none |
| bf16 | BW-frozen | 0.25 | 2.885496 | none |
| bf16 | BW-frozen | 0.5 | 2.774236 | none |

## Timing decomposition · mean ± sample SD

Three disposable warm steps before each fresh paired run; method order rotates.
Update includes FP32-to-FP64 conversion and allocation for parameters and gradients,
state updates, decay and BW refresh. It excludes graph work, final copy-back,
Python BF16 write emulation and probes.
Loop includes graph, updates, writes and copies; excludes evaluation, initialization
and all 33 diagnostic SVDs. Probe ms covers all diagnostics per run. These are
concurrent host measurements, not hardware BF16 latency.

| Write | Matrix rule | Update ms/step | Python BF16 ms/step | Probes ms/run | Loop s |
|---|---|---|---|---|---|
| fp32 | SGD-M | 1.5893 ± 0.9282 | 0.0000 ± 0.0000 | 11.6225 ± 4.1780 | 1.3574 ± 0.2419 |
| fp32 | AdamW | 2.1536 ± 0.0519 | 0.0000 ± 0.0000 | 8.2142 ± 2.9688 | 1.1621 ± 0.0778 |
| fp32 | PolarMuon | 5.7626 ± 0.9504 | 0.0000 ± 0.0000 | 31.3026 ± 32.5466 | 1.8906 ± 0.4572 |
| fp32 | BW-stream | 4.3865 ± 1.5416 | 0.0000 ± 0.0000 | 18.6477 ± 7.8982 | 1.5921 ± 0.5078 |
| fp32 | BW-frozen | 2.3910 ± 0.7827 | 0.0000 ± 0.0000 | 14.9730 ± 4.2809 | 1.2621 ± 0.2553 |
| bf16 | SGD-M | 1.4259 ± 0.6719 | 2.8887 ± 1.1976 | 15.1819 ± 5.7100 | 1.5818 ± 0.5321 |
| bf16 | AdamW | 2.6657 ± 0.4514 | 2.2201 ± 0.0700 | 10.1288 ± 3.4923 | 1.6431 ± 0.1359 |
| bf16 | PolarMuon | 5.1997 ± 1.5946 | 2.2971 ± 0.7902 | 12.7634 ± 5.6708 | 1.8765 ± 0.5809 |
| bf16 | BW-stream | 4.2694 ± 0.4806 | 2.8543 ± 0.6142 | 19.6394 ± 2.9297 | 2.0262 ± 0.3376 |
| bf16 | BW-frozen | 1.8967 ± 0.2559 | 2.1785 ± 0.3529 | 11.5715 ± 2.2384 | 1.3284 ± 0.1778 |

## Held NLL by update and by shared loop budget

At a time budget use the last observed checkpoint at or before it, including the initial model. Budgets use unrounded seconds from JSON. No interpolation. Coarse checkpoints and concurrent timings limit interpretation.

| Write | Matrix rule | 0 | 30 | 60 | 90 | 120 |
|---|---|---|---|---|---|---|
| fp32 | SGD-M | 5.6839 ± 0.0199 | 3.1114 ± 0.0089 | 2.8182 ± 0.0156 | 2.7145 ± 0.0075 | 2.6695 ± 0.0091 |
| fp32 | AdamW | 5.6839 ± 0.0199 | 2.7344 ± 0.0332 | 2.6048 ± 0.0130 | 2.5439 ± 0.0133 | 2.5315 ± 0.0162 |
| fp32 | PolarMuon | 5.6839 ± 0.0199 | 3.3055 ± 0.0543 | 2.7427 ± 0.0090 | 2.6000 ± 0.0114 | 2.5748 ± 0.0139 |
| fp32 | BW-stream | 5.6839 ± 0.0199 | 3.3579 ± 0.0553 | 2.9216 ± 0.0098 | 2.7866 ± 0.0111 | 2.7225 ± 0.0054 |
| fp32 | BW-frozen | 5.6839 ± 0.0199 | 3.2902 ± 0.0435 | 2.9036 ± 0.0101 | 2.7692 ± 0.0077 | 2.7083 ± 0.0075 |
| bf16 | SGD-M | 5.6840 ± 0.0199 | 3.1183 ± 0.0109 | 2.8315 ± 0.0122 | 2.7313 ± 0.0098 | 2.6869 ± 0.0102 |
| bf16 | AdamW | 5.6840 ± 0.0199 | 2.7363 ± 0.0331 | 2.6061 ± 0.0142 | 2.5464 ± 0.0148 | 2.5312 ± 0.0170 |
| bf16 | PolarMuon | 5.6840 ± 0.0199 | 3.3240 ± 0.0626 | 2.7533 ± 0.0108 | 2.6080 ± 0.0131 | 2.5777 ± 0.0145 |
| bf16 | BW-stream | 5.6840 ± 0.0199 | 3.3656 ± 0.0568 | 2.9392 ± 0.0115 | 2.8102 ± 0.0117 | 2.7481 ± 0.0065 |
| bf16 | BW-frozen | 5.6840 ± 0.0199 | 3.3008 ± 0.0454 | 2.9204 ± 0.0153 | 2.7893 ± 0.0087 | 2.7306 ± 0.0087 |

| Write | Matrix rule | 0.246 s | 0.493 s | 0.739 s | 0.986 s |
|---|---|---|---|---|---|
| fp32 | SGD-M | 5.6839 ± 0.0199 | 3.9789 ± 1.4940 | 2.9145 ± 0.1627 | 2.8711 ± 0.2057 |
| fp32 | AdamW | 5.6839 ± 0.0199 | 2.7344 ± 0.0332 | 2.6048 ± 0.0130 | 2.5439 ± 0.0133 |
| fp32 | PolarMuon | 5.6839 ± 0.0199 | 4.0857 ± 1.4016 | 3.1340 ± 0.3419 | 2.9464 ± 0.3612 |
| fp32 | BW-stream | 5.6839 ± 0.0199 | 4.1319 ± 1.3449 | 3.0673 ± 0.2551 | 3.0240 ± 0.3017 |
| fp32 | BW-frozen | 5.6839 ± 0.0199 | 3.2902 ± 0.0435 | 3.0192 ± 0.1925 | 2.8139 ± 0.0700 |
| bf16 | SGD-M | 5.6840 ± 0.0199 | 3.1183 ± 0.0109 | 2.9217 ± 0.1681 | 2.8802 ± 0.2142 |
| bf16 | AdamW | 5.6840 ± 0.0199 | 2.7363 ± 0.0331 | 2.7363 ± 0.0331 | 2.6574 ± 0.1010 |
| bf16 | PolarMuon | 5.6840 ± 0.0199 | 4.1301 ± 1.3458 | 3.1160 ± 0.3044 | 2.9259 ± 0.2941 |
| bf16 | BW-stream | 5.6840 ± 0.0199 | 4.1270 ± 1.3662 | 3.9851 ± 1.4997 | 3.0968 ± 0.2799 |
| bf16 | BW-frozen | 5.6840 ± 0.0199 | 3.3008 ± 0.0454 | 3.0542 ± 0.2279 | 2.8776 ± 0.0855 |


<!-- hashes:start -->
## Release SHA-256

~~~text
490c335c2b5003f42157eed8fa55e65bd1d3218c037f6f080d04d9adaa8a68a3  paper/paper.tex
2aade0aee98a6df8f903570005f23e83a8506739f01424dd5bb06b26361b31ab  paper/paper.pdf
6eb0ac4bb5f16fc7197fcbadb8875f2917010e70ab4797337cb3fa413447da8a  paper/fig1_separation.pdf
3b949cd9fa9d2b28b3ea554cd94ac50d5a78986bdef922f4e7121b92d362b5e3  paper/fig2_neural_bit.pdf
7b0e53dc0dbf690cf0cff193d9a0c1ecad300ba570215044be1ced81ac28fca8  benchmarks/results.json
9276564089a814c7c383e3acf65e60479feae3745afc93d2ba083a2172413c7f  benchmarks/geo_opt_chart.svg
996de1bac857b499be0d3a604cda9813ba68f1ca2eab248dd046109229315152  evidence/certificate_b.json
7ab23305eea858e692ad42b5a1b81a09e114ecf30db50f666ff14ef1ac1e384e  geo_minimax_opt/optimizers.py
8b4e2bb76e9f98e24fa13637d83d925dfb0657d465c38cb8970b9a7a90206b97  dist/geo_minimax_opt-0.2.14-py3-none-any.whl
~~~
<!-- hashes:end -->
