# F01 · bw_precond v3.10.0

[**Paper / 论文**](../unified_flagship.pdf) · [**Showcase / 总览**](../../../wheels/README.md#f01) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl) · [**Track E SVG**](docs/llm_3b_benchmark_chart.svg) · [**CPU SVG**](docs/benchmark_chart.svg)

## Tier 1 · Practical Gain Verified / 已有明确实测工程增益

**Targets / 对标现有工具**<br>
QuaRot and SmoothQuant for 4-bit weights and activations (W4A4); FlatQuant and SpinQuant for layer calibration.<br>
QuaRot、SmoothQuant 的权重与激活 4 位量化（W4A4），以及 FlatQuant、SpinQuant 的逐层校准。

**What Changed / 具体改了什么**<br>
Before rounding, cs_diag uses sample inputs and weights to calculate a scale for each channel, then rescales the two in opposite directions. bw_dkron balances groups of channels with two small matrices instead of fitting one large matrix.<br>
cs_diag 根据样本算出各通道的缩放比例，在舍入前反向调整输入和权重。bw_dkron 用两个小矩阵分组调整通道，省去拟合大矩阵的步骤。

**Tangible Gain / 实测体感变化**<br>
BF16 is the uncompressed 16-bit quality ceiling; 4-bit exists to slash memory and speed up inference. On M4 Pro native MLX (`bw_mlx v0.1.0`, Qwen2.5-3B), `bw_fold` cuts peak Metal RAM **3.1–3.6×** (`6.19 → 1.71–2.00 GB`) and boosts decode speed **1.73–2.15×** (`18.27 → 31.59–39.30 tok/s`, zero extra runtime FLOPs), while recovering **35%–40%** of default MLX 4-bit's Affine PPL loss vs BF16 (`WT2 15.78 → 15.06`, `Python 2.49 → 2.42`). In W4A4 QDQ (Track E), `cs_diag` shrinks the accuracy drop from BF16 by **68%** vs QuaRot (`-1.51%` vs `-4.77%`, `60.65%` vs `57.39%` in 6.3 s), so a `1.71 GB` 4-bit 3B model (`60.65%`) beats an uncompressed `1.00 GB` BF16 0.5B model (`48.48%`) by **+12.17 points**.<br>
BF16 是无损 16 位质量天花板，4 位量化的核心收益是大幅省显存和提速。在 M4 Pro 原生 MLX（`bw_mlx v0.1.0`，Qwen2.5-3B）上，`bw_fold` 将峰值显存压低 **3.1–3.6 倍**（`6.19 → 1.71–2.00 GB`）、解码提速 **1.73–2.15 倍**（`18.27 → 31.59–39.30 tok/s`，零推理额外算力），并在 Affine 4 位下追回 MLX 默认 4 位相对 BF16 困惑度损失的 **35%–40%**（`WT2 15.78 → 15.06`，`Python 2.49 → 2.42`）。Track E W4A4 回放中，`cs_diag` 将相对 BF16 的掉点从 QuaRot 的 `-4.77%` 压到 `-1.51%`（掉点减少 **68%**，校准 6.3 秒），使 `1.71 GB` 的 4 位 3B（`60.65%`）在相近显存下比 `1.00 GB` 的 BF16 0.5B（`48.48%`）高出 **+12.17 个百分点**。

**Remaining Hardware Gap / 硬件短板与边界**<br>
On native MLX NVFP4 (3B), default MLX slightly beat `bw_fold` (`WT2 15.71` vs `15.86`). On 3B MXFP4 QDQ, full/low-rank transforms (`bw_shared_full`, `bw_dlr64`) collapsed while `cs_diag` and `bw_dkron` succeeded. NVIDIA CUDA/Blackwell kernels remain future work.<br>
在原生 MLX NVFP4（3B）上，默认 MLX 略优于 `bw_fold`（`WT2 15.71` 对 `15.86`）；3B MXFP4 整模回放中全矩阵/低秩方案会崩塌，应选用 `cs_diag` / `bw_dkron` / `bw_fold`；NVIDIA CUDA/Blackwell 内核尚待开发。

## Real Apple Silicon MLX 4-Bit Hardware Runtime (`bw_mlx v0.2.0`)

[`bw_mlx v0.2.0`](../../../engines/bw_mlx/README.md) is the native Apple Silicon MLX 4-bit companion runtime to `bw_precond v3.10.0`. Install separately on Apple Silicon; weights are not included. / Apple 芯片原生 4 位运行时，单独安装，不含权重。

[`wheels/bw_mlx-0.2.0-py3-none-any.whl`](../../../wheels/bw_mlx-0.2.0-py3-none-any.whl) · [M4 Pro v0.1.0 results](../../../engines/bw_mlx/benchmarks/RESULTS.md) · [MXFP4 E8M0 v0.2.0 ablation / 防爆消融实测](../../../engines/bw_mlx/benchmarks/MXFP4_OPT.md)

![M4 Pro Metal · Qwen2.5 3B and 0.5B](../../../engines/bw_mlx/benchmarks/mlx_benchmark_chart.svg)

### Dedicated MXFP4 Anti-Explosion & E8M0 Optimizer (`mxfp4_e8m0_clip`, v0.2.0)

Capping fold condition number at $\kappa \le 4$ stops the 3B `sq_fold` explosion (`WT2 16,021.96 → 42.46`). More importantly, native MLX MXFP4 rounds `E8M0` scales to the **nearest** power of two, clipping active weights in **24.44%** of all 32-element blocks (`23.57M / 96.43M` blocks on 3B). Testing discrete `E8M0` exponents `{e-2, e-1, e, e+1}` per block with **zero coordinate distortion (`Max κ = 1.0`, zero explosion risk, 0 extra FLOPs, 5.4 s build)** delivers the strongest MXFP4 result on both models:
- **Qwen2.5-3B MXFP4 (`1.64 GB` disk · `1.71 GB` Metal · `29.06 tok/s` vs `15.32 tok/s` BF16 · `5.4 s` build):** WT2 **`17.04 → 16.10`** (**+28.3%** of MXFP4 gap closed) · Python **`2.87 → 2.66`** (**+37.9%** closed) · `0/8` leave-one-out reversals.
- **Qwen2.5-0.5B MXFP4 (`0.263 GB` disk · `0.305 GB` Metal · `1.0 s` build):** WT2 **`36.32 → 31.26`** (**+36.5%** closed) · Python **`5.09 → 4.39`** (**+35.6%** closed) · `8/8` window wins, `0/8` reversals.

![MXFP4 Bounded Scaling & E8M0 Optimization](../../../engines/bw_mlx/benchmarks/mxfp4_opt_chart.svg)

**Qwen2.5-3B · BF16 → 4-bit bw_fold.** Peak Metal memory during generation fell from 6.19 GB to 1.71–2.00 GB. Decode rose from 18.27 to 31.59–39.30 tok/s. Calibration and conversion took 23.74–30.35 s, excluding load and save.

**Held-out perplexity · MLX default → bw_fold** (2,040 targets per domain; lower is better). Affine: WT2 15.78 → 15.06, Python 2.49 → 2.42. MXFP4: WT2 17.04 → 16.84, Python 2.87 → 2.82. NVFP4 favored the default: WT2 15.71 → 15.86, Python 2.54 → 2.71. BF16 had the lowest PPL on both sets.

**Qwen2.5-0.5B.** BF16 → bw_fold: peak 1.0020 → 0.3053–0.3528 GB; decode 75.36 → 71.65–99.52 tok/s. Affine improved WT2 (26.33 → 24.78) and Python (3.75 → 3.56) over default; MXFP4 worsened both (36.32 → 37.15 and 5.09 → 5.12). NVFP4 decoded more slowly than BF16. These are local measurements, not guaranteed speedups.

## Separate M4 Pro GPU End-to-End W4A4 QDQ Evaluation (Track E, outside locked CPU monograph Table 1)

独立 M4 Pro GPU 端到端 W4A4 量化回放（Track E，不属于锁定的 CPU 专著表 1）

On 3B MXFP4, cs_diag had the highest five-task average accuracy among 4-bit runs. bw_dkron gave the lowest perplexity on both text and code. On 3B NVFP4 it still led 4-bit perplexity, but its 59.16% accuracy trailed both QuaRot and SmoothQuant.<br>
3B 的 MXFP4 测试中，cs_diag 的五项平均准确率在 4 位方案中最高，bw_dkron 在文本和代码上的困惑度最低。换成 NVFP4 后，bw_dkron 的两项困惑度仍是 4 位方案中最低的，但准确率 59.16% 低于 QuaRot 和 SmoothQuant。

![Qwen2.5 · Track E · W4A4 QDQ](docs/llm_3b_benchmark_chart.svg)

Why test the whole model? On fixed WikiText inputs, bw_shared_full had a lower median error across 252 isolated projections than cs_diag (0.00944 vs 0.00969). In the full model each layer receives earlier rounding errors, and WikiText-2 perplexity reversed: 389.38 vs 9.12. The shared run mixes full, low-rank and Kronecker transforms; this comparison does not isolate a single cause.<br>
为什么要测整模？固定维基文本输入，单独测 252 个投影，bw_shared_full 的误差中位数比 cs_diag 低（0.00944 对 0.00969）。整模运行时，后层接收的输入已带有前层的舍入误差，维基文本困惑度反而是 389.38 对 9.12。共享方案混用了全矩阵、低秩和克罗内克变换，无法把失效归因于某一种变换。

### Qwen2.5-3B & Qwen2.5-0.5B · All runs / 全部结果

Accuracy ↑ is the unweighted mean of ARC-E, ARC-C, HellaSwag, LAMBADA and WinoGrande. Lower perplexity (PPL ↓) means better next-token prediction on WikiText-2 (WT2) and Python code (PY). QuaRot = quarot_h32; SmoothQuant = sq_h32. BF16 is the unquantized reference.<br>
准确率 ↑ 是 ARC-E、ARC-C、HellaSwag、LAMBADA 和 WinoGrande 的等权平均。维基文本 WikiText-2（WT2）与 Python 代码（PY）的困惑度 PPL ↓ 越低，预测下一个词元越准。QuaRot 对应 quarot_h32，SmoothQuant 对应 sq_h32，BF16 为未量化参照。

#### Qwen2.5-3B · MXFP4

| Method / 方法 | 5-task avg / 五项平均 ↑ | Δ vs BF16 | WT2 PPL ↓ | PY PPL ↓ | Calibration / 校准 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BF16 (Uncompressed Ref / 无损参照) | 62.16% | Ref | 8.03 | 2.74 | 0.00 |
| QuaRot | 57.39% | -4.77% | 12.12 | 4.08 | 4.83 |
| SmoothQuant | 58.63% | -3.53% | 9.37 | 3.10 | 6.59 |
| **bw_dkron (Recommended / 推荐)** | 59.51% | -2.65% | **9.07** | **3.01** | 22.83 |
| **cs_diag (Recommended / 推荐)** | **60.65%** | **-1.51%** | 9.12 | 3.03 | **6.32** |
| *bw_shared_full (Retired negative control / 淘汰反例)* | 36.25% | -25.91% | 389.38 | 2259.55 | 94.82 |
| *bw_dlr64 (Retired negative control / 淘汰反例)* | 38.81% | -23.35% | 253.86 | 2020.44 | 41.55 |
| *fisher_bw_shared (Retired negative control / 淘汰反例)* | 28.36% | -33.80% | 5129.24 | 276548.74 | 100.79 |

#### Qwen2.5-3B · NVFP4

| Method / 方法 | 5-task avg / 五项平均 ↑ | WT2 PPL ↓ | PY PPL ↓ | Calibration / 校准 (s) |
| :--- | ---: | ---: | ---: | ---: |
| BF16 | 62.16% | 8.03 | 2.74 | 0.00 |
| QuaRot | 59.56% | 9.39 | 3.88 | 8.47 |
| SmoothQuant | 59.65% | 8.88 | 2.97 | 10.97 |
| bw_dkron | 59.16% | 8.67 | 2.91 | 25.72 |
| cs_diag | 60.03% | 8.72 | 2.92 | 5.79 |
| bw_shared_full | 58.01% | 10.51 | 3.93 | 96.51 |
| bw_dlr64 | 57.98% | 10.34 | 3.68 | 12.36 |
| fisher_bw_shared | 51.47% | 18.11 | 80.60 | 105.35 |

#### Qwen2.5-0.5B · MXFP4

| Method / 方法 | 5-task avg / 五项平均 ↑ | WT2 PPL ↓ | PY PPL ↓ | Calibration / 校准 (s) |
| :--- | ---: | ---: | ---: | ---: |
| BF16 | 48.48% | 13.08 | 3.55 | 0.00 |
| QuaRot | 41.53% | 19.84 | 4.84 | 0.72 |
| SmoothQuant | 43.26% | 17.74 | 4.53 | 0.85 |
| bw_dkron | 44.73% | 16.59 | 4.32 | 5.33 |
| cs_diag | 44.45% | 16.77 | 4.39 | 0.74 |
| bw_shared_full | 35.13% | 34.38 | 7.09 | 8.18 |
| bw_dlr64 | 36.73% | 32.22 | 6.66 | 8.74 |
| fisher_bw_shared | 31.52% | 151.97 | 33.24 | 13.75 |

#### Qwen2.5-0.5B · NVFP4

| Method / 方法 | 5-task avg / 五项平均 ↑ | WT2 PPL ↓ | PY PPL ↓ | Calibration / 校准 (s) |
| :--- | ---: | ---: | ---: | ---: |
| BF16 | 48.48% | 13.08 | 3.55 | 0.00 |
| QuaRot | 43.19% | 17.01 | 4.41 | 0.55 |
| SmoothQuant | 45.28% | 15.75 | 4.15 | 1.03 |
| bw_dkron | 46.87% | 15.31 | 4.06 | 6.08 |
| cs_diag | 45.94% | 15.40 | 4.08 | 1.02 |
| bw_shared_full | 40.97% | 25.84 | 6.25 | 21.75 |
| bw_dlr64 | 40.65% | 24.50 | 5.75 | 8.28 |
| fisher_bw_shared | 37.75% | 36.48 | 11.34 | 7.47 |

Track E uses FP32 quantization and dequantization followed by BF16 matrix multiplication, with no KV quantization. Seconds are setup.calibration_s, not generation time. The 0.5B MXFP4 bw_dlr64 row combines tasks from two attempts and reports the final setup time. Track D compares local layer implementations, excluding search, replay, packing and evaluation.<br>
Track E 用 FP32 模拟量化和反量化，再以 BF16 做矩阵乘法，键值缓存未量化。秒数取自 setup.calibration_s，不是生成用时。0.5B MXFP4 的 bw_dlr64 汇总两次运行的任务，计时取最后一次校准。Track D 对照本地逐层实现，不计搜索、回放、打包和评估用时。

Sources / 数据来源（SHA-256）

- Track E · `bw_flagship_results.json` · `46b1a920ec621ff2e9cc3f49cfbd8de08276e67f92afc5ab909310614c6d508f`
- Track D · `SUMMARY_D.md` · `46af9bbaef81815e1d4b45f6febc0a1100ffc08532f0097e1dee489ef66a4da2`


## Locked CPU monograph Table 1 · Gaussian rounding error / 锁定的 CPU 专著表 1 · 高斯舍入误差

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Compare policies within a format. D is Gaussian mean squared error per scalar, displayed to ten decimal places; (1) and (2) are different NV scaling definitions.<br>
在同一格式内比较策略。D 为高斯分布下每个标量的均方误差，显示到小数点后十位；(1) 与 (2) 对应不同的 NV 缩放定义。

| Format / 格式 | Scale / 缩放 | Scalar MSE ↓ / 标量均方误差 ↓ |
| --- | --- | --- |
| MXFP4 / 32 | Max | 0.0132187623 |
| MXFP4 / 32 | RMS | 0.0126931777 |
| NVFP4 / 16 | Max | 0.0090452628 |
| NVFP4 / 16 | RMS (1) | 0.0121325674 |
| NVFP4 / 16 | RMS (2) | 0.0121323313 |

**When to use / 适用场景**

- Compare maximum and RMS scales on calibration tensors. / 在校准张量上比较最大值与均方根缩放。
- Check how a dual coordinate change affects a rounded dot product. / 检查对偶坐标变换对舍入后点积的影响。

> **When not to use / 适用边界**<br>
> Use these certified integrals for independent standard Gaussian blocks. RMS reduces MXFP4 error but increases unit-gain NVFP4 error; neither predicts model perplexity or hardware throughput.<br>
> 这些认证积分仅适用于独立标准高斯分块。RMS 降低 MXFP4 误差，却增大单位增益 NVFP4 误差；不能据此推断模型困惑度或硬件吞吐量。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl
```

Round the same CPU tensor twice and print reconstruction MSE.<br>
对同一个 CPU 张量做两次量化，打印重建均方误差。

```python
import torch
from bw_precond import quantize_mxfp4

x = torch.linspace(-2, 2, 64).reshape(2, 32)
for mode in ("ocp", "rms"):
    restored = quantize_mxfp4(x, mode=mode)
    print(mode, (restored - x).square().mean().item())
```

## Verification & paper / 核验与论文

[Paper / 论文](../unified_flagship.pdf) · [B3 · Table 1](../unified_flagship.tex#L1338-L1376) · [unified_certificate.json](../anc/unified_certificate.json) → `native_table.cells`

B3 · Table 1 checked against unified_certificate.json (native_table.cells). Archived R12 pytest: 450 passed. CPU example checked separately against the local wheel.<br>
B3 · Table 1 已与 unified_certificate.json（native_table.cells）核对。归档 R12 pytest 通过 450 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../../wheels/bw_precond-3.10.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q tests
```

[R12 engine certificate / 引擎证书](evidence/engine_certificate_r12.json) · [Replay / 复核](../../../README.md#replay-the-f01-engine-certificate)
