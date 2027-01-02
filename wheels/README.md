# 15 CPU packages: uses and benchmarks / 十五款 CPU 工具的用途与实测

[Original CPU benchmark index / 原始 CPU 图表索引](engines_overview.svg)

**Compare methods only within the same workload.** The original CPU charts use locked paper tables and local certificates. Each plot labels its own units and direction; a dot axis may be zoomed. Test counts are archived pytest passes, not new runs or benchmark sample sizes.<br>
**只比较同一任务下的结果。** 原始 CPU 图表来自锁定论文和本地证书，各自标明单位与优劣方向，点图可局部放大。测试数为归档 pytest 通过项数，不是本轮重跑结果或评测样本量。

The release URLs work once the v4.0.0 assets are published. Before publication use the [local installer and hashes](#install-from-a-checkout). Each example runs on CPU with toy inputs; it checks an API, not the paper result.<br>
v4.0.0 资产发布后可使用下载链接。此前请用[本地安装与哈希核验](#install-from-a-checkout)。各示例以小型输入检查 CPU 接口，不用于复现论文数值。

## Engine comparison / 引擎对照

### What the tiers mean / 分级说明

Tier 1 identifies a measured gain on a named task, not production readiness. Tier 2 depends on the workload. Tier 3 helps diagnose failures.<br>
一级在指定任务上有明确收益，不代表可直接上线；二级依赖测试条件；三级用于定位失效原因。

**M4 Pro GPU: end-to-end W4A4 quality after quantization and dequantization (QDQ, Track E; separate from CPU monograph Table 1)**<br>
M4 Pro GPU：W4A4 量化再反量化后的端到端质量（Track E，与 CPU 专著表 1 分开报告）

[Qwen2.5 · 3B + 0.5B](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md) · [GPU SVG](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/docs/llm_3b_benchmark_chart.svg)

| Tier | Engine / 引擎 | Targets / 对标 | Guide & CPU chart / 指南与 CPU 图表 | Wheel |
| :--- | :--- | :--- | :--- | :--- |
| 1 | F01 · [`bw_precond`](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md)<br>v3.10.0 | QuaRot and SmoothQuant for 4-bit weights and activations (W4A4); FlatQuant and SpinQuant for layer calibration.<br>QuaRot、SmoothQuant 的权重与激活 4 位量化（W4A4），以及 FlatQuant、SpinQuant 的逐层校准。 | [Guide / 指南](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md) · [SVG](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/docs/benchmark_chart.svg) · [Code / 示例](#f01) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/bw_precond-3.10.0-py3-none-any.whl) · [pip install ↓](#f01) |
| 2 | A01 · [`kv_geom_cache`](../atg_applied/A01_kv_geom_cache_engine/README.md)<br>v0.4.0 | KIVI4, a 4-bit key and value cache for attention.<br>KIVI4 注意力键值缓存的 4 位量化。 | [Guide / 指南](../atg_applied/A01_kv_geom_cache_engine/README.md) · [SVG](../atg_applied/A01_kv_geom_cache_engine/docs/benchmark_chart.svg) · [Code / 示例](#a01) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/kv_geom_cache-0.4.0-py3-none-any.whl) · [pip install ↓](#a01) |
| 2 | A02 · [`cheby_muon`](../atg_applied/A02_cheby_muon_engine/README.md)<br>v0.4.0 | Muon matrix updates, with AdamW as a training baseline.<br>Muon 的矩阵更新步骤，以 AdamW 作训练对照。 | [Guide / 指南](../atg_applied/A02_cheby_muon_engine/README.md) · [SVG](../atg_applied/A02_cheby_muon_engine/docs/benchmark_chart.svg) · [Code / 示例](#a02) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/cheby_muon-0.4.0-py3-none-any.whl) · [pip install ↓](#a02) |
| 1 | A03 · [`lambert_rlvr`](../atg_applied/A03_lambert_rlvr_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 | Best-of-N selection with full RLVR verification of candidate answers.<br>Best-of-N 选答及 RLVR 对候选答案的逐一验证。 | [Guide / 指南](../atg_applied/A03_lambert_rlvr_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A03_lambert_rlvr_engine/docs/benchmark_chart.svg) · [Code / 示例](#a03) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/lambert_rlvr-0.3.0-py3-none-any.whl) · [pip install ↓](#a03) |
| 1 | A04 · [`geom_stabilizer`](../atg_applied/A04_geom_stabilizer_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 | Standard Transformer QK-Norm and fixed attention clipping.<br>标准 Transformer 的 QK-Norm 和固定阈值注意力裁剪。 | [Guide / 指南](../atg_applied/A04_geom_stabilizer_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A04_geom_stabilizer_engine/docs/benchmark_chart.svg) · [Code / 示例](#a04) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/geom_stabilizer-0.3.0-py3-none-any.whl) · [pip install ↓](#a04) |
| 2 | A05 · [`skip_cayley_ssm`](../atg_applied/A05_skip_cayley_ssm_engine/README.md)<br>v0.3.0 | A fixed-size KV cache versus recurrent state-space memory.<br>固定容量的键值缓存与递归状态空间记忆。 | [Guide / 指南](../atg_applied/A05_skip_cayley_ssm_engine/README.md) · [SVG](../atg_applied/A05_skip_cayley_ssm_engine/docs/benchmark_chart.svg) · [Code / 示例](#a05) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl) · [pip install ↓](#a05) |
| 3 | A06 · [`tri_quant`](../atg_applied/A06_tri_quant_engine/BENCHMARK_SHOWCASE.md)<br>v0.2.1 | Round-to-nearest (RTN) weight quantization in a Transformer decoder.<br>Transformer 解码器的权重就近舍入量化（RTN）。 | [Guide / 指南](../atg_applied/A06_tri_quant_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A06_tri_quant_engine/docs/benchmark_chart.svg) · [Code / 示例](#a06) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tri_quant-0.2.1-py3-none-any.whl) · [pip install ↓](#a06) |
| 2 | A07 · [`dyadic_muon`](../atg_applied/A07_dyadic_muon_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 | Muon with full-precision momentum or a low-cost update (Cheap).<br>使用全精度动量的 Muon，以及简化更新方案 Cheap。 | [Guide / 指南](../atg_applied/A07_dyadic_muon_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A07_dyadic_muon_engine/docs/benchmark_chart.svg) · [Code / 示例](#a07) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/dyadic_muon-0.3.0-py3-none-any.whl) · [pip install ↓](#a07) |
| 3 | A08 · [`tt_shampoo`](../atg_applied/A08_tt_shampoo_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.3 | Shampoo, an optimizer that rescales updates using past gradients.<br>用历史梯度调整更新幅度的 Shampoo 优化器。 | [Guide / 指南](../atg_applied/A08_tt_shampoo_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A08_tt_shampoo_engine/docs/benchmark_chart.svg) · [Code / 示例](#a08) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tt_shampoo-0.3.3-py3-none-any.whl) · [pip install ↓](#a08) |
| 3 | A09 · [`ultrametric_router`](../atg_applied/A09_ultrametric_router_engine/BENCHMARK_SHOWCASE.md)<br>v0.4.0 | Fixed-budget attention and flat mixture-of-experts routing.<br>固定读取预算的注意力和扁平混合专家路由（MoE）。 | [Guide / 指南](../atg_applied/A09_ultrametric_router_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A09_ultrametric_router_engine/docs/benchmark_chart.svg) · [Code / 示例](#a09) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/ultrametric_router-0.4.0-py3-none-any.whl) · [pip install ↓](#a09) |
| 3 | A10 · [`arb_tensor_engine`](../atg_applied/A10_arb_tensor_engine/README.md)<br>v0.3.0 | Order-book backtests that assume every leg of a hedge fills immediately.<br>假定对冲各笔订单都能立即成交的订单簿回测。 | [Guide / 指南](../atg_applied/A10_arb_tensor_engine/README.md) · [SVG](../atg_applied/A10_arb_tensor_engine/docs/benchmark_chart.svg) · [Code / 示例](#a10) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl) · [pip install ↓](#a10) |
| 2 | N02 · [`geo_minimax_opt`](../nonconvex_d7/N02_noneuclidean_minimax/README.md)<br>v0.2.14 | Compare FP32 and BF16 writes for Euclidean GD, AdamW, PolarMuon, and streaming or frozen BW. The byte-model test also reports SGD-M.<br>比较欧氏梯度下降、AdamW、PolarMuon 和流式或冻结 BW 在 FP32 与 BF16 下的写回结果。字节模型另列 SGD-M 对照。 | [Guide / 指南](../nonconvex_d7/N02_noneuclidean_minimax/README.md) · [SVG](../nonconvex_d7/N02_noneuclidean_minimax/benchmarks/geo_opt_chart.svg) · [Code / 示例](#n02) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/geo_minimax_opt-0.2.14-py3-none-any.whl) · [Quick start / 快速上手](#n02) |
| 2 | N03 · [`varstep_geo_opt`](../nonconvex_d7/N03_varstep_polar_muon/README.md)<br>v0.2.17 | Compare PolarMuon, which recomputes the polar factor at each step, with variable-step He–Jiang and NACC, which hold the spectral metric fixed for each epoch.<br>PolarMuon 每步重算极因子；变步长 He–Jiang 和 NACC 在每个周期内固定谱度量。 | [Guide / 指南](../nonconvex_d7/N03_varstep_polar_muon/README.md) · [SVG](../nonconvex_d7/N03_varstep_polar_muon/benchmarks/varstep_chart.svg) · [Code / 示例](#n03) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/varstep_geo_opt-0.2.17-py3-none-any.whl) · [Quick start / 快速上手](#n03) |
| 2 | N04 · [`lattice_opt`](../nonconvex_d7/N04_lattice_lowbit_opt/README.md)<br>v0.2.9 | Test how rounding to nearest (RTN), stochastic rounding, error feedback, Walsh rotation, and polar updates affect stored weights on BF16/FP8/MXFP4/NVFP4 grids.<br>在 BF16/FP8/MXFP4/NVFP4 格点上，比较就近舍入、随机舍入、误差反馈、Walsh 旋转和极分解更新对权重写回的影响。 | [Guide / 指南](../nonconvex_d7/N04_lattice_lowbit_opt/README.md) · [SVG](../nonconvex_d7/N04_lattice_lowbit_opt/benchmarks/lattice_opt_chart.svg) · [Code / 示例](#n04) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/lattice_opt-0.2.9-py3-none-any.whl) · [Quick start / 快速上手](#n04) |
| 2 | N05 · [`reff_geo_opt`](../nonconvex_d7/N05_reff_routed_opt/README.md)<br>v0.2.11 | Compare PolarMuon at every step with an SVD-free stable-rank test that decides when to skip the polar calculation. Compare frozen BW with streaming damped BW.<br>比较每步计算极因子的 PolarMuon 与用稳定秩判断能否省去极分解的方案，判断过程无需 SVD。另比较冻结 BW 与流式阻尼 BW。 | [Guide / 指南](../nonconvex_d7/N05_reff_routed_opt/README.md) · [SVG](../nonconvex_d7/N05_reff_routed_opt/benchmarks/reff_opt_chart.svg) · [Code / 示例](#n05) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/reff_geo_opt-0.2.11-py3-none-any.whl) · [Quick start / 快速上手](#n05) |

## Benchmarks & quick starts / 评测与快速上手

```bash
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
```

<a id="f01"></a>

### F01 · bw_precond v3.10.0

#### Tier 1 · Measured gain on the stated task / 指定任务上的实测收益

**Targets / 对标现有工具**<br>
QuaRot and SmoothQuant for 4-bit weights and activations (W4A4); FlatQuant and SpinQuant for layer calibration.<br>
QuaRot、SmoothQuant 的权重与激活 4 位量化（W4A4），以及 FlatQuant、SpinQuant 的逐层校准。

**What Changed / 具体改了什么**<br>
Before rounding, cs_diag uses sample inputs and weights to calculate a scale for each channel, then rescales the two in opposite directions. bw_dkron balances groups of channels with two small matrices instead of fitting one large matrix.<br>
cs_diag 根据样本算出各通道的缩放比例，在舍入前反向调整输入和权重。bw_dkron 用两个小矩阵分组调整通道，省去拟合大矩阵的步骤。

**Measured results / 实测结果**<br>
On Qwen2.5-3B MXFP4 (Track E), cs_diag raised five-task accuracy from 57.39% to 60.65% vs QuaRot (+3.26 percentage points, 6.3 s calibration); bw_dkron cut WikiText-2 perplexity from 12.12 to 9.07 and Python from 4.08 to 3.01 (22.8 s). Separately, across six CPU layers (Track D), FlatQuant took 75.09× as long to calibrate as zero-step Kron at the median, but had lower reconstruction error on both splits in every layer.<br>
Track E 中，Qwen2.5-3B 用 MXFP4 量化时，相比 QuaRot，cs_diag 将五项平均准确率从 57.39% 提至 60.65%（+3.26 个百分点，校准 6.3 秒）；bw_dkron 将维基文本困惑度从 12.12 降至 9.07，Python 代码从 4.08 降至 3.01（校准 22.8 秒）。Track D 另测了六层 CPU 校准：FlatQuant 用时是免训练 Kron 的 75.09 倍（逐层比值的中位数），但两组数据上每一层的重建误差都是 FlatQuant 更低。

**Remaining Hardware Gap / 硬件短板与边界**<br>
Track E measures quality after simulated rounding (QDQ). The separate MLX runtime measures native 4-bit decoding on M4 Pro. NVIDIA CUDA/Blackwell kernels remain future work.<br>
Track E 用量化再反量化（QDQ）评估质量。独立的 MLX 运行时已在 M4 Pro 上实测原生 4 位解码。NVIDIA CUDA/Blackwell 内核尚待开发。

[`bw_mlx v0.1.0`](../engines/bw_mlx/README.md) is the native Apple Silicon MLX 4-bit companion runtime to `bw_precond v3.10.0`. Install separately on Apple Silicon; weights are not included. / Apple 芯片原生 4 位运行时，单独安装，不含权重。

[`wheels/bw_mlx-0.1.0-py3-none-any.whl`](../wheels/bw_mlx-0.1.0-py3-none-any.whl) · [M4 Pro results / 实测数据](../engines/bw_mlx/benchmarks/RESULTS.md)

SHA-256: `59ca1f377d949b602114ca7e87b2f7f1ffcdb75eacae4a4543253d9d28abacfe`

**Separate M4 Pro GPU End-to-End W4A4 QDQ Evaluation (Track E, outside locked CPU monograph Table 1)**<br>
独立 M4 Pro GPU 端到端 W4A4 量化回放（Track E，不属于锁定的 CPU 专著表 1）

![Qwen2.5 · Track E](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/docs/llm_3b_benchmark_chart.svg)

On 3B MXFP4, cs_diag had the highest five-task average accuracy among 4-bit runs. bw_dkron gave the lowest perplexity on both text and code. On 3B NVFP4 it still led 4-bit perplexity, but its 59.16% accuracy trailed both QuaRot and SmoothQuant.<br>
3B 的 MXFP4 测试中，cs_diag 的五项平均准确率在 4 位方案中最高，bw_dkron 在文本和代码上的困惑度最低。换成 NVFP4 后，bw_dkron 的两项困惑度仍是 4 位方案中最低的，但准确率 59.16% 低于 QuaRot 和 SmoothQuant。

[All 32 rows, including failures / 全部 32 行，含失败方案](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md)

#### Locked CPU monograph Table 1 · Gaussian rounding error / 锁定的 CPU 专著表 1 · 高斯舍入误差

[Full guide / 完整指南](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md) · [Paper / 论文](../frontier_papers/F01_bures_wasserstein_unified/unified_flagship.pdf) · [B3 · Table 1](../frontier_papers/F01_bures_wasserstein_unified/unified_flagship.tex#L1338-L1376) · [unified_certificate.json](../frontier_papers/F01_bures_wasserstein_unified/anc/unified_certificate.json) → `native_table.cells`

![Benchmark Chart](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/docs/benchmark_chart.svg)

Compare policies within a format. D is Gaussian mean squared error per scalar, displayed to ten decimal places; (1) and (2) are different NV scaling definitions.<br>
在同一格式内比较策略。D 为高斯分布下每个标量的均方误差，显示到小数点后十位；(1) 与 (2) 对应不同的 NV 缩放定义。

| Format / 格式 | Scale / 缩放 | Scalar MSE ↓ / 标量均方误差 ↓ |
| --- | --- | --- |
| MXFP4 / 32 | Max | 0.0132187623 |
| MXFP4 / 32 | RMS | 0.0126931777 |
| NVFP4 / 16 | Max | 0.0090452628 |
| NVFP4 / 16 | RMS (1) | 0.0121325674 |
| NVFP4 / 16 | RMS (2) | 0.0121323313 |

> **Limit / 边界**<br>
> Use these certified integrals for independent standard Gaussian blocks. RMS reduces MXFP4 error but increases unit-gain NVFP4 error; neither predicts model perplexity or hardware throughput.<br>
> 这些认证积分仅适用于独立标准高斯分块。RMS 降低 MXFP4 误差，却增大单位增益 NVFP4 误差；不能据此推断模型困惑度或硬件吞吐量。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/bw_precond-3.10.0-py3-none-any.whl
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

<a id="a01"></a>

### A01 · kv_geom_cache v0.4.0

#### Tier 2 · Conditional Prototype / 特定条件见效的研究原型

**Targets / 对标现有工具**<br>
KIVI4, a 4-bit key and value cache for attention.<br>
KIVI4 注意力键值缓存的 4 位量化。

**What Changed / 具体改了什么**<br>
Geom4 rescales keys and refits the range used to store each group of values. It measures the error after attention reads the cache.<br>
Geom4 调整键的尺度，重新拟合分组量化范围，再检查注意力读取缓存后的输出误差。

**Measured results / 实测结果**<br>
On the 8,192-token test trace, average squared output error fell from 0.0009585157 with KIVI4 to 0.0004520981 with Geom4.<br>
在 8,192 个词元的测试轨迹上，注意力输出的均方误差从 KIVI4 的 0.0009585157 降到 Geom4 的 0.0004520981。

**Honest Gap / 当前短板与边界**<br>
On the earlier trace Geom4 lost (0.001329766 vs 0.001074914); neither faster decoding nor lower memory use follows from this test.<br>
早期轨迹上 Geom4 误差更高（0.001329766 对 0.001074914），也没有证据表明解码更快或内存更省。

[Full guide / 完整指南](../atg_applied/A01_kv_geom_cache_engine/README.md) · [Paper / 论文](../atg_applied/A01_kv_geom_cache_engine/paper/paper.pdf) · [§4 · test / earlier, N = 8192](../atg_applied/A01_kv_geom_cache_engine/paper/paper.tex#L753-L780) · [a01_certificate.json](../atg_applied/A01_kv_geom_cache_engine/evidence/a01_certificate.json) → `tex_rows.test / earlier`

![Benchmark Chart](../atg_applied/A01_kv_geom_cache_engine/docs/benchmark_chart.svg)

Qwen2.5-0.5B, 8,192-token prefix. The paper averages attention-output coordinate MSE across three layers. Geom4 combines several changes; this comparison does not isolate key scaling.<br>
Qwen2.5-0.5B，前缀长 8,192 个词元。论文对三层注意力输出的逐坐标均方误差取平均。Geom4 同时改变多项设置，无法单独归因于键缩放。

| Trace / 轨迹 | Codec / 编码 | Coordinate MSE ↓ / 坐标均方误差 ↓ |
| --- | --- | --- |
| Test · 测试 | KIVI4 | 0.0009585157 |
| Test · 测试 | Geom4 | 0.0004520981 |
| Earlier · 早期验证 | KIVI4 | 0.001074914 |
| Earlier · 早期验证 | Geom4 | 0.001329766 |

> **Limit / 边界**<br>
> Use for trace-level comparisons. On the earlier validation trace Geom4 is worse than KIVI4; lower output MSE on the matched test does not guarantee better retrieval, fewer resident bytes or faster decoding.<br>
> 适合按轨迹比较。在较早的验证轨迹上 Geom4 落后于 KIVI4；匹配测试的输出误差较低，不能保证检索更准、常驻内存更少或解码更快。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/kv_geom_cache-0.4.0-py3-none-any.whl
```

Append one batch and inspect retained bytes. This uses the default codec, not the paper’s calibrated Geom4 recipe.<br>
追加一批数据并查看常驻字节数。示例使用默认编码，未加载论文校准后的 Geom4 方案。

```python
import torch
from kv_geom_cache import KVGeomCache

cache = KVGeomCache(bits=4, group=32, residual=32)
x = torch.linspace(-1, 1, 96 * 64).reshape(1, 1, 96, 64)
keys, values = cache.update(x, x.flip(-1), layer_idx=0)
print(keys.shape, cache.storage())
```

<a id="a02"></a>

### A02 · cheby_muon v0.4.0

#### Tier 2 · Conditional Prototype / 特定条件见效的研究原型

**Targets / 对标现有工具**<br>
Muon matrix updates, with AdamW as a training baseline.<br>
Muon 的矩阵更新步骤，以 AdamW 作训练对照。

**What Changed / 具体改了什么**<br>
Split a batch in two and compare the suggested updates. Cheby uses their disagreement to filter out noisy directions before updating the weights.<br>
把一批样本分成两半，各算一次更新方向。Cheby 根据两次结果的分歧，在更新权重前削弱噪声。

**Measured results / 实测结果**<br>
On the controlled D problem, Cheby reduced squared error from AdamW’s 0.61776 to 0.23879, but Pure did better at 0.19951.<br>
在受控问题 D 上，Cheby 将平方误差从 AdamW 的 0.61776 降至 0.23879，但 Pure 更低，为 0.19951。

**Honest Gap / 当前短板与边界**<br>
On noisy C0, Cheby lost to AdamW (0.13926 vs 0.13323); neither test measures language model training speed.<br>
含噪任务 C0 上 Cheby 落后于 AdamW（0.13926 对 0.13323），两项测试均未测量语言模型训练速度。

[Full guide / 完整指南](../atg_applied/A02_cheby_muon_engine/README.md) · [Paper / 论文](../atg_applied/A02_cheby_muon_engine/paper/paper.pdf) · [Table 16 · C0 and D](../atg_applied/A02_cheby_muon_engine/paper/paper.tex#L1029-L1051) · [a02_certificate.json](../atg_applied/A02_cheby_muon_engine/evidence/a02_certificate.json) → `results.round3.cells`

![Benchmark Chart](../atg_applied/A02_cheby_muon_engine/docs/benchmark_chart.svg)

Step 150, independently tuned arms. C0 measures clean-response MSE after noisy training. D measures squared Frobenius distance to a three-spike matrix. The units differ.<br>
各方案独立调参，比较第 150 步。C0 在含噪训练后评估干净响应的均方误差；D 计算与三尖峰目标矩阵的 Frobenius 距离平方。两列量纲不同。

| Method / 方法 | C0 MSE ↓ / C0 均方误差 ↓ | D squared error ↓ / D 距离平方 ↓ |
| --- | --- | --- |
| Raw | 0.15193 | 0.89692 |
| AdamW | 0.13323 | 0.61776 |
| Gate | 0.11963 | 0.59452 |
| Pure | 0.16763 | 0.19951 |
| Cheby | 0.13926 | 0.23879 |

> **Limit / 边界**<br>
> Use on dense CPU matrices with meaningful noise estimates. Cheby trails Gate and AdamW on C-noisy-0 and trails Pure on D; D is a controlled quadratic, not language-model training.<br>
> 适用于能可靠估计噪声的稠密 CPU 矩阵。Cheby 在 C-noisy-0 上落后于 Gate 和 AdamW，在 D 上落后于 Pure；D 是受控二次问题，不能代表语言模型训练。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/cheby_muon-0.4.0-py3-none-any.whl
```

Pass two toy half-batch gradients together with their mean.<br>
传入两份示例半批梯度及其均值。

```python
import torch
from cheby_muon import ChebySoftPolarMuon

torch.manual_seed(7)
w = torch.nn.Parameter(torch.eye(16))
opt = ChebySoftPolarMuon([w], noise_estimator="split")
a, b = torch.randn_like(w), torch.randn_like(w)
w.grad = (a + b) / 2
opt.step(split_grads={w: (a, b)})
print(w.detach().norm().item())
```

<a id="a03"></a>

### A03 · lambert_rlvr v0.3.0

#### Tier 1 · Measured gain on the stated task / 指定任务上的实测收益

**Targets / 对标现有工具**<br>
Best-of-N selection with full RLVR verification of candidate answers.<br>
Best-of-N 选答及 RLVR 对候选答案的逐一验证。

**What Changed / 具体改了什么**<br>
Check answers one at a time. Stop when the verifier scores give enough evidence to choose, instead of always ranking every answer.<br>
逐个检查候选答案。验证器的分数足以支持选择时就停止，无需每次都给所有答案打分。

**Measured results / 实测结果**<br>
On replayed math questions, early stopping used 11.40 checks per request instead of 16.00. The pass rate fell from 33.47% to 32.48%.<br>
回放数学题时，提前停止把每题平均验证次数从 16.00 次降至 11.40 次，通过率从 33.47% 降至 32.48%。

**Honest Gap / 当前短板与边界**<br>
The saving depends on reliable scores; replay does not establish a speedup or a training gain online.<br>
节省调用依赖可靠的评分，回放无法证明在线提速或训练效果提升。

[Full guide / 完整指南](../atg_applied/A03_lambert_rlvr_engine/BENCHMARK_SHOWCASE.md) · [Paper / 论文](../atg_applied/A03_lambert_rlvr_engine/paper/paper.pdf) · [Table 6 · math-native](../atg_applied/A03_lambert_rlvr_engine/paper/paper.tex#L723-L764) · [a03_certificate.json](../atg_applied/A03_lambert_rlvr_engine/evidence/a03_certificate.json) → `tables.bootstrap`

![Benchmark Chart](../atg_applied/A03_lambert_rlvr_engine/docs/benchmark_chart.svg)

Native math replay with replacement. Pass is a percentage; checks are means per request. Ranked and LLR-all tie. The Bellman example below solves a separate small search problem.<br>
原生数学评分有放回回放。通过率以百分比计，检查次数按请求取均值。完整排序与 LLR-all 持平。下方 Bellman 示例单独求解小规模搜索问题。

| Policy / 策略 | Pass (%) ↑ / 通过率 (%) ↑ | Checks/request ↓ / 次/请求 ↓ |
| --- | --- | --- |
| BoN-1 | 29.74 | 16.00 |
| Ranked | 33.47 | 16.00 |
| Prefix-8 | 32.41 | 8.00 |
| LLR-early | 32.48 | 11.40 |

> **Limit / 边界**<br>
> Use when the verifier score has been calibrated. Early stopping trails full ranking here; the native code syntax proxy cannot distinguish mixed pools. Replay is not an online training gain.<br>
> 适合验证分数已校准的场景。这里提前停止的通过率低于完整排序；原生代码语法代理无法区分混合候选池。回放结果不能当作在线训练收益。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/lambert_rlvr-0.3.0-py3-none-any.whl
```

Inspect exact serial failure risk and the size of the action map.<br>
查看串行搜索的精确失败风险与动作表大小。

```python
from lambert_rlvr import Rates, bellman

rates = Rates(p=0.9, e=0.15, q=0.1)
risk, actions = bellman(6, rates)
print(float(risk), len(actions))
```

<a id="a04"></a>

### A04 · geom_stabilizer v0.3.0

#### Tier 1 · Measured gain on the stated task / 指定任务上的实测收益

**Targets / 对标现有工具**<br>
Standard Transformer QK-Norm and fixed attention clipping.<br>
标准 Transformer 的 QK-Norm 和固定阈值注意力裁剪。

**What Changed / 具体改了什么**<br>
Learn how much to limit the strength of attention scores so that one token is less likely to take most of the weight.<br>
让模型学习该把注意力分数的放大幅度限制到什么程度，减少单个词元拿走大部分权重的情况。

**Measured results / 实测结果**<br>
Under high gain, one token took over half the weight in 990 of 55,296 rows with the guard, down from 21,096 with QK-Norm.<br>
高增益压力测试共 55,296 行。单个词元占权重过半的行数从 QK-Norm 的 21,096 行降至 990 行。

**Honest Gap / 当前短板与边界**<br>
Prediction quality fell under stress (perplexity 25.6828 to 26.9718), and unguarded QK-Norm still won on ordinary data.<br>
压力下预测变差（困惑度从 25.6828 升至 26.9718），常规数据上也未超过原版 QK-Norm。

[Full guide / 完整指南](../atg_applied/A04_geom_stabilizer_engine/BENCHMARK_SHOWCASE.md) · [Paper / 论文](../atg_applied/A04_geom_stabilizer_engine/paper/paper.pdf) · [Tables 2–3 · N = 2048](../atg_applied/A04_geom_stabilizer_engine/paper/paper.tex#L489-L571) · [a04_certificate.json](../atg_applied/A04_geom_stabilizer_engine/evidence/a04_certificate.json) → `rows.context / stress`

![Benchmark Chart](../atg_applied/A04_geom_stabilizer_engine/docs/benchmark_chart.svg)

Mean test perplexity at 2,048 bytes, three seeds. “Any” counts rows with a weight above one half. Ordinary and stress splits use different data; compare only within a split.<br>
上下文为 2,048 字节，测试困惑度取三个种子的均值。Any 统计存在单项权重过半的行数。常规和压力组数据不同，只在组内比较。

| Split / 分组 | Method / 方法 | Test PPL ↓ / 测试困惑度 ↓ | Any / rows / 过半行数 / 总行数 |
| --- | --- | --- | --- |
| Ordinary · 常规 | QK | 23.3636 | 0 / 27,648 |
| Ordinary · 常规 | Fixed | 23.6273 | 0 / 27,648 |
| Ordinary · 常规 | Learned | 23.3749 | 0 / 27,648 |
| Stress · 压力 | QK-8 | 25.6828 | 21,096 / 55,296 |
| Stress · 压力 | Learned-8 | 26.9718 | 990 / 55,296 |

> **Limit / 边界**<br>
> Use with both prediction and concentration metrics. At high initial gain the guard reduces majority rows from 21,096 to 990 but raises perplexity. On ordinary data it trails unguarded QK-Norm.<br>
> 应同时观察预测质量和注意力集中度。初始增益高时，保护机制把过半权重行数从 21,096 降到 990，却提高了困惑度；在常规数据上也没有超过无保护的 QK-Norm。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/geom_stabilizer-0.3.0-py3-none-any.whl
```

Read the peak weight on the last query of a causal attention head.<br>
读取因果注意力头最后一个查询的最大权重。

```python
import torch
from geom_stabilizer import LearnedSafeQKNormGuard

torch.manual_seed(7)
guard = LearnedSafeQKNormGuard(num_heads=2)
x = torch.randn(1, 2, 16, 8)
y, weights = guard(x, x, x, is_causal=True, need_weights=True)
print(y.shape, weights[0, 0, -1].max().item())
```

<a id="a05"></a>

### A05 · skip_cayley_ssm v0.3.0

#### Tier 2 · Conditional Prototype / 特定条件见效的研究原型

**Targets / 对标现有工具**<br>
A fixed-size KV cache versus recurrent state-space memory.<br>
固定容量的键值缓存与递归状态空间记忆。

**What Changed / 具体改了什么**<br>
Keep selected key and value pairs intact. Skip those writes in the recurrent memory, which summarizes the rest within the same byte budget.<br>
选中的键值对原样保留，不再写入递归状态；其余内容压缩进状态，总字节预算不变。

**Measured results / 实测结果**<br>
With full-precision values on a finite test alphabet, hybrid H8 reduced mean squared error from 0.4583 for KV13 to 0.3181.<br>
在取值有限的全精度测试中，混合方案 H8 将均方误差从纯缓存 KV13 的 0.4583 降到 0.3181。

**Honest Gap / 当前短板与边界**<br>
When lossless indexing fit more entries, pure KV won (0.20833 vs 0.21762 for PH11); continuous values remain untested here.<br>
无损索引能存更多条目时，纯缓存反超（0.20833，混合 PH11 为 0.21762），结论不能直接用于连续取值。

[Full guide / 完整指南](../atg_applied/A05_skip_cayley_ssm_engine/README.md) · [Paper / 论文](../atg_applied/A05_skip_cayley_ssm_engine/paper/paper.pdf) · [Prefix budget / simplex · N=24, D=0](../atg_applied/A05_skip_cayley_ssm_engine/paper/paper.tex#L846-L929) · [a05_certificate.json](../atg_applied/A05_skip_cayley_ssm_engine/evidence/a05_certificate.json) → `analysis.storage.simplex/24/0/early`

![Benchmark Chart](../atg_applied/A05_skip_cayley_ssm_engine/docs/benchmark_chart.svg)

Prefix retention, 24 writes, no distractors, 1,288 persistent bytes maximum. H denotes a hybrid and K pure KV; suffixes count slots. The indexed store can reconstruct each of the eight possible values.<br>
保留前缀，写入 24 次，无干扰项，常驻上限 1,288 字节。H 为混合方案，K 为纯 KV，数字表示槽数。索引可无损还原八种可能取值。

| Store / 存储 | Prefix arm / 前缀方案 | Vector MSE ↓ / 向量均方误差 ↓ |
| --- | --- | --- |
| FP32 | KV13 | 0.4583 |
| FP32 | H4 | 0.3420 |
| FP32 | H8 | 0.3181 |
| Indexed · 索引 | PK19 | 0.20833 |
| Indexed · 索引 | PH5 | 0.31118 |
| Indexed · 索引 | PH11 | 0.21762 |

> **Limit / 边界**<br>
> Use this comparison for a discrete simplex alphabet only. Once a lossless index fits more values, pure KV beats the hybrid. Do not extrapolate to continuous values, learned bindings or arbitrary delays.<br>
> 该比较仅适用于离散单纯形取值。无损索引使缓存能容纳更多值后，纯 KV 超过混合方案。不能外推到连续值、学习得到的绑定或任意延迟。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl
```

Run one sequence and inspect the recurrent state carried to the next chunk.<br>
处理一个序列，查看传给下一段的递归状态。

```python
import torch
from skip_cayley_ssm import SkipCayleyHybridBlock

torch.manual_seed(7)
layer = SkipCayleyHybridBlock(d_model=16, num_heads=2, cache_size=4)
y, state = layer(torch.randn(1, 12, 16), return_state=True)
print(y.shape, state.memory.shape)
```

<a id="a06"></a>

### A06 · tri_quant v0.2.1

#### Tier 3 · Failure diagnostics / 失效诊断

**Targets / 对标现有工具**<br>
Round-to-nearest (RTN) weight quantization in a Transformer decoder.<br>
Transformer 解码器的权重就近舍入量化（RTN）。

**What Changed / 具体改了什么**<br>
Balance three linked weight matrices before rounding. Swap one pair of projections at a time to locate the source of prediction failures.<br>
舍入前先平衡三个相连的权重矩阵。每次只替换一对投影，查出哪一处使预测失效。

**Measured results / 实测结果**<br>
Perplexity was 18.16 with RTN and 18.11 after swapping queries and keys. Swapping only values and outputs sent it to 5528.22.<br>
直接舍入时困惑度为 18.16；只换查询和键投影为 18.11，只换值和输出投影则飙升至 5528.22。

**Honest Gap / 当前短板与边界**<br>
Preserving the product before rounding did not protect the decoder; this CPU diagnostic does not measure kernel speed.<br>
舍入前保持矩阵乘积不变仍可能破坏解码，这项 CPU 诊断没有测量内核速度。

[Full guide / 完整指南](../atg_applied/A06_tri_quant_engine/BENCHMARK_SHOWCASE.md) · [Paper / 论文](../atg_applied/A06_tri_quant_engine/paper/paper.pdf) · [Table 12 · confirm / joint](../atg_applied/A06_tri_quant_engine/paper/paper.tex#L901-L920) · [a06_certificate.json](../atg_applied/A06_tri_quant_engine/evidence/a06_certificate.json) → `observations.interventions.confirm`

![Benchmark Chart](../atg_applied/A06_tri_quant_engine/docs/benchmark_chart.svg)

Qwen2.5-0.5B on twelve WikiText-2 confirmation articles, MXFP4. RTN means direct rounding. Each partial intervention starts from RTN and substitutes the named part of the joint policy. The two panels use different scales.<br>
在十二篇 WikiText-2 确认文章上评估 Qwen2.5-0.5B 的 MXFP4 量化。RTN 为直接舍入。各局部干预从 RTN 出发，仅替换联合方案的指定部分。两图刻度不同。

| Intervention / 干预 | Policy / 方案 | PPL ↓ / 困惑度 ↓ |
| --- | --- | --- |
| RTN | Direct · 直接 | 18.16 |
| Q/K | Joint · 联合 | 18.11 |
| MLP | Joint · 联合 | 18.42 |
| Attention · 注意力 | Joint · 联合 | 4395.83 |
| V/O | Joint · 联合 | 5528.22 |
| All · 全部 | Joint · 联合 | 6482.26 |

> **Limit / 边界**<br>
> Use block swaps to localize failures. The value/output swap alone raises perplexity to 5528.22. Linear product preservation gives no decoder guarantee; these are dense CPU simulations, not kernel timings.<br>
> 用分块替换定位故障。仅替换值与输出投影就使困惑度升至 5528.22。保持线性乘积并不能保证解码质量；这是稠密 CPU 模拟，未测内核速度。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tri_quant-0.2.1-py3-none-any.whl
```

Check the linear Q Kᵀ V identity before rounding. This is not a softmax test.<br>
舍入前检查线性 Q Kᵀ V 恒等式。此例不涉及 softmax。

```python
import numpy as np
from tri_quant import balance_qkv

q = np.diag([1., 2., 4., 8.])
k = v = np.eye(4)
a, b, c = balance_qkv(q, k, v).factors
print(np.allclose(a @ b @ c, q @ k.T @ v))
```

<a id="a07"></a>

### A07 · dyadic_muon v0.3.0

#### Tier 2 · Conditional Prototype / 特定条件见效的研究原型

**Targets / 对标现有工具**<br>
Muon with full-precision momentum or a low-cost update (Cheap).<br>
使用全精度动量的 Muon，以及简化更新方案 Cheap。

**What Changed / 具体改了什么**<br>
Simulate storing the running update in fewer bits. Compare a cheap correction with a fuller one that checks how many independent directions remain.<br>
模拟用更少的位数保存累积更新，比较简化修正和会检查剩余独立方向数量的完整修正。

**Measured results / 实测结果**<br>
On Alice, Full lowered prediction loss from 2.2612 to 2.2478 nats vs Cheap. On Austen it raised loss from 2.2390 to 2.2467.<br>
与 Cheap 相比，Full 在 Alice 上把预测损失从 2.2612 降至 2.2478 纳特，在 Austen 上却从 2.2390 升至 2.2467 纳特。

**Honest Gap / 当前短板与边界**<br>
Both paired intervals include zero, so the CPU simulation shows neither a reliable win nor a hardware speedup.<br>
两组配对差值区间都包含零，CPU 模拟未证实稳定优势或硬件提速。

[Full guide / 完整指南](../atg_applied/A07_dyadic_muon_engine/BENCHMARK_SHOWCASE.md) · [Paper / 论文](../atg_applied/A07_dyadic_muon_engine/paper/paper.pdf) · [Held-out Alice / Austen · test](../atg_applied/A07_dyadic_muon_engine/paper/paper.tex#L1376-L1466) · [a07_certificate.json](../atg_applied/A07_dyadic_muon_engine/evidence/a07_certificate.json) → `tables.Alice / Austen`

![Benchmark Chart](../atg_applied/A07_dyadic_muon_engine/docs/benchmark_chart.svg)

Held-out cross-entropy at 144 steps, five paired seeds per text. Austen also uses a larger model. Compare methods within each task; the difference between tasks cannot be attributed to text alone.<br>
第 144 步的留出集交叉熵，每项任务五个配对种子。Austen 还使用了更大的模型。仅在各任务内比较方法，跨任务差异不能只归因于文本。

| Method / 方法 | Alice (nats) ↓ / Alice（纳特）↓ | Austen (nats) ↓ / Austen（纳特）↓ |
| --- | --- | --- |
| FP32 | 2.2442 | 2.2176 |
| BSR | 2.2448 | 2.2085 |
| Cheap | 2.2612 | 2.2390 |
| NoRank | 2.2522 | 2.2486 |
| Full | 2.2478 | 2.2467 |

> **Limit / 边界**<br>
> Use for CPU simulation, not hardware speed claims. Full beats Cheap in mean on Alice but loses on Austen; the paired intervals for this comparison include zero on both texts. BSR beats Full on Austen.<br>
> 用于 CPU 模拟，不能据此声称硬件提速。Full 的均值在 Alice 上优于 Cheap，在 Austen 上落后；两组配对区间均包含零。Austen 上 BSR 也优于 Full。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/dyadic_muon-0.3.0-py3-none-any.whl
```

Take a BF16 simulation step and read packed and decoded byte counts.<br>
执行一步 BF16 模拟，查看打包与解码字节数。

```python
import torch
from dyadic_muon import DyadicMuon

torch.manual_seed(7)
w = torch.nn.Parameter(torch.eye(16))
opt = DyadicMuon([w], fmt="BF16")
w.grad = torch.randn_like(w)
opt.step()
print(opt.memory())
```

<a id="a08"></a>

### A08 · tt_shampoo v0.3.3

#### Tier 3 · Failure diagnostics / 失效诊断

**Targets / 对标现有工具**<br>
Shampoo, an optimizer that rescales updates using past gradients.<br>
用历史梯度调整更新幅度的 Shampoo 优化器。

**What Changed / 具体改了什么**<br>
Break the scaling calculation into smaller factors. Compare factors estimated from recent gradients with factors supplied from the known test problem.<br>
把缩放计算拆成多个小因子，对比从近期梯度估出的因子和由测试问题直接给出的因子。

**Measured results / 实测结果**<br>
With supplied factors the solver reached the target in 30 of 40 trials. With fitted factors it reached it in 0 of 40, even after rescaling the step.<br>
给定因子时，40 次试验有 30 次达标；自行拟合时为 0 次，即使调整步长也没有达标。

**Honest Gap / 当前短板与边界**<br>
The reference depends on information the fitted method failed to recover, so this is not a demonstrated training improvement.<br>
参考方案依赖拟合方法未能恢复的信息，尚无神经网络训练收益证据。

[Full guide / 完整指南](../atg_applied/A08_tt_shampoo_engine/BENCHMARK_SHOWCASE.md) · [Paper / 论文](../atg_applied/A08_tt_shampoo_engine/paper/paper.pdf) · [Terminal selection · matched grid](../atg_applied/A08_tt_shampoo_engine/paper/paper.tex#L1147-L1197) · [certificate.json](../atg_applied/A08_tt_shampoo_engine/evidence/certificate.json) → `tables.sensitivity`

![Benchmark Chart](../atg_applied/A08_tt_shampoo_engine/docs/benchmark_chart.svg)

Dimension-matched sensitivity grid, terminal-loss selection, four quadratics and 40 starts per arm. Hits reach relative loss ≤ 10⁻⁶ within 100 steps. Final is the mean final/initial loss among completions. RMS adds momentum and normalization.<br>
按维数匹配的敏感性网格，以终点损失选参，四个二次问题，每组 40 个起点。命中指 100 步内相对损失达到 10⁻⁶ 或更低。终值为完成运行的终点与初始损失之比的均值。RMS 加入动量和归一化。

| Method / 方法 | Hits / 40 ↑ / 命中数 / 40 ↑ | Mean final ratio ↓ / 平均终值比 ↓ |
| --- | --- | --- |
| Known | 30 | 0.000101 |
| KnownRMS | 30 | 0.000163 |
| Fit | 0 | 0.555 |
| FitRMS | 0 | 0.112 |

> **Limit / 边界**<br>
> Use supplied factors as a diagnostic reference only. Neither fitted arm shown reaches the target. These controlled quadratics do not establish an advantage in neural network training.<br>
> 给定因子只用于诊断参照。图中两种拟合方案均未达到目标。这组受控二次问题不能证明神经网络训练受益。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tt_shampoo-0.3.3-py3-none-any.whl
```

Refresh a two-term preconditioner on toy gradients. For this CPU smoke test use NumPy 2.6.0; the local NumPy 2.2.6 / SciPy 1.15.3 environment raised a matrix-multiply overflow.<br>
用示例梯度刷新双项预处理器。此 CPU 示例在 NumPy 2.6.0 上通过；本机使用 NumPy 2.2.6 / SciPy 1.15.3 时矩阵乘法报溢出。

```python
import torch
from tt_shampoo import TTShampoo

torch.manual_seed(7)
w = torch.nn.Parameter(torch.eye(8))
opt = TTShampoo([w], bond=2, window=4, refresh=4)
for _ in range(8):
    w.grad = torch.randn_like(w)
    opt.step()
print(w.detach().norm().item())
```

<a id="a09"></a>

### A09 · ultrametric_router v0.4.0

#### Tier 3 · Failure diagnostics / 失效诊断

**Targets / 对标现有工具**<br>
Fixed-budget attention and flat mixture-of-experts routing.<br>
固定读取预算的注意力和扁平混合专家路由（MoE）。

**What Changed / 具体改了什么**<br>
Let each query choose which earlier tokens to read. Separately, feed expert loads back into a tree router to try to distribute work more evenly.<br>
让每次查询自行选择要读的历史词元。另在树形路由中反馈各专家的负载，检验能否分配得更均匀。

**Measured results / 实测结果**<br>
At 64 reads the fixed rule had lower mean squared error than per-query selection (0.00419 vs 0.00515). Three feedback steps increased load variation by 0.07688 vs one.<br>
同样读取 64 次，固定规则的均方误差低于逐查询选择（0.00419 对 0.00515）。反馈从一步增至三步，负载变异系数反而增加 0.07688。

**Honest Gap / 当前短板与边界**<br>
The sparse paths did not justify their CPU cost, and extra feedback made the imbalance worse.<br>
减少读取未抵消额外 CPU 开销，增加反馈还加剧了负载不均。

[Full guide / 完整指南](../atg_applied/A09_ultrametric_router_engine/BENCHMARK_SHOWCASE.md) · [Paper / 论文](../atg_applied/A09_ultrametric_router_engine/paper/paper.pdf) · [Study A quality / B intervals](../atg_applied/A09_ultrametric_router_engine/paper/paper.tex#L1753-L1785) · [B · ΔCV](../atg_applied/A09_ultrametric_router_engine/paper/paper.tex#L2072-L2095) · [a09_certificate.json](../atg_applied/A09_ultrametric_router_engine/evidence/a09_certificate.json) → `results.decision.A / B`

![Benchmark Chart](../atg_applied/A09_ultrametric_router_engine/docs/benchmark_chart.svg)

Study A: strict attention at 256 frozen rows, layer 1, 64 reads. Study B: paired mean differences in the coefficient of variation (CV) over 20 seeds, first policy minus second. Positive means worse balance. The studies have different units.<br>
研究 A：冻结 256 行，在第 1 层严格读取 64 行。研究 B：20 个种子的负载变异系数（CV）配对均差，前者减后者。正数表示更不均衡。两项研究量纲不同。

| Study / 研究 | Policy or contrast / 方案或对照 | Metric ↓ / 指标 ↓ | Estimate / 估计值 | 95% CI / 95% 区间 |
| --- | --- | --- | --- | --- |
| A | Fixed · 固定 | MSE | 0.00419 | — |
| A | Trace · 轨迹 | MSE | 0.00485 | — |
| A | Query · 逐查询 | MSE | 0.00515 | — |
| B | One − flat | ΔCV | +0.00654 | [-0.01051, 0.02359] |
| B | Three − flat | ΔCV | +0.08343 | [0.06171, 0.10514] |
| B | Three − one | ΔCV | +0.07688 | [0.05104, 0.10273] |

> **Limit / 边界**<br>
> Use for offline comparisons. No sparse path earned its CPU cost. In Study B the three-step MoE controller worsens load CV by +0.07688 versus one step (95% paired interval 0.05104 to 0.10273).<br>
> 适合离线比较。所有稀疏路径都未抵消 CPU 成本。研究 B 中，三步 MoE 控制器相对一步使负载变异系数恶化 +0.07688（95% 配对区间 0.05104 至 0.10273）。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/ultrametric_router-0.4.0-py3-none-any.whl
```

Count hard top-k assignments per expert; the counts need not be equal.<br>
统计每位专家实际收到的 top-k 分派次数；结果未必均等。

```python
import torch
from ultrametric_router import UltrametricMoERouter

torch.manual_seed(7)
router = UltrametricMoERouter(dim=16, num_experts=8, top_k=2)
ids, weights = router(torch.randn(32, 16))
print(torch.bincount(ids.flatten(), minlength=8))
```

<a id="a10"></a>

### A10 · arb_tensor_engine v0.3.0

#### Tier 3 · Failure diagnostics / 失效诊断

**Targets / 对标现有工具**<br>
Order-book backtests that assume every leg of a hedge fills immediately.<br>
假定对冲各笔订单都能立即成交的订单簿回测。

**What Changed / 具体改了什么**<br>
Replay partial fills and delayed exits. Compare a joint reserve rule with one based on observed fills when one side remains open.<br>
回放部分成交和延迟退出，检查单边未成交时，联合预留规则和按经验预留的规则各剩多少现金。

**Measured results / 实测结果**<br>
In the base simulation, final cash was 22.19585 for the joint rule and 22.59440 for the empirical rule. Capped, delayed exits pushed both below zero (−11.654 and −7.385).<br>
基础模拟中，联合规则和经验规则的期末现金分别为 22.19585 和 22.59440；限量且延迟退出时，两者均转负（−11.654 和 −7.385）。

**Honest Gap / 当前短板与边界**<br>
These are synthetic cash balances, not market returns; the engine has no live exchange connection.<br>
这里只报告模拟现金余额，不代表市场收益，也没有接入实盘交易所。

[Full guide / 完整指南](../atg_applied/A10_arb_tensor_engine/README.md) · [Paper / 论文](../atg_applied/A10_arb_tensor_engine/paper/paper.pdf) · [Original suffix / capped burst](../atg_applied/A10_arb_tensor_engine/paper/paper.tex#L1004-L1034) · [Capped burst](../atg_applied/A10_arb_tensor_engine/paper/paper.tex#L1126-L1166) · [a10_certificate.json](../atg_applied/A10_arb_tensor_engine/evidence/a10_certificate.json) → `results.scenarios`

![Benchmark Chart](../atg_applied/A10_arb_tensor_engine/docs/benchmark_chart.svg)

Total cash in model units. Compare the joint allowance rule with a prefix-trained empirical rule on the original 1,024-episode suffix. The burst stress uses a different generator, finite reverse depth and a delayed exit; compare within rows.<br>
按模型单位汇总现金。在原始 1,024 个后缀情景中，对比联合预留规则和用前缀训练的经验规则。突发压力组更换了生成器，并限制反向深度、延迟退出；仅在行内比较。

| Scenario / 情景 | Joint cash ↑ / 联合现金 ↑ | Empirical cash ↑ / 经验现金 ↑ |
| --- | --- | --- |
| Base · 基础 | 22.19585 | 22.59440 |
| Instant · 即时 | 29.93835 | 28.89185 |
| Capped burst · 突发封顶 | -11.654 | -7.385 |

> **Limit / 边界**<br>
> Use only for synthetic scenario analysis. Instant delivery reverses the original ranking; under capped delayed exits both rules lose money. There is no live exchange adapter and these totals are not market returns.<br>
> 仅适用于合成情景分析。即时交割逆转原排序；延迟退出且剩余损失封顶时，两种规则都亏损。没有实盘交易所适配器，现金合计不代表市场收益。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl
```

Send a limit order to a local book. Inspect the partial fill and remaining asks.<br>
向本地订单簿提交限价单，查看部分成交与剩余卖盘。

```python
from arb_tensor_engine import Book

book = Book(bids=[(99, 4)], asks=[(101, 2), (102, 3)])
fill = book.hit(1, 4, limit=101)
print(fill.quantity, fill.cash, book.levels(1))
```

## Install from a checkout

**从本地安装。** 全套需要 Python 3.11+。在仓库根目录的虚拟环境中选择一种方式；使用 `--local --check` 仅校验 SHA-256。

Run from the repository root. Choose **one** installation command.

```bash
pip install wheels/*.whl
```

Alternatively, [install_all.sh](install_all.sh) checks every local SHA-256 before invoking pip. It works from any directory; set `PYTHON` to select the interpreter.

```bash
./wheels/install_all.sh --local --check  # check files only
./wheels/install_all.sh --local          # check, then install
```

## Locked wheels / 锁定安装包

| Paper | Package | Version | What it solves | SHA-256 |
| --- | --- | --- | --- | --- |
| F01 | [`bw_precond`](bw_precond-3.10.0-py3-none-any.whl) | 3.10.0 | Calibrate dual preconditioners and measure grouped FP4 rounding error. | `733c7f8167c0c966c98d179766a0a7fc26f96e7f2628af4b1c06e4a185cd29dc` |
| A01 | [`kv_geom_cache`](kv_geom_cache-0.4.0-py3-none-any.whl) | 0.4.0 | Compress attention keys and values under a cache budget. | `886f60c971427eb17083f151183ab34662fc2a0b03821093219b66daeb829e0d` |
| A02 | [`cheby_muon`](cheby_muon-0.4.0-py3-none-any.whl) | 0.4.0 | Filter noisy matrix updates with Chebyshev polynomials. | `48e883a96099d1940567060dd7c28ccd0e5e719729d4f6bba15681cfc37e40d8` |
| A03 | [`lambert_rlvr`](lambert_rlvr-0.3.0-py3-none-any.whl) | 0.3.0 | Allocate a finite verification budget and monitor collapse. | `bcd425a462e936f9ba4b853dd4dd4eec0208162600a9cfd057a8a5bf1f66461f` |
| A04 | [`geom_stabilizer`](geom_stabilizer-0.3.0-py3-none-any.whl) | 0.3.0 | Guard attention gains and damp unstable polar updates. | `df3b9378ad684fed8bc99fc2d54091271c4e1bfadab3f361b5f1714d9f67e6eb` |
| A05 | [`skip_cayley_ssm`](skip_cayley_ssm-0.3.0-py3-none-any.whl) | 0.3.0 | Route tokens between recurrent memory and an exact cache. | `eb5a91e5ed1d9f4218576d095c0777d0a5782893a4d98816885d3617547c69a1` |
| A06 | [`tri_quant`](tri_quant-0.2.1-py3-none-any.whl) | 0.2.1 | Balance three-factor projections and test low-bit rounding. | `0f6319beff31fb8fde4069bdb1129d29960f1e792801f71152430fa392fe138b` |
| A07 | [`dyadic_muon`](dyadic_muon-0.3.0-py3-none-any.whl) | 0.3.0 | Compare low-precision matrix stores and polar repair. | `960263e90741c3bcf6a56430bb7d9e149a3b53029eafab86b245efd2b65c6689` |
| A08 | [`tt_shampoo`](tt_shampoo-0.3.3-py3-none-any.whl) | 0.3.3 | Precondition with tensor trains and diagnose curvature error. | `88b30145f6110315ed8dd7cf18f10d2caf2a54a3081a3a134e9a22c5590c2f9f` |
| A09 | [`ultrametric_router`](ultrametric_router-0.4.0-py3-none-any.whl) | 0.4.0 | Budget prefix reads and balance hierarchical expert routing. | `f89fadba1d034a74443b794e4f98849918ced4fe0f5536eb3162f54518c7bfe1` |
| A10 | [`arb_tensor_engine`](arb_tensor_engine-0.3.0-py3-none-any.whl) | 0.3.0 | Replay finite-state hedge placement and partial fills offline. | `79b2fd3bdf1384317f6dc37556c241c6a83f31a14adbd6c75925b1a50bd91203` |
| N02 | [`geo_minimax_opt`](geo_minimax_opt-0.2.14-py3-none-any.whl) | 0.2.14 | Compare CPU optimizers, certify spectral descent, and identify the rounding threshold in each direction (813/813 pytest cases passed). | `8b4e2bb76e9f98e24fa13637d83d925dfb0657d465c38cb8970b9a7a90206b97` |
| N03 | [`varstep_geo_opt`](varstep_geo_opt-0.2.17-py3-none-any.whl) | 0.2.17 | Hold the spectral metric fixed within each He–Jiang or NACC epoch (4,565/4,565 pytest cases passed). `audit` checks schema, coverage, and aggregate counts; `replay_c.py` checks trajectories. | `3773891f938ba0f80a312f46599bb3ba225ff4672e623eab68e9d1f84dbf9a9f` |
| N04 | [`lattice_opt`](lattice_opt-0.2.9-py3-none-any.whl) | 0.2.9 | Test when block rounding hides an update or changes the shared scale. Compare error feedback and Walsh rotation (1,479/1,479 pytest cases passed). | `7963a444f805cd59da21a0f590ec952dde78e722a79b4230184a1dd6e05e514a` |
| N05 | [`reff_geo_opt`](reff_geo_opt-0.2.11-py3-none-any.whl) | 0.2.11 | Use stable rank to decide whether to skip a polar step without computing an SVD. Test streaming damped Bures–Wasserstein whitening (3,352/3,352 pytest cases passed). | `d99f71e57ac589f5434feacb7806561e46c77c24742f42bff0ffc399f197a574` |

## Nonconvex d ≥ 7 CPU Reference Engines (`N02–N05`) / 非凸优化系列 CPU 参考引擎

<a id="n02"></a>

### N02 · geo_minimax_opt v0.2.14

The binary64 CPU implementations of `EuclideanGD`, `AdamWRef`, `PolarMuon`, `BWPrecondGD`, and `LowPrecisionAdapter` use transactional updates. Exact rational replay is available within `size <= 32, t <= 64`. On the WikiText-2 byte model (120 updates, 3 paired seeds), held-out negative log-likelihood (FP32 / BF16; lower is better) was `2.5315` / `2.5312` for `AdamW`, `2.5748` / `2.5777` for `PolarMuon (NS6+EMA)`, and `2.6695` / `2.6869` for `SGD-M`. Checks: `813/813` pytest cases passed; 3/3 Codex reviews.

```python
import numpy as np
from geo_minimax_opt import PolarMuon, audit
w = np.eye(4)
opt = PolarMuon(lr=0.05)
print(audit(w))
```

<a id="n03"></a>

### N03 · varstep_geo_opt v0.2.17

`EpochSpectralHJ` and `EpochSpectralNACC` hold the spectral metric fixed within each epoch. Under the assumptions in Paper C, the He–Jiang schedule retains its log-free $O(\varepsilon^{-7/4})$ bound. The NACC bound has additional conditions on when the metric may change. Mean SVD counts fell from `80.0` (`PolarMuon`) to `16.2` (`Frozen HJ rel.`) on factorization and `16.1` on Rosenbrock. CPU time did not consistently fall. On digits, full-batch accuracy was `0.943` versus `0.960` for `PolarMuon`. Checks: `4,565/4,565` pytest cases passed; `258/258` evaluation rows matched. Across 5 consecutive 3× Codex rounds, reviewers reported `0` Critical and `0` Major findings. `varstep-geo-opt audit` checks schema, coverage, and aggregate work counts. Use `code/replay_c.py` to check trajectories.

```python
import numpy as np
from varstep_geo_opt import EpochSpectralHJ
x0 = np.full((2, 3), 0.4)
out = EpochSpectralHJ(L=6, rho=6, eps=1e-6).minimize(lambda x: x - 2*np.sin(x), x0, budget=200)
print(out.status, out.evaluations, out.solves)
```

<a id="n04"></a>

### N04 · lattice_opt v0.2.9

`LatticeSGD`, `LatticeAdamW`, and `LatticePolarMuon` simulate updates on BF16, FP8 E4M3FN, MXFP4, and local NVFP4 grids. The diagnostics identify exact dead zones and scale cliffs and test error feedback (`EF32`/`EF16`) and Walsh-Hadamard rotation. On the WikiText-2 byte model, NVFP4 round-to-nearest (RTN) diverged without error feedback. With feedback, NLL fell from `352.6` to `2.426` (PPL `11.32`). For MXFP4 RTN, `R-EF` reduced NLL from `2.550` to `2.430`. Neither 4-bit polar variant matched FP32 Polar (`2.390` NLL). Checks: `1,479/1,479` pytest cases passed; 3/3 Codex reviews.

```python
import numpy as np
from lattice_opt import LatticeSGD
w = np.r_[6., np.zeros(31)]
opt = LatticeSGD([w], lr=0.125, fmt="mxfp4", mode="ef")
for _ in range(3):
    opt.step([-np.eye(32)[1]])
print(w[1])  # 0.5
```

<a id="n05"></a>

### N05 · reff_geo_opt v0.2.11

`SpectralGate` and `ReffRoutedOptimizer` use two-sided stable-rank bounds to decide whether to skip a polar step without computing an SVD. In near-rank-1 and near-flat tests, the gate skipped `100%` of polar calls (`0` misses versus `4` for point power estimates). In the stress test, `FrozenBW` failed in `3/3` runs and `StreamingDampedBW` in `0/3`. The streaming method uses damped Bures–Wasserstein whitening with a scale-independent condition bound. On the WikiText-2 byte model, CPU training with the Python/NumPy power-iteration gate was slower: `59.2 ms/step` for Routed versus `14.9 ms/step` for direct `Polar`. Step PPL was `14.053` for direct `Polar` and `14.735` for Routed. Checks: `3,352/3,352` pytest cases passed; 3/3 Codex reviews.

```python
import numpy as np
from reff_geo_opt import ReffRoutedOptimizer, audit
w = np.eye(4)
opt = ReffRoutedOptimizer([w], lr=0.01, tau=1.25)
opt.step([w.copy()])
print(opt.telemetry())
```

## Install from GitHub Releases / 从发布页安装

These commands target the v4.0.0 assets and require the release to be published. `./wheels/install_all.sh --release` sends all fifteen URLs with SHA-256 fragments to pip. Use `--release --check` to print the pinned URLs without downloading them.

To install just one package, copy its line:

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/bw_precond-3.10.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/kv_geom_cache-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/cheby_muon-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/lambert_rlvr-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/geom_stabilizer-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tri_quant-0.2.1-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/dyadic_muon-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tt_shampoo-0.3.3-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/ultrametric_router-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/geo_minimax_opt-0.2.14-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/varstep_geo_opt-0.2.17-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/lattice_opt-0.2.9-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/reff_geo_opt-0.2.11-py3-none-any.whl
```

## Verify the imports / 核对导入与版本

Each line imports one public entry point. These imports were tested using Python 3.13.5 with all fifteen wheels installed into an isolated target and dependencies supplied by the CPU environment.

```python
from bw_precond import BWLinear
from kv_geom_cache import KVGeomCache
from cheby_muon import ChebySoftPolarMuon
from lambert_rlvr import LambertBellmanScheduler
from geom_stabilizer import GeomAttentionGuard
from skip_cayley_ssm import SkipCayleyHybridBlock
from tri_quant import balance_qkv
from dyadic_muon import DyadicMuon
from tt_shampoo import TTShampoo
from ultrametric_router import UltrametricMoERouter
from arb_tensor_engine import Book
from geo_minimax_opt import PolarMuon
from varstep_geo_opt import EpochSpectralHJ
from lattice_opt import LatticeSGD
from reff_geo_opt import ReffRoutedOptimizer
```

Check installed versions against the table:

```python
from importlib.metadata import version

expected = {
  "bw_precond": "3.10.0",
  "kv_geom_cache": "0.4.0",
  "cheby_muon": "0.4.0",
  "lambert_rlvr": "0.3.0",
  "geom_stabilizer": "0.3.0",
  "skip_cayley_ssm": "0.3.0",
  "tri_quant": "0.2.1",
  "dyadic_muon": "0.3.0",
  "tt_shampoo": "0.3.3",
  "ultrametric_router": "0.4.0",
  "arb_tensor_engine": "0.3.0",
  "geo_minimax_opt": "0.2.14",
  "varstep_geo_opt": "0.2.17",
  "lattice_opt": "0.2.9",
  "reff_geo_opt": "0.2.11"
}
for name, wanted in expected.items():
    installed = version(name)
    if installed != wanted:
        raise RuntimeError(f"{name}: expected {wanted}, got {installed}")
    print(name, installed)
```

[Manuscripts, source packages and verification scopes](../README.md) · [MIT for code and engines](../LICENSE)
