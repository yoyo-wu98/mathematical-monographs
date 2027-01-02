# Mathematical Monographs & Arithmetic Tensor Geometry

**Shuang (Yoyo) Wu (吴双), Bank of China (中国银行)**  
[wushuang.nji@gmail.com](mailto:wushuang.nji@gmail.com) · [https://yoyo-wu98.github.io](https://yoyo-wu98.github.io)

**Release v4.0.0** contains 51 manuscripts (1,149 pages) in six collections. Each manuscript includes a signed PDF, LaTeX source, and verification scripts. **Nonconvex $d \ge 7$ & Adaptive Geometry** comprises 7 standalone papers (`N01–N07`) and a 19-page monograph (`M01`). See [`wheels/`](wheels/) for 15 CPU Python wheels and the native Apple Silicon MLX runtime `bw_mlx v0.3.0`.

## Engineering tools and evidence / 工程工具与证据 (`wheels/`)

[Original CPU benchmark index / 原始 CPU 图表索引](wheels/engines_overview.svg)

**[Bilingual guides, evidence & runnable examples / 双语实测与可运行示例](wheels/README.md)** · [Wheel hashes / 安装包哈希](wheels/README.md#install-from-a-checkout)

Compare methods within one workload only. Test counts are archived pytest passes. The guide links below open the benchmark even where the original README is hash-pinned.<br>
请仅在同一任务内比较。测试数取自归档 pytest 通过记录。原说明受哈希保护时，指南链接直达独立评测页。

Use Python 3.11+ for the full set. Run `pip install wheels/*.whl` locally or [check hashes first](wheels/install_all.sh). Direct links target v4.0.0 assets once published.<br>
全套使用 Python 3.11+。发布前可先校验哈希并从本地安装，发布后可用下表中的下载链接。

### What the tiers mean / 分级说明

Tier 1 identifies a measured gain on a named task, not production readiness. Tier 2 depends on the workload. Tier 3 helps diagnose failures.<br>
一级在指定任务上有明确收益，不代表可直接上线；二级依赖测试条件；三级用于定位失效原因。

**M4 Pro GPU: end-to-end W4A4 quality after quantization and dequantization (QDQ, Track E; separate from CPU monograph Table 1)**<br>
M4 Pro GPU：W4A4 量化再反量化后的端到端质量（Track E，与 CPU 专著表 1 分开报告）

[Qwen2.5 · 3B + 0.5B](frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md) · [GPU SVG](frontier_papers/F01_bures_wasserstein_unified/bw_precond/docs/llm_3b_benchmark_chart.svg)

| Tier | Engine / 引擎 | Targets / 对标 | Guide & CPU chart / 指南与 CPU 图表 | Wheel |
| :--- | :--- | :--- | :--- | :--- |
| 1 | F01 · [`bw_precond`](frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md)<br>v3.10.0 · [Source](frontier_papers/F01_bures_wasserstein_unified/bw_precond/bw_precond/) | QuaRot and SmoothQuant for 4-bit weights and activations (W4A4); FlatQuant and SpinQuant for layer calibration.<br>QuaRot、SmoothQuant 的权重与激活 4 位量化（W4A4），以及 FlatQuant、SpinQuant 的逐层校准。 | [Guide / 指南](frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md) · [SVG](frontier_papers/F01_bures_wasserstein_unified/bw_precond/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/bw_precond-3.10.0-py3-none-any.whl) |
| 2 | A01 · [`kv_geom_cache`](atg_applied/A01_kv_geom_cache_engine/README.md)<br>v0.4.0 · [Source](atg_applied/A01_kv_geom_cache_engine/code/kv_geom_cache/) | KIVI4, a 4-bit key and value cache for attention.<br>KIVI4 注意力键值缓存的 4 位量化。 | [Guide / 指南](atg_applied/A01_kv_geom_cache_engine/README.md) · [SVG](atg_applied/A01_kv_geom_cache_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/kv_geom_cache-0.4.0-py3-none-any.whl) |
| 2 | A02 · [`cheby_muon`](atg_applied/A02_cheby_muon_engine/README.md)<br>v0.4.0 · [Source](atg_applied/A02_cheby_muon_engine/code/cheby_muon/) | Muon matrix updates, with AdamW as a training baseline.<br>Muon 的矩阵更新步骤，以 AdamW 作训练对照。 | [Guide / 指南](atg_applied/A02_cheby_muon_engine/README.md) · [SVG](atg_applied/A02_cheby_muon_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/cheby_muon-0.4.0-py3-none-any.whl) |
| 1 | A03 · [`lambert_rlvr`](atg_applied/A03_lambert_rlvr_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 · [Source](atg_applied/A03_lambert_rlvr_engine/code/snapshot/lambert_rlvr/) | Best-of-N selection with full RLVR verification of candidate answers.<br>Best-of-N 选答及 RLVR 对候选答案的逐一验证。 | [Guide / 指南](atg_applied/A03_lambert_rlvr_engine/BENCHMARK_SHOWCASE.md) · [SVG](atg_applied/A03_lambert_rlvr_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/lambert_rlvr-0.3.0-py3-none-any.whl) |
| 1 | A04 · [`geom_stabilizer`](atg_applied/A04_geom_stabilizer_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 · [Source](atg_applied/A04_geom_stabilizer_engine/code/geom_stabilizer/) | Standard Transformer QK-Norm and fixed attention clipping.<br>标准 Transformer 的 QK-Norm 和固定阈值注意力裁剪。 | [Guide / 指南](atg_applied/A04_geom_stabilizer_engine/BENCHMARK_SHOWCASE.md) · [SVG](atg_applied/A04_geom_stabilizer_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/geom_stabilizer-0.3.0-py3-none-any.whl) |
| 2 | A05 · [`skip_cayley_ssm`](atg_applied/A05_skip_cayley_ssm_engine/README.md)<br>v0.3.0 · [Source](atg_applied/A05_skip_cayley_ssm_engine/code/skip_cayley_ssm/) | A fixed-size KV cache versus recurrent state-space memory.<br>固定容量的键值缓存与递归状态空间记忆。 | [Guide / 指南](atg_applied/A05_skip_cayley_ssm_engine/README.md) · [SVG](atg_applied/A05_skip_cayley_ssm_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl) |
| 3 | A06 · [`tri_quant`](atg_applied/A06_tri_quant_engine/BENCHMARK_SHOWCASE.md)<br>v0.2.1 · [Source](atg_applied/A06_tri_quant_engine/tri_quant/) | Round-to-nearest (RTN) weight quantization in a Transformer decoder.<br>Transformer 解码器的权重就近舍入量化（RTN）。 | [Guide / 指南](atg_applied/A06_tri_quant_engine/BENCHMARK_SHOWCASE.md) · [SVG](atg_applied/A06_tri_quant_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tri_quant-0.2.1-py3-none-any.whl) |
| 2 | A07 · [`dyadic_muon`](atg_applied/A07_dyadic_muon_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 · [Source](atg_applied/A07_dyadic_muon_engine/dyadic_muon/) | Muon with full-precision momentum or a low-cost update (Cheap).<br>使用全精度动量的 Muon，以及简化更新方案 Cheap。 | [Guide / 指南](atg_applied/A07_dyadic_muon_engine/BENCHMARK_SHOWCASE.md) · [SVG](atg_applied/A07_dyadic_muon_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/dyadic_muon-0.3.0-py3-none-any.whl) |
| 3 | A08 · [`tt_shampoo`](atg_applied/A08_tt_shampoo_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.3 · [Source](atg_applied/A08_tt_shampoo_engine/tt_shampoo/) | Shampoo, an optimizer that rescales updates using past gradients.<br>用历史梯度调整更新幅度的 Shampoo 优化器。 | [Guide / 指南](atg_applied/A08_tt_shampoo_engine/BENCHMARK_SHOWCASE.md) · [SVG](atg_applied/A08_tt_shampoo_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/tt_shampoo-0.3.3-py3-none-any.whl) |
| 3 | A09 · [`ultrametric_router`](atg_applied/A09_ultrametric_router_engine/BENCHMARK_SHOWCASE.md)<br>v0.4.0 · [Source](atg_applied/A09_ultrametric_router_engine/ultrametric_router/) | Fixed-budget attention and flat mixture-of-experts routing.<br>固定读取预算的注意力和扁平混合专家路由（MoE）。 | [Guide / 指南](atg_applied/A09_ultrametric_router_engine/BENCHMARK_SHOWCASE.md) · [SVG](atg_applied/A09_ultrametric_router_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/ultrametric_router-0.4.0-py3-none-any.whl) |
| 3 | A10 · [`arb_tensor_engine`](atg_applied/A10_arb_tensor_engine/README.md)<br>v0.3.0 · [Source](atg_applied/A10_arb_tensor_engine/arb_tensor_engine/) | Order-book backtests that assume every leg of a hedge fills immediately.<br>假定对冲各笔订单都能立即成交的订单簿回测。 | [Guide / 指南](atg_applied/A10_arb_tensor_engine/README.md) · [SVG](atg_applied/A10_arb_tensor_engine/docs/benchmark_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl) |
| 2 | N02 · [`geo_minimax_opt`](nonconvex_d7/N02_noneuclidean_minimax/README.md)<br>v0.2.14 · [Source](nonconvex_d7/N02_noneuclidean_minimax/geo_minimax_opt/) | Compare FP32 and BF16 writes for Euclidean GD, AdamW, PolarMuon, and streaming or frozen BW. The byte-model test also reports SGD-M.<br>比较欧氏梯度下降、AdamW、PolarMuon 和流式或冻结 BW 在 FP32 与 BF16 下的写回结果。字节模型另列 SGD-M 对照。 | [Guide / 指南](nonconvex_d7/N02_noneuclidean_minimax/README.md) · [SVG](nonconvex_d7/N02_noneuclidean_minimax/benchmarks/geo_opt_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/geo_minimax_opt-0.2.14-py3-none-any.whl) |
| 2 | N03 · [`varstep_geo_opt`](nonconvex_d7/N03_varstep_polar_muon/README.md)<br>v0.2.17 · [Source](nonconvex_d7/N03_varstep_polar_muon/varstep_geo_opt/) | Compare PolarMuon, which recomputes the polar factor at each step, with variable-step He–Jiang and NACC, which hold the spectral metric fixed for each epoch.<br>PolarMuon 每步重算极因子；变步长 He–Jiang 和 NACC 在每个周期内固定谱度量。 | [Guide / 指南](nonconvex_d7/N03_varstep_polar_muon/README.md) · [SVG](nonconvex_d7/N03_varstep_polar_muon/benchmarks/varstep_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/varstep_geo_opt-0.2.17-py3-none-any.whl) |
| 2 | N04 · [`lattice_opt`](nonconvex_d7/N04_lattice_lowbit_opt/README.md)<br>v0.2.9 · [Source](nonconvex_d7/N04_lattice_lowbit_opt/lattice_opt/) | Test how rounding to nearest (RTN), stochastic rounding, error feedback, Walsh rotation, and polar updates affect stored weights on BF16/FP8/MXFP4/NVFP4 grids.<br>在 BF16/FP8/MXFP4/NVFP4 格点上，比较就近舍入、随机舍入、误差反馈、Walsh 旋转和极分解更新对权重写回的影响。 | [Guide / 指南](nonconvex_d7/N04_lattice_lowbit_opt/README.md) · [SVG](nonconvex_d7/N04_lattice_lowbit_opt/benchmarks/lattice_opt_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/lattice_opt-0.2.9-py3-none-any.whl) |
| 2 | N05 · [`reff_geo_opt`](nonconvex_d7/N05_reff_routed_opt/README.md)<br>v0.2.11 · [Source](nonconvex_d7/N05_reff_routed_opt/reff_geo_opt/) | Compare PolarMuon at every step with an SVD-free stable-rank test that decides when to skip the polar calculation. Compare frozen BW with streaming damped BW.<br>比较每步计算极因子的 PolarMuon 与用稳定秩判断能否省去极分解的方案，判断过程无需 SVD。另比较冻结 BW 与流式阻尼 BW。 | [Guide / 指南](nonconvex_d7/N05_reff_routed_opt/README.md) · [SVG](nonconvex_d7/N05_reff_routed_opt/benchmarks/reff_opt_chart.svg) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v4.0.0/reff_geo_opt-0.2.11-py3-none-any.whl) |

<details open>
<summary>Tier 1 · F01 · bw_precond · Measured gain on the stated task / 指定任务上的实测收益</summary>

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

[`bw_mlx v0.3.0`](engines/bw_mlx/README.md) is the native Apple Silicon MLX 4-bit companion runtime to `bw_precond v3.10.0`. Across all three native 4-bit storage formats (`MXFP4` `1.64 GB`, `NVFP4` `1.74 GB`, `Affine` `1.93 GB`), the tests compared the following methods with default Apple MLX packing and SmoothQuant on Qwen2.5-0.5B and Qwen2.5-3B. Reported text and code perplexities: **NVFP4 `nvfp4_e4m3_clip`** (`Max κ = 1.0`, `5.5 s`, WT2 `15.71 → 14.71`, Py `2.54 → 2.42`, `50%` of the gap to BF16 recovered — lowest 4-bit WT2 perplexity reported here), **MXFP4 `mxfp4_e8m0_clip`** (`Max κ = 1.0`, `5.4 s`, WT2 `17.04 → 16.10`, Py `2.87 → 2.66`, `28%–38%`), and **Affine `bw_fold`** (WT2 `15.78 → 15.06`, Py `2.49 → 2.42`, `35%–40%`). Install separately on Apple Silicon; weights are not included. / Apple 芯片原生 4 位运行时，比较 MXFP4、NVFP4、Affine 三种格式下的困惑度，对照为 Apple MLX 默认打包和 SmoothQuant，单独安装，不含权重。

[`wheels/bw_mlx-0.3.0-py3-none-any.whl`](wheels/bw_mlx-0.3.0-py3-none-any.whl) · [NVFP4 v0.3.0](engines/bw_mlx/benchmarks/NVFP4_OPT.md) · [MXFP4 v0.2.0](engines/bw_mlx/benchmarks/MXFP4_OPT.md) · [All-format v0.1.0](engines/bw_mlx/benchmarks/RESULTS.md)

SHA-256: `c0773aa14fd426a941fe3745bb1429e8d37d7029c8ea7f1c870d46e613822b8f`

</details>

<details>
<summary>Tier 2 · A01 · kv_geom_cache · Conditional Prototype / 特定条件见效的研究原型</summary>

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

</details>

<details>
<summary>Tier 2 · A02 · cheby_muon · Conditional Prototype / 特定条件见效的研究原型</summary>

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

</details>

<details>
<summary>Tier 1 · A03 · lambert_rlvr · Measured gain on the stated task / 指定任务上的实测收益</summary>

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

</details>

<details>
<summary>Tier 1 · A04 · geom_stabilizer · Measured gain on the stated task / 指定任务上的实测收益</summary>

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

</details>

<details>
<summary>Tier 2 · A05 · skip_cayley_ssm · Conditional Prototype / 特定条件见效的研究原型</summary>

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

</details>

<details>
<summary>Tier 3 · A06 · tri_quant · Failure diagnostics / 失效诊断</summary>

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

</details>

<details>
<summary>Tier 2 · A07 · dyadic_muon · Conditional Prototype / 特定条件见效的研究原型</summary>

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

</details>

<details>
<summary>Tier 3 · A08 · tt_shampoo · Failure diagnostics / 失效诊断</summary>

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

</details>

<details>
<summary>Tier 3 · A09 · ultrametric_router · Failure diagnostics / 失效诊断</summary>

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

</details>

<details>
<summary>Tier 3 · A10 · arb_tensor_engine · Failure diagnostics / 失效诊断</summary>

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

</details>

### Apple M4 Pro benchmarks (v4.0.0)

Four Apple M4 Pro suites (MPS / MLX / CPU) measured low-bit quantization error and model quality, polar optimizer training speed, and recurrent fast-weight stability. These results are separate from the mathematical bounds and CPU reference tests.

| Benchmark | Test scope | Measured results | Baselines and limitations |
| :--- | :--- | :--- | :--- |
| **W4A4 QDQ (`bw_precond` Track E)** | 48 runs · 336 tasks (Qwen2.5-0.5B/3B, Llama-3.2-3B × MXFP4/NVFP4) | `bw_dkron` had the lowest quantized perplexity (PPL) in **10/12** model–format–corpus comparisons (**0/6** runs reached twice the matched baseline PPL). For Qwen2.5-3B MXFP4, WT2 PPL was `9.0662` vs QuaRot's `12.1170`. `bw_dlr64` had the lowest quantized WT2 PPL on Llama-3.2-3B NVFP4 (`8.5069`) and the highest quantized 5-task mean accuracy (`59.918%`). | All 42 quantized runs had higher PPL and lower mean accuracy than the matched BF16 baseline. Among quantized methods, `cs_diag` had the highest 5-task mean accuracy on Qwen 3B MXFP4/NVFP4 and Llama MXFP4; `fisher_bw_shared`, `bw_shared_full`, and `bw_dlr64` each exceeded twice the baseline PPL on Qwen2.5-3B MXFP4. |
| **Held-Out Calibration Gate (`EntropyStabilityGateV2`)** | 38/38 tests passed; 16 Qwen2.5-0.5B MXFP4 sites | Bimodal MXFP4 ratio: `5.6170× → 1.0000×`. Against identity: `31W/9T/0L` on synthetic cases; `-35.04%` mean activation MSE across 16 Qwen2.5-0.5B sites (`15W/1T/0L`). | Error exceeded that of Hadamard-32 (H32) on Layer 8 gate/up (`+10.09%`) and Layer 22 `vo` (`+0.58%`). Layer 22 weight-only down-projection error also increased (`+10.02%`). |
| **Non-Normal Polar Training (`Fast-FlashSpecMuon`, Project #3 v4)** | 44/44 MPS trials (64.3M Transformer, WT103 360 steps / 11.8M tok) | Optimizer step speedup over standard Newton–Schulz at `d=768`: **`1.89×`** for rectangular matrices and **`1.77×`** for square matrices. Highest throughput among tested Muon variants at `T=512..4096` (`+52.3%..+9.0%`). Shortest training times to PPL 200 (`1,364.6 s`) and PPL 170 (`1,802.9 s`). Throughput: `6,543 tok/s`; test PPL: `161.02`. | `Muon + QK-Norm` had lower test PPL at step 360 (`147.72`) but lower throughput (`4,808 tok/s`, `1,921.7 s` to PPL 170, `2.64 GB` vs `2.43 GB` peak memory). |
| **Fast-Weight Stability (`CayleyDeltaNet`, Project #4)** | 80 MPS trials (75 completed + 5 predicted divergences; 103h19m) | **5/5** divergences occurred with unconstrained `AsymRank1`. `CayleyDeltaNet` had **0/16 failures**. Among stable models, it ranked first or tied for first on MQAR1 (`T=256: 98.6% token / 17.4% exact`), MQAR100 (`96.9% token / 10.3% exact`), $\mathbb{Z}_5$ (`49.8%..24.1%`), and short $S_3$ (`38.3%/35.6%`). | `GatedDeltaNet` had lower WT103 test PPL (`352.20` vs `363.34`), higher accuracy on long Parity (`T=256/512: 92.6%/82.9%` vs `87.5%/72.9%`), and higher accuracy on long $S_3$ (`34.4%/33.5%` vs `32.8%/26.6%`). |

## Manuscripts

Select a title for the signed PDF, **Source** for the local LaTeX source or archive, or a verification scope for the corresponding checker or certificate. **Showcase** points to the companion website. Page counts refer to the signed PDFs.

### Nonconvex $d \ge 7$ & Adaptive Geometry (M01, N01–N07)

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| M01 | [Geometric Complexity, Variable-Stepsize Acceleration, and Discrete-Lattice Nonconvex Optimization (Unified Synthesis Monograph A–G)](nonconvex_d7/M01_nonconvex_d7_monograph/monograph.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/m01.html) · [Source](nonconvex_d7/M01_nonconvex_d7_monograph/monograph.tex) | [11/11 figures byte-identical; 0 unembedded fonts; 11/11 SHA-256 digests](nonconvex_d7/M01_nonconvex_d7_monograph/code/verify_monograph.py) |
| N01 | [Mesoscopic Non-Self-Similar Riverbeds: Randomized First-Order Lower Bounds in Dimensions 4–6, Constrained–Unconstrained Separation, and a Scaling Obstruction for Hessian-Lipschitz Smoothness](nonconvex_d7/N01_mesoscopic_riverbed/paper/paper.pdf) | 18 | [Showcase](https://yoyo-wu98.github.io/papers/n01.html) · [Source](nonconvex_d7/N01_mesoscopic_riverbed/paper/paper.tex) | [Exact mesoscopic LP exponents; 3/3 Codex reviews of certificates](nonconvex_d7/N01_mesoscopic_riverbed/code/verify_paper_a.py) |
| N02 | [What changes under a new gradient geometry? Oracle rates, step restrictions and rounded writes](nonconvex_d7/N02_noneuclidean_minimax/paper/paper.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/n02.html) · [Source](nonconvex_d7/N02_noneuclidean_minimax/paper/paper.tex) · [`geo_minimax_opt v0.2.14`](nonconvex_d7/N02_noneuclidean_minimax/README.md) | [Schatten embedding multiplier at least 1/3; 813/813 pytest cases passed; 3/3 Codex reviews](nonconvex_d7/N02_noneuclidean_minimax/code/verify_theory_b.py) |
| N03 | [Epoch-Frozen Spectral Metrics for Variable-Step Nonconvex Matrix Optimization](nonconvex_d7/N03_varstep_polar_muon/paper/paper.pdf) | 14 | [Showcase](https://yoyo-wu98.github.io/papers/n03.html) · [Source](nonconvex_d7/N03_varstep_polar_muon/paper/paper.tex) · [`varstep_geo_opt v0.2.17`](nonconvex_d7/N03_varstep_polar_muon/README.md) | [3,182 trials; 4,565/4,565 pytest cases passed; 0 Critical and 0 Major findings in 5×3 Codex reviews; Minor CLI findings](nonconvex_d7/N03_varstep_polar_muon/review/round19_disposition.md) |
| N04 | [Dead Zones and Scale Cliffs in Block-Floating-Point Optimization](nonconvex_d7/N04_lattice_lowbit_opt/paper/paper.pdf) | 12 | [Showcase](https://yoyo-wu98.github.io/papers/n04.html) · [Source](nonconvex_d7/N04_lattice_lowbit_opt/paper/paper.tex) · [`lattice_opt v0.2.9`](nonconvex_d7/N04_lattice_lowbit_opt/README.md) | [Exact MXFP4/NVFP4 dead zones and scale cliffs; 1,479/1,479 pytest cases passed; 3/3 Codex reviews](nonconvex_d7/N04_lattice_lowbit_opt/code/verify_theory_d.py) |
| N05 | [When Can We Skip the Polar Step? Sharp Stable-Rank Certificates for Adaptive Geometry and Streaming Damped Bures–Wasserstein Transport](nonconvex_d7/N05_reff_routed_opt/paper/paper.pdf) | 11 | [Showcase](https://yoyo-wu98.github.io/papers/n05.html) · [Source](nonconvex_d7/N05_reff_routed_opt/paper/paper.tex) · [`reff_geo_opt v0.2.11`](nonconvex_d7/N05_reff_routed_opt/README.md) | [Stable-rank bounds; 3,352/3,352 pytest cases passed; 3/3 Codex reviews](nonconvex_d7/N05_reff_routed_opt/code/verify_theory_e.py) |
| N06 | [Stochastic Nonconvex Optimization in Constant Dimension: Gaussian Lower Bounds, Mesoscopic Riverbeds and Mean-Squared Smoothness](nonconvex_d7/N06_stochastic_critical_dim/paper/paper.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/n06.html) · [Source](nonconvex_d7/N06_stochastic_critical_dim/paper/paper.tex) | [SGD optimality at $d_\star = 14$ under independent Gaussian noise; 3/3 Codex reviews](nonconvex_d7/N06_stochastic_critical_dim/code/verify_paper_f.py) |
| N07 | [Stationarity with a Lipschitz Hessian in Six Dimensions: Smooth Riverbeds, Serial Sheets and the Cost of Quadratic Gates](nonconvex_d7/N07_beyond_1d_riverbed/paper/paper.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/n07.html) · [Source](nonconvex_d7/N07_beyond_1d_riverbed/paper/paper.tex) | [Lipschitz-Hessian lower bound in $\R^6$: $\Omega(\eps^{-3/2})$; 3/3 Codex reviews](nonconvex_d7/N07_beyond_1d_riverbed/code/verify_paper_g.py) |

### Core Monographs 01–09

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| P01 | [Volume-rank profiles, variance envelopes and changes of optimizer](papers/01_volume_rank_profiles/volume_rank_profiles.pdf) | 59 | [Showcase](https://yoyo-wu98.github.io/papers/paper01.html) · [Source](papers/01_volume_rank_profiles/volume_rank_profiles_arxiv.tar.gz) | [Interval covers, variance bounds and price checks](papers/01_volume_rank_profiles/anc/verify_paper1.py) |
| P02 | [Fixed-Step Gradient Descent Minimax Recovery: Reversed Gram Cones, Finite-Horizon Chain 2…201, and an Unconditional Asymptotic Window \[0.5317, 0.53691\]](papers/02_fixed_step_minimax_recovery/fixed_step_minimax_recovery.pdf) | 25 | [Showcase](https://yoyo-wu98.github.io/papers/paper02.html) · [Source](papers/02_fixed_step_minimax_recovery/fixed_step_minimax_recovery_arxiv.tar.gz) | [Finite-horizon recovery certificates (ZIP)](papers/02_fixed_step_minimax_recovery/zenodo_paper2_certificates.zip) |
| P03 | [When to Stop Gaussian Selection: Matched Weights and Polynomial Certificates](papers/03_gaussian_selection_sos/gaussian_selection_sos.pdf) | 28 | [Showcase](https://yoyo-wu98.github.io/papers/paper03.html) · [Source](papers/03_gaussian_selection_sos/gaussian_selection_sos_arxiv.tar.gz) | [Gaussian selection and spherical certificates](papers/03_gaussian_selection_sos/anc/verify_paper3.py) |
| P04 | [Gaussian Characterization by One-Step Logistic Deferral](papers/04_gaussian_logistic_deferral/gaussian_logistic_deferral.pdf) | 15 | [Showcase](https://yoyo-wu98.github.io/papers/paper04.html) · [Source](papers/04_gaussian_logistic_deferral/gaussian_logistic_deferral_arxiv.tar.gz) | [Logistic deferral identities and counterchecks](papers/04_gaussian_logistic_deferral/anc/verify_paper4.py) |
| P05 | [What Does Optimal Posterior Covariance Identify? Spectral Floors in Multi-Sender Persuasion](papers/05_posterior_covariance_persuasion/posterior_covariance_persuasion.pdf) | 25 | [Showcase](https://yoyo-wu98.github.io/papers/paper05.html) · [Source](papers/05_posterior_covariance_persuasion/posterior_covariance_persuasion_arxiv.tar.gz) | [Exact posterior-covariance witnesses](papers/05_posterior_covariance_persuasion/anc/verify_paper5.py) |
| P06 | [Affine fourth moments of polygons and simplex face cuts](papers/06_affine_thin_shell_variance/affine_thin_shell_variance.pdf) | 18 | [Showcase](https://yoyo-wu98.github.io/papers/paper06.html) · [Source](papers/06_affine_thin_shell_variance/affine_thin_shell_variance_arxiv.tar.gz) | [Polygon moments and simplex-cut certificates](papers/06_affine_thin_shell_variance/anc/verify_paper6.py) |
| P07 | [Freezing and two concentration windows in shrinking-power ℓ_{p_d}^d balls: Poisson–Dirichlet fragmentation, surface area and stretched-exponential ensembles](papers/07_nonconvex_highdim_geometry/nonconvex_highdim_geometry.pdf) | 12 | [Showcase](https://yoyo-wu98.github.io/papers/paper07.html) · [Source](papers/07_nonconvex_highdim_geometry/nonconvex_highdim_geometry_arxiv.tar.gz) | [Shrinking-power boundary diagnostics](papers/07_nonconvex_highdim_geometry/anc/verify_nonconvex_geometry.py) |
| P08 | [Affine thin shells at the simplex: local stability and boundary geometry](papers/08_highdim_thinshell_push/highdim_thinshell_push.pdf) | 14 | [Showcase](https://yoyo-wu98.github.io/papers/paper08.html) · [Source](papers/08_highdim_thinshell_push/highdim_thinshell_push_arxiv.tar.gz) | [Simplex stability and boundary checks](papers/08_highdim_thinshell_push/anc/verify_highdim_thinshell.py) |
| P09 | [Eventwise Adaptive Spectral Collapse, Non-Monotone Goodhart Reversals and Verification Budget Thresholds in Recursive Learning](papers/09_rsi_spectral_collapse_limits/rsi_spectral_collapse_theory.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/paper09.html) · [Source](papers/09_rsi_spectral_collapse_limits/rsi_spectral_collapse_theory_arxiv.tar.gz) | [Spectral collapse and budget simulations](papers/09_rsi_spectral_collapse_limits/anc/verify_rsi_limits.py) |

### Short Papers S01–S04

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| S01 | [Half-Interleavings of Floor Extensions: Summand Deletion and Cochain Rank Erosion](short_papers/01_cochain_interleaving/cochain_interleaving.pdf) | 14 | [Showcase](https://yoyo-wu98.github.io/papers/short01.html) · [Source](short_papers/01_cochain_interleaving/cochain_interleaving_arxiv.tar.gz) | [Exact cochain and rank calculations](short_papers/01_cochain_interleaving/verify_short1.py) |
| S02 | [Sharp Invariant-Graph Thresholds and Hidden-Return Horizons for Block Non-Normal Flows](short_papers/02_block_nonnormal_horizons/block_nonnormal_horizons.pdf) | 10 | [Showcase](https://yoyo-wu98.github.io/papers/short02.html) · [Source](short_papers/02_block_nonnormal_horizons/block_nonnormal_horizons_arxiv.tar.gz) | [Integer minors and hidden-return horizons](short_papers/02_block_nonnormal_horizons/verify_short2.py) |
| S03 | [Counting Extrema Under Fixed-Ranking Selection and Refresh](short_papers/03_rotating_simplex_reversals/rotating_simplex_reversals.pdf) | 11 | [Showcase](https://yoyo-wu98.github.io/papers/short03.html) · [Source](short_papers/03_rotating_simplex_reversals/rotating_simplex_reversals_arxiv.tar.gz) | [Exact three-type reversal certificates](short_papers/03_rotating_simplex_reversals/verify_short3.py) |
| S04 | [Three-Mode Heat Varentropy Reversals on the Two-Sphere](short_papers/04_sphere_heat_entropy_reversals/sphere_heat_entropy_reversals.pdf) | 5 | [Showcase](https://yoyo-wu98.github.io/papers/short04.html) · [Source](short_papers/04_sphere_heat_entropy_reversals/sphere_heat_entropy_reversals_arxiv.tar.gz) | [Whole-cell heat-flow bounds](short_papers/04_sphere_heat_entropy_reversals/verify_short4.py) |

### Quantization, Attention & Spectral Theory F01–F10

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| F01 | [Bures–Wasserstein transport for microscaled bilinear maps](frontier_papers/F01_bures_wasserstein_unified/unified_flagship.pdf) | 27 | [Showcase](https://yoyo-wu98.github.io/papers/f01.html) · [Source](frontier_papers/F01_bures_wasserstein_unified/unified_flagship_arxiv.tar.gz) | [Metric, codec and interval certificates](frontier_papers/F01_bures_wasserstein_unified/anc/verify_unified.py) |
| F02 | [Attention error under compression: Fisher variation, rotary symmetries and finite cache budgets](frontier_papers/F02_kv_cache_attention_geometry/kv_attention_geometry.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/f02.html) · [Source](frontier_papers/F02_kv_cache_attention_geometry/kv_attention_geometry_arxiv.tar.gz) | [Fisher error and rotary cache constraints](frontier_papers/F02_kv_cache_attention_geometry/anc/verify_kv_theory.py) |
| F03 | [Spectral descent under noise: bulk alignment and the BBP transition](frontier_papers/F03_spectral_muon_dynamics/spectral_muon_theory.pdf) | 57 | [Showcase](https://yoyo-wu98.github.io/papers/f03.html) · [Source](frontier_papers/F03_spectral_muon_dynamics/spectral_muon_theory_arxiv.tar.gz) | [Bulk identities, SVD and noise controls](frontier_papers/F03_spectral_muon_dynamics/anc/verify_muon_rmt.py) |
| F04 | [What a contractive state can remember: Non-normal products, selective erasure and known-mask routing](frontier_papers/F04_nonnormal_ssm_attention_limits/ssm_attention_limits.pdf) | 49 | [Showcase](https://yoyo-wu98.github.io/papers/f04.html) · [Source](frontier_papers/F04_nonnormal_ssm_attention_limits/ssm_attention_limits_arxiv.tar.gz) | [State products, leakage and masking](frontier_papers/F04_nonnormal_ssm_attention_limits/anc/verify_ssm_theory.py) |
| F05 | [Symmetric thin-shell variance: quadratic stability of the cross-polytope and linear stability of the cube](frontier_papers/F05_symmetric_thinshell_crosspolytope/symmetric_thinshell_crosspolytope.pdf) | 16 | [Showcase](https://yoyo-wu98.github.io/papers/f05.html) · [Source](frontier_papers/F05_symmetric_thinshell_crosspolytope/symmetric_thinshell_crosspolytope_arxiv.tar.gz) | [Symmetric-body stability screens](frontier_papers/F05_symmetric_thinshell_crosspolytope/anc/verify_symmetric_thinshell.py) |
| F06 | [Verification compute and the timing of reward hacking](frontier_papers/F06_rlvr_verification_spectral_collapse/rlvr_verification_spectral_collapse.pdf) | 34 | [Showcase](https://yoyo-wu98.github.io/papers/f06.html) · [Source](frontier_papers/F06_rlvr_verification_spectral_collapse/rlvr_verification_spectral_collapse_arxiv.tar.gz) | [Verification thresholds and timing](frontier_papers/F06_rlvr_verification_spectral_collapse/anc/verify_rlvr_collapse.py) |
| F07 | [Tikhonov-damped polar descent under noise: The bulk cost and a sharp polynomial degree threshold](frontier_papers/F07_bures_muon_spectral_snr/bures_muon_spectral_snr.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/f07.html) · [Source](frontier_papers/F07_bures_muon_spectral_snr/bures_muon_spectral_snr_arxiv.tar.gz) | [Polar damping and spectral thresholds](frontier_papers/F07_bures_muon_spectral_snr/anc/verify_bures_muon.py) |
| F08 | [Spectral selection and curvature drift in damped polar descent](frontier_papers/F08_nonconvex_polar_landscape_eos/nonconvex_polar_landscape_eos.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/f08.html) · [Source](frontier_papers/F08_nonconvex_polar_landscape_eos/nonconvex_polar_landscape_eos_arxiv.tar.gz) | [Curvature drift and mode selection](frontier_papers/F08_nonconvex_polar_landscape_eos/anc/verify_nonconvex_polar.py) |
| F09 | [Attention sinks under learned gain: freezing, optimizer clocks and the soft-cap fold](frontier_papers/F09_nonconvex_attention_sink_bifurcation/nonconvex_attention_sink_bifurcation.pdf) | 20 | [Showcase](https://yoyo-wu98.github.io/papers/f09.html) · [Source](frontier_papers/F09_nonconvex_attention_sink_bifurcation/nonconvex_attention_sink_bifurcation_arxiv.tar.gz) | [Gain, sink and fold diagnostics](frontier_papers/F09_nonconvex_attention_sink_bifurcation/anc/verify_attention_sink.py) |
| F10 | [Polar descent on deep matrix products: First passage, balance and the geometry of a two-step return](frontier_papers/F10_nonconvex_deep_residual_muon_dynamics/nonconvex_deep_residual_muon_dynamics.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/f10.html) · [Source](frontier_papers/F10_nonconvex_deep_residual_muon_dynamics/nonconvex_deep_residual_muon_dynamics_arxiv.tar.gz) | [First passage and two-step returns](frontier_papers/F10_nonconvex_deep_residual_muon_dynamics/anc/verify_deep_residual_muon.py) |

### Arithmetic Tensor Geometry — Theory T01–T10

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| T01 | [All-Orders Orbit Floors for Multi-Mode Matrix Chains: The Local 1/4 Bures–Riccati Sweep Rate at Depth Three and a Four-Term Transport Hierarchy with Holonomy](atg_theory/T01_bures_strassen_3way_quant/T01_bures_strassen_3way_quant.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/t01.html) · [Source](atg_theory/T01_bures_strassen_3way_quant/T01_bures_strassen_3way_quant_arxiv.tar.gz) | [Orbit floors and transport sweeps](atg_theory/T01_bures_strassen_3way_quant/anc/verify_t01.py) |
| T02 | [Two-Error Arithmetic Dynamics: Rounding-Induced Cycles, Polar Steps and the Precision of Exact Replay](atg_theory/T02_two_error_arithmetic_dynamics/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/t02.html) · [Source](atg_theory/T02_two_error_arithmetic_dynamics/paper_arxiv.tar.gz) | [Finite rounding and cycle replay](atg_theory/T02_two_error_arithmetic_dynamics/anc/verify_t02.py) |
| T03 | [Mean Width of Random Placed Tensors: A Thin-Shell Transition and a Geometric–Spectral Bridge](atg_theory/T03_random_placed_tensor_thinshell/paper.pdf) | 21 | [Showcase](https://yoyo-wu98.github.io/papers/t03.html) · [Source](atg_theory/T03_random_placed_tensor_thinshell/paper_arxiv.tar.gz) | [Tensor width and shell witnesses](atg_theory/T03_random_placed_tensor_thinshell/anc/verify_t03.py) |
| T04 | [Joint Rank Expansion of Kronecker Powers under a Shared Coordinate Cache](atg_theory/T04_causal_placed_tensor_ssm/paper.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/t04.html) · [Source](atg_theory/T04_causal_placed_tensor_ssm/paper_arxiv.tar.gz) | [Joint ranks and cache witnesses](atg_theory/T04_causal_placed_tensor_ssm/anc/verify_t04.py) |
| T05 | [Spectral Envelopes, Vector Budget Transport, and Coordination Gaps in Multi-Agent Verification and Information Design](atg_theory/T05_tensor_spectra_multiagent_rlvr/T05_tensor_spectra_multiagent_rlvr.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/t05.html) · [Source](atg_theory/T05_tensor_spectra_multiagent_rlvr/T05_tensor_spectra_multiagent_rlvr_arxiv.tar.gz) | [Budget transport and coordination](atg_theory/T05_tensor_spectra_multiagent_rlvr/anc/verify_t05.py) |
| T06 | [Rectangular Krylov Windows, Conditional-Sphere Half-Degree Laws, and Sub-BBP Restart Exponents for Spiked Random Tensors](atg_theory/T06_spiked_random_tensors_strassen/paper.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/t06.html) · [Source](atg_theory/T06_spiked_random_tensors_strassen/paper_arxiv.tar.gz) | [Krylov filtering and restart checks](atg_theory/T06_spiked_random_tensors_strassen/anc/verify_t06.py) |
| T07 | [Heterogeneous Byzantine Frontiers, Finite-Memory Error Feedback, and Exact Aggregation Tradeoffs in Distributed Optimization](atg_theory/T07_local_global_distributed_opt/T07_local_global_distributed_opt.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/t07.html) · [Source](atg_theory/T07_local_global_distributed_opt/T07_local_global_distributed_opt_arxiv.tar.gz) | [Aggregation and error-feedback bounds](atg_theory/T07_local_global_distributed_opt/anc/verify_t07.py) |
| T08 | [Quenched Prefix Information in Capped Gaussian Trees: Tied Bottlenecks and Sharp List Coverage in Ultrametric Attention](atg_theory/T08_tropical_ultrametric_attention/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/t08.html) · [Source](atg_theory/T08_tropical_ultrametric_attention/paper_arxiv.tar.gz) | [Gaussian-tree prefix coverage](atg_theory/T08_tropical_ultrametric_attention/anc/verify_t08.py) |
| T09 | [Kronecker and Tensor-Train Preconditioning Obstructions: Bond-2 Transitions, Marginal-Power Envelopes, and Rank–Bit Frontiers](atg_theory/T09_kronecker_tt_precond_obstructions/paper.pdf) | 17 | [Showcase](https://yoyo-wu98.github.io/papers/t09.html) · [Source](atg_theory/T09_kronecker_tt_precond_obstructions/paper_arxiv.tar.gz) | [Product metrics and rank–bit bounds](atg_theory/T09_kronecker_tt_precond_obstructions/anc/verify_t09.py) |
| T10 | [Finite-Precision Polar Iteration: Observation Thresholds, Rounded Cycles and Exact Replay With Sharp Error Bounds for Second-Kind Chebyshev Filters](atg_theory/T10_arithmetic_bit_complexity_solvers/paper.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/t10.html) · [Source](atg_theory/T10_arithmetic_bit_complexity_solvers/paper_arxiv.tar.gz) | [Polar iteration and Chebyshev error](atg_theory/T10_arithmetic_bit_complexity_solvers/verify_t10.py) |

### Arithmetic Tensor Geometry — Applied & Tool Optimization A01–A10

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| A01 | [What survives a four-bit KV cache? A CPU study of scaling, eviction and sparse reads](atg_applied/A01_kv_geom_cache_engine/paper/paper.pdf) | 25 | [Showcase](https://yoyo-wu98.github.io/papers/a01.html) · [Source](atg_applied/A01_kv_geom_cache_engine/paper_arxiv.tar.gz) | [Compression, eviction and cache traces](atg_applied/A01_kv_geom_cache_engine/code/verify_a01.py) |
| A02 | [ChebySoftPolarMuon: Routing with a Split-Half Variance Estimate — Signal Scale, Residuals and the Cost of Chebyshev Filtering in Matrix Optimization](atg_applied/A02_cheby_muon_engine/paper/paper.pdf) | 26 | [Showcase](https://yoyo-wu98.github.io/papers/a02.html) · [Source](atg_applied/A02_cheby_muon_engine/paper_arxiv.tar.gz) | [Split-gradient filtering and residuals](atg_applied/A02_cheby_muon_engine/code/verify_a02.py) |
| A03 | [Lambert-RLVR: When Does Another Check Pay? Serial Search, Prefix Ranking and Reference Alarms](atg_applied/A03_lambert_rlvr_engine/paper/paper.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/a03.html) · [Source](atg_applied/A03_lambert_rlvr_engine/paper_arxiv.tar.gz) | [Search budgets and reference alarms](atg_applied/A03_lambert_rlvr_engine/code/verify_a03.py) |
| A04 | [geom_stabilizer: Fold-Safe Learned QK-Norm, Momentum Depth-Scaled Polar Optimization, and Soft-Triggered Edge-of-Stability Damping for Deep Transformers](atg_applied/A04_geom_stabilizer_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a04.html) · [Source](atg_applied/A04_geom_stabilizer_engine/paper_arxiv.tar.gz) | [Gain guards, damping and trace checks](atg_applied/A04_geom_stabilizer_engine/code/verify_a04.py) |
| A05 | [Skip-Cayley-SSM: When Should a Cache Admission Freeze Recurrent Memory? Conditional Risk and Fixed-Budget Tests](atg_applied/A05_skip_cayley_ssm_engine/paper/paper.pdf) | 28 | [Showcase](https://yoyo-wu98.github.io/papers/a05.html) · [Source](atg_applied/A05_skip_cayley_ssm_engine/paper_arxiv.tar.gz) | [Memory admission and paired risk tests](atg_applied/A05_skip_cayley_ssm_engine/code/verify_a05.py) |
| A06 | [When a Balanced Basis Fails at Four Bits: Tracing Decoder Error to Value and Output Projections](atg_applied/A06_tri_quant_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a06.html) · [Source](atg_applied/A06_tri_quant_engine/paper_arxiv.tar.gz) | [Four-bit projection error and balances](atg_applied/A06_tri_quant_engine/code/verify_a06.py) |
| A07 | [What Does Wide Polar Repair Buy? A Two-Store Audit of Low-Precision Muon](atg_applied/A07_dyadic_muon_engine/paper/paper.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/a07.html) · [Source](atg_applied/A07_dyadic_muon_engine/paper_arxiv.tar.gz) | [Momentum and weight-store audits](atg_applied/A07_dyadic_muon_engine/code/verify_a07.py) |
| A08 | [tt_shampoo: Two-Product Solves, Spectral Diagnostics, and the Limits of Learning a Second Channel](atg_applied/A08_tt_shampoo_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a08.html) · [Source](atg_applied/A08_tt_shampoo_engine/paper_arxiv.tar.gz) | [Tensor-train solves and diagnostics](atg_applied/A08_tt_shampoo_engine/code/verify.py) |
| A09 | [Sparse Reads and Expert Balance: What Does Binary Routing Add?](atg_applied/A09_ultrametric_router_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a09.html) · [Source](atg_applied/A09_ultrametric_router_engine/paper_arxiv.tar.gz) | [Prefix routing and expert balance](atg_applied/A09_ultrametric_router_engine/code/verify_a09.py) |
| A10 | [When a Complete Hedge Does Not Fill: Finite-State Placement, Tariff Uncertainty and Inventory Risk on Displayed Books](atg_applied/A10_arb_tensor_engine/paper/paper.pdf) | 28 | [Showcase](https://yoyo-wu98.github.io/papers/a10.html) · [Source](atg_applied/A10_arb_tensor_engine/paper_arxiv.tar.gz) | [Finite-state placement and book replay](atg_applied/A10_arb_tensor_engine/code/verify.py) |

## Quick local verification

Run from the repository root. The first check needs Python 3.11+; the S02 checker uses only the standard library. The [wheel guide](wheels/README.md) includes a live API smoke test for all eleven packages.

```bash
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONDONTWRITEBYTECODE=1 COPYFILE_DISABLE=1
./wheels/install_all.sh --local --check
python3 -m json.tool .zenodo.json >/dev/null
python3 -B short_papers/02_block_nonnormal_horizons/verify_short2.py
```

### Rebuild F01 (R4b, 27 pages)

This uses pdfLaTeX with AMS packages, geometry and array, plus Poppler’s `pdfinfo`. Both passes run in a temporary directory. The two figure PDFs are inputs, not additional manuscripts.

```bash
(
  set -eu
  work=$(mktemp -d "${TMPDIR:-/tmp}/f01.XXXXXXXX")
  trap 'rm -rf "$work"' EXIT
  tar -xzf frontier_papers/F01_bures_wasserstein_unified/unified_flagship_arxiv.tar.gz -C "$work"
  cd "$work"
  for pass in 1 2; do
    pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode unified_flagship.tex
    if grep -Ei '^!|warning:|undefined (references|citations)' unified_flagship.log; then exit 1; fi
  done
  pdfinfo unified_flagship.pdf | grep -E '^Pages:[[:space:]]+27[[:space:]]*$'
)
```

### Replay the F01 engine certificate

Use a CPU environment with PyTorch, NumPy, mpmath and pytest. The locked R12 verifier expects its original directory names. The ZIP supplies the matching source snapshot; this command reconstructs that layout temporarily and checks 533 predicates.

```bash
(
  set -eu
  engine=frontier_papers/F01_bures_wasserstein_unified/bw_precond
  work=$(mktemp -d "${TMPDIR:-/tmp}/bw_r12.XXXXXXXX")
  trap 'rm -rf "$work"' EXIT
  mkdir "$work/track_c_engine"
  cp -R "$engine/evidence" "$work/"
  cp "$engine"/bw_precond-3.10.0* "$work/track_c_engine/"
  python3 -B -m zipfile -e "$engine/bw_precond-3.10.0.zip" "$work/track_c_engine"
  python3 -B "$work/evidence/verify_r12.py" --engine-only
)
```

### What the checks cover

The release checks compare PDF hashes, author lines and page counts, rebuild the 43 archives with two pdfLaTeX passes and test imports from the installed wheels. The table links describe the scope of each research verifier. Some original certificates bind review-only files, historical logs or project-relative inputs, including F01’s full research replay. Those inputs are not all part of the public archives. The checks above do not rerun training or establish the analytic proofs.

## License

[MIT](LICENSE) for code, engines and verifiers. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for manuscripts, LaTeX sources and PDFs.
