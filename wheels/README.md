# 11-Engine Showcase & Evaluation Hub / 十一款引擎用途与实测

![11 Production Engines Overview](engines_overview.svg)

**Choose a workload, then read the comparison within that row.** The charts use locked paper tables and local certificates. Each plot labels its own units and direction; a dot axis may be zoomed. Test counts are archived pytest passes, not new runs or benchmark sample sizes.<br>
**按工作负载选工具，再看同一行的对照。** 图表来自锁定论文和本地证书，各自标明单位与优劣方向，点图可局部放大。测试数为归档 pytest 通过项数，不是本轮重跑结果或评测样本量。

The release URLs work once the v3.0.0 assets are published. Before publication use the [local installer and hashes](#install-from-a-checkout). Each example runs on CPU with toy inputs; it checks an API, not the paper result.<br>
v3.0.0 资产发布后可使用下载链接。此前请用[本地安装与哈希核验](#install-from-a-checkout)。各示例以小型输入检查 CPU 接口，不用于复现论文数值。

## Engine comparison / 引擎对照

| Engine / 引擎 | What it solves / 用途 | Verified benchmark effect / 实测效果 | Honest limit / 适用边界 | Visual showcase & chart / 评测与图表 | pip install |
| --- | --- | --- | --- | --- | --- |
| F01 · [`bw_precond`](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md)<br>v3.10.0 | Calibrate FP4 layers<br>校准 FP4 线性层 | MX error: 0.0132187623 → 0.0126931777 (max → RMS)<br>MX 误差：最大值 → RMS，0.0132187623 → 0.0126931777 | RMS loses on unit-gain NVFP4<br>单位增益 NVFP4 反转 | [Guide / 指南](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/README.md) · [SVG](../frontier_papers/F01_bures_wasserstein_unified/bw_precond/docs/benchmark_chart.svg) · [Code / 示例](#f01) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl) · [pip install ↓](#f01) |
| A01 · [`kv_geom_cache`](../atg_applied/A01_kv_geom_cache_engine/README.md)<br>v0.4.0 | Compress the KV cache<br>压缩键值缓存 | Test MSE: 0.0009585157 → 0.0004520981 (KIVI4 → Geom4)<br>测试均方误差：KIVI4 → Geom4，0.0009585157 → 0.0004520981 | Earlier validation reverses<br>早期验证反转 | [Guide / 指南](../atg_applied/A01_kv_geom_cache_engine/README.md) · [SVG](../atg_applied/A01_kv_geom_cache_engine/docs/benchmark_chart.svg) · [Code / 示例](#a01) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/kv_geom_cache-0.4.0-py3-none-any.whl) · [pip install ↓](#a01) |
| A02 · [`cheby_muon`](../atg_applied/A02_cheby_muon_engine/README.md)<br>v0.4.0 | Filter matrix gradients<br>过滤矩阵梯度 | D error²: 0.61776 → 0.23879 (AdamW → Cheby)<br>D 距离平方：AdamW → Cheby，0.61776 → 0.23879 | Gate wins noisy C0<br>含噪 C0 上 Gate 更好 | [Guide / 指南](../atg_applied/A02_cheby_muon_engine/README.md) · [SVG](../atg_applied/A02_cheby_muon_engine/docs/benchmark_chart.svg) · [Code / 示例](#a02) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/cheby_muon-0.4.0-py3-none-any.whl) · [pip install ↓](#a02) |
| A03 · [`lambert_rlvr`](../atg_applied/A03_lambert_rlvr_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 | Budget verifier calls<br>分配验证调用预算 | Checks: 16.00 → 11.40; pass 33.47% → 32.48% (ranked → early)<br>完整排序 → 提前停止：检查 16.00 → 11.40 次，通过率 33.47% → 32.48% | Replay only; weak code proxy<br>仅回放，代码代理弱 | [Guide / 指南](../atg_applied/A03_lambert_rlvr_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A03_lambert_rlvr_engine/docs/benchmark_chart.svg) · [Code / 示例](#a03) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/lambert_rlvr-0.3.0-py3-none-any.whl) · [pip install ↓](#a03) |
| A04 · [`geom_stabilizer`](../atg_applied/A04_geom_stabilizer_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 | Control attention gain<br>控制注意力增益 | Ordinary PPL: 23.6273 → 23.3749 (fixed → learned)<br>常规困惑度：固定 → 可学习，23.6273 → 23.3749 | High gain raises PPL<br>高增益下困惑度升高 | [Guide / 指南](../atg_applied/A04_geom_stabilizer_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A04_geom_stabilizer_engine/docs/benchmark_chart.svg) · [Code / 示例](#a04) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/geom_stabilizer-0.3.0-py3-none-any.whl) · [pip install ↓](#a04) |
| A05 · [`skip_cayley_ssm`](../atg_applied/A05_skip_cayley_ssm_engine/README.md)<br>v0.3.0 | Split cache and state<br>分配缓存与递归状态 | FP32 MSE: 0.4583 → 0.3181 (KV13 → H8)<br>FP32 均方误差：KV13 → H8，0.4583 → 0.3181 | Finite alphabet only<br>仅有限取值集 | [Guide / 指南](../atg_applied/A05_skip_cayley_ssm_engine/README.md) · [SVG](../atg_applied/A05_skip_cayley_ssm_engine/docs/benchmark_chart.svg) · [Code / 示例](#a05) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl) · [pip install ↓](#a05) |
| A06 · [`tri_quant`](../atg_applied/A06_tri_quant_engine/BENCHMARK_SHOWCASE.md)<br>v0.2.1 | Diagnose low-bit projections<br>诊断低比特投影 | PPL: RTN 18.16, Q/K 18.11, V/O 5528.22<br>困惑度：直接舍入 18.16，Q/K 18.11，V/O 5528.22 | V/O can break the decoder<br>值与输出投影可能失效 | [Guide / 指南](../atg_applied/A06_tri_quant_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A06_tri_quant_engine/docs/benchmark_chart.svg) · [Code / 示例](#a06) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tri_quant-0.2.1-py3-none-any.whl) · [pip install ↓](#a06) |
| A07 · [`dyadic_muon`](../atg_applied/A07_dyadic_muon_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.0 | Test low-precision updates<br>测试低精度更新 | Alice CE: 2.2612 → 2.2478 (Cheap → Full)<br>Alice 交叉熵：Cheap → Full，2.2612 → 2.2478 | Full loses on Austen<br>Austen 上 Full 落后 | [Guide / 指南](../atg_applied/A07_dyadic_muon_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A07_dyadic_muon_engine/docs/benchmark_chart.svg) · [Code / 示例](#a07) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/dyadic_muon-0.3.0-py3-none-any.whl) · [pip install ↓](#a07) |
| A08 · [`tt_shampoo`](../atg_applied/A08_tt_shampoo_engine/BENCHMARK_SHOWCASE.md)<br>v0.3.3 | Fit curvature factors<br>拟合曲率因子 | Hits: supplied 30/40, fitted 0/40<br>命中：给定因子 30/40，拟合因子 0/40 | Fitted arms miss<br>给定因子的优势未迁移 | [Guide / 指南](../atg_applied/A08_tt_shampoo_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A08_tt_shampoo_engine/docs/benchmark_chart.svg) · [Code / 示例](#a08) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tt_shampoo-0.3.3-py3-none-any.whl) · [pip install ↓](#a08) |
| A09 · [`ultrametric_router`](../atg_applied/A09_ultrametric_router_engine/BENCHMARK_SHOWCASE.md)<br>v0.4.0 | Budget reads and route experts<br>限制读取并分配专家 | Head MSE: fixed 0.00419, adaptive 0.00515; MoE ΔCV +0.07688<br>头部均方误差：固定 0.00419，自适应 0.00515；MoE ΔCV +0.07688 | MoE balance degrades<br>MoE 均衡度下降 | [Guide / 指南](../atg_applied/A09_ultrametric_router_engine/BENCHMARK_SHOWCASE.md) · [SVG](../atg_applied/A09_ultrametric_router_engine/docs/benchmark_chart.svg) · [Code / 示例](#a09) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/ultrametric_router-0.4.0-py3-none-any.whl) · [pip install ↓](#a09) |
| A10 · [`arb_tensor_engine`](../atg_applied/A10_arb_tensor_engine/README.md)<br>v0.3.0 | Replay partial fills offline<br>离线回放部分成交 | Base cash: 22.19585 → 22.59440 (joint → empirical)<br>基础现金：联合 → 经验，22.19585 → 22.59440 | Offline; no exchange adapter<br>仅离线，无交易所接口 | [Guide / 指南](../atg_applied/A10_arb_tensor_engine/README.md) · [SVG](../atg_applied/A10_arb_tensor_engine/docs/benchmark_chart.svg) · [Code / 示例](#a10) | [Wheel](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl) · [pip install ↓](#a10) |

## Benchmarks & quick starts / 评测与快速上手

```bash
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
```

<a id="f01"></a>

### F01 · bw_precond v3.10.0

Choose a scale for grouped FP4 rounding before deploying a linear layer.<br>
在线性层部署前，比较分组 FP4 舍入的缩放策略。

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

<a id="a01"></a>

### A01 · kv_geom_cache v0.4.0

Store attention keys and values in fewer bits and measure what changes when the model reads them.<br>
用更少的位数存储注意力键和值，测量模型读取时产生的误差。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/kv_geom_cache-0.4.0-py3-none-any.whl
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

Filter noisy matrix gradients before an optimizer step using two gradient estimates.<br>
利用两份梯度估计，在优化器更新前过滤矩阵梯度中的噪声。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/cheby_muon-0.4.0-py3-none-any.whl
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

Decide how many candidates to check before selecting one answer under a fixed budget.<br>
在固定预算下决定检查多少个候选，再选出一个答案。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/lambert_rlvr-0.3.0-py3-none-any.whl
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

Limit extreme attention weights and check whether the guard helps the model predict the next byte.<br>
限制极端注意力权重，并检查这种约束能否改善下一字节预测。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/geom_stabilizer-0.3.0-py3-none-any.whl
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

Keep selected key–value pairs exactly while a recurrent state summarizes other writes.<br>
精确保留选中的键值对，其他写入由递归状态汇总。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl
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

Balance three matrix factors and isolate which low-bit projection changes break a decoder.<br>
平衡三个矩阵因子，定位哪些低比特投影改动会破坏解码质量。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tri_quant-0.2.1-py3-none-any.whl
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

Simulate low-precision momentum and compare polar-update repairs before choosing an optimizer state format.<br>
模拟低精度动量，比较极分解更新的修复方法，再选择优化器状态格式。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/dyadic_muon-0.3.0-py3-none-any.whl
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

Precondition a matrix update with tensor factors and check whether recent gradients recover useful curvature.<br>
用张量因子预处理矩阵更新，并检查近期梯度能否恢复有用的曲率。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tt_shampoo-0.3.3-py3-none-any.whl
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

Limit prefix reads in attention and measure how evenly a router assigns tokens to experts.<br>
限制注意力前缀读取量，测量路由器向专家分派词元的均衡度。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/ultrametric_router-0.4.0-py3-none-any.whl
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

Replay partial fills and unmatched hedge legs in a finite-state, offline order book.<br>
在离线有限状态订单簿中回放部分成交和未配对的对冲腿。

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
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl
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

## Install from GitHub Releases / 从发布页安装

These commands target the v3.0.0 assets and require the release to be published. `./wheels/install_all.sh --release` sends all eleven URLs with SHA-256 fragments to pip. Use `--release --check` to print the pinned URLs without downloading them.

To install just one package, copy its line:

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/kv_geom_cache-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/cheby_muon-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/lambert_rlvr-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/geom_stabilizer-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tri_quant-0.2.1-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/dyadic_muon-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tt_shampoo-0.3.3-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/ultrametric_router-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl
```

## Verify the imports / 核对导入与版本

Each line imports one public entry point. These imports were tested using Python 3.13.5 with all eleven wheels installed into an isolated target and dependencies supplied by the CPU environment.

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
  "arb_tensor_engine": "0.3.0"
}
for name, wanted in expected.items():
    installed = version(name)
    if installed != wanted:
        raise RuntimeError(f"{name}: expected {wanted}, got {installed}")
    print(name, installed)
```

[Manuscripts, source packages and verification scopes](../README.md) · [MIT for code and engines](../LICENSE)
