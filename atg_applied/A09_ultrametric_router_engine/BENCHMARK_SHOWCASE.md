# A09 · ultrametric_router v0.4.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a09) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/ultrametric_router-0.4.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 3 · Diagnostic & Pitfall Audit / 避坑诊断与负面证伪工具

**Targets / 对标现有工具**<br>
Fixed-budget attention and flat mixture-of-experts routing.<br>
固定读取预算的注意力和扁平混合专家路由（MoE）。

**What Changed / 具体改了什么**<br>
Let each query choose which earlier tokens to read. Separately, feed expert loads back into a tree router to try to distribute work more evenly.<br>
让每次查询自行选择要读的历史词元。另在树形路由中反馈各专家的负载，检验能否分配得更均匀。

**Real Effect / 实测体感变化**<br>
At 64 reads the fixed rule had lower mean squared error than per-query selection (0.00419 vs 0.00515). Three feedback steps increased load variation by 0.07688 vs one.<br>
同样读取 64 次，固定规则的均方误差低于逐查询选择（0.00419 对 0.00515）。反馈从一步增至三步，负载变异系数反而增加 0.07688。

**Honest Gap / 当前短板与边界**<br>
The sparse paths did not justify their CPU cost, and extra feedback made the imbalance worse.<br>
减少读取未抵消额外 CPU 开销，增加反馈还加剧了负载不均。

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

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

**When to use / 适用场景**

- Compare a fixed prefix cut with a per-query cut. / 比较固定切分和逐查询切分。
- Measure whether extra feedback steps reduce expert imbalance. / 检验额外反馈步骤能否缓解专家负载不均。

> **When not to use / 适用边界**<br>
> Use for offline comparisons. No sparse path earned its CPU cost. In Study B the three-step MoE controller worsens load CV by +0.07688 versus one step (95% paired interval 0.05104 to 0.10273).<br>
> 适合离线比较。所有稀疏路径都未抵消 CPU 成本。研究 B 中，三步 MoE 控制器相对一步使负载变异系数恶化 +0.07688（95% 配对区间 0.05104 至 0.10273）。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Study A quality / B intervals](paper/paper.tex#L1753-L1785) · [B · ΔCV](paper/paper.tex#L2072-L2095) · [a09_certificate.json](evidence/a09_certificate.json) → `results.decision.A / B`

Study A quality / B intervals checked against a09_certificate.json (results.decision.A / B). Archived release pytest: 77 passed. CPU example checked separately against the local wheel.<br>
Study A quality / B intervals 已与 a09_certificate.json（results.decision.A / B）核对。归档发布版 pytest 通过 77 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/ultrametric_router-0.4.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q tests
```

[Original pinned guide / 原始锁定说明](README.md)

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
