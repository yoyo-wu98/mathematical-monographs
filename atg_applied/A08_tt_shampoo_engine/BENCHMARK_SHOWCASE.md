# A08 · tt_shampoo v0.3.3

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a08) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tt_shampoo-0.3.3-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 3 · Diagnostic & Pitfall Audit / 避坑诊断与负面证伪工具

**Targets / 对标现有工具**<br>
Shampoo, an optimizer that rescales updates using past gradients.<br>
用历史梯度调整更新幅度的 Shampoo 优化器。

**What Changed / 具体改了什么**<br>
Break the scaling calculation into smaller factors. Compare factors estimated from recent gradients with factors supplied from the known test problem.<br>
把缩放计算拆成多个小因子，对比从近期梯度估出的因子和由测试问题直接给出的因子。

**Real Effect / 实测体感变化**<br>
With supplied factors the solver reached the target in 30 of 40 trials. With fitted factors it reached it in 0 of 40, even after rescaling the step.<br>
给定因子时，40 次试验有 30 次达标；自行拟合时为 0 次，即使调整步长也没有达标。

**Honest Gap / 当前短板与边界**<br>
The reference depends on information the fitted method failed to recover, so this is not a demonstrated training improvement.<br>
参考方案依赖拟合方法未能恢复的信息，尚无神经网络训练收益证据。

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Dimension-matched sensitivity grid, terminal-loss selection, four quadratics and 40 starts per arm. Hits reach relative loss ≤ 10⁻⁶ within 100 steps. Final is the mean final/initial loss among completions. RMS adds momentum and normalization.<br>
按维数匹配的敏感性网格，以终点损失选参，四个二次问题，每组 40 个起点。命中指 100 步内相对损失达到 10⁻⁶ 或更低。终值为完成运行的终点与初始损失之比的均值。RMS 加入动量和归一化。

| Method / 方法 | Hits / 40 ↑ / 命中数 / 40 ↑ | Mean final ratio ↓ / 平均终值比 ↓ |
| --- | --- | --- |
| Known | 30 | 0.000101 |
| KnownRMS | 30 | 0.000163 |
| Fit | 0 | 0.555 |
| FitRMS | 0 | 0.112 |

**When to use / 适用场景**

- Benchmark a supplied metric against a rolling gradient estimate. / 对比给定度量和滚动梯度估计。
- Separate the effect of normalization from the source of curvature. / 区分归一化与曲率来源各自的影响。

> **When not to use / 适用边界**<br>
> Use supplied factors as a diagnostic reference only. Neither fitted arm shown reaches the target. These controlled quadratics do not establish an advantage in neural network training.<br>
> 给定因子只用于诊断参照。图中两种拟合方案均未达到目标。这组受控二次问题不能证明神经网络训练受益。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Terminal selection · matched grid](paper/paper.tex#L1147-L1197) · [certificate.json](evidence/certificate.json) → `tables.sensitivity`

Terminal selection · matched grid checked against certificate.json (tables.sensitivity). Archived release pytest: 95 passed. CPU example checked separately against the local wheel.<br>
Terminal selection · matched grid 已与 certificate.json（tables.sensitivity）核对。归档发布版 pytest 通过 95 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/tt_shampoo-0.3.3-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q tests
```

[Original pinned guide / 原始锁定说明](README.md)

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
