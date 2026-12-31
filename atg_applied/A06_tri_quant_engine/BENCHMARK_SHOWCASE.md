# A06 · tri_quant v0.2.1

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a06) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tri_quant-0.2.1-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## What it does / 核心用途

Balance three matrix factors and isolate which low-bit projection changes break a decoder.<br>
平衡三个矩阵因子，定位哪些低比特投影改动会破坏解码质量。

**PPL: RTN 18.16, Q/K 18.11, V/O 5528.22**<br>
**困惑度：直接舍入 18.16，Q/K 18.11，V/O 5528.22**

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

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

**When to use / 适用场景**

- Verify a linear product before rounding the factors. / 量化因子前检查线性乘积。
- Swap query/key and value/output projections separately during a decoder audit. / 审计解码器时分别替换查询与键、值与输出投影。

> **When not to use / 适用边界**<br>
> Use block swaps to localize failures. The value/output swap alone raises perplexity to 5528.22. Linear product preservation gives no decoder guarantee; these are dense CPU simulations, not kernel timings.<br>
> 用分块替换定位故障。仅替换值与输出投影就使困惑度升至 5528.22。保持线性乘积并不能保证解码质量；这是稠密 CPU 模拟，未测内核速度。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Table 12 · confirm / joint](paper/paper.tex#L901-L920) · [a06_certificate.json](evidence/a06_certificate.json) → `observations.interventions.confirm`

Table 12 · confirm / joint checked against a06_certificate.json (observations.interventions.confirm). Archived release pytest: 118 passed. CPU example checked separately against the local wheel.<br>
Table 12 · confirm / joint 已与 a06_certificate.json（observations.interventions.confirm）核对。归档发布版 pytest 通过 118 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/tri_quant-0.2.1-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q tests
```

[Original pinned guide / 原始锁定说明](README.md)

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
