# A05 · skip_cayley_ssm v0.3.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a05) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## What it does / 核心用途

Keep selected key–value pairs exactly while a recurrent state summarizes other writes.<br>
精确保留选中的键值对，其他写入由递归状态汇总。

**FP32 MSE: 0.4583 → 0.3181 (KV13 → H8)**<br>
**FP32 均方误差：KV13 → H8，0.4583 → 0.3181**

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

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

**When to use / 适用场景**

- Choose how to divide a fixed byte budget between slots and recurrent state. / 在固定字节预算下分配缓存槽和递归状态。
- Test a lossless code for a known, finite value alphabet. / 为已知有限取值集合测试无损编码。

> **When not to use / 适用边界**<br>
> Use this comparison for a discrete simplex alphabet only. Once a lossless index fits more values, pure KV beats the hybrid. Do not extrapolate to continuous values, learned bindings or arbitrary delays.<br>
> 该比较仅适用于离散单纯形取值。无损索引使缓存能容纳更多值后，纯 KV 超过混合方案。不能外推到连续值、学习得到的绑定或任意延迟。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Prefix budget / simplex · N=24, D=0](paper/paper.tex#L846-L929) · [a05_certificate.json](evidence/a05_certificate.json) → `analysis.storage.simplex/24/0/early`

Prefix budget / simplex · N=24, D=0 checked against a05_certificate.json (analysis.storage.simplex/24/0/early). Archived release pytest: 63 passed. CPU example checked separately against the local wheel.<br>
Prefix budget / simplex · N=24, D=0 已与 a05_certificate.json（analysis.storage.simplex/24/0/early）核对。归档发布版 pytest 通过 63 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/skip_cayley_ssm-0.3.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q code/tests
```

[Original protocol / 原评测方案](README.txt)

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
