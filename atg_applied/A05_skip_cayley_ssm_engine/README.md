# A05 · skip_cayley_ssm v0.3.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a05) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 2 · Conditional Prototype / 特定条件见效的研究原型

**Targets / 对标现有工具**<br>
A fixed-size KV cache versus recurrent state-space memory.<br>
固定容量的键值缓存与递归状态空间记忆。

**What Changed / 具体改了什么**<br>
Keep selected key and value pairs intact. Skip those writes in the recurrent memory, which summarizes the rest within the same byte budget.<br>
选中的键值对原样保留，不再写入递归状态；其余内容压缩进状态，总字节预算不变。

**Real Effect / 实测体感变化**<br>
With full-precision values on a finite test alphabet, hybrid H8 reduced mean squared error from 0.4583 for KV13 to 0.3181.<br>
在取值有限的全精度测试中，混合方案 H8 将均方误差从纯缓存 KV13 的 0.4583 降到 0.3181。

**Honest Gap / 当前短板与边界**<br>
When lossless indexing fit more entries, pure KV won (0.20833 vs 0.21762 for PH11); continuous values remain untested here.<br>
无损索引能存更多条目时，纯缓存反超（0.20833，混合 PH11 为 0.21762），结论不能直接用于连续取值。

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
