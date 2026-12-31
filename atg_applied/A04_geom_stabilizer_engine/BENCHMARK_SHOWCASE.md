# A04 · geom_stabilizer v0.3.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a04) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/geom_stabilizer-0.3.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 1 · Practical Gain Verified / 已有明确实测工程增益

**Targets / 对标现有工具**<br>
Standard Transformer QK-Norm and fixed attention clipping.<br>
标准 Transformer 的 QK-Norm 和固定阈值注意力裁剪。

**What Changed / 具体改了什么**<br>
Learn how much to limit the strength of attention scores so that one token is less likely to take most of the weight.<br>
让模型学习该把注意力分数的放大幅度限制到什么程度，减少单个词元拿走大部分权重的情况。

**Real Effect / 实测体感变化**<br>
Under high gain, one token took over half the weight in 990 of 55,296 rows with the guard, down from 21,096 with QK-Norm.<br>
高增益压力测试共 55,296 行。单个词元占权重过半的行数从 QK-Norm 的 21,096 行降至 990 行。

**Honest Gap / 当前短板与边界**<br>
Prediction quality fell under stress (perplexity 25.6828 to 26.9718), and unguarded QK-Norm still won on ordinary data.<br>
压力下预测变差（困惑度从 25.6828 升至 26.9718），常规数据上也未超过原版 QK-Norm。

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Mean test perplexity at 2,048 bytes, three seeds. “Any” counts rows with a weight above one half. Ordinary and stress splits use different data; compare only within a split.<br>
上下文为 2,048 字节，测试困惑度取三个种子的均值。Any 统计存在单项权重过半的行数。常规和压力组数据不同，只在组内比较。

| Split / 分组 | Method / 方法 | Test PPL ↓ / 测试困惑度 ↓ | Any / rows / 过半行数 / 总行数 |
| --- | --- | --- | --- |
| Ordinary · 常规 | QK | 23.3636 | 0 / 27,648 |
| Ordinary · 常规 | Fixed | 23.6273 | 0 / 27,648 |
| Ordinary · 常规 | Learned | 23.3749 | 0 / 27,648 |
| Stress · 压力 | QK-8 | 25.6828 | 21,096 / 55,296 |
| Stress · 压力 | Learned-8 | 26.9718 | 990 / 55,296 |

**When to use / 适用场景**

- Compare a learned gain guard with fixed clipping. / 比较可学习增益保护和固定截断。
- Inspect peak attention on long causal windows. / 检查长因果窗口中的注意力峰值。

> **When not to use / 适用边界**<br>
> Use with both prediction and concentration metrics. At high initial gain the guard reduces majority rows from 21,096 to 990 but raises perplexity. On ordinary data it trails unguarded QK-Norm.<br>
> 应同时观察预测质量和注意力集中度。初始增益高时，保护机制把过半权重行数从 21,096 降到 990，却提高了困惑度；在常规数据上也没有超过无保护的 QK-Norm。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Tables 2–3 · N = 2048](paper/paper.tex#L489-L571) · [a04_certificate.json](evidence/a04_certificate.json) → `rows.context / stress`

Tables 2–3 · N = 2048 checked against a04_certificate.json (rows.context / stress). Archived release pytest: 112 passed. CPU example checked separately against the local wheel.<br>
Tables 2–3 · N = 2048 已与 a04_certificate.json（rows.context / stress）核对。归档发布版 pytest 通过 112 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/geom_stabilizer-0.3.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q code/tests
```

[Original pinned guide / 原始锁定说明](README.md)

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
