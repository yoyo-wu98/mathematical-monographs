# A03 · lambert_rlvr v0.3.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a03) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/lambert_rlvr-0.3.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 1 · Practical Gain Verified / 已有明确实测工程增益

**Targets / 对标现有工具**<br>
Best-of-N selection with full RLVR verification of candidate answers.<br>
Best-of-N 选答及 RLVR 对候选答案的逐一验证。

**What Changed / 具体改了什么**<br>
Check answers one at a time. Stop when the verifier scores give enough evidence to choose, instead of always ranking every answer.<br>
逐个检查候选答案。验证器的分数足以支持选择时就停止，无需每次都给所有答案打分。

**Real Effect / 实测体感变化**<br>
On replayed math questions, early stopping used 11.40 checks per request instead of 16.00. The pass rate fell from 33.47% to 32.48%.<br>
回放数学题时，提前停止把每题平均验证次数从 16.00 次降至 11.40 次，通过率从 33.47% 降至 32.48%。

**Honest Gap / 当前短板与边界**<br>
The saving depends on reliable scores; replay does not establish a speedup or a training gain online.<br>
节省调用依赖可靠的评分，回放无法证明在线提速或训练效果提升。

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Native math replay with replacement. Pass is a percentage; checks are means per request. Ranked and LLR-all tie. The Bellman example below solves a separate small search problem.<br>
原生数学评分有放回回放。通过率以百分比计，检查次数按请求取均值。完整排序与 LLR-all 持平。下方 Bellman 示例单独求解小规模搜索问题。

| Policy / 策略 | Pass (%) ↑ / 通过率 (%) ↑ | Checks/request ↓ / 次/请求 ↓ |
| --- | --- | --- |
| BoN-1 | 29.74 | 16.00 |
| Ranked | 33.47 | 16.00 |
| Prefix-8 | 32.41 | 8.00 |
| LLR-early | 32.48 | 11.40 |

**When to use / 适用场景**

- Compute exact risk for a small serial search budget. / 为小预算串行搜索计算精确风险。
- Compare stopping policies on already scored traces. / 在已有评分轨迹上比较停止策略。

> **When not to use / 适用边界**<br>
> Use when the verifier score has been calibrated. Early stopping trails full ranking here; the native code syntax proxy cannot distinguish mixed pools. Replay is not an online training gain.<br>
> 适合验证分数已校准的场景。这里提前停止的通过率低于完整排序；原生代码语法代理无法区分混合候选池。回放结果不能当作在线训练收益。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Table 6 · math-native](paper/paper.tex#L723-L764) · [a03_certificate.json](evidence/a03_certificate.json) → `tables.bootstrap`

Table 6 · math-native checked against a03_certificate.json (tables.bootstrap). Archived release pytest: 73 passed. CPU example checked separately against the local wheel.<br>
Table 6 · math-native 已与 a03_certificate.json（tables.bootstrap）核对。归档发布版 pytest 通过 73 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/lambert_rlvr-0.3.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
cd code/snapshot
python -B -m pytest -p no:cacheprovider -q tests
```

[Original pinned guide / 原始锁定说明](README.md)

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
