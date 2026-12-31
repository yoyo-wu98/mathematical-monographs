# A10 · arb_tensor_engine v0.3.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a10) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 3 · Diagnostic & Pitfall Audit / 避坑诊断与负面证伪工具

**Targets / 对标现有工具**<br>
Order-book backtests that assume every leg of a hedge fills immediately.<br>
假定对冲各笔订单都能立即成交的订单簿回测。

**What Changed / 具体改了什么**<br>
Replay partial fills and delayed exits. Compare a joint reserve rule with one based on observed fills when one side remains open.<br>
回放部分成交和延迟退出，检查单边未成交时，联合预留规则和按经验预留的规则各剩多少现金。

**Real Effect / 实测体感变化**<br>
In the base simulation, final cash was 22.19585 for the joint rule and 22.59440 for the empirical rule. Capped, delayed exits pushed both below zero (−11.654 and −7.385).<br>
基础模拟中，联合规则和经验规则的期末现金分别为 22.19585 和 22.59440；限量且延迟退出时，两者均转负（−11.654 和 −7.385）。

**Honest Gap / 当前短板与边界**<br>
These are synthetic cash balances, not market returns; the engine has no live exchange connection.<br>
这里只报告模拟现金余额，不代表市场收益，也没有接入实盘交易所。

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Total cash in model units. Compare the joint allowance rule with a prefix-trained empirical rule on the original 1,024-episode suffix. The burst stress uses a different generator, finite reverse depth and a delayed exit; compare within rows.<br>
按模型单位汇总现金。在原始 1,024 个后缀情景中，对比联合预留规则和用前缀训练的经验规则。突发压力组更换了生成器，并限制反向深度、延迟退出；仅在行内比较。

| Scenario / 情景 | Joint cash ↑ / 联合现金 ↑ | Empirical cash ↑ / 经验现金 ↑ |
| --- | --- | --- |
| Base · 基础 | 22.19585 | 22.59440 |
| Instant · 即时 | 29.93835 | 28.89185 |
| Capped burst · 突发封顶 | -11.654 | -7.385 |

**When to use / 适用场景**

- Test how disappearing depth changes a multi-leg fill. / 检查盘口深度消失对多腿成交的影响。
- Stress a reserve rule under delayed liquidation. / 在延迟平仓条件下对准备金规则进行压力测试。

> **When not to use / 适用边界**<br>
> Use only for synthetic scenario analysis. Instant delivery reverses the original ranking; under capped delayed exits both rules lose money. There is no live exchange adapter and these totals are not market returns.<br>
> 仅适用于合成情景分析。即时交割逆转原排序；延迟退出且剩余损失封顶时，两种规则都亏损。没有实盘交易所适配器，现金合计不代表市场收益。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Original suffix / capped burst](paper/paper.tex#L1004-L1034) · [Capped burst](paper/paper.tex#L1126-L1166) · [a10_certificate.json](evidence/a10_certificate.json) → `results.scenarios`

Original suffix / capped burst checked against a10_certificate.json (results.scenarios). Archived release pytest: 94 passed. CPU example checked separately against the local wheel.<br>
Original suffix / capped burst 已与 a10_certificate.json（results.scenarios）核对。归档发布版 pytest 通过 94 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/arb_tensor_engine-0.3.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q tests
```

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
