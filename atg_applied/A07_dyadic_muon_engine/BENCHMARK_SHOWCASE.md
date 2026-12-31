# A07 · dyadic_muon v0.3.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a07) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/dyadic_muon-0.3.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 2 · Conditional Prototype / 特定条件见效的研究原型

**Targets / 对标现有工具**<br>
Muon with full-precision momentum or a low-cost update (Cheap).<br>
使用全精度动量的 Muon，以及简化更新方案 Cheap。

**What Changed / 具体改了什么**<br>
Simulate storing the running update in fewer bits. Compare a cheap correction with a fuller one that checks how many independent directions remain.<br>
模拟用更少的位数保存累积更新，比较简化修正和会检查剩余独立方向数量的完整修正。

**Real Effect / 实测体感变化**<br>
On Alice, Full lowered prediction loss from 2.2612 to 2.2478 nats vs Cheap. On Austen it raised loss from 2.2390 to 2.2467.<br>
与 Cheap 相比，Full 在 Alice 上把预测损失从 2.2612 降至 2.2478 纳特，在 Austen 上却从 2.2390 升至 2.2467 纳特。

**Honest Gap / 当前短板与边界**<br>
Both paired intervals include zero, so the CPU simulation shows neither a reliable win nor a hardware speedup.<br>
两组配对差值区间都包含零，CPU 模拟未证实稳定优势或硬件提速。

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Held-out cross-entropy at 144 steps, five paired seeds per text. Austen also uses a larger model. Compare methods within each task; the difference between tasks cannot be attributed to text alone.<br>
第 144 步的留出集交叉熵，每项任务五个配对种子。Austen 还使用了更大的模型。仅在各任务内比较方法，跨任务差异不能只归因于文本。

| Method / 方法 | Alice (nats) ↓ / Alice（纳特）↓ | Austen (nats) ↓ / Austen（纳特）↓ |
| --- | --- | --- |
| FP32 | 2.2442 | 2.2176 |
| BSR | 2.2448 | 2.2085 |
| Cheap | 2.2612 | 2.2390 |
| NoRank | 2.2522 | 2.2486 |
| Full | 2.2478 | 2.2467 |

**When to use / 适用场景**

- Compare a short polynomial schedule with rank checks. / 比较短多项式方案与秩检查。
- Track logical packed bytes separately from decoded state. / 分别记录打包后的逻辑字节数与解码状态大小。

> **When not to use / 适用边界**<br>
> Use for CPU simulation, not hardware speed claims. Full beats Cheap in mean on Alice but loses on Austen; the paired intervals for this comparison include zero on both texts. BSR beats Full on Austen.<br>
> 用于 CPU 模拟，不能据此声称硬件提速。Full 的均值在 Alice 上优于 Cheap，在 Austen 上落后；两组配对区间均包含零。Austen 上 BSR 也优于 Full。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Held-out Alice / Austen · test](paper/paper.tex#L1376-L1466) · [a07_certificate.json](evidence/a07_certificate.json) → `tables.Alice / Austen`

Held-out Alice / Austen · test checked against a07_certificate.json (tables.Alice / Austen). Archived release pytest: 65 passed. CPU example checked separately against the local wheel.<br>
Held-out Alice / Austen · test 已与 a07_certificate.json（tables.Alice / Austen）核对。归档发布版 pytest 通过 65 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/dyadic_muon-0.3.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q tests
```

[Original pinned guide / 原始锁定说明](README.md)

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
