# A02 · cheby_muon v0.4.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a02) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/cheby_muon-0.4.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## Tier 2 · Conditional Prototype / 特定条件见效的研究原型

**Targets / 对标现有工具**<br>
Muon matrix updates, with AdamW as a training baseline.<br>
Muon 的矩阵更新步骤，以 AdamW 作训练对照。

**What Changed / 具体改了什么**<br>
Split a batch in two and compare the suggested updates. Cheby uses their disagreement to filter out noisy directions before updating the weights.<br>
把一批样本分成两半，各算一次更新方向。Cheby 根据两次结果的分歧，在更新权重前削弱噪声。

**Real Effect / 实测体感变化**<br>
On the controlled D problem, Cheby reduced squared error from AdamW’s 0.61776 to 0.23879, but Pure did better at 0.19951.<br>
在受控问题 D 上，Cheby 将平方误差从 AdamW 的 0.61776 降至 0.23879，但 Pure 更低，为 0.19951。

**Honest Gap / 当前短板与边界**<br>
On noisy C0, Cheby lost to AdamW (0.13926 vs 0.13323); neither test measures language model training speed.<br>
含噪任务 C0 上 Cheby 落后于 AdamW（0.13926 对 0.13323），两项测试均未测量语言模型训练速度。

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Step 150, independently tuned arms. C0 measures clean-response MSE after noisy training. D measures squared Frobenius distance to a three-spike matrix. The units differ.<br>
各方案独立调参，比较第 150 步。C0 在含噪训练后评估干净响应的均方误差；D 计算与三尖峰目标矩阵的 Frobenius 距离平方。两列量纲不同。

| Method / 方法 | C0 MSE ↓ / C0 均方误差 ↓ | D squared error ↓ / D 距离平方 ↓ |
| --- | --- | --- |
| Raw | 0.15193 | 0.89692 |
| AdamW | 0.13323 | 0.61776 |
| Gate | 0.11963 | 0.59452 |
| Pure | 0.16763 | 0.19951 |
| Cheby | 0.13926 | 0.23879 |

**When to use / 适用场景**

- Compare split-batch updates against AdamW on noisy regression. / 在含噪回归上比较分批更新与 AdamW。
- Test whether a spectral filter helps recover a low-rank target. / 测试谱滤波能否改善低秩目标的恢复。

> **When not to use / 适用边界**<br>
> Use on dense CPU matrices with meaningful noise estimates. Cheby trails Gate and AdamW on C-noisy-0 and trails Pure on D; D is a controlled quadratic, not language-model training.<br>
> 适用于能可靠估计噪声的稠密 CPU 矩阵。Cheby 在 C-noisy-0 上落后于 Gate 和 AdamW，在 D 上落后于 Pure；D 是受控二次问题，不能代表语言模型训练。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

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

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [Table 16 · C0 and D](paper/paper.tex#L1029-L1051) · [a02_certificate.json](evidence/a02_certificate.json) → `results.round3.cells`

Table 16 · C0 and D checked against a02_certificate.json (results.round3.cells). Archived release pytest: 115 passed. CPU example checked separately against the local wheel.<br>
Table 16 · C0 and D 已与 a02_certificate.json（results.round3.cells）核对。归档发布版 pytest 通过 115 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/cheby_muon-0.4.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
cd code
python -B -m pytest -p no:cacheprovider -q --import-mode=importlib tests
```

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
