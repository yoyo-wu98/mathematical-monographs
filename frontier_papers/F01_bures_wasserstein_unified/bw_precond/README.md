# F01 · bw_precond v3.10.0

[**Paper / 论文**](../unified_flagship.pdf) · [**Showcase / 总览**](../../../wheels/README.md#f01) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## What it does / 核心用途

Choose a scale for grouped FP4 rounding before deploying a linear layer.<br>
在线性层部署前，比较分组 FP4 舍入的缩放策略。

**MX error: 0.0132187623 → 0.0126931777 (max → RMS)**<br>
**MX 误差：最大值 → RMS，0.0132187623 → 0.0126931777**

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Compare policies within a format. D is Gaussian mean squared error per scalar, displayed to ten decimal places; (1) and (2) are different NV scaling definitions.<br>
在同一格式内比较策略。D 为高斯分布下每个标量的均方误差，显示到小数点后十位；(1) 与 (2) 对应不同的 NV 缩放定义。

| Format / 格式 | Scale / 缩放 | Scalar MSE ↓ / 标量均方误差 ↓ |
| --- | --- | --- |
| MXFP4 / 32 | Max | 0.0132187623 |
| MXFP4 / 32 | RMS | 0.0126931777 |
| NVFP4 / 16 | Max | 0.0090452628 |
| NVFP4 / 16 | RMS (1) | 0.0121325674 |
| NVFP4 / 16 | RMS (2) | 0.0121323313 |

**When to use / 适用场景**

- Compare maximum and RMS scales on calibration tensors. / 在校准张量上比较最大值与均方根缩放。
- Check how a dual coordinate change affects a rounded dot product. / 检查对偶坐标变换对舍入后点积的影响。

> **When not to use / 适用边界**<br>
> Use these certified integrals for independent standard Gaussian blocks. RMS reduces MXFP4 error but increases unit-gain NVFP4 error; neither predicts model perplexity or hardware throughput.<br>
> 这些认证积分仅适用于独立标准高斯分块。RMS 降低 MXFP4 误差，却增大单位增益 NVFP4 误差；不能据此推断模型困惑度或硬件吞吐量。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl
```

Round the same CPU tensor twice and print reconstruction MSE.<br>
对同一个 CPU 张量做两次量化，打印重建均方误差。

```python
import torch
from bw_precond import quantize_mxfp4

x = torch.linspace(-2, 2, 64).reshape(2, 32)
for mode in ("ocp", "rms"):
    restored = quantize_mxfp4(x, mode=mode)
    print(mode, (restored - x).square().mean().item())
```

## Verification & paper / 核验与论文

[Paper / 论文](../unified_flagship.pdf) · [B3 · Table 1](../unified_flagship.tex#L1338-L1376) · [unified_certificate.json](../anc/unified_certificate.json) → `native_table.cells`

B3 · Table 1 checked against unified_certificate.json (native_table.cells). Archived R12 pytest: 450 passed. CPU example checked separately against the local wheel.<br>
B3 · Table 1 已与 unified_certificate.json（native_table.cells）核对。归档 R12 pytest 通过 450 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../../wheels/bw_precond-3.10.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -p no:cacheprovider -q tests
```

[R12 engine certificate / 引擎证书](evidence/engine_certificate_r12.json) · [Replay / 复核](../../../README.md#replay-the-f01-engine-certificate)
