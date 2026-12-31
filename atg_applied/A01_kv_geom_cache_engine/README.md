# A01 · kv_geom_cache v0.4.0

[**Paper / 论文**](paper/paper.pdf) · [**Showcase / 总览**](../../wheels/README.md#a01) · [**v3.0.0 ↓ Wheel**](https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/kv_geom_cache-0.4.0-py3-none-any.whl) · [**SVG**](docs/benchmark_chart.svg)

## What it does / 核心用途

Store attention keys and values in fewer bits and measure what changes when the model reads them.<br>
用更少的位数存储注意力键和值，测量模型读取时产生的误差。

**Test MSE: 0.0009585157 → 0.0004520981 (KIVI4 → Geom4)**<br>
**测试均方误差：KIVI4 → Geom4，0.0009585157 → 0.0004520981**

## Visual benchmark results / 可视化评测结果

![Benchmark Chart](docs/benchmark_chart.svg)

## Evaluated benchmarks & honest boundaries / 实测评测表与适用边界

Qwen2.5-0.5B, 8,192-token prefix. The paper averages attention-output coordinate MSE across three layers. Geom4 combines several changes; this comparison does not isolate key scaling.<br>
Qwen2.5-0.5B，前缀长 8,192 个词元。论文对三层注意力输出的逐坐标均方误差取平均。Geom4 同时改变多项设置，无法单独归因于键缩放。

| Trace / 轨迹 | Codec / 编码 | Coordinate MSE ↓ / 坐标均方误差 ↓ |
| --- | --- | --- |
| Test · 测试 | KIVI4 | 0.0009585157 |
| Test · 测试 | Geom4 | 0.0004520981 |
| Earlier · 早期验证 | KIVI4 | 0.001074914 |
| Earlier · 早期验证 | Geom4 | 0.001329766 |

**When to use / 适用场景**

- Check attention error before extending a decoder context. / 扩展解码器上下文前检查注意力误差。
- Account for codes, metadata and scratch separately under a memory cap. / 在内存上限下分别核算编码、元数据与临时空间。

> **When not to use / 适用边界**<br>
> Use for trace-level comparisons. On the earlier validation trace Geom4 is worse than KIVI4; lower output MSE on the matched test does not guarantee better retrieval, fewer resident bytes or faster decoding.<br>
> 适合按轨迹比较。在较早的验证轨迹上 Geom4 落后于 KIVI4；匹配测试的输出误差较低，不能保证检索更准、常驻内存更少或解码更快。

## 1-minute quick start / 一分钟上手

In a Python 3.11+ CPU environment, use the release URL once published or install the local wheel below.<br>
使用 Python 3.11+ CPU 环境。发布后可用以下链接，发布前可安装文末的本地 wheel。

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/kv_geom_cache-0.4.0-py3-none-any.whl
```

Append one batch and inspect retained bytes. This uses the default codec, not the paper’s calibrated Geom4 recipe.<br>
追加一批数据并查看常驻字节数。示例使用默认编码，未加载论文校准后的 Geom4 方案。

```python
import torch
from kv_geom_cache import KVGeomCache

cache = KVGeomCache(bits=4, group=32, residual=32)
x = torch.linspace(-1, 1, 96 * 64).reshape(1, 1, 96, 64)
keys, values = cache.update(x, x.flip(-1), layer_idx=0)
print(keys.shape, cache.storage())
```

## Verification & paper / 核验与论文

[Paper / 论文](paper/paper.pdf) · [§4 · test / earlier, N = 8192](paper/paper.tex#L753-L780) · [a01_certificate.json](evidence/a01_certificate.json) → `tex_rows.test / earlier`

§4 · test / earlier, N = 8192 checked against a01_certificate.json (tex_rows.test / earlier). Archived release pytest: 63 passed. CPU example checked separately against the local wheel.<br>
§4 · test / earlier, N = 8192 已与 a01_certificate.json（tex_rows.test / earlier）核对。归档发布版 pytest 通过 63 项。CPU 示例另用本地 wheel 验证。

From this directory, with pytest available / 在本目录下运行，需安装 pytest：

```bash
python -m pip install ../../wheels/kv_geom_cache-0.4.0-py3-none-any.whl
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1
cd code
python -B -m pytest -p no:cacheprovider -q --import-mode=importlib tests
```

The public paper is signed. Anonymous review inputs are not included; this is a table check, not a full certificate rerun.<br>
公开版论文已署名，不含匿名评审输入。本页核对表格，未重跑完整证书。
