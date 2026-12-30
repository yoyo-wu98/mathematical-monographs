# Production Python engines · v3.0.0

These are the eleven locked wheels paired with F01 and A01–A10. The full set requires Python 3.11 or newer. Use a virtual environment with pip and CPU-compatible dependencies. The engines share NumPy, SciPy, PyTorch, Transformers and mpmath across the collection; pip resolves each wheel’s declared requirements.

## Install from a checkout

Run from the repository root. Choose **one** installation command.

```bash
pip install wheels/*.whl
```

Alternatively, [install_all.sh](install_all.sh) checks every local SHA-256 before invoking pip. It works from any directory; set `PYTHON` to select the interpreter.

```bash
./wheels/install_all.sh --local --check  # check files only
./wheels/install_all.sh --local          # check, then install
```

## Locked wheels

| Paper | Package | Version | What it solves | SHA-256 |
| --- | --- | --- | --- | --- |
| F01 | [`bw_precond`](bw_precond-3.10.0-py3-none-any.whl) | 3.10.0 | Calibrate dual preconditioners and measure grouped FP4 rounding error. | `733c7f8167c0c966c98d179766a0a7fc26f96e7f2628af4b1c06e4a185cd29dc` |
| A01 | [`kv_geom_cache`](kv_geom_cache-0.4.0-py3-none-any.whl) | 0.4.0 | Compress attention keys and values under a cache budget. | `886f60c971427eb17083f151183ab34662fc2a0b03821093219b66daeb829e0d` |
| A02 | [`cheby_muon`](cheby_muon-0.4.0-py3-none-any.whl) | 0.4.0 | Filter noisy matrix updates with Chebyshev polynomials. | `48e883a96099d1940567060dd7c28ccd0e5e719729d4f6bba15681cfc37e40d8` |
| A03 | [`lambert_rlvr`](lambert_rlvr-0.3.0-py3-none-any.whl) | 0.3.0 | Allocate a finite verification budget and monitor collapse. | `bcd425a462e936f9ba4b853dd4dd4eec0208162600a9cfd057a8a5bf1f66461f` |
| A04 | [`geom_stabilizer`](geom_stabilizer-0.3.0-py3-none-any.whl) | 0.3.0 | Guard attention gains and damp unstable polar updates. | `df3b9378ad684fed8bc99fc2d54091271c4e1bfadab3f361b5f1714d9f67e6eb` |
| A05 | [`skip_cayley_ssm`](skip_cayley_ssm-0.3.0-py3-none-any.whl) | 0.3.0 | Route tokens between recurrent memory and an exact cache. | `eb5a91e5ed1d9f4218576d095c0777d0a5782893a4d98816885d3617547c69a1` |
| A06 | [`tri_quant`](tri_quant-0.2.1-py3-none-any.whl) | 0.2.1 | Balance three-factor projections and test low-bit rounding. | `0f6319beff31fb8fde4069bdb1129d29960f1e792801f71152430fa392fe138b` |
| A07 | [`dyadic_muon`](dyadic_muon-0.3.0-py3-none-any.whl) | 0.3.0 | Compare low-precision matrix stores and polar repair. | `960263e90741c3bcf6a56430bb7d9e149a3b53029eafab86b245efd2b65c6689` |
| A08 | [`tt_shampoo`](tt_shampoo-0.3.3-py3-none-any.whl) | 0.3.3 | Precondition with tensor trains and diagnose curvature error. | `88b30145f6110315ed8dd7cf18f10d2caf2a54a3081a3a134e9a22c5590c2f9f` |
| A09 | [`ultrametric_router`](ultrametric_router-0.4.0-py3-none-any.whl) | 0.4.0 | Budget prefix reads and balance hierarchical expert routing. | `f89fadba1d034a74443b794e4f98849918ced4fe0f5536eb3162f54518c7bfe1` |
| A10 | [`arb_tensor_engine`](arb_tensor_engine-0.3.0-py3-none-any.whl) | 0.3.0 | Replay finite-state hedge placement and partial fills offline. | `79b2fd3bdf1384317f6dc37556c241c6a83f31a14adbd6c75925b1a50bd91203` |

## Install from GitHub Releases

These commands target the v3.0.0 assets and require the release to be published. `./wheels/install_all.sh --release` sends all eleven URLs with SHA-256 fragments to pip. Use `--release --check` to print the pinned URLs without downloading them.

To install just one package, copy its line:

```bash
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/kv_geom_cache-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/cheby_muon-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/lambert_rlvr-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/geom_stabilizer-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tri_quant-0.2.1-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/dyadic_muon-0.3.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tt_shampoo-0.3.3-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/ultrametric_router-0.4.0-py3-none-any.whl
pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl
```

## Verify the imports

Each line imports one public entry point. These imports were tested using Python 3.13.5 with all eleven wheels installed into an isolated target and dependencies supplied by the CPU environment.

```python
from bw_precond import BWLinear
from kv_geom_cache import KVGeomCache
from cheby_muon import ChebySoftPolarMuon
from lambert_rlvr import LambertBellmanScheduler
from geom_stabilizer import GeomAttentionGuard
from skip_cayley_ssm import SkipCayleyHybridBlock
from tri_quant import balance_qkv
from dyadic_muon import DyadicMuon
from tt_shampoo import TTShampoo
from ultrametric_router import UltrametricMoERouter
from arb_tensor_engine import Book
```

Check installed versions against the table:

```python
from importlib.metadata import version

expected = {
  "bw_precond": "3.10.0",
  "kv_geom_cache": "0.4.0",
  "cheby_muon": "0.4.0",
  "lambert_rlvr": "0.3.0",
  "geom_stabilizer": "0.3.0",
  "skip_cayley_ssm": "0.3.0",
  "tri_quant": "0.2.1",
  "dyadic_muon": "0.3.0",
  "tt_shampoo": "0.3.3",
  "ultrametric_router": "0.4.0",
  "arb_tensor_engine": "0.3.0"
}
for name, wanted in expected.items():
    installed = version(name)
    if installed != wanted:
        raise RuntimeError(f"{name}: expected {wanted}, got {installed}")
    print(name, installed)
```

[Manuscripts, source packages and verification scopes](../README.md) · [MIT for code and engines](../LICENSE)
