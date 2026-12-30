"""Support a structured tree and an extraction flattened to unique basenames."""
import importlib.util
from pathlib import Path
import sys
import types

base = Path(__file__).resolve().parent
root = base.parent if base.name=="tests" else base
bench = root/"benchmarks" if (root/"benchmarks").is_dir() else root
sys.path[:0] = [str(root),str(bench)]
if not (root/"skip_cayley_ssm").is_dir():
    spec = importlib.util.spec_from_file_location("skip_cayley_ssm",root/"__init__.py",
                                                  submodule_search_locations=[str(root)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
pkg = types.ModuleType("benchmarks")
pkg.__path__ = [str(bench)]
sys.modules["benchmarks"] = pkg
