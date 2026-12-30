"""Support root, code/ and basename-only runs without installing a package."""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name=="tests" else HERE
if (ROOT/"dyadic_muon").is_dir():
    sys.path.insert(0,str(ROOT))
else:
    sys.path.insert(0,str(next(ROOT.rglob("dyadic_muon-0.3.0-*.whl"))))
sys.path.insert(0,str(ROOT/"code" if (ROOT/"code").is_dir() else ROOT))

if (ROOT/"__init__.py").is_file() and (ROOT/"paper.tex").is_file():
    # In a flat directory literally named code/, pytest imports code.conftest
    # before loading pdb. Its parent package then shadows the stdlib code
    # module. Supply the real stdlib public API without replacing the package.
    parent = sys.modules.get("code")
    if parent is not None and getattr(parent,"__file__",None)==str(ROOT/"__init__.py"):
        import sysconfig
        path = Path(sysconfig.get_path("stdlib"))/"code.py"
        spec = importlib.util.spec_from_file_location("_stdlib_code",path)
        console = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(console)
        for name in console.__all__:
            setattr(parent,name,getattr(console,name))

    # A basename extraction in a directory with a hyphen has no Python
    # package name. Pytest still imports its initializer as "__init__".
    # Load that real file with a package context for the relative imports.
    spec = importlib.util.spec_from_file_location("__init__",ROOT/"__init__.py",
                                                   submodule_search_locations=[str(ROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    import dyadic_muon
    assert ".whl" in dyadic_muon.__file__
