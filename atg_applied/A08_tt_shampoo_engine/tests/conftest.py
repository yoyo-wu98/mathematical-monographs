"""Only a flattened extraction loses the package directory. Use its own wheel."""
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
wheel=here/'tt_shampoo-0.3.3-py3-none-any.whl'
if wheel.is_file() and (here/'verify.py').is_file():
    sys.path.insert(0,str(wheel))
    # Pytest may collect this flattened __init__.py as package "code".
    # Preserve that package for collection, but expose stdlib code's public
    # API to pdb in this test process only.
    shadow=sys.modules.get("code")
    if getattr(shadow,"__file__",None) and Path(shadow.__file__).resolve()==here/"__init__.py":
        import runpy
        import sysconfig
        std=runpy.run_path(str(Path(sysconfig.get_path("stdlib"))/"code.py"))
        for key in std["__all__"]:
            setattr(shadow,key,std[key])
