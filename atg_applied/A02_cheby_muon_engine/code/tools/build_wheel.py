"""Build a deterministic pure-Python wheel without an external build backend."""
import base64
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = "cheby_muon-0.4.0.dist-info"
NAME = "cheby_muon-0.4.0-py3-none-any.whl"


def build():
    entries = {str(p.relative_to(ROOT)):p.read_bytes() for p in sorted((ROOT/"cheby_muon").glob("*.py"))}
    assert b'__version__ = "0.4.0"' in entries["cheby_muon/__init__.py"]
    entries[DIST+"/METADATA"] = (
        "Metadata-Version: 2.1\nName: cheby-muon\nVersion: 0.4.0\n"
        "Summary: CPU matrix updates with split-gradient noise calibration\n"
        "Requires-Python: >=3.10\nRequires-Dist: torch>=2.2\n\n").encode()
    entries[DIST+"/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: stdlib\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    rec = ""
    for name,raw in entries.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
        rec += f"{name},sha256={digest},{len(raw)}\n"
    entries[DIST+"/RECORD"] = (rec+DIST+"/RECORD,,\n").encode()
    out = ROOT/"dist"/NAME
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out,"w") as z:
        for name,data in sorted(entries.items()):
            zi = zipfile.ZipInfo(name)
            zi.create_system = 3
            zi.external_attr = 0o100644<<16
            z.writestr(zi,data,compress_type=8,compresslevel=9)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None and all(z.read(n)==v for n,v in entries.items())
    print(out.name,len(out.read_bytes()),hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    build()
