"""Build in a temporary copy; publish normalized metadata, no local paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

root = Path(__file__).resolve().parents[1]
out = root / "dist/ultrametric_router-0.4.0-py3-none-any.whl"
with TemporaryDirectory(prefix="a09-wheel-") as temp:
    src = Path(temp)
    shutil.copy2(root/"pyproject.toml",src)
    shutil.copytree(root/"ultrametric_router",src/"ultrametric_router",ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "-B", "-m", "pip", "--disable-pip-version-check", "wheel",
                    "--no-deps", "--no-build-isolation", "--no-cache-dir", "--no-index", "."],
                   cwd=src, env=dict(os.environ,SOURCE_DATE_EPOCH="946684800",TZ="UTC"),check=True)
    with zipfile.ZipFile(src/out.name) as original, zipfile.ZipFile(src/"clean.whl","w") as z:
        for name in sorted(original.namelist()):
            info = zipfile.ZipInfo(name,(2000,1,1,0,0,0))
            info.external_attr = 0o100644 << 16
            z.writestr(info,original.read(name),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(src/"clean.whl") as z:
        assert not z.testzip()
        for p in (root/"ultrametric_router").glob("*.py"):
            assert p.read_bytes()==z.read(str(p.relative_to(root)))
    out.parent.mkdir(exist_ok=True)
    shutil.copyfile(src/"clean.whl",out)
    raw = out.read_bytes()
    print(out,len(raw),hashlib.sha256(raw).hexdigest(),repr(raw[:32]))
