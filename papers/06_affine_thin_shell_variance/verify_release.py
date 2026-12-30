#!/usr/bin/env python3
"""Replay the locked R5 verifier with original names and unmodified input bytes."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix="paper6-replay-") as temp:
    folder = Path(temp)
    for name in ("verify_paper6.py", "certificate_manifest.json"):
        shutil.copyfile(root / "anc" / name, folder / name)
    shutil.copyfile(root / "affine_thin_shell_variance.tex",
                    folder / "paper6_thin_shell_barycentric.tex")
    subprocess.run([sys.executable, "-B", "verify_paper6.py"], cwd=folder, check=True)
