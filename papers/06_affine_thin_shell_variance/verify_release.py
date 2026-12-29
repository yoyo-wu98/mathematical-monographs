#!/usr/bin/env python3
"""Run the original Paper 06 checker in an isolated legacy layout."""
from pathlib import Path
import tempfile, subprocess, shutil, sys
p = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as wd:
    dest = Path(wd)
    shutil.copyfile(p/"anc/verify_paper6.py", dest/"verify_paper6.py")
    guard, body = (p/"affine_thin_shell_variance.tex").read_bytes().split(b"\n",1)
    assert guard == rb"\ifx\XeTeXversion\undefined\pdfoutput=1\fi"
    # Only the legacy file name, engine guard and six nonprinting boundaries differ.
    text = body.decode()
    for anchor, before, after in [
        (r"\newcommand{\pVIE}", "BEGIN_CUSTOM_MACROS", ""),
        (r"\title[", "END_CUSTOM_MACROS", ""),
        (r"\maketitle", "", "BEGIN_BODY"),
        (r"\begin{thebibliography}{99}\raggedright", "END_BODY", "BEGIN_BIB"),
        (r"\end{thebibliography}", "END_BIB", "")]:
        assert text.count(anchor) == 1
        text = text.replace(anchor, ("% === "+before+" ===\n" if before else "") +
                            anchor + ("\n% === "+after+" ===" if after else ""))
    assert "".join(s for s in text.splitlines(True) if not s.startswith("% === ")).encode() == body
    (dest/"paper6_thin_shell_barycentric.tex").write_text(text)
    subprocess.run([sys.executable, "-B", "verify_paper6.py"], cwd=wd, check=True)
