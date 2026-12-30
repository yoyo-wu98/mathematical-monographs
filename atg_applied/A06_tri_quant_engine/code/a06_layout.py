"""Fixed logical names; no output paths are taken from the certificate."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import sys

WHEEL='dist/tri_quant-0.2.1-py3-none-any.whl'
PKG=['tri_quant/'+k+'.py' for k in '__init__ modules dyadic_align gauge_3way'.split()]
FILES=['README.md','pyproject.toml','requirements.lock','tests/test_tri_quant.py',
       'blind/paper.tex','blind/paper.pdf','code/verify_a06.py','code/report.py',
       'code/reductions.py','code/a06_layout.py',WHEEL,*PKG,'benchmarks/mx.c',
       *['benchmarks/'+k+'.py' for k in 'paired clean controlled real cross corpus intervene primary transfer confirm fast independent'.split()],
       *['evidence/'+k+'.json' for k in 'real clean controlled cross discovery confirm inputs primary sensitivity transfer independent paired'.split()],
       *['evidence/full_'+k+'.jsonl' for k in ('fp','safe','smooth')],
       *['evidence/'+k+'.md' for k in ('protocol','extension','confirmation')]]

MEMBERS = FILES + ['evidence/a06_certificate.json']
HERE = Path(__file__).resolve().parent


def activate():
    global _scratch
    if (HERE/'verify_a06.py').is_file() and (HERE/'report.py').is_file() and (
            HERE/'a06_certificate.json').is_file():
        # Reconstitute a basename-only extraction without modifying the input.
        names = {Path(k).name:k for k in MEMBERS}
        if len(names)!=len(MEMBERS) or {p.name for p in HERE.iterdir()}!=set(names):
            raise ValueError('unexpected or missing member')
        _scratch = TemporaryDirectory(prefix='tri-verify-')
        root = Path(_scratch.name)
        for name, path in names.items():
            src = HERE/name
            if src.is_symlink() or not src.is_file():
                raise ValueError('unexpected link or non-file')
            (root/path).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,root/path)
    else:
        root = HERE.parent
    sys.path[:0] = [str(root), str(root/'code')]
    return root


ROOT = activate()
