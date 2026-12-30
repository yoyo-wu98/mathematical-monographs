"""Private offline wheel build and isolated installation test."""
from pathlib import Path
import shutil
import os
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'arb_tensor_engine-0.3.0-py3-none-any.whl'


def run(*args, cwd):
    subprocess.run([sys.executable,'-I','-B',*map(str,args)],cwd=cwd,check=True)


if __name__=='__main__':
    os.environ['SOURCE_DATE_EPOCH'] = '1704067200'
    os.environ['PIP_CONFIG_FILE'] = os.devnull
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp)
        shutil.copy(ROOT/'pyproject.toml',path)
        shutil.copytree(ROOT/'arb_tensor_engine',path/'arb_tensor_engine',
                        ignore=shutil.ignore_patterns('__pycache__'))
        run('-m','pip','--isolated','--disable-pip-version-check','--no-cache-dir',
            'wheel','--no-deps','--no-index','--no-build-isolation',
            '--wheel-dir',ROOT/'dist','.',cwd=path)
        wheel = ROOT/'dist'/NAME
        with zipfile.ZipFile(wheel) as z:
            for f in (ROOT/'arb_tensor_engine').glob('*.py'):
                if z.read('arb_tensor_engine/'+f.name)!=f.read_bytes():
                    raise ValueError(f.name)
        run('-m','pip','--isolated','--disable-pip-version-check','--no-cache-dir',
            'install','--no-compile','--no-index','--no-deps','--target',path/'installed',
            wheel,cwd=path)
        run('-S','-c',"import sys; sys.path.insert(0,'installed'); "
            "import arb_tensor_engine as a; print(a.__version__,a.__file__); "
            "import unittest; unittest.main(module=None,argv=['test','discover','-s',sys.argv[1]])",
            ROOT/'tests',cwd=path)
