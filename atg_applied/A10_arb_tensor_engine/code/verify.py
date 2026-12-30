"""Workspace alias for the same neutral invocation used in the archive."""
from pathlib import Path
from runpy import run_path

if __name__=='__main__':
    run_path(str(Path(__file__).with_name('verify_a10.py')),run_name='__main__')
