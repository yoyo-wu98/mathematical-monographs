"""Explicit local build of the optional CPU kernel; no automatic compilation."""
import argparse
from pathlib import Path
import subprocess

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('Use a fresh output path')
    subprocess.run(['cc', '-std=c11', '-O3', '-ffp-contract=off',
                    '-fPIC', '-shared', str(Path(__file__).with_name('decode.c')),
                    '-o', str(args.output.resolve()), '-lm'], check=True)
    from .native import Decode64
    Decode64(args.output)
    print(args.output.resolve(), args.output.stat().st_size)
