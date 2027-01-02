"""lattice-opt verify | lattice-opt audit [--step D] [32 or more values]"""
import argparse
import json
import sys
import numpy as np
from .diagnostics import compare
from .formats import FORMATS, quantize, hadamard, spacing

def _argument(token):
    # argparse may classify -1e-3 as a short option before type=float.
    # A leading space is ignored by float, but only protect numeric tokens.
    if not isinstance(token,str):
        raise ValueError("text arguments required")
    if token.startswith("-"):
        try:
            float(token)
        except ValueError:
            pass
        else:
            return " "+token
    return token

def _finite(token):
    value=float(token)
    if not np.isfinite(value):
        raise argparse.ArgumentTypeError("finite number required")
    return value

def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("command",choices=["verify","audit"])
    parser.add_argument("--step",type=_finite,action="append")
    parser.add_argument("values",nargs="*",type=_finite)
    try:
        args=[_argument(s) for s in sys.argv[1:]]
    except ValueError as exc:
        parser.error(str(exc))
    a=parser.parse_intermixed_args(args)
    if a.command=="audit":
        if a.step and len(a.step)>1:
            parser.error("--step may be specified only once")
        step=a.step[0] if a.step else .01
        x=np.asarray(a.values or [6.]+[0.]*31)
        if len(x)%32:
            parser.error("provide a multiple of 32 values")
        try:
            print(json.dumps(compare(x,step),indent=2,allow_nan=False))
        except ValueError as exc:
            parser.error(str(exc))
    else:
        if a.step is not None or a.values:
            parser.error("verify takes no arguments; use audit for --step and values")
        np.testing.assert_equal(spacing(0.,"bf16"),2.**-133)
        np.testing.assert_equal(spacing(0.,"fp8"),2.**-9)
        z=np.arange(32.)
        for g in (16,32):
            np.testing.assert_allclose(hadamard(hadamard(z,g),g),z,atol=1e-12)
        for f in FORMATS:
            y=quantize(z,f)
            np.testing.assert_equal(quantize(y,f),y)
        print("PASS: scalar zero cells, orthogonality and four grid checks")

if __name__=="__main__":
    main()
