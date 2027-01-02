"""Command-line diagnostics and a small CPU calibration benchmark."""
import argparse
import json
import math
import numpy as np
from .diagnostics import audit, stall_threshold, _ThresholdRangeError
from .optimizers import EuclideanGD, PolarMuon


def main(argv=None):
    p = argparse.ArgumentParser(prog="geo-minimax-opt")
    commands = p.add_subparsers(dest="cmd", required=True)
    a = commands.add_parser("audit", help="audit a gradient (.npy) or identity")
    a.add_argument("path", nargs="?")
    a.add_argument("--L", type=float, default=1.)
    a.add_argument("--fmt", default="bf16")
    a.add_argument("--x", type=float, default=1.5)
    a.add_argument("--lr", type=float, default=1.)
    b = commands.add_parser("benchmark", help="flat rank quadratic, L_op=1")
    b.add_argument("--rank", type=int, default=8)
    b.add_argument("--steps", type=int, default=4)
    args = p.parse_args(argv)
    if args.cmd == "audit":
        g = np.load(args.path, allow_pickle=False) if args.path else np.eye(4)
        result = audit(g, args.L)
        def threshold(d):
            try:
                return float(stall_threshold(args.x, args.lr, args.fmt, d))
            except _ThresholdRangeError as error:
                return error.kind
        neg, pos = threshold(-1), threshold(1)
        result.update(threshold_neg_dir=neg, threshold_pos_dir=pos)
        if args.x == 0:
            result["symmetric_zero_threshold"] = neg
        else:
            result["inward_threshold"], result["outward_threshold"] = (
                (neg, pos) if args.x > 0 else (pos, neg))
        result = {k: "infinite" if isinstance(v, float) and math.isinf(v) else v
                  for k, v in result.items()}
    else:
        n = args.rank
        if not (1 <= n <= 1024 and args.steps > 0):
            p.error("rank must be 1..1024 and steps positive")
        result = {}
        for label, opt in [("gd", EuclideanGD()), ("polar", PolarMuon(L=1))]:
            x = np.eye(n)
            for _ in range(args.steps):
                x = opt.step(x, x/n)
            result[label+"_final_loss"] = float(np.sum(x*x)/(2*n))
    print(json.dumps(result, indent=2, allow_nan=False))
