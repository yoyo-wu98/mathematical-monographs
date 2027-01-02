"""Audit one real .npy or comma-delimited text matrix."""
import argparse
import json
import warnings
import zipfile
from decimal import Decimal, InvalidOperation
import numpy as np
from .spectral_gate import audit, SpectralGate


def _token(token):
    # Text denotes binary64 literals. Do not silently round integer data
    # (including scientific notation) or replace a nonzero by zero.
    if isinstance(token, bytes):
        token = token.decode("ascii")
    try:
        # float enforces separators between digits; Decimal alone strips
        # even misplaced underscores. Keep the original text for loss checks.
        f = float(token)
        value = Decimal(token)
        if (not value.is_finite() or not np.isfinite(f) or (value and not f)
                or (value == value.to_integral_value() and value != f)):
            raise ValueError("invalid or lossy binary64 literal")
        return f
    except InvalidOperation as exc:
        raise ValueError("invalid numeric literal") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix")
    parser.add_argument("--tau", type=_token, default=1.25)
    args = parser.parse_args()
    try:
        if args.matrix.lower().endswith(".npy"):
            g = np.load(args.matrix, allow_pickle=False)
            if isinstance(g, np.lib.npyio.NpzFile):
                g.close()
                raise ValueError("expected a single NPY matrix")
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "loadtxt: input contained no data")
                g = np.loadtxt(args.matrix, delimiter=",", ndmin=2, converters=_token)
        gate = SpectralGate(tau=args.tau, hysteresis=0.)
        print(json.dumps(dict(audit(g), route=gate.route(g),
                              s_hat=gate.estimates[0].s_hat,
                              interval_U=gate.estimates[0].upper_gain)))
    except (EOFError, OSError, ValueError, TypeError, OverflowError, zipfile.BadZipFile) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
