"""Conditional cell diagnostics; block scales are codes, not multipliers."""
import math
import numpy as np
from .formats import _integers, _units, _root_units
from .formats import _array, FORMATS, GROUP, canonical, blocks, crest_factor, quantize, spacing

def _real_array(x):
    """Own a finite binary64 snapshot without changing caller write flags."""
    a = _array(x, copy=True)
    a.flags.writeable = False
    return a


def _snapshots(x, step):
    a = _real_array(x)
    return a, a if step is x else _real_array(step)


def scale_flips(old,new):
    """Check original integer bytes before making read-only comparisons."""
    a = _integers(old, 255, "scale byte")
    b = a if new is old else _integers(new, 255, "scale byte")
    a.flags.writeable = b.flags.writeable = False
    if a.shape!=b.shape:
        raise ValueError("scale shapes differ")
    return int(np.count_nonzero(a!=b))

def dead_fraction(w,step,fmt,scales=None):
    """Fraction strictly trapped among nonzero proposed displacements."""
    w, step = _snapshots(w, step)
    return _dead_fraction(w, step, fmt, scales)


def _dead_fraction(w,step,fmt,scales):
    a = np.broadcast_to(step,w.shape)
    if not a.size:
        raise ValueError("empty diagnostic")
    d = spacing(w,fmt,a,scales=scales)
    return np.count_nonzero((a!=0)&(np.abs(a)<.5*d))/max(1,np.count_nonzero(a))

def _block_l2(x,y,err):
    peak = np.max(np.abs(err))
    if peak==0:
        return 0.
    if 2.**-500 <= peak <= 2.**500:
        return math.hypot(*err)
    # At both range limits, round only once, after exact subtraction.
    square = sum((_units(a)-_units(b))**2 for a,b in zip(x,y))
    try:
        return _root_units(square)
    except OverflowError as exc:
        raise ValueError("block norm outside binary64 range") from exc

def audit(x,fmt,step=0.):
    """Audit one format using one read-only snapshot of each real input."""
    x, step = _snapshots(x, step)
    return _audit(x, canonical(fmt), step)


def _audit(x,f,step):
    g = GROUP.get(f,1)
    y,c = quantize(x,f,return_scales=True)
    err = blocks(y-x,g)
    norms = [_block_l2(a,b,e) for a,b,e in zip(blocks(x,g),blocks(y,g),err)]
    return dict(crest=crest_factor(x,g).tolist(), scale_codes=None if c is None else c.tolist(),
                block_l2=norms, max_abs=float(np.max(np.abs(err))),
                dead_fraction=_dead_fraction(y,step,f,c), image=y.tolist())

def compare(x,step):
    """Share the same two read-only float64 snapshots across all formats."""
    x, step = _snapshots(x, step)
    return {f: _audit(x, f, step) for f in FORMATS}
