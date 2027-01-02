"""Finite-lattice CPU reference. Inputs interpreted in binary64, last axis grouped.
Numeric inputs: exact ndarray (dtype kind i/u/f), strided CPU Torch Tensor/Parameter
with scalar real numeric dtype, memoryview (one of bBhHiIlLqQefd, optional <>=!@
prefix), exact int/float or NumPy integer/floating scalars, and exact nested
lists/tuples thereof. Excludes Boolean, temporal, masked and object storage.
Unsupported types raise TypeError before any conversion or protocol lookup.
NVFP4 denotes the paper's 480-maximum local scale variant, not a kernel ABI.
"""
from functools import lru_cache
from fractions import Fraction
import ctypes
import re
import math
import sys
import numpy as np

BF16, FP8_E4M3FN, MXFP4, NVFP4 = FORMATS = ("bf16","fp8","mxfp4","nvfp4")
GROUP = {MXFP4:32, NVFP4:16}
E2M1 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])

def _decode(k, m, bias):
    exp, man = np.divmod(k, 2**m)
    return np.ldexp((exp > 0) + man/2**m, np.maximum(exp,1)-bias)

SCALES = {MXFP4:np.exp2(np.arange(-127.,128.)),
          NVFP4:_decode(np.arange(128),3,7)}
GRID = {BF16:_decode(np.arange(0x7f80),7,127),
        FP8_E4M3FN:SCALES[NVFP4][:127], MXFP4:E2M1, NVFP4:E2M1}
for _g in [*GRID.values(),*SCALES.values()]:
    _g.flags.writeable = False

def canonical(fmt):
    if not isinstance(fmt, str):
        raise ValueError("format name required")
    f = fmt.lower()
    if f=="fp8_e4m3fn":
        f = "fp8"
    if f not in GRID:
        raise ValueError(f"unknown lattice {fmt}")
    return f

# Identity checks also exclude subclasses with custom conversion methods,
# proxies advertising a fake __class__, and metaclasses redefining equality.
_INTEGERS = (int, *(np.dtype(c).type for c in np.typecodes["AllInteger"]))
_FLOATS = (float, *(np.dtype(c).type for c in np.typecodes["Float"]))
_VIEW = re.compile(r"[<>=!@]?[bBhHiIlLqQefd]")


def _exact(x, classes):
    return any(type(x) is cls for cls in classes)


def _is_integer(x):
    return _exact(x, _INTEGERS)


def _width(g):
    if not _is_integer(g):
        raise TypeError("integer block size required")
    if g <= 0:
        raise ValueError("positive block size required")
    return int(g)  # Keep row dimensions out of narrow NumPy arithmetic.


def _tensor_array(x, *, carrier=False):
    """Only native CPU tensors and Parameters; never import Torch for a duck."""
    torch = sys.modules.get("torch")
    if torch is None or not _exact(x, (torch.Tensor, torch.nn.Parameter)):
        raise TypeError("expected a supported numeric input")
    if (x.layout is not torch.strided or x.device.type != "cpu"
            or x.is_quantized or x.is_nested):
        raise TypeError("expected a strided real CPU tensor")
    if carrier:
        if x.is_inference() or x.dtype not in (torch.float32, torch.float64):
            raise TypeError("expected a writable non-inference FP32/64 CPU tensor")
        # A contiguous snapshot would hide a broadcast destination.
        if any(n > 1 and stride == 0 for n, stride in zip(x.shape, x.stride())):
            raise ValueError("overlapping broadcast carrier")
    integers = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
                *(getattr(torch, k, None) for k in ("uint16", "uint32", "uint64")))
    floats = (torch.float16, torch.bfloat16, torch.float32, torch.float64,
              *(getattr(torch, k, None) for k in (
                  "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
                  "float8_e5m3fnu", "float8_e8m0fnu")))
    if x.dtype not in integers and x.dtype not in floats:
        raise TypeError("expected a scalar real numeric CPU dtype")
    # NumPy export permanently disables storage growth, even after detach().
    # Export only independent storage. Keep carrier precision and integer bounds;
    # widen other floats (including bfloat16 and float8) for NumPy.
    a = x.detach().resolve_neg()
    if not carrier and a.dtype in floats and a.dtype != torch.float64:
        a = a.to(torch.float64, memory_format=torch.contiguous_format)
    else:
        a = a.clone(memory_format=torch.contiguous_format)
    return a.numpy()


def _view_array(x):
    try:
        fmt, owner = x.format, x.obj
    except ValueError as exc:
        raise TypeError("released memoryview") from exc
    if not _VIEW.fullmatch(fmt):
        raise TypeError("expected a standard real scalar memoryview")
    # A view can still carry a mask on its owner, or have been byte-cast.
    if issubclass(type(owner), (np.ndarray, np.generic)):
        numeric = type(owner) is np.ndarray or _is_integer(owner) or _exact(owner, _FLOATS)
        if not numeric or owner.dtype.kind not in "iuf":
            raise TypeError("unsupported memoryview owner")
    return np.asarray(x)


def _validated(x, limit, label):
    """Walk only exact lists/tuples. Never pass an unknown object to NumPy."""
    t = type(x)
    if t is list or t is tuple:
        return [_validated(item, limit, label) for item in x]
    if t is np.ndarray:
        a = x
    elif t is memoryview:
        a = _view_array(x)
    elif t is int:
        if limit is not None and not 0 <= x < limit:
            raise ValueError("invalid " + label)
        # Large Python ints would otherwise cause object-dtype inference.
        a = np.asarray(x, dtype=np.int64 if limit is not None else np.float64)
    elif _is_integer(x) or _exact(x, _FLOATS):
        a = np.asarray(x)
    else:
        a = _tensor_array(x)
    if a.dtype.kind not in "iuf":
        raise TypeError("expected real non-Boolean numeric storage")
    if limit is not None:
        # Validate before int64 + uint64 promotion or narrowing. Integral
        # floats are not codes, even when accompanied by an integer row.
        if a.dtype.kind not in "iu":
            raise ValueError("invalid " + label)
        a = a.copy()
        if a.size and (int(a.min()) < 0 or int(a.max()) >= limit):
            raise ValueError("invalid " + label)
        return a.astype(np.int64, copy=False)
    return a


def _numeric(x, limit=None, label=None):
    try:
        return np.asarray(_validated(x, limit, label))
    except RecursionError as exc:
        raise TypeError("cyclic or excessively nested input") from exc
    except OverflowError as exc:
        raise ValueError("input outside binary64 range") from exc


def blocks(x, g):
    g = _width(g)
    x = _numeric(x)
    if x.dtype.kind == "f" and not np.isfinite(x).all():
        raise ValueError("expected finite values")
    if not x.ndim and g==1:
        return x.reshape(1,1)
    if not x.ndim or x.shape[-1] % g or not x.size:
        raise ValueError(f"last dimension must be a positive multiple of {g}")
    return x.reshape(-1,g)

def _array(x, *, copy=False):
    with np.errstate(over="ignore", under="ignore"):
        a = _numeric(x).astype(np.float64, copy=copy)
    if not np.isfinite(a).all():
        raise ValueError("finite inputs required")
    return a


def _real(x):
    """Scalar fields accept only built-in and NumPy real numeric scalars."""
    if not (_is_integer(x) or _exact(x, _FLOATS)):
        raise TypeError("real scalar required")
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError("scalar outside binary64 range") from exc
    if not math.isfinite(value):
        raise ValueError("finite scalar required")
    return value


def _integers(x,limit,label):
    a = _numeric(x,limit,label)
    if a.dtype.kind not in "iu":  # e.g. an untyped empty list
        raise ValueError("invalid "+label)
    return a

def decode_scale(code, fmt):
    fmt = canonical(fmt)
    if fmt not in GROUP:
        raise ValueError("no shared scales")
    return SCALES[fmt][_integers(code,len(SCALES[fmt]),"scale byte")]

def scale_code(x, fmt):
    """Minimum covering byte; clamp at limits. Shape (..., last/G)."""
    f = canonical(fmt)
    a = _array(x)
    if f not in GROUP:
        raise ValueError("no shared scales")
    g = GROUP[f]
    s = SCALES[f]
    peak = np.max(np.abs(blocks(a,g)),axis=-1)
    return np.minimum(np.searchsorted(6*s, peak),len(s)-1).astype('u1').reshape(
        *a.shape[:-1], a.shape[-1]//g)

_BITS = (np.random.PCG64,np.random.PCG64DXSM,np.random.MT19937,
         np.random.Philox,np.random.SFC64)


class _BitGen(ctypes.Structure):
    """NumPy numpy/random/bitgen.h: bitgen_t. Never invoke these pointers."""
    _fields_ = [(name, ctypes.c_void_p) for name in
                ("state", "next_uint64", "next_uint32", "next_double", "next_raw")]


# Indexing gives us a private binding, without changing another caller's ABI.
_capsule_pointer = ctypes.pythonapi["PyCapsule_GetPointer"]
_capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_capsule_pointer.restype = ctypes.c_void_p


def _check_engine(bit):
    # A failed __init__ may leave a lock and capsule but no usable state.
    # Only inspect capsules belonging to the exact native engines below.
    if not _exact(bit, _BITS):
        raise TypeError("expected an initialized NumPy Generator or bit generator")
    cap = getattr(bit, "capsule", None)
    if cap is None or type(cap).__name__ != "PyCapsule" or bit.lock is None:
        raise TypeError("uninitialized BitGenerator")
    try:
        ptr = _capsule_pointer(cap, b"BitGenerator")
    except ValueError as exc:
        raise TypeError("uninitialized BitGenerator") from exc
    if not ptr:
        raise TypeError("uninitialized BitGenerator")
    bg = _BitGen.from_address(ptr)
    if not (bg.state and bg.next_uint64 and bg.next_uint32 and bg.next_double and bg.next_raw):
        raise TypeError("uninitialized BitGenerator")
    return ptr


def _rng(value, *, seed=False):
    """Accept None or exact initialized NumPy streams; only seeds allow ints."""
    if value is None:
        return np.random.default_rng() if seed else None
    if seed and _is_integer(value):
        return np.random.default_rng(int(value))

    bit = getattr(value, "bit_generator", None) if type(value) is np.random.Generator else value
    ptr = _check_engine(bit)
    if bit is not value:
        # Generator caches bitgen_t by value and holds its own lock reference.
        # Check the exact CPython object without assuming offsets or probing a draw.
        if sys.implementation.name != "cpython":
            raise TypeError("Generator inspection requires CPython")
        raw = ctypes.string_at(id(value), value.__sizeof__())
        bg_bytes = ctypes.string_at(ptr, ctypes.sizeof(_BitGen))
        lock_bytes = bytes(ctypes.c_void_p(id(bit.lock)))
        bit_bytes = bytes(ctypes.c_void_p(id(bit)))
        if not (bg_bytes in raw and lock_bytes in raw and bit_bytes in raw):
            raise TypeError("uninitialized or stale Generator wrapper")
    state = bit.state
    if not isinstance(state, dict) or state.get("bit_generator") != type(bit).__name__:
        raise TypeError("invalid NumPy bit generator state")
    return np.random.Generator(bit) if bit is value else value


def _sr(a, lo, hi, rng):
    # Draw the first 53 bits of U. Refine ambiguous bins with exact rationals:
    # even input probabilities smaller than 2^-53 must not round up systematically.
    u = rng.random(a.shape)
    with np.errstate(under="ignore"):
        p = (a-lo)/(hi-lo)
    take = np.asarray(u<p)
    for i in np.flatnonzero((a!=lo)&(a!=hi)&(np.abs(p-u)<2.**-50)):
        l, h, x, v = (Fraction(float(b.flat[i])) for b in (lo,hi,a,u))
        q = ((x-l)/(h-l)-v)*2**53
        if not 0 < q < 1:
            take.flat[i] = q>=1
            continue
        n = q.denominator.bit_length()
        while True:
            z = int.from_bytes(rng.bytes((n+7)//8),"little") % (1<<n)
            if z < q.denominator:
                take.flat[i] = z < q.numerator
                break
    return take

def _code(a, grid, s, rng):
    # Use the quotient only to find a bracket. All decisions use scaled
    # endpoints or midpoints (exact binary64 products on these codebooks).
    v = np.minimum(np.abs(a),grid[-1]*s)
    if grid is E2M1:
        # A pinned zero scale has a singleton image. v is already zero.
        s = np.where(s==0.,1.,s)
    with np.errstate(under="ignore"):
        i = np.clip(np.searchsorted(grid,v/s),1,len(grid)-1)
    lo, hi = grid[i-1]*s, grid[i]*s
    if rng is None:
        mid = (lo+hi)*.5
        up = (v>mid)|((v==mid)&((i&1)==0))
    else:
        up = _sr(v,lo,hi,rng)
    return i-1+up

def _exact_delta(b,w,y,z):
    # Sign of sum w*(y-z)*(y+z-2*b). Binary64 inputs are dyadic.
    terms = []
    for x,t,a,d in zip(b,w,y,z):
        if t and a!=d:
            t,x,a,d = map(Fraction,map(float,(t,x,a,d)))
            terms.append(t*(a-d)*(a+d-2*x))
    return sum(terms)

def _choose(a, f, c, weights, previous):
    """Cover, predecessor, successor. A previous candidate wins exact ties."""
    g, scales = GROUP[f], SCALES[f]
    b = np.abs(blocks(a,g))
    if weights is None:
        w = np.broadcast_to(1.,b.shape)
    else:
        w = blocks(np.broadcast_to(_array(weights),a.shape),g)
        if np.any(w<0):
            raise ValueError("negative weight")
    base = c.ravel().astype(int)
    prev = None if previous is None else np.broadcast_to(
        _integers(previous,len(scales),"previous scale byte"),c.shape).ravel()
    ids = np.clip(base+np.array([[0],[-1],[1]]),0,len(scales)-1)
    s = scales[ids,None]
    y = E2M1[_code(b,E2M1,s,None)]*s
    # Cover still sees every entry. Only positive weights set the two
    # common divisors. No candidate-dependent rescaling, no floor at one.
    active = w>0
    err = np.where(active,b-y,0.)
    bound = np.max(np.abs(err),axis=(0,2))[:,None]
    peak = np.max(w,axis=1,keepdims=True)
    with np.errstate(under="ignore"):
        wn = w / np.where(peak>0,peak,1.)
        err /= np.where(bound>0,bound,1.)
        loss = np.sum(wn*err**2,axis=2)
    rows = np.arange(base.size)
    best = np.zeros_like(base)
    # Each normalized summand is <=1. Allow 64 eps per term for both
    # scores (including up to 31 additions and absolute subnormal error).
    # Larger gaps are decisive; otherwise compare the original dyadics.
    tol = 64*g*np.finfo(float).eps
    for j in (1,2):
        inc = ids[best,rows]
        gap = loss[j]-loss[best,rows]
        win = gap < -tol
        close = (np.abs(gap)<=tol)&(ids[j]!=inc)
        if close.any():
            ix = rows[close]
            distinct = np.any(active[ix] & (y[j,ix]!=y[best[ix],ix]),axis=1)
            if prev is not None:
                win[ix] = ids[j,ix]==prev[ix]
            for i in ix[distinct]:
                delta = _exact_delta(b[i],w[i],y[j,i],y[best[i],i])
                if delta:
                    win[i] = delta<0
        best[win] = j
    return ids[best,rows].astype('u1').reshape(c.shape)

def encode(x, fmt, mode="rtn", *, rng=None, scales=None, adjacent=False,
           previous=None, weights=None):
    """Return sign-magnitude element codes and optional shared scale bytes.
    Saturate finite overflow. Both modes accept rng=None or an exact initialized
    NumPy Generator or engine (PCG64, PCG64DXSM, MT19937, Philox, SFC64).
    Only SR draws; adapters, classes, subclasses and RandomState are rejected.
    """
    f = canonical(fmt)
    a = _array(x)
    if not isinstance(adjacent,(bool,np.bool_)):
        raise ValueError("Boolean adjacent required")
    if not isinstance(mode,str) or mode not in ("rtn","sr") or (adjacent and (mode=="sr" or scales is not None)):
        raise ValueError("choose RTN or SR; adjacent selection needs unpinned RTN")
    if not adjacent and (previous is not None or weights is not None):
        raise ValueError("previous and weights require adjacent=True")
    rng = _rng(rng)
    gen = (np.random.default_rng() if rng is None else rng) if mode=="sr" else None
    if f in GROUP:
        g = GROUP[f]
        b = blocks(a,g)
        shape = a.shape[:-1]+(a.shape[-1]//g,)
        c = scale_code(a,f) if scales is None else np.broadcast_to(_integers(scales,len(SCALES[f]),"scale byte"),shape)
        if adjacent:
            c = _choose(a,f,c,weights,previous)
        s = decode_scale(c,f).reshape(-1,1)
        idx = _code(b,E2M1,s,gen).reshape(a.shape)
        return (idx+8*np.signbit(a)).astype('u1'), c.astype('u1')
    if scales is not None or adjacent:
        raise ValueError("no shared scales")
    sign = 32768 if f==BF16 else 128
    return (_code(a,GRID[f],1.,gen)+np.signbit(a).astype('i8')*sign).astype(
        'uint16' if f==BF16 else 'u1'), None

def _cells(codes,fmt,scales):
    f = canonical(fmt)
    sign = 8 if f in GROUP else (128 if f==FP8_E4M3FN else 32768)
    k = _integers(codes,2*sign,"element code")
    i = k & (sign-1)
    if f in GROUP:
        g = GROUP[f]
        blocks(k,g)
        shape = k.shape[:-1]+(k.shape[-1]//g,)
        scale = np.repeat(np.broadcast_to(decode_scale(scales,f),shape),g,axis=-1)
    else:
        if scales is not None:
            raise ValueError("no shared scales")
        if np.any(i>=len(GRID[f])):
            raise ValueError("nonfinite element code")
        scale = 1.
    return GRID[f],i,k>=sign,scale

def decode(codes, fmt, scales=None):
    """Decode finite element codes only; reserved patterns raise ValueError."""
    grid,i,neg,s = _cells(codes,fmt,scales)
    v = grid[i]*s
    return np.where(neg,-v,v)

def quantize(x, fmt, mode="rtn", *, return_scales=False, **kw):
    """Round supported real numeric inputs; see encode for the RNG contract."""
    if not isinstance(return_scales,(bool,np.bool_)):
        raise ValueError("Boolean return_scales required")
    k, c = encode(x,fmt,mode,**kw)
    y = decode(k,fmt,c)
    return (y,c) if return_scales else y

def gaps(codes, fmt, scales=None):
    """Down/up distances conditional on stored scales; infinity means saturation."""
    grid,i,neg,s = _cells(codes,fmt,scales)
    up = np.where((s==0)|(i==len(grid)-1),np.inf,
                  (grid[np.minimum(i+1,len(grid)-1)]-grid[i])*s)
    down = np.where((s==0)|(i==0),up,(grid[i]-grid[np.maximum(i-1,0)])*s)
    return np.where(neg,up,down), np.where(neg,down,up)

def spacing(x, fmt, direction=0, *, scales=None):
    """At the RTN image of x. direction = signed displacement, 0 = smaller gap."""
    k,c = encode(x,fmt,scales=scales)
    d,u = gaps(k,fmt,c)
    a = _array(direction)
    return np.where(a>0,u,np.where(a<0,d,np.minimum(d,u)))

def stall_threshold(x, fmt, eta, direction=0, *, scales=None):
    eta = _real(eta)
    if eta<=0:
        raise ValueError("positive finite step required")
    return spacing(x,fmt,direction,scales=scales)*.5/eta

def crest_factor(x, g):
    """Zero convention: crest(0)=0."""
    a = np.abs(blocks(_array(x),g))
    m = a.max(axis=1)
    with np.errstate(under="ignore"):
        scaled = a/np.where(m>0,m,1)[:,None]
        norm = np.sqrt(np.sum(scaled*scaled,axis=1))
    return np.divide(1.,norm,out=np.zeros_like(m),where=m>0)

def matrix(g):
    g = _width(g)
    if g not in (16,32):
        raise ValueError("expected 16 or 32")
    return _matrix(g)

@lru_cache(maxsize=2)
def _matrix(g):
    h = np.ones((1,1))
    while len(h)<g:
        h = np.block([[h,h],[h,-h]])
    h /= np.sqrt(g)
    h.flags.writeable = False
    return h

def _units(x):
    """Exact signed integer in units of the smallest binary64 subnormal."""
    n,d = float(x).as_integer_ratio()
    return n << (1075-d.bit_length())

def _root_units(square, divisor=1):
    """Round sqrt(square/divisor) * 2^-1074 once, including subnormals."""
    root = math.isqrt(square//divisor)
    shift = max(0,root.bit_length()-53)
    k = root >> shift
    # Compare against the exact squared midpoint in the target binade.
    delta = 4*square - ((divisor*(2*k+1)**2) << (2*shift))
    if delta>0 or (delta==0 and k%2):
        k += 1
    return math.ldexp(k,shift-1074)  # raises OverflowError on real overflow

class _WalshOverflow(FloatingPointError, ValueError):
    """Keep the public ValueError contract for out-of-range coefficients."""


def _exact_walsh(row):
    # Scaling by the largest entry alone would erase tiny terms surviving
    # cancellation. Use an unbounded fixed-point butterfly for extreme rows.
    v = [_units(x) for x in row]
    stride = 1
    while stride<len(v):
        for start in range(0,len(v),2*stride):
            for i in range(start,start+stride):
                a,b = v[i],v[i+stride]
                v[i],v[i+stride] = a+b,a-b
        stride *= 2
    try:
        return [(-1 if n<0 else 1)*_root_units(n*n,len(v)) for n in v]
    except OverflowError as exc:
        raise _WalshOverflow("Walsh coefficient outside binary64 range") from exc

def _bounded_matmul(y, h):
    """Only for bounded Walsh rows and products of orthonormal factors."""
    if not np.isfinite(y).all() or not np.isfinite(h).all():
        raise FloatingPointError("nonfinite matrix operand")
    # Accelerate can set spurious flags for finite products (NumPy #28687).
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        out = y @ h
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite matrix product")
    return out


def hadamard(x,g):
    """Keep the original dense product for ordinary blocks, including FP32."""
    a = _array(x)
    g = _width(g)
    h = matrix(g)
    b = blocks(a,g)
    mag = np.abs(b)
    extreme = np.any((mag>2.**500) | ((mag>0) & (mag<2.**-500)),axis=1)
    # At most 32 terms of magnitude <= 2**500 reach any dense sum.
    # Preserve the product shape and use exact arithmetic for all other rows.
    y = b
    if extreme.any():
        y = b.copy()
        y[extreme] = 0.
    out = _bounded_matmul(y, h)
    for i in np.flatnonzero(extreme):
        out[i] = _exact_walsh(b[i])
    return out.reshape(a.shape)
