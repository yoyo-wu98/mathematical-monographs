"""Transactional CPU optimizers for NumPy and optional PyTorch parameters."""
import math
from copy import deepcopy
import numpy as np
from .formats import (_array, _real, _tensor_array, _width, _is_integer, _rng, blocks,
                      _bounded_matmul, _BITS, _exact, canonical, decode, decode_scale,
                      encode, gaps, hadamard, GROUP, E2M1)

MODES = ("fp32","rtn","sr","ef","ef_hadamard","sr_hadamard")
MAX32 = float(np.finfo('f4').max)


def polar(g):
    """Thin partial polar factor with conventional numerical rank cutoff."""
    a = _array(g)
    if a.ndim!=2 or not a.size:
        raise ValueError("nonempty finite matrix required")
    peak = np.abs(a).max()
    with np.errstate(under="ignore"):
        if peak and (peak>1e150 or peak<1e-150):
            a = a/peak
        u,d,vt = np.linalg.svd(a,full_matrices=False)
        keep = d>np.finfo(float).eps*max(a.shape)*d[0]
        return _bounded_matmul(u[:,keep], vt[keep])


def _clone_rng_state(rng):
    """Stage a validated stream, including cached bits, without seed metadata."""
    bg = rng.bit_generator
    if not _exact(bg, _BITS):
        raise TypeError("expected a supported NumPy bit generator")
    snap = deepcopy(bg.state)
    staged = type(bg)(0)
    staged.state = snap
    return np.random.Generator(staged)


def _batch(values):
    """Freeze the outer batch, preserving parameter identities."""
    if type(values) is not list and type(values) is not tuple:
        raise TypeError("expected a list or tuple of CPU arrays")
    return list(values)


def _carrier(p):
    x = p if type(p) is np.ndarray else _tensor_array(p, carrier=True)
    if x.dtype.kind != "f" or x.dtype.itemsize not in (4, 8):
        raise TypeError("use float32 or float64 CPU carriers")
    if not x.size or not x.flags.writeable or not np.isfinite(x).all():
        raise ValueError("nonempty writable finite carrier required")
    if any(n>1 and stride==0 for n,stride in zip(x.shape,x.strides)):
        raise ValueError("overlapping broadcast carrier")
    return x


def _fp32(a):
    x = _array(a)
    with np.errstate(under="ignore"):
        return np.asarray(np.clip(x,-MAX32,MAX32),dtype="f4")


def _put(p,x):
    if type(p) is np.ndarray:
        p[...] = np.asarray(x).astype(p.dtype, copy=False)
    else:
        import torch
        p.detach().copy_(torch.from_numpy(np.asarray(x)))


def _decay(v):
    x = _real(v)
    if not 0 <= x < 1 or x != v:
        raise ValueError("EMA coefficient must be exactly representable in binary64 and in [0,1)")
    return x


def _betas(values):
    """Validate outer storage before accessing either coefficient."""
    if type(values) is np.ndarray:
        if values.dtype.kind not in "iuf":
            raise TypeError("betas require real numeric storage")
        if values.shape != (2,):
            raise ValueError("expected betas with shape (2,)")
    elif type(values) is list or type(values) is tuple:
        if len(values) != 2:
            raise ValueError("expected two betas")
    else:
        raise TypeError("betas must be a list, tuple or ndarray")
    return _decay(values[0]), _decay(values[1])


class LatticeSGD:
    """Element/scale codes are authoritative, without a master parameter.

    Use exact list/tuple batches of writable FP32/64 arrays or CPU tensors.
    Seed: None, a nonnegative built-in/NumPy integer, or an exact initialized
    Generator or engine (PCG64, PCG64DXSM, MT19937, Philox, SFC64).
    """
    moments = ()

    def __init__(self, params, lr=.01, *, fmt="mxfp4", mode="rtn",
                 residual_dtype="fp32", weight_decay=0., seed=0, group=None,
                 adjacent=None, audit=True):
        self.params = _batch(params)
        if (not self.params or not isinstance(mode,str) or mode not in MODES
                or not isinstance(residual_dtype,str) or residual_dtype not in ("fp32","bf16","fp8")):
            raise ValueError("empty params, invalid mode or residual dtype")
        self.lr, self.weight_decay = _real(lr), _real(weight_decay)
        if self.lr<=0 or self.weight_decay<0:
            raise ValueError("require positive lr and nonnegative weight_decay")
        self.fmt, self.mode = canonical(fmt), mode
        self.ef, self.rot = mode.startswith("ef"), mode.endswith("hadamard")
        if group is not None:
            group = _width(group)
        self.g = GROUP.get(self.fmt,32 if group is None else group)
        if self.g not in (16,32) or (group is not None and group!=self.g):
            raise ValueError("invalid group width")
        if adjacent is not None and not isinstance(adjacent,(bool,np.bool_)):
            raise ValueError("Boolean adjacent required")
        self.adjacent = self.ef and self.fmt in GROUP and (
            self.rot if adjacent is None else adjacent)
        if not isinstance(audit,(bool,np.bool_)):
            raise ValueError("Boolean audit required")
        self.rd, self.audit = residual_dtype,audit
        self.rng = _rng(seed,seed=True)
        self.state = []
        self._shapes = []
        self.dead = self.active = self.flips = self.trials = 0
        images = []
        for p in self.params:
            x = _carrier(p)
            if self.moments==("m",) and x.ndim!=2:
                raise ValueError("polar requires matrices")
            st = {"t":0, **{key:np.zeros(x.shape,"f4") for key in self.moments}}
            if mode=="fp32":
                image = _fp32(x)
            else:
                k,c = encode(self._basis(x),self.fmt)
                k,c,_,image = self._reconstruct(k,c,x.dtype)
                st.update(k=k,c=c)
                if self.ef:
                    st["r"] = self._store(np.zeros_like(x))
            images.append(image)
            self.state.append(st)
            self._shapes.append(tuple(p.shape))
        for p,image in zip(self.params,images):
            _put(p,image)

    def _basis(self,x):
        return hadamard(x,self.g) if self.rot else x

    def _reconstruct(self,k,c,dtype):
        """Guard the codes themselves, including after inverse rotation."""
        y = decode(k,self.fmt,c)
        image = self._basis(y)
        if dtype.itemsize == 4:
            while np.any(np.abs(image)>MAX32):
                if not self.rot:
                    # Only MX can exceed MAX32. Saturate at its last legal
                    # magnitude on THIS byte, preserving both sign and scale.
                    cap = np.searchsorted(E2M1,MAX32/decode_scale(c,self.fmt),side='right')-1
                    k = ((k&8)+np.minimum(k&7,np.repeat(cap,self.g,axis=-1))).astype('u1')
                else:
                    # Halve only affected basis blocks until inversion fits.
                    bad = (np.abs(blocks(image,self.g))>MAX32).any(axis=1)
                    if c is not None:
                        c = c.copy()
                        c.flat[bad] -= 1
                    else:
                        half = np.where(bad[:,None],.5,1.)*blocks(y,self.g)
                        k,_ = encode(half.reshape(y.shape),self.fmt)
                y = decode(k,self.fmt,c)
                image = self._basis(y)
            image = _fp32(image)
        return k,c,y,image

    def _store(self,r):
        return _fp32(r) if self.rd=="fp32" else encode(r,self.rd)[0]

    def residual(self,i=0):
        """Return decoded feedback in storage coordinates; no EF -> ValueError."""
        if not self.ef:
            raise ValueError("residual requires an EF mode")
        if not _is_integer(i) or not 0<=int(i)<len(self.state):
            raise KeyError(i)
        r = self.state[int(i)]["r"]
        return r.astype("f8") if self.rd=="fp32" else decode(r,self.rd)

    def direction(self,g,st):
        g = _array(g)
        return g

    def zero_grad(self):
        for p in self.params:
            if type(p) is not np.ndarray:
                p.grad = None

    def step(self,grads=None):
        _rng(self.rng)  # The caller may have reinitialized the engine since construction.
        if grads is None:
            if any(type(p) is np.ndarray for p in self.params):
                raise ValueError("explicit gradients required for NumPy")
            grads = [p.grad for p in self.params]
        grads = _batch(grads)
        if len(grads)!=len(self.params):
            raise ValueError("one gradient per parameter required")
        pending = []
        for i,(p,grad) in enumerate(zip(self.params,grads)):
            if grad is None:
                continue
            shape, st = self._shapes[i], self.state[i]
            if (tuple(p.shape) != shape
                    or any(st[key].shape != shape for key in ("k","m","v","r") if key in st)
                    or (st.get("c") is not None
                        and st["c"].shape != shape[:-1] + (shape[-1]//self.g,))):
                raise ValueError("parameter shape changed since initialization")
            x = _carrier(p)
            g = _array(grad)
            if g.shape!=x.shape or np.any(np.abs(g)>MAX32):
                raise ValueError("gradient must match shape and fit FP32")
            pending.append((i,x.astype('f8',copy=False),_fp32(g).astype('f8'),x.dtype))

        # State arrays are replaced, never modified in place. Stage even the
        # random draws, so a failed later proposal cannot change an SR retry.
        if not pending:
            return
        rng = _clone_rng_state(self.rng) if self.mode.startswith('sr') else None
        updates = []
        dead = active = flips = trials = 0
        with np.errstate(over="raise",invalid="raise",divide="raise",under="ignore"):
            for i,x,g,dtype in pending:
                st = self.state[i].copy()
                st["t"] += 1
                d = self.direction(g,st)
                if self.weight_decay:
                    d = d+self.weight_decay*x
                if self.mode=="fp32":
                    image = _fp32(x-self.lr*d)
                else:
                    step = -self.lr*self._basis(d)
                    k,c = st["k"],st["c"]
                    if self.audit:
                        down,up = gaps(k,self.fmt,c)
                        active += np.count_nonzero(step)
                        dead += np.count_nonzero((step!=0)&(np.abs(step)<.5*np.where(step>0,up,down)))
                    u = decode(k,self.fmt,c)
                    if self.ef:
                        u += self.residual(i)
                    u += step
                    kn,cn = encode(u,self.fmt,"sr" if rng is not None else "rtn",
                                   rng=rng,adjacent=self.adjacent,previous=c if self.adjacent else None)
                    kn,cn,y,image = self._reconstruct(kn,cn,dtype)
                    if c is not None:
                        trials += c.size
                        flips += np.count_nonzero(cn!=c)
                    if self.ef:
                        st["r"] = self._store(u-y)
                    st.update(k=kn,c=cn)
                updates.append((i,st,image,dtype))
        # Neither NumPy assignment nor Torch copy_ requires an exact shape.
        # Validate every destination again before the first irreversible write.
        for i,_,image,dtype in updates:
            p = self.params[i]
            if tuple(image.shape) != tuple(p.shape) or tuple(p.shape) != self._shapes[i]:
                raise ValueError("staged image and parameter shape must match")
            if _carrier(p).dtype != dtype:
                raise TypeError("parameter dtype changed during step")
        for i,st,image,_ in updates:
            _put(self.params[i],image)
            self.state[i] = st
        if rng is not None:
            self.rng.bit_generator.state = rng.bit_generator.state
        self.dead += dead
        self.active += active
        self.flips += flips
        self.trials += trials

    def stats(self):
        # Count logical payloads without exporting or copying the carriers.
        n = sum(math.prod(s) for s in self._shapes)
        carriers = sum(p.nbytes if type(p) is np.ndarray else p.numel()*p.element_size()
                       for p in self.params)
        arrays = sum(v.nbytes for s in self.state for v in s.values()
                     if isinstance(v,(np.ndarray,np.generic)))
        state = sum(s[k].nbytes for s in self.state for k in ("m","v","r") if k in s)
        return dict(dead=self.dead,active=self.active,flips=self.flips,trials=self.trials,
                    dead_pct=100*self.dead/max(1,self.active),flip_pct=100*self.flips/max(1,self.trials),
                    state_B=state/n,array_B=(arrays+carriers)/n)


class LatticeAdamW(LatticeSGD):
    """The FP32 v slot holds sqrt(second moment), not the squared value.

    Betas: exact list/tuple of two real scalars or exact real ndarray of
    shape (2,). Each must be finite, in [0,1) and lossless in binary64.
    """
    moments = ("m","v")

    def __init__(self,*args,betas=(.9,.999),eps=1e-8,weight_decay=.01,**kw):
        self.betas, self.eps = _betas(betas), _real(eps)
        if self.eps<=0:
            raise ValueError("positive epsilon required")
        super().__init__(*args,weight_decay=weight_decay,**kw)

    def direction(self,g,st):
        g = _array(g)
        a,b = self.betas
        t = st["t"]
        m = a*st["m"].astype('f8')+(1-a)*g
        # All finite FP32 squares and EMA sums fit binary64. Store their
        # square root, which by convexity fits FP32 too.
        v = np.sqrt(b*st["v"].astype('f8')**2+(1-b)*g**2)
        st.update(m=_fp32(m),v=_fp32(v))
        return (m/(1-a**t))/(v/np.sqrt(1-b**t)+self.eps)


class LatticePolarMuon(LatticeSGD):
    """Partial polar of an EMA; no Newton-Schulz approximation or aspect rescaling."""
    moments = ("m",)

    def __init__(self,*args,momentum=.9,**kw):
        self.momentum = _decay(momentum)
        super().__init__(*args,**kw)

    def direction(self,g,st):
        g = _array(g)
        st["m"] = _fp32(self.momentum*st["m"].astype('f8')+(1-self.momentum)*g)
        return polar(st["m"])
