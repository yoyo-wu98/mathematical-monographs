"""CPU-only optimizer with a bounded score history and refresh-time routing."""
import math
import numpy as np
import torch
from .diagnostics import fit, _ratio
from .spectrum import score_inflation
from .normal import (unit, tiny_ridge, common_score, product_action,
                     accumulate, encode_rhs, decode_rhs)
from .tt_precond import factorize, cached
from .tt_precond import solve, pack, unpack


def route(info, bond, threshold, fallback, limit):
    if bond != "auto":
        return bond
    if fallback and (info["above"] if "above" in info else info["inflation"] > limit):
        return fallback
    return 2 if info["ratio"] >= threshold else 1


def _encode(pairs, storage):
    return [torch.from_numpy(a.copy()) if storage is None else
            tuple(torch.as_tensor(v) for v in pack(a, storage))
            for pair in pairs for a in pair]


def _decode(blocks):
    arrays = [a.numpy() if torch.is_tensor(a) else
              unpack((a[0].numpy(), a[1].item())) for a in blocks]
    return list(zip(arrays[::2], arrays[1::2]))


def _group(c):
    b=c["bond"]
    nums=("lr","momentum","damping","threshold","limit","weight_decay")
    if not (all(type(c[k]) in (int,float) and math.isfinite(c[k]) for k in nums)
            and 0 <= c["momentum"] < 1 and 0 <= c["lr"] and 0 < c["damping"] <= 1
            and 0 <= c["threshold"] <= 1 and c["limit"] > 0 and c["weight_decay"] >= 0
            and all(type(c[k]) is int and c[k]>0 for k in ("window","refresh"))
            and (b=="auto" or type(b) is int and b in (1,2))
            and c["fallback"] in (None,"sgd","muon")
            and c["storage"] in (None,"int8","fp16") and type(c["normalize"]) is bool):
        raise ValueError("bad optimizer group")


def _state(s,p,cfg):
    def check(ok):
        if not ok:
            raise ValueError("inconsistent checkpoint")
    def array(x,shape,dtype):
        check(torch.is_tensor(x) and x.device.type=="cpu" and x.dtype==dtype
              and x.layout==torch.strided and tuple(x.shape)==tuple(shape)
              and torch.isfinite(x).all())
    check(isinstance(s,dict))
    if not s:
        return
    t,r,c=s["t"],s["rejects"],s["counts"]
    check(type(t) is int and t>0 and type(r) is int and 0<=r<=t)
    check(type(c) is list and len(c)==4 and all(type(i) is int and i>=0 for i in c))
    array(s["buf"],p.shape,p.dtype)
    if p.ndim!=2:
        check(sum(c)==r==0 and not set(s).intersection(("choice","blocks","cache","ring","rhs")))
        return
    m,n=p.shape
    array(s["ring"],(cfg["window"],m,n),p.dtype)
    mode=cfg["storage"]
    a,b,info,choice=s["cache"],s["blocks"],s["info"],s["choice"]
    check(type(a) is list and type(b) is list and type(info) is dict)
    check(type(choice) in (str,int) and choice in (1,2,"sgd","muon"))
    check(sum(c)==t and c[(1,2,"sgd","muon").index(choice)]>0 and r<=c[2]
          and (mode or not r))
    bond, fallback, limit = cfg["bond"], cfg["fallback"], cfg["limit"]
    # Fixed routing options throughout a run; only packing can add SGD.
    span = (t-1)%cfg["refresh"] + 1
    check(r <= (t-1)//cfg["refresh"]+1)
    if bond != "auto":
        check(c[2-bond]==0 and c[3]==0 and c[2]<=r*cfg["refresh"])
    else:
        check((fallback=="muon" or c[3]==0)
              and (fallback=="sgd" or c[2]<=r*cfg["refresh"]))
        if fallback:
            above,screen = info["above"],info["screen"]
            check(type(above) is bool and type(screen) is bool)
            lo,hi = info["bounds"]
            check(0<=lo<=hi*(1+1e-10) and 0<hi<math.inf)
            if screen:
                check(lo>limit+1e-7 if above else hi<limit-1e-7)
            else:
                point = info["ratios"][0]
                check(0<point<math.inf and lo*(1-1e-9)<=point<=hi*(1+1e-9))
                check(above==(point>limit))
        if not fallback or not info["above"]:
            check(0<=info["ratio"]<=1+1e-10)
    if not r:
        # All completed refresh periods charged exactly one action apiece.
        for count,action in zip(c,(1,2,"sgd","muon")):
            prior = count - (span if action==choice else 0)
            check(prior>=0 and prior%cfg["refresh"]==0)
    expected=route(info,cfg["bond"],cfg["threshold"],cfg["fallback"],cfg["limit"])
    rejected=(choice=="sgd" and expected in (1,2) and mode and r>0)
    check(choice==expected or rejected)
    check(info.get("exact_rhs",False) is ("rhs" in s))
    if "rhs" in s:
        check(type(s["rhs"]) is bytes)
        rhs = decode_rhs(s["rhs"],(m,n))
        check(encode_rhs(rhs)==s["rhs"])
        check(torch.equal(torch.from_numpy(rhs.astype(float)).to(p.dtype),s["buf"]))
    if choice not in (1,2):
        check(not a and not b)
        return
    if info.get("exact_product",False):
        check(info["exact_product"] is True and not mode and not b and len(a)==2
              and "rhs" in s)
        for tensor in a:
            array(tensor,(m,n),torch.float64)
        common = common_score(a[0].numpy()[None])
        check(common is not None and common[1] and info["zero_term"]==(choice==2))
        check(np.array_equal(product_action(a[0].numpy(),rhs,cfg["damping"]),a[1].numpy()))
        return
    if mode:
        check(not a and len(b)==2*choice)
        for i,(payload,exponent) in enumerate(b):
            d=(m,n)[i%2]
            array(payload,(d,d),torch.int8 if mode=="int8" else torch.float16)
            array(exponent,(),torch.int16)
            check(-1073<=exponent.item()<=1024)
    else:
        check(not b and len(a)==3)
        full=choice==2 and not info.get("zero_term",False)
        dtype=torch.complex128 if full and info["skew"] else torch.float64
        array(a[0],(m,m),dtype)
        array(a[1],(n,n),dtype)
        array(a[2],(m,n) if full else (1,1),torch.float64)
        check((a[2]>0).all())


class TTShampoo(torch.optim.Optimizer):
    """2-D CPU float parameters use TT, other shapes use momentum SGD.
    Set normalize=False for unscaled inverse steps. The optional block codec
    affects factors, not the momentum or score ring.
    """
    def __init__(self, params, lr=.003, momentum=.9, bond="auto", window=8,
                 refresh=8, damping=.1, threshold=.5, fallback=None,
                 limit=1.05, storage=None, normalize=True, weight_decay=0.):
        super().__init__(params, dict(lr=lr, momentum=momentum, bond=bond,
            window=window, refresh=refresh, damping=damping, threshold=threshold,
            fallback=fallback, limit=limit, storage=storage, normalize=normalize,
            weight_decay=weight_decay))

    def add_param_group(self, param_group):
        _group({**self.defaults,**param_group})
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        import copy
        try:
            old = state_dict["param_groups"]
            if len(old) != len(self.param_groups):
                raise ValueError("group count")
            keys = set()
            for cfg,new in zip(old,self.param_groups):
                _group(cfg)
                for key,p in zip(cfg["params"],new["params"],strict=True):
                    if type(key) is not int or key in keys:
                        raise ValueError("invalid parameter ID")
                    keys.add(key)
                    if key in state_dict["state"]:
                        _state(state_dict["state"][key],p,cfg)
            if set(state_dict["state"])-keys:
                raise ValueError("unknown state key")
        except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError, RuntimeError) as exc:
            raise ValueError("malformed checkpoint") from exc
        self._restore(state_dict)

    def _restore(self,state_dict):
        # Isolate state whose strings/complex bases/packed dtypes PyTorch
        # would otherwise recursively cast. Also accept old string choices.
        import copy
        clean = copy.deepcopy(state_dict)
        for s in clean["state"].values():
            for name in ("choice","blocks","cache","rhs"):
                s.pop(name,None)
        from contextlib import nullcontext
        policy = getattr(torch.optim,"preserve_state_dtype_on_load",nullcontext)
        # Preserve the existing cast policy only on the cleaned checkpoint.
        with policy(False):
            super().load_state_dict(clean)
        for new, old in zip(self.param_groups, state_dict["param_groups"]):
            for p, key in zip(new["params"], old["params"]):
                saved = state_dict["state"].get(key, {})
                for name in ("choice","blocks","cache","rhs"):
                    if name in saved:
                        self.state[p][name] = copy.deepcopy(saved[name])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for cfg in self.param_groups:
            _group(cfg)
            for p in cfg["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if (g.device.type != "cpu" or g.dtype not in (torch.float32, torch.float64)
                        or g.layout != torch.strided or not torch.isfinite(g).all()):
                    raise ValueError("finite dense CPU float32/64 gradients only")
                # Stage each parameter separately, including the overwritten
                # ring slot and counts. Cache and blocks are read-only.
                s = self.state.get(p,{}).copy()
                if s:
                    s["counts"] = s["counts"].copy()
                    if "ring" in s:
                        s["ring"] = s["ring"].clone()
                if not s:
                    s.update(t=0, buf=torch.zeros_like(g), counts=[0]*4, rejects=0)
                v = s["buf"] = s["buf"].mul(cfg["momentum"]).add_(g)
                if not torch.isfinite(v).all():
                    raise FloatingPointError("momentum overflow")
                if g.ndim == 2:
                    v = self._matrix(g, v, s, cfg)
                result = p.mul(1-cfg["lr"]*cfg["weight_decay"]).add_(v,alpha=-cfg["lr"])
                if not torch.isfinite(result).all():
                    raise FloatingPointError("parameter overflow")
                p.copy_(result)
                s["t"] += 1
                self.state[p] = s
        return loss

    @staticmethod
    def _matrix(g, v, s, cfg):
        t, w = s["t"], cfg["window"]
        if not t:
            s["ring"] = g.new_zeros((w, *g.shape))
        s["ring"][t % w].copy_(g)
        if t % cfg["refresh"] == 0:
            history = s["ring"][:min(w,t+1)].numpy()
            bond = cfg["bond"]
            info = {}
            exact = None
            if bond=="auto":
                if cfg["fallback"]:
                    info = score_inflation(history,cfg["damping"],1.,limit=cfg["limit"],
                                           allow_long=True)
            # Proof on original dyadics, independent of either floating dtype.
            # Keep an exact RHS through zero windows and cached off-axis steps.
            common = common_score(history)
            if (common is not None and common[1]) or not history.any():
                info["exact_rhs"] = True
                if t and cfg["momentum"] and "rhs" not in s:
                    raise ArithmeticError("unresolved prior momentum")
            if not info.get("above",False):
                if common is not None and common[1]:
                    if not cfg["storage"]:
                        exact = torch.from_numpy(common[0].astype(float,copy=True))
                    elif tiny_ridge(cfg["damping"],max(g.shape)):
                        raise ArithmeticError("cannot pack unresolved rank-one anchor")
                if bond=="auto":
                    scores = unit(np.asarray(history,dtype=float),g.numel())
                    info["ratio"] = 0. if exact is not None else _ratio(scores)
            choice = route(info,bond,cfg["threshold"],cfg["fallback"],cfg["limit"])
            old = s.get("cache",[]) if s.get("info",{}).get("exact_product") else []
            s.update(info=info,choice=choice,blocks=[],cache=[])
            if exact is not None:
                # H0 is already a product. The correction vanishes identically.
                info.update(exact_product=True,zero_term=choice==2,shrink=1.,skew=False)
                if old and cfg["momentum"] and tiny_ridge(cfg["damping"],max(g.shape)):
                    if common_score(torch.stack([old[0],exact]).numpy()) is None:
                        raise ArithmeticError("unresolved momentum basis change")
                s["cache"] = [exact]
            elif choice in (1,2):
                details,terms = fit(history,cfg["damping"],kind="anchor" if choice==1 else "both")
                info.update(details)
                info["zero_term"] = choice==2 and not all(x.any() for x in terms[1])
                if cfg["storage"]:
                    s["blocks"] = _encode(terms[:choice],cfg["storage"])
                else:
                    s["cache"] = [torch.from_numpy(x) for x in factorize(terms[:choice])]
        choice = s["choice"]
        y = v.double().numpy()
        previous = s.pop("rhs",None)
        if previous is not None or s["info"].get("exact_rhs"):
            # Linearity gives P^-1 (mu*M+G) without rounding either summand.
            # Retain every component, not just the projection on the score.
            rhs = accumulate(previous,g.numpy(),cfg["momentum"])
            y = rhs.astype(float)
            s["buf"] = torch.from_numpy(y).to(g.dtype)
            if not torch.isfinite(s["buf"]).all():
                raise FloatingPointError("momentum overflow")
            if s["info"].get("exact_rhs"):
                s["rhs"] = encode_rhs(rhs)
        if s["info"].get("exact_product"):
            ref = s["cache"][0]
            y = product_action(ref.numpy(),rhs,cfg["damping"])
            s["cache"] = [ref,torch.from_numpy(y)]
        elif choice in (1, 2):
            try:
                y = (cached([x.numpy() for x in s["cache"]],y) if s.get("cache")
                     else solve(_decode(s["blocks"]),y))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                if not cfg["storage"]:
                    raise
                s["rejects"] += 1
                choice = s["choice"] = "sgd"
                s["blocks"] = []
        if choice == "muon":
            u,z,h = np.linalg.svd(y,full_matrices=False)
            y = (u*(z>z.max()*1e-6))@h
        s["counts"][(1,2,"sgd","muon").index(choice)] += 1
        result = torch.from_numpy(unit(y,g.numel()) if cfg["normalize"] else y).to(g.dtype)
        if s["info"].get("exact_rhs") and rhs.any() and (
                not torch.isfinite(result).all() or result.abs().max()<torch.finfo(g.dtype).tiny):
            raise FloatingPointError("unrepresentable momentum action")
        return result
