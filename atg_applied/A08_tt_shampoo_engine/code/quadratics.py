"""Known metric versus learned metric, full batch, row-major."""
import math
from functools import lru_cache
from time import perf_counter
import numpy as np
import torch
from tt_shampoo import TTShampoo, solve, apply, factor_ratio, inflation
from archive import Archived as TTShampoo, diagnose

tasks = ("parity16", "skew", "circulant", "bilinear")
methods = ("SGD", "AdamW", "Muon", "Shampoo", "SOAP", "TT2", "Window")
grid = (.0001, .001, .003, .01, .02, .05, .1, .3, .5, 1.)
steps = 100


def circulant():
    r = np.ones((10,10))
    for i in range(5):
        r[i,:5] = np.roll([9,1,1,6,6],i)
        r[i+5,5:] = np.roll([1,9,2,2,9],i)
    return r*r


def heads():
    # Two linear observation heads W -> sqrt(A_h) W sqrt(B_h).
    rng = np.random.default_rng(421)
    def matrix(n, span):
        u = np.linalg.qr(rng.standard_normal((n,n)))[0]
        return (u*np.geomspace(.1,span,n)) @ u.T
    return [(matrix(8,2),matrix(6,2)), (matrix(8,1),matrix(6,1))]


@lru_cache(None)
def problem(task):
    if task == "circulant":
        w = circulant()
        diag = np.diag
        terms = [(diag(e),diag(row)) for e,row in zip(np.eye(10),w)]
        # Project the table to two row groups. Rebase with a positive anchor.
        a, b = w[:5].mean(0), w[5:].mean(0)
        metric = [(np.eye(10),diag((a+b)/2)),
                  (diag(np.repeat([1.,-1.],5)),diag((a-b)/2))]
        action = lambda x: w*x
    else:
        if task == "bilinear":
            terms = heads()
        else:
            n = 16 if task == "parity16" else 2
            if n == 2:
                z = y = np.array([[0.,-1.],[1.,0.]])
                rho = .8
            else:
                z = np.diag(np.repeat([1.,-1.],8)*np.tile([1.,-1.],8))
                y = np.diag(np.tile([1.,-1.],8))
                rho = 15/17
            terms = [(np.eye(n),np.eye(n)),(rho*z,y)]
        metric = terms
        action = lambda x: sum(a@x@b.T for a,b in terms)
    l = sum(a*b.trace() for a,b in terms)
    r = sum(b*a.trace() for a,b in terms)
    a, u = np.linalg.eigh(l)
    b, v = np.linalg.eigh(r)
    shampoo = ((u*a**(-.25))@u.T, (v*b**(-.25))@v.T)
    # Offline spectral audit only. Never used for the solve or the timed loop.
    h = sum(np.kron(x,y) for x,y in terms)
    def cond(c):
        e = np.linalg.eigvalsh(c.T@h@c)
        return float(e[-1]/e[0])
    t = cond(np.eye(len(h)))
    power = cond(np.kron(u*a**(-.125),v*b**(-.125)))
    oracle = (float((w/np.repeat(np.stack([w[:5].mean(0),w[5:].mean(0)]),5,0)).max()/
                    (w/np.repeat(np.stack([w[:5].mean(0),w[5:].mean(0)]),5,0)).min())
              if task=="circulant" else 1.)
    return (action,metric,u,v,shampoo,dict(raw=t, marginal=power, oracle=oracle,
            ratio=factor_ratio(terms), inflation=inflation(t,power,
                  t if task!="bilinear" else None)))


def trial(task, seed, method, lr):
    action,metric,u,v,shampoo,spec = problem(task)
    x = np.random.default_rng(seed).normal(size=(len(u),len(v)))
    x /= np.linalg.norm(x)
    initial = (x*action(x)).sum()*.5
    m, var = np.zeros_like(x), np.zeros_like(x)
    if method == "Window":
        p = torch.nn.Parameter(torch.from_numpy(x))
        opt = TTShampoo([p], bond=2, lr=lr)
    hit = None
    start = perf_counter()
    for t in range(1,steps+1):
        g = action(x)
        if method == "SGD":
            update = g
        elif method == "Shampoo":
            update = shampoo[0] @ g @ shampoo[1]
        elif method == "TT2":
            update = solve(metric, g)
        elif method == "Window":
            p.grad = torch.from_numpy(g)
            opt.step()
        else:
            m = .9*m+.1*g
            if method == "Muon":
                q, z, h = np.linalg.svd(m, full_matrices=False)
                update = (q*(z > z.max()*1e-12)) @ h
            else:
                rot = method == "SOAP"
                z, b = (u.T@g@v, u.T@m@v) if rot else (g,m)
                var = .95*var+.05*z*z
                update = (b/(1-.9**t))/(np.sqrt(var/(1-.95**t))+1e-8)
                if rot:
                    update = u@update@v.T
                else:
                    x *= 1-.01*lr
        if method != "Window":
            x -= lr*update
        final = .5*float((x*action(x)).sum())
        if not math.isfinite(final) or final/initial > 1e20:
            return dict(loss=None, failed_at=t)
        if hit is None and final <= 1e-6*initial:
            hit = t
    elapsed = perf_counter()-start
    def size(d):
        if isinstance(d, (list,tuple)):
            return sum(map(size,d))
        if isinstance(d,dict):
            return size(list(d.values()))
        return d.nbytes if isinstance(d,(np.ndarray,torch.Tensor)) else 0
    state = {"SGD":[], "AdamW":[m,var], "SOAP":[m,var,u,v], "Muon":[m],
             "Shampoo":shampoo, "TT2":metric}.get(method)
    return dict(loss=float(final/initial), initial=float(initial), final=final, hit=hit,
                us=elapsed*1e6/steps, bytes=size(opt.state if state is None else state),
                spec=spec, condition={"SGD":spec["raw"],"Shampoo":spec["marginal"],
                                      "TT2":spec["oracle"]}.get(method))
