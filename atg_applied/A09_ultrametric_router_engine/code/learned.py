"""CPU teacher-forced inference on longer, newly trained byte LMs."""
import argparse
import math
from pathlib import Path
import random
import time
import bench_lm as lm
from bench_lm import torch, F, ROOT, STEPS, H, sha
import numpy as np
from ultrametric_router import __version__, UltrametricPrefixAttention, StratifiedAttention
from ultrametric_router.geometry import profile, choose_cut
from ultrametric_router.prefix_attention import softmax, _expanded
from matched import write
from decision import commitment, schedules, chunks


def stamp():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(start):
    return [b-a for a,b in zip(start,stamp())]


def build(keys, values, method, gated):
    if method == "dense":
        return None, None, {}
    order = np.argsort(keys[:,keys.var(0).argmax()], kind="stable")
    x,v = keys[order],values[order]
    tree = UltrametricPrefixAttention(x, values=v)
    mid = tree.depth//2
    cut = None
    if method == "fixed":
        cut = mid+1
    elif method == "trace":
        cut = choose_cut(profile(np.trace(tree.scatter,axis1=1,axis2=2)/tree.d))
    elif method != "query":
        raise ValueError(method)
    gates = {}
    if gated:
        for depth in ([cut] if cut else range(mid-1,mid+2)):
            gates[depth] = StratifiedAttention(x,v,1<<depth,detect=True,thresholds=(.65,.8))
    return tree,cut,gates


def attend(q, x, v, n, k, index):
    """x,v contain exactly the visible rows. k bounds the immutable prefix."""
    tree,cut,gates = index
    t = q/math.sqrt(len(q))
    if tree is not None:
        if cut is None:
            cut = choose_cut(tree.clock(q))
        if not gates or gates[cut].accepts(t):
            plan = tree.plan(q,k,cut=cut,allocator="proportional",offsets="balanced")
            ids = plan["indices"]
            # One normalizer. Center the union, not each side separately.
            scores = np.concatenate((tree.keys[ids] @ t, x[n:] @ t))
            delta = np.concatenate((plan["correction"], np.zeros(len(x)-n)))
            values = np.concatenate((tree.values[ids], v[n:]))
            return softmax(_expanded(scores,delta)) @ values, cut, True
    return softmax(x @ t) @ v, cut, False


class Intervention:
    def __init__(self,n,method,k,gated):
        self.n,self.method,self.k,self.gated = n,method,k,gated

    def __call__(self,q,k,v):
        n = self.n
        # Only rows before the intervention use native attention here.
        pre = F.scaled_dot_product_attention(q[:,:,:n-1],k[:,:,:n-1],v[:,:,:n-1],is_causal=True)
        qs,xs,vs = (a[0].double().numpy() for a in (q,k,v))
        tail = np.empty_like(qs[:,n-1:])
        self.cuts, self.use = [], []
        start = stamp()
        indices = [build(x[:n],v[:n],self.method,self.gated) for x,v in zip(xs,vs)]
        self.build = elapsed(start)
        start = stamp()
        for h,(x,v,index) in enumerate(zip(xs,vs,indices)):
            for j,z in enumerate(qs[h,n-1:]):
                y,depth,sparse = attend(z,x[:n+j],v[:n+j],n,self.k,index)
                tail[h,j] = y
                self.cuts.append(depth)
                self.use.append(sparse)
        self.calls = elapsed(start)
        self.out, self.inputs = tail,(qs,xs,vs)
        return torch.cat((pre,torch.from_numpy(tail).to(q.dtype).unsqueeze(0)),dim=2)


def infer(model,layer,seq,n,policy):
    hook = Intervention(n,*policy) if policy else None
    block = model.layers[layer-1]
    block.intervention = hook
    try:
        start = stamp()
        logits = model(seq[None,:-1])[0]
        full = elapsed(start)
    finally:
        del block.intervention
    losses = F.cross_entropy(logits[0,n-1:].double(),seq[n:],reduction="none").tolist()
    result = dict(full=full,losses=losses)
    if hook:
        result.update(build=hook.build,calls=hook.calls)
    return result,hook


def diagnostics(n,refs,rows,hooks):
    # Untimed, separate prefix-only comparisons and auditable cut inputs.
    qs,xs,vs = refs.inputs
    meta = []
    for h,(x,v) in enumerate(zip(xs,vs)):
        tree,_,gates = build(x[:n],v[:n],"query",True)
        trace = (np.trace(tree.scatter,axis1=1,axis2=2)/tree.d).tolist()
        rises, fractions = [], []
        for j,q in enumerate(qs[h,n-1:]):
            t = q/math.sqrt(len(q))
            rises.append(tree.clock(q)["variance"].tolist())
            fractions.append([[g.strength(t),g.alignment] for g in gates.values()])
            y = softmax(x[:n] @ t) @ v[:n]
            for name,(method,k,gated) in schedules(n).items():
                if method=="dense":
                    continue
                hook = hooks[name]
                i = 16*h+j
                cut = hook.cuts[i]
                if hook.use[i]:
                    pred = tree(q,None,k,cut=cut,allocator="proportional",offsets="balanced")
                    if not j:
                        np.testing.assert_allclose(pred,hook.out[h,j],atol=1e-12,rtol=1e-12)
                else:
                    pred = y
                rows[name].setdefault("prefix",[]).append(float(np.mean((pred-y)**2)))
        meta.append(dict(trace=trace,rises=rises,fractions=fractions))
    for name,hook in hooks.items():
        if name=="dense":
            continue
        rows[name].update(cuts=hook.cuts,use=hook.use,
                         mse=((hook.out-refs.out)**2).mean(-1).ravel().tolist())
    return meta


@torch.no_grad()
def evaluate(model,test,n,seed):
    rng = random.Random(seed*1000+n)
    policies = dict(native=None,**schedules(n))
    cases = []
    for layer in (1,4):
        for policy in policies.values():
            infer(model,layer,test[0],n,policy)
        for chunk,seq in enumerate(test):
            order = list(policies)
            rng.shuffle(order)
            rows,hooks = {},{}
            for name in order:
                rows[name],hook = infer(model,layer,seq,n,policies[name])
                if hook:
                    hooks[name] = hook
            heads = diagnostics(n,hooks["dense"],rows,hooks)
            cases.append(dict(layer=layer,chunk=chunk,order=order,rows=rows,heads=heads))
    return cases


def study(n,seed):
    lm.T = n+15
    def data(name):
        raw = chunks(ROOT/"corpus",name,n)
        return torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().view(-1,n+16),sha(raw)
    train,tr = data("train")
    test,te = data("test")
    row,model = lm.run("plain",7,seed,train,test,STEPS,return_model=True)
    cases = evaluate(model,test,n,seed)
    return dict(n=n,seed=seed,train=tr,test=te,fit=row,cases=cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    protocol = commitment(ROOT/"evidence")
    results = []
    for n in (128,256):
        for seed in (8101,8102):
            results.append(study(n,seed))
            print("completed",n,seed,len(results[-1]["cases"]),flush=True)
    write(args.out/"learned.json",dict(protocol=protocol,release=__version__,
          torch=str(torch.__version__),numpy=np.__version__,results=results))
