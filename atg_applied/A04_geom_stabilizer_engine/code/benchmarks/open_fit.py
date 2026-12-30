"""A single fresh CPU fit. See DESIGN.md and replay_open.py."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTORCH_ENABLE_MPS_FALLBACK="0")
import sys
from pathlib import Path
import math
import json
import resource
from time import perf_counter as clock
from statistics import median
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_benchmarks as b
from open_plan import DEV, TEST, OPEN, eta_decay
from geom_stabilizer import LearnedSafeQKNormGuard, local_secant, SoftTriggeredPolar
from geom_stabilizer.attention_guard import standardized_cosine


def inputs(held):
    def tensor(data):
        return torch.tensor(list(data), dtype=torch.long, device="cpu")
    a = (OPEN/"alice.bin").read_bytes()
    assert len(a) == 139266
    spans = {"val": tensor(a[131072:135169])[None]}
    if held:
        spans.update(test=tensor(a[135169:])[None], oz=tensor((OPEN/"oz.bin").read_bytes())[None])
    assert all(x.shape==(1,4097) for x in spans.values())
    return [tensor(a[:131072])], spans


class Intervention(LearnedSafeQKNormGuard):
    """One registered scalar per head; saturated Clip has zero task gradient."""
    def __init__(self, arm, g):
        super().__init__(b.HEADS, init_gain=g)
        self.arm = arm
        if arm=="Fixed":
            self.a_safe = .95
        if arm=="Matched":
            with torch.no_grad():
                tab = super()._scales(torch.arange(513.).view(-1,1))[0]
                self.register_buffer("tab", tab[0,:,0].clone())

    def _scores(self, z, mask):
        if self.arm == "Fixed":
            return super()._scores(z, mask)
        n = mask.sum(-1, keepdim=True).to(z.dtype)
        h, cap, gate = self._scales(n)
        g = self.gain[:,None,None]
        if self.arm=="Clip":
            lim = self.a_safe * (2*n.clamp_min(2).log()).sqrt()
            h = g.clamp(-lim,lim)
        if self.arm=="Matched":
            h = self.tab[n.long()] + (g-8.)
        if self.arm=="Cap":
            h = g
        raw = h*z
        if self.arm in ("Clip","Compress","MidNone"):
            return raw, raw
        capped = cap*(raw/cap).tanh()
        if self.arm in ("Matched","Cap"):
            return raw, capped
        if self.arm in ("Hard","MidHard"):
            return raw, torch.where(gate>=.5, capped, raw)
        raise ValueError("unknown intervention: "+self.arm)


def make(spec):
    family, arm, lr, seed = spec
    b.WIDTH = 48
    torch.random.default_generator.manual_seed(seed)
    recipe = ("qknorm" if arm.startswith("Q") else "learned") if family=="A" else "vanilla"
    depth = 12 if family=="D" and arm!="Ref" else 6
    model = b.LM(depth, recipe)
    eta, decay = eta_decay(spec)
    for block in model.blocks:
        a = block.attn.branch
        if family=="D":
            block.ff.alpha = block.attn.alpha = 1.
        if family=="A":
            g = 1. if arm.endswith("1") else 2.65 if arm.startswith("Mid") else 8.
            if recipe=="qknorm":
                a.gain.data.fill_(g)
            elif arm in ("Fold1","Fold","MidFold"):
                a.guard = LearnedSafeQKNormGuard(b.HEADS, init_gain=g)
            else:
                a.guard = Intervention(arm,g)
    method = dict(A="adamw", D="muon", E="polar")[family]
    if arm=="Exact":
        method = "branch_exact"
    if family=="E" and arm!="Raw":
        method = "trigger"
    opt, aux = b.optimizers(model,method,lr if arm=="Exact" else eta)
    opt.param_groups[0]["weight_decay"] = decay
    if arm.endswith("Full"):
        # Keep the same EMA implementation; override only the scalar response.
        opt = Full(model.matrices(),lr=eta,weight_decay=decay,cosine_trigger=False)
    return model, opt, aux


class Full(SoftTriggeredPolar):
    def _tau(self, p, g, group, eta):
        super()._tau(p,g,group,eta)
        state = self.state[p]
        tau = 1.1*(eta*state["curvature"]/(2-eta*group["weight_decay"]))
        state.update(tau=tau, triggered=tau>0)
        return tau


@torch.no_grad()
def transport(model, before, shrink, probe):
    """Isolated finite branch perturbations transported to last residual."""
    ps = model.matrices()
    after = [p.clone() for p in ps]
    def hidden():
        x = model.emb(probe[:,:-1])
        for layer in model.blocks:
            x = layer(x,model.cos[:64],model.sin[:64],False)
        return x.double().flatten()
    try:
        for p,w in zip(ps,before):
            p.copy_(w)
        ref = hidden()
        v = []
        for i in range(0,len(ps),2):
            for j in (i,i+1):
                ps[j].add_(after[j]-before[j]*shrink)
            v.append(hidden()-ref)
            for j in (i,i+1):
                ps[j].copy_(before[j])
        gram = torch.stack(v) @ torch.stack(v).T / ref.numel()
        return [gram.trace().item(),gram.sum().item()]
    finally:
        for p,w in zip(ps,after):
            p.copy_(w)


@torch.no_grad()
def inference(model, data, arm, cost):
    # End-to-end observer overhead (same model and 4096 targets).
    model.eval()
    def timed(fn):
        fn()
        ts = []
        for _ in range(3):
            t = clock()
            y = fn()
            ts.append(clock()-t)
        return y, median(ts)
    plain,cost["plain"] = timed(lambda:b.evaluate(model,data,512))
    seen,cost["observed"] = timed(lambda:b.evaluate(model,data,512,True))
    assert plain["loss"]==seen["loss"]
    if arm not in ("Fold","Fold1","MidFold"):
        return {}
    # First attention layer on one actual 512-byte input.
    layer = model.blocks[0].attn.branch
    x = model.emb(data[:,:512])
    q,k,v = layer.qkv(layer.pre(x)).view(1,512,3,2,24).permute(2,0,3,1,4).unbind(0)
    q,k = (b.rope(t,model.cos[:512],model.sin[:512]) for t in (q,k))
    y,cost["dense"] = timed(lambda:layer.guard(q,k,v,is_causal=True))
    z,cost["chunk"] = timed(lambda:layer.guard.chunked(q,k,v,is_causal=True,chunk_size=64))
    gates = torch.cat([bl.attn.branch.guard._scales(torch.arange(449.,513.)[:,None])[2].flatten()
                       for bl in model.blocks])
    return dict(chunk_error=(y-z).abs().max().item(),
                gates=[int((gates==0).sum()),int(((gates>0)&(gates<1)).sum()),int((gates==1).sum())])


def digest(xs):
    return b.sha(b"".join(x.detach().contiguous().numpy().tobytes() for x in xs))


def fit(spec, steps=512):
    t0 = clock()
    k,arm,lr,seed = spec
    assert seed in DEV+TEST and torch.get_default_device().type=="cpu"
    held = seed in TEST
    eta,decay = eta_decay(spec)
    train,spans = inputs(held)
    windows = b.batches(train,64,steps,seed)
    probe = b.batches(train,64,1,seed+98765)[0]
    model,opt,aux = make(spec)
    ps = model.matrices()
    drift = b.imbalance(model)
    times = dict(train=0.,probe=0.,eval=0.,same=0.,cross=0.,transport=0.,cumulative=[])
    r = dict(spec=list(spec), eta=eta, decay=decay, status="ok", train=[], probe=[], controller=[],
             curve=[], params=sum(p.numel() for p in model.parameters()), width=b.WIDTH,
             device=str(ps[0].device), threads=[torch.get_num_threads(),torch.get_num_interop_threads()],
             deterministic=torch.are_deterministic_algorithms_enabled(), torch=str(torch.__version__),
             init=digest(ps), full_init=digest(model.parameters()), windows=digest(windows),
             probe_id=digest([probe]), spans={s:digest([v]) for s,v in spans.items()}, cost=times)
    times["setup"] = clock()-t0
    prev = None
    try:
        for i,batch in enumerate(windows,1):
            if i==1 and k=="D":
                before = [p.detach().clone() for p in ps]
            start = clock()
            model.zero_grad(set_to_none=True)
            loss = b.loss(model,batch)
            loss.backward()
            if not torch.isfinite(loss) or not torch.stack([p.grad.isfinite().all() for p in model.parameters()]).all():
                raise FloatingPointError("nonfinite loss/gradient")
            r["train"].append(loss.item())
            if k=="E" and arm!="Raw":
                t = clock()
                same = local_secant(ps,lambda:b.loss(model,batch))
                times["same"] += clock()-t
                t = clock()
                x = torch.cat([p.detach().flatten() for p in ps]).double()
                g = torch.cat([p.grad.flatten() for p in ps]).double()
                cross = same if prev is None else ((g-prev[1]).norm()/(x-prev[0]).norm()).item()
                prev = x,g
                if not math.isfinite(cross):
                    raise FloatingPointError("cross-step estimate")
                times["cross"] += clock()-t
                opt.param_groups[0]["curvature"] = same if arm.startswith("Same") else cross
            opt.step()
            aux.step()
            if k=="E" and arm!="Raw":
                state = opt.state[ps[0]]
                r["controller"].append([same,cross,state["curvature"],state["tau"]])
            times["train"] += clock()-start
            if i==8:
                times["cold8"] = times["train"]
            if i==1 and k=="D":
                t = clock()
                r["transport"] = transport(model,before,1-eta*decay,probe)
                times["transport"] = clock()-t
            if i%64==0 or i==steps:
                times["cumulative"].append(times["train"])
                t = clock()
                ref = b.loss(model,probe)
                norm = torch.cat([v.flatten() for v in torch.autograd.grad(ref,ps)]).norm().item()
                if not math.isfinite(ref.item()+norm):
                    raise FloatingPointError("probe")
                r["probe"].append([ref.item(),norm])
                times["probe"] += clock()-t
                t = clock()
                curve = {}
                if arm in ("Fold1","Fold","MidFold","MidHard","MidNone"):
                    with torch.no_grad():
                        gs = torch.cat([bl.attn.branch.guard._scales(torch.arange(2.,65.)[:,None])[2].flatten()
                                        for bl in model.blocks])
                    curve["train_gate"] = [int((gs==0).sum()),int(((gs>0)&(gs<1)).sum()),int((gs==1).sum())]
                for name,data in spans.items():
                    z = b.evaluate(model,data,512 if k=="A" else 64,k=="A" and name!="val")
                    curve[name] = z["loss"]
                    if "peak_fraction" in z:
                        curve[name+"_count"] = round(z["peak_fraction"]*6144)
                        curve[name+"_mass"] = z["participation"]
                r["curve"].append(curve)
                times["eval"] += clock()-t
        times["wall"] = clock()-t0
        times["rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024)
        r.update(drift=b.imbalance(model)-drift, final=digest(model.parameters()))
        if held and k=="A":
            r.update(inference(model,spans["test"],arm,times))
    except (FloatingPointError,torch.linalg.LinAlgError,OverflowError) as err:
        r.update(status="failed",reason=str(err),failed_at=len(r["train"]))
    return r


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(fit(json.loads(sys.argv[1])),allow_nan=False,separators=(",",":")))
