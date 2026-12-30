"""Inference-only D controls: lossless ID storage with a bounded append bank."""
import json
from pathlib import Path
import random
import sys
import time
import weakref

from learned import (torch, Binding, NEW, TEST, batch, rng, train, train_data,
                     digest, sources, unit, scan, fingerprint, cpu_name)
from torch.utils._python_dispatch import TorchDispatchMode

BASE = Path(__file__).resolve().parent
ARMS = ("Full","KV13","All","Mute","Decay","Freeze")
MODES = ("write","pack","read","rebuild","packed_read")


def append(state, ids, colors, cap):
    """Synchronous streams. No implicit overflow or persistent input views."""
    if state is None:
        state = (torch.zeros(len(ids),cap,2,dtype=torch.uint8),
                 torch.zeros(len(ids),dtype=torch.int16))
    bank,count = state
    start = int(count[0])
    end = start+ids.size(1)
    if bank.size(1)!=cap or end>cap or not (count==start).all():
        raise ValueError("capacity or asynchronous batch")
    if ids.shape!=colors.shape or ids.dtype!=torch.long or colors.dtype!=torch.long:
        raise ValueError("expected paired long inputs")
    if (ids<0).any() or (ids>255).any() or (colors<0).any() or (colors>7).any():
        raise ValueError("not a D symbol")
    bank[:,start:end,0].copy_(ids)
    bank[:,start:end,1].copy_(colors)
    count.fill_(end)
    return state


def pack(net,ids,v,fill=False):
    """Base: same pins, same edits. Fill: expand only the read set."""
    h = None
    if net.d:
        k,y = unit(net.addr(ids)), net.val(v)
        j = torch.arange(ids.size(1))
        pin = (j<16)&(j%2==1)
        beta = net.gate(ids).sigmoid()
        a = torch.full_like(beta,.999)
        if net.edit!="all":
            y = y.masked_fill(pin[None,:,None],0.)
            if net.edit in ("decay","freeze"):
                beta = beta.masked_fill(pin[None,:,None],0.)
            if net.edit=="freeze":
                a = a.masked_fill(pin[None,:,None],1.)
        _,h = scan(k[:,None],k[:,None],(y*beta)[:,None],k[:,None],
                   a[:,None],beta[:,None],(a*0)[:,None],kind="delta")
        h = h[:,0]
        if fill:
            cap = (1288-512-2)//2
            ids,v = ids[:,:cap],v[:,:cap]
        else:
            cap = 8
            ids,v = ids[:,pin],v[:,pin]
    elif net.m==13 and not fill:
        cap = 13
        ids,v = ids[:,:cap],v[:,:cap]
    else:
        cap = 496
    return h,*append(None,ids,v,cap)


def unpack(net, state):
    h,bank,count = state
    n = int(count[0])
    if not n or not (count==n).all():
        raise ValueError("empty or asynchronous batch")
    ids,v = bank[:,:n].long().unbind(-1)
    return h,unit(net.addr(ids)),net.val(v),torch.ones_like(ids,dtype=torch.bool)


def size(state):
    return sum(x.untyped_storage().nbytes()//len(x) for x in state if x is not None)


class Live(TorchDispatchMode):
    """Peak visible new tensor storage at operator returns, including result.

    Hold weak references only. Deduplicate aliases by CPU storage data pointer;
    ignore model, inputs, and existing state. Not native workspaces or RSS.
    """
    def __init__(self, external):
        super().__init__()
        self.external = {x.untyped_storage().data_ptr() for x in external if x is not None}
        self.refs = weakref.WeakValueDictionary()
        self.peak = 0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out = func(*args,**(kwargs or {}))
        for x in out if isinstance(out,(list,tuple)) else (out,):
            if isinstance(x,torch.Tensor):
                assert x.device.type=="cpu"
                self.refs[id(x)] = x
        live = {}
        for x in list(self.refs.values()):
            storage = x.untyped_storage()
            if storage.data_ptr() not in self.external:
                live[storage.data_ptr()] = storage.nbytes()
        self.peak = max(self.peak,sum(live.values()))
        return out


def probe(net,seed,n,t,clock):
    ids,v,q = [x[:1] for x in batch(128,n,t,rng(91000+seed+t*100))[:3]]
    a,b = net.write(ids,v),pack(net,ids,v)
    tasks = dict(write=lambda:net.write(ids,v),pack=lambda:pack(net,ids,v),
                 read=lambda:net.query(q,a),rebuild=lambda:unpack(net,b),
                 packed_read=lambda:net.query(q,unpack(net,b)))
    assert torch.equal(tasks["read"](),tasks["packed_read"]())
    peaks = {}
    for name,fn in tasks.items():
        monitor = Live([*net.parameters(),ids,v,q,*a,*b])
        with monitor:
            fn()
        peaks[name] = monitor.peak
    times = []
    if clock:
        g = random.Random(451000+seed+t*100)
        for rep in range(-2,9):
            order = list(tasks)
            g.shuffle(order)
            for index,mode in enumerate(order):
                fn = tasks[mode]
                start = time.perf_counter_ns()
                for _ in range(10):
                    fn()
                elapsed = time.perf_counter_ns()-start
                if rep>=0:
                    times.append(dict(rep=rep,mode=mode,order=index,ns=elapsed,calls=10))
    return dict(seed=seed,length=t,peak=peaks,times=times,checkpoint=fingerprint(net))


@torch.inference_mode()
def evaluate(net,seed,arm,n,t,fill):
    ids,v,q,y,alt,y2,_ = batch(128,n,t,rng(91000+seed+t*100))
    logits = []
    changes = []
    for values in (v,alt):
        dense = net(ids,values,q)
        state = pack(net,ids,values,fill)
        out = net.query(q,unpack(net,state))
        delta = (out-dense).abs()
        changes.append([int((delta!=0).sum()),float(delta.max())])
        if not fill:
            assert torch.equal(out,dense)
        logits.append(out)
    out,cf = logits
    loss = -out.double().log_softmax(-1).gather(-1,y[...,None]).sum()
    changed = y[:,0]!=y2[:,0]
    correct = out.argmax(-1)==y
    both = correct[:,0] & (cf[:,0].argmax(-1)==y2[:,0]) & changed
    return dict(seed=seed,arm=arm,fill=fill,length=t,n=y.numel(),bytes=size(state),
                kept=int(state[-1][0]),correct=int(correct.sum()),nll=float(loss),
                changed=int(changed.sum()),both=int(both.sum()),diff=changes,
                logits=2*out.numel())


def run(clock=True):
    src = {**sources(),**{"benchmarks/"+p:digest(BASE/p) for p in
                           ("packed.py","learned.py","protocol.txt")}}
    data = dict(sources=src,runs=[],rows=[],profiles=[],cpu=cpu_name())
    for seed in NEW:
        for arm in ARMS:
            torch.random.default_generator.manual_seed(seed)
            net = Binding(arm)
            info = train(net,train_data(seed),.012)
            data["runs"].append(dict(seed=seed,arm=arm,**info))
            for n,t in TEST:
                for fill in ((False,True) if arm!="Full" else (False,)):
                    data["rows"].append(evaluate(net,seed,arm,n,t,fill))
                if arm=="Full":
                    with torch.inference_mode():
                        data["profiles"].append(probe(net,seed,n,t,clock))
            assert fingerprint(net)==info["checkpoint"]
            print("packed",seed,arm,info["checkpoint"],flush=True)
    return data


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.empty(0).device.type=="cpu"
    data = run()
    if sys.argv[1:]==["--write"]:
        p = Path(__file__).with_suffix(".json")
        p.write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
        print(p,p.stat().st_size,digest(p),p.read_text().splitlines()[0])
