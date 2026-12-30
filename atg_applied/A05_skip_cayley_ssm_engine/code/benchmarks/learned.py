"""D: read-only queries on learned event bindings. E: chronological character LM."""
from pathlib import Path
import json
import sys
from run_benchmarks import (torch, nn, F, rng, perm, scan, unit, follow, digest,
                            TinyLM, ARMS, SEEDS, sources, ROOT)
from timing import cpu_name, measure, fingerprint

BASE = Path(__file__).resolve().parent
NEW = tuple(range(307,313))
# (recurrent width, slots, admission edit); -1 means unrestricted softmax.
PLAN = {"Local": (0,0,"none"), "KV13": (0,13,"none"), "D40": (40,0,"all"),
        "All": (16,8,"all"), "Mute": (16,8,"mute"), "Decay": (16,8,"decay"),
        "Freeze": (16,8,"freeze"), "Full": (0,-1,"none")}
TEST = ((16,64),(32,128),(64,256),(16,512))


def batch(b, n, length, g):
    # [key,value] events, then nuisance writes from a disjoint key alphabet.
    # Read events carry only a key. No values enter the query block.
    m = length - 2*n
    ids = torch.cat((perm(b,128,g)[:,:n],torch.randint(128,256,(b,m),generator=g)),1)
    vals = torch.randint(8,ids.shape,generator=g)
    j = perm(b,n,g)
    query = ids.gather(1,j)
    target = vals.gather(1,j)
    alt = vals.clone()
    alt[:,:n] = vals[:,:n].roll(1,1)
    return ids,vals,query,target,alt,alt.gather(1,j),j


class Binding(nn.Module):
    """A structured transducer, not an unmarked token LM.

    Fixed odd-index pins for hybrids, prefix for KV13. No equality lookup, label readout
    or test-time optimization. Shared key and value tables in all 16-wide arms.
    """
    def __init__(self, arm):
        super().__init__()
        self.d,self.m,self.edit = PLAN[arm]
        d = self.d or 16
        self.addr = nn.Embedding(256,d)
        self.val = nn.Embedding(8,8)
        self.gate = nn.Embedding(256,1)
        nn.init.zeros_(self.gate.weight)
        self.read = nn.Linear(8,8)
        self.scale = nn.Parameter(torch.tensor(8.))
        self.mix = nn.Parameter(torch.tensor(0.))
        self.local = nn.Linear(d,8)

    def write(self, ids, vals, state=None, start=0):
        # Carry only dense [8,d], and the raw learned KV plus validity bits.
        b,t = ids.shape
        h,kc,vc,valid = (None,None,None,None) if state is None else state
        if not self.d and not self.m:
            return None,None,None,None
        k,v = unit(self.addr(ids)), self.val(vals)
        pos = torch.arange(start,start+t)
        if self.m:
            pin = (pos<16)&(pos%2==1) if self.d else ((pos<self.m) | (self.m<0))
            if self.m<0:
                kc = k if kc is None else torch.cat((kc,k),1)
                vc = v if vc is None else torch.cat((vc,v),1)
                valid = torch.ones(kc.shape[:2],dtype=torch.bool)
            else:
                if kc is None:
                    kc = k.new_zeros(b,self.m,k.size(-1))
                    vc = v.new_zeros(b,self.m,v.size(-1))
                    valid = torch.zeros(b,self.m,dtype=torch.bool)
                slots = pos[pin]//2 if self.d else pos[pin]
                kc = kc.index_copy(1,slots,k[:,pin])
                vc = vc.index_copy(1,slots,v[:,pin])
                valid = valid.index_fill(1,slots,True)
        if self.d:
            beta = self.gate(ids).sigmoid()
            a = torch.full_like(beta,.999)
            if self.m and self.edit!="all":
                pin = pin[None,:,None]
                v = v.masked_fill(pin,0.)
                if self.edit in ("decay","freeze"):
                    beta = beta.masked_fill(pin,0.)
                if self.edit=="freeze":
                    a = a.masked_fill(pin,1.)
            if t==1:
                e = k.transpose(1,2)
                s = k.new_zeros(b,8,self.d) if h is None else h
                h = a*s + beta*(v.transpose(1,2)-a*(s@e))@k
            else:
                _,h = scan(k[:,None],k[:,None],(v*beta)[:,None],k[:,None],a[:,None],
                           beta[:,None],(a*0)[:,None],None if h is None else h[:,None],kind="delta")
                h = h[:,0]
        return h,kc,vc,valid

    def query(self,q,state):
        h,kc,vc,valid = state
        x = unit(self.addr(q))
        if not self.d and not self.m:
            return self.local(x)
        r = x @ h.mT if self.d else None
        if self.m:
            dots = (x @ kc.mT).masked_fill(~valid[:,None],-torch.inf)
            z = (self.scale*dots).softmax(-1) @ vc
            if self.d:
                w = (12*(dots.amax(-1,True)-.8)+self.mix).sigmoid()
                z = torch.lerp(r,z,w)
            r = z
        return self.read(r)

    def forward(self,ids,vals,q):
        return self.query(q,self.write(ids,vals))


def train(net, stream, lr):
    opt = torch.optim.AdamW(net.parameters(),lr=lr,foreach=False)
    trace = []
    for inputs,y in stream:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(*inputs).flatten(0,1),y.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        trace.append(float(loss.detach()))
    net.eval()
    return dict(params=sum(p.numel() for p in net.parameters()),losses=trace,
                checkpoint=fingerprint(net))


def train_data(seed):
    g = rng(81000+seed)
    for _ in range(160):
        ids,v,q,y,*_ = batch(32,16,64,g)
        yield (ids,v,q),y


@torch.inference_mode()
def evaluate(net, seed,n,length,arm):
    ids,v,q,y,alt,y2,j = batch(128,n,length,rng(91000+seed+length*100))
    state = net.write(ids,v)
    mem = sum(z[0].numel()*z.element_size() for z in state if z is not None)
    out = net.query(q,state)
    cf = net(ids,alt,q)
    # Common partition by chronology, NOT a learned hit indicator.
    loss = -out.double().log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    pin = (j<16)&(j%2==1)
    return dict(seed=seed, length=length, arm=arm, n=loss.numel(), bytes=mem,
                correct=int((out.argmax(-1)==y).sum()), nll=float(loss.sum()),
                pinned=float(loss[pin].sum()), rest=float(loss[~pin].sum()),
                **follow(out[:,0],cf[:,0],y[:,0],y2[:,0]))


@torch.inference_mode()
def clocks(seed,nets):
    ids,v,q,*_ = batch(128,32,128,rng(91000+seed+12800))
    stream = list(zip(ids[:1].split(1,1),v[:1].split(1,1)))
    asks = q[:1].split(1,1)
    def step(net):
        h = None
        for pos,(i,y) in enumerate(stream):
            h = net.write(i,y,h,start=pos)
        return torch.cat([net.query(k,h) for k in asks],1)
    def prefill(net):
        return net(ids[:1],v[:1],q[:1])
    for net in nets.values():
        torch.testing.assert_close(step(net),prefill(net),atol=3e-5,rtol=3e-5)
    return measure(seed,nets,dict(step=step,prefill=prefill,
                   batch=lambda net:net(ids[:8],v[:8],q[:8])),
                   dict(step=128,prefill=128,batch=1024))


def chars():
    lines = (BASE/"alice.txt").read_text(encoding="ascii").splitlines()
    assert len(lines)==12
    def encode(chapters):
        return torch.tensor([0 if c==" " else ord(c)-96 for c in " ".join(chapters)])
    return encode(lines[:9]),encode(lines[10:])


def windows(text,seed):
    g = rng(seed+200000)
    for _ in range(160):
        i = torch.randint(len(text)-128,(8,1),generator=g)+torch.arange(129)
        x = text[i]
        yield (x[:,:-1],),x[:,1:]


def english(seed,arm):
    tr,te = chars()
    # Disjoint 129-character test windows, no context carried across windows.
    a = te[:len(te)//129*129].view(-1,129)
    x,y = a[:,:-1],a[:,1:]
    info = {}
    if arm=="Bigram":
        c = torch.ones(729,dtype=torch.double)
        for (u,),label in windows(tr,seed):
            c += (27*u+label).flatten().bincount(minlength=729)
        out = c.view(27,27).log()[x]
    else:
        torch.random.default_generator.manual_seed(seed)
        net = TinyLM(arm)
        net.token,net.prev = nn.Embedding(27,24),nn.Embedding(27,24)
        net.head[-1] = nn.Linear(24,27)
        info = train(net,windows(tr,seed),.004)
        with torch.inference_mode():
            out = torch.cat([net(z) for z in x.split(8)])
    nll = F.cross_entropy(out.double().flatten(0,1),y.flatten(),reduction="sum")
    return dict(seed=seed,arm=arm,n=y.numel(),nll=float(nll),**info)


def run(clock=True):
    result = dict(sources={**sources(), **{"benchmarks/"+n:digest(BASE/n)
                   for n in ("learned.py","protocol.txt","alice.txt")}},
                   D=[],runs=[],inter=[],E=[])
    if clock:
        result["cpu"] = cpu_name()
    for seed in NEW:
        nets = {}
        for arm in PLAN:
            torch.random.default_generator.manual_seed(seed)
            model = nets[arm] = Binding(arm)
            info = train(model,train_data(seed),.012)
            result["runs"].append(dict(seed=seed,arm=arm,**info))
            for n,length in TEST:
                result["D"].append(evaluate(model,seed,n,length,arm))
        print("D",seed,"trained",flush=True)
        if clock:
            result["inter"].extend(clocks(seed,nets))
    for seed in SEEDS[:3]:
        for arm in (*ARMS,"Bigram"):
            r = english(seed,arm)
            result["E"].append(r)
            print("E",seed,arm,r["nll"]/r["n"],flush=True)
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.empty(0).device.type=="cpu"
    data = run()
    if sys.argv[1:]==["--write"]:
        p = BASE/"learned.json"
        p.write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
        print(p,p.stat().st_size,digest(p),p.read_text().splitlines()[0])
