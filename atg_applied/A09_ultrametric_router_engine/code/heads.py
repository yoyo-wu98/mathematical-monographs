"""Frozen, last-visible positions of a CPU byte model and a scaling probe."""
from bench_lm import (torch, run, corpus, B, H, STEPS, Path, sys, json, ROOT,
                      UltrametricMoERouter)
from study import StratifiedAttention, softmax, mse, top, math, now, np, median


def heads(model, blocks, shifted=False):
    # No future rows: the only query is at time 63, sees exactly 0..63.
    z = model.token(blocks[:, :-1]) + model.pos
    index = 3 if shifted else 0
    for layer in model.layers[:index]:
        z, _, _ = layer(z)
    layer = model.layers[index]
    qkv = layer.qkv(layer.n1(z)).view(len(z),64,3,H,12).permute(0,3,2,1,4)
    return qkv.double().numpy()


def ordered(x, v, rule):
    if rule == "position":
        return x,v
    ids = np.argsort(x[:, x.var(0).argmax()], kind="stable")
    return x[ids],v[ids]


def evaluate(traces, rule, thresholds, kind):
    rows = []
    for b, block in enumerate(traces):
        for h, (queries,x,v) in enumerate(block):
            q = queries[-1]
            t = q/math.sqrt(12)
            if kind == "perm":
                v = v[np.random.default_rng([b,h,10]).permutation(64)]
            if kind == "shuffle":
                ids = np.random.default_rng([b,h,11]).permutation(64)
                x,v = x[ids],v[ids]
            start = now()
            x,v = ordered(x,v,rule)
            gate = StratifiedAttention(x,v,8,detect=True,thresholds=thresholds)
            build = now()-start
            y = softmax(x@t)@v
            for k in (3,6,13):
                ns, err = {}, {}
                calls = dict(dense=lambda:softmax(x@(q/math.sqrt(12)))@v,
                             top=lambda:top(x,v,q/math.sqrt(12),k),
                             one=lambda:gate._sparse(t,k),gate=lambda:gate(q,k))
                for key in np.random.default_rng([b,h,k]).permutation(list(calls)).tolist():
                    fn = calls[key]
                    fn()
                    laps = []
                    for _ in range(3):
                        start = now()
                        z = fn()
                        laps.append(now()-start)
                    err[key] = mse(z,y)
                    ns[key] = median(laps)
                a = bool(gate(q,k,return_route=True)[1])
                assert err["gate"] == (err["one"] if a else 0.)
                rows.append([b,h,k,gate.strength(t),gate.alignment,a,err,ns,build])
    return rows


def scale():
    # Same 512 CPU rows, no expert networks; include rank, mix and count.
    torch.random.default_generator.manual_seed(718)
    times = {}
    for e in (8,32,128):
        x = torch.randn(512,48)
        m = UltrametricMoERouter(48,e).eval()
        bias = torch.linspace(-.02,.02,e)
        def route(name):
            if name == "flat":
                s = m.proj(x)
            else:
                m.gamma = .72 if name == "guard" else .54
                m.steps = 1 if name == "once" else 3
                s = m.log_probs(x)
            ids = (s+bias).topk(2).indices
            mix = s.gather(1,ids).softmax(-1)
            return mix, torch.bincount(ids.flatten(),minlength=e)

        names = ["flat","guard","once","three"]
        for name in names:
            times[name+str(e)] = []
        rng = np.random.default_rng([718,e])
        for i in range(55):
            for name in rng.permutation(names).tolist():
                start = now()
                mix,c = route(name)
                ns = now()-start
                assert int(c.sum()) == 1024 and mix.shape == (512,2)
                if i >= 5:
                    times[name+str(e)].append(ns)
    return times


def main():
    data, info = corpus(ROOT/"corpus",True)
    final = json.loads((ROOT/"evidence/final.json").read_bytes())
    ref = next(r for r in final["rows"] if r["method"]=="plain" and r["seed"]==101)
    r, model = run("plain", ref["config"], 101, data["train"], data["test"],
                   STEPS, return_model=True)
    assert info == final["info"]
    for key in ("losses","load","initial","order","batches","trace","churn"):
        if r[key] != ref[key]:
            raise ValueError("frozen refit differs: "+key)
    thresholds = json.loads((ROOT/"evidence/study.json").read_bytes())["locks"]["4096"]["thresholds"]
    with torch.no_grad():
        val = heads(model,data["validation"][:16])
        costs = {name:sum(row[6]["one"] for row in evaluate(val,name,thresholds,"validation")
                          if row[2]==6)/64 for name in ("position","axis")}
        rule = min(costs,key=costs.get)
        test = data["test"][:64]
        x = heads(model,test)
        rows = {k:evaluate(x,rule,thresholds,k) for k in ("visible","perm","shuffle")}
        rows["layer4"] = evaluate(heads(model,test,True),rule,thresholds,"layer4")
        with Path(sys.argv[1]).open("x") as f:
            json.dump(dict(val=costs, rule=rule,rows=rows,scale=scale()),
                      f,allow_nan=False,separators=(",",":"))
    print("paired frozen refit matched", costs,rule)


if __name__ == "__main__":
    main()
