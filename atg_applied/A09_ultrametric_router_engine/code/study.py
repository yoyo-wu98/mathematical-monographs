"""Matched single-query CPU frontiers. See DESIGN.md. No model training."""
from bench_attention import (sample, softmax, UltrametricPrefixAttention, kmeans,
                             np, math, median, now, Path, json, sys, D)
from ultrametric_router import StratifiedAttention
from ultrametric_router.geometry import choose_cut, minimax_counts

BUDGETS = (5, 10, 20)
PRIMARY = ('hier', 'flat', 'perm', 'shuffle')
STRESS = ('mixed', 'irregular', 'noisy', 'shift')
TIMED = 'dense top heap vector six tuned cluster ranked gate strict detect'.split()


def context(seed, n, kind):
    x, v, q = sample(seed, n, "flat" if kind == "flat" else "hier")
    r = np.random.default_rng([991, seed, n])
    if kind == "perm":
        v = v[r.permutation(n)]
    elif kind == "shuffle":
        order = r.permutation(n)
        x, v = x[order], v[order]
    elif kind == "mixed":
        # Disjoint query coordinates see depth five or seven in the same KV.
        for i, g in enumerate((32, 128)):
            a = np.repeat(r.normal(size=(g, D//2)), n//g, axis=0)
            x[:, i*16:(i+1)*16] = a + .22*r.normal(size=a.shape)
            q[i::2, (1-i)*16:(2-i)*16] = 0
        v = np.repeat(r.normal(size=(128,D)), n//128, axis=0) + .2*r.normal(size=v.shape)
    elif kind == "irregular":
        sizes = 1 + r.multinomial(n-53, r.dirichlet(np.ones(53)*2))
        x, v = [np.repeat(r.normal(size=(53,D)), sizes, axis=0) +
                .25*r.normal(size=(n,D)) for _ in range(2)]
    elif kind == "noisy":
        x += .9*r.normal(size=x.shape)
    elif kind == "shift":
        # Aligned in bulk, rare large residuals invisible to the average test.
        idx = r.choice(n, n//128, replace=False)
        x[idx] += 3*r.normal(size=(len(idx),D))
        v[idx] = r.normal(size=(len(idx),D))
    return x, v, q


def mse(y, truth):
    return float(np.mean((y-truth)**2))


def top(x, v, t, k):
    a = x @ t
    idx = np.argpartition(-a, k-1)[:k]
    return softmax(a[idx]) @ v[idx]


def calibrate(n):
    trials = []
    for seed in range(601,606):
        for kind in ("hier", "flat", "perm"):
            x, v, queries = context(seed, n, kind)
            for depth in (5,6,7):
                obj = StratifiedAttention(x, v, 1 << depth, detect=True)
                for query_id, q in enumerate(queries):
                    t = q/math.sqrt(D)
                    y = softmax(x@t)@v
                    k = round(.1*n)
                    trials.append([seed, kind, depth, obj.strength(t), obj.alignment,
                                   mse(obj._sparse(t,k),y), mse(top(x,v,t,k),y), query_id])
    # Minimize validation error on the intended (ordered) workload.
    best = min((sum(r[5] for r in trials if r[2]==d and r[1]=="hier"), d)
               for d in (5,6,7))[1]
    # Minimize top-relative regret of accepted rows incl. opposite controls;
    # break equal scores in favor of stricter cutoffs.
    def loss(a,b):
        return sum(r[5]-r[6] for r in trials if r[2]==best and r[3]>=a and r[4]>=b)
    _, a, b = min((loss(a,b), -a, -b) for a in (.35,.5,.65,.8) for b in (.35,.5,.65,.8))
    return dict(depth=best, thresholds=[-a,-b], trials=trials)


def heap(tree, v, q, k):
    l = choose_cut(tree.clock(q))
    t = q/math.sqrt(D)
    m = len(v) >> l
    p = softmax(tree.centroids[l] @ t)
    counts = minimax_counts(p, k, tree.v[l-1:])
    ids = np.concatenate([i*m+tree.offset[l][:j] for i,j in enumerate(counts) if j])
    return softmax(tree.keys[ids]@t + np.log(m/np.repeat(counts, counts)))@v[ids], ids


def crossed(tree, v, q, k, truth, depth, rng):
    errors = {}
    t = q/math.sqrt(D)
    for cut, l in (("six",6), ("lock",depth), ("hull",choose_cut(tree.clock(q)))):
        m = len(v)>>l
        random = rng.permuted(np.broadcast_to(np.arange(m), (1<<l,m)), axis=1)
        for a in ("minimax", "proportional"):
            plan = tree.plan(q,k,cut=l,allocator=a)
            c = np.asarray(plan["counts"])
            g = np.repeat(np.arange(len(c)), c)
            rank = np.arange(k) - (c.cumsum()-c)[g]
            for o, off in (("bit",tree.offset[l][rank]), ("first",rank),
                           ("space",rank*m//c[g]), ("random",random[g,rank])):
                ids = g*m + off
                assert len(np.unique(ids)) == k
                s = tree.keys[ids] @ t
                for b, logits in (("ratio", s+np.log(m/c[g])), ("raw",s)):
                    errors[".".join((cut,a,o,b))] = mse(softmax(logits) @ v[ids], truth)
    return errors


def arrays(obj):
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(map(arrays, obj.values()))
    if isinstance(obj, (list, tuple)):
        return sum(map(arrays,obj))
    return 0


def run(seed, n, kind, lock):
    x, v, qs = context(seed,n,kind)
    depth = lock["depth"]
    builds = {}
    def build(key, make):
        start = now()
        obj = make()
        builds[key] = [now()-start, arrays(vars(obj))]
        return obj
    tree = build("vector", lambda: UltrametricPrefixAttention(x, values=v))
    six = build("six", lambda: StratifiedAttention(x,v,64))
    fixed = build("tuned", lambda: StratifiedAttention(x,v,1<<depth))
    gate = build("gate", lambda: StratifiedAttention(x,v,1<<depth,detect=True,
                                                     thresholds=lock["thresholds"]))
    def fit():
        _, bins = kmeans(x, 1<<depth)
        return StratifiedAttention(x,v,[a for a in bins if len(a)])
    cluster = build("cluster", fit)
    def ranked(t,k):
        order = np.argsort(-(cluster.centers @ t))
        count = cluster.sizes[order]
        g = order[:np.searchsorted(count.cumsum(),k)+1]
        j = count[:len(g)].copy()
        j[-1] -= j.sum()-k
        ids = cluster.ids[np.arange(k)+np.repeat(cluster.start[g]-j.cumsum()+j, j)]
        return softmax(x[ids] @ t) @ v[ids]
    records = []
    for f in BUDGETS:
        k = round(n*f/100)
        for i,q in enumerate(qs if n<16384 else qs[:8]):
            t = q/math.sqrt(D)
            truth = softmax(x@t) @ v
            def accept():
                return gate.accepts(t)
            calls = dict(dense=lambda:softmax(x@(q/math.sqrt(D)))@v,
                         top=lambda:top(x,v,q/math.sqrt(D),k),
                         heap=lambda:heap(tree,v,q,k)[0],
                         vector=lambda:tree(q,None,k), six=lambda:six(q,k),
                         tuned=lambda:fixed(q,k), cluster=lambda:cluster(q,k),
                         ranked=lambda:ranked(q/math.sqrt(D),k),
                         detect=accept, gate=lambda:gate(q,k),
                         strict=lambda:fixed(q,k) if accept() else ranked(q/math.sqrt(D),k))
            rng = np.random.default_rng([seed,n,f,i])
            if i == 0:
                for fn in calls.values():
                    fn()
            times, errors = {}, {}
            for key in rng.permutation(TIMED).tolist():
                fn = calls[key]
                laps = []
                for _ in range(5):
                    start = now()
                    z = fn()
                    laps.append(now()-start)
                times[key] = median(laps)
                if key != "detect":
                    errors[key] = mse(z,truth)
            p = tree.plan(q,k)
            assert np.array_equal(p["indices"], heap(tree,v,q,k)[1])
            assert abs(errors["heap"]-errors["vector"]) < 1e-12
            ok = bool(accept())
            assert errors["gate"] == (errors["tuned"] if ok else 0.)
            assert errors["strict"] == errors["tuned" if ok else "ranked"]
            cross = crossed(tree,v,q,k,truth,depth,rng) if n < 16384 else {}
            if cross:
                for key,label in (("vector","hull.minimax.bit.ratio"),
                                  ("six","six.proportional.first.ratio"),
                                  ("tuned","lock.proportional.first.ratio")):
                    assert abs(errors[key]-cross[label]) < 1e-11
            records.append(dict(q=i, f=f, key=gate.strength(t), accepted=ok, cut=p["cut"],
                                ns=times, err=errors, cross=cross))
    return dict(seed=seed,n=n,kind=kind,build=builds,value=gate.alignment,records=records)


if __name__ == "__main__":
    locks = {str(n):calibrate(n) for n in (1024,4096)}
    rows = []
    for n, kinds, base in ((1024,PRIMARY,700),(4096,PRIMARY,700),
                            (4096,STRESS,800),(16384,("hier",),800)):
        for kind in kinds:
            for seed in range(base+1,base+6):
                rows.append(run(seed,n,kind,locks[str(min(n,4096))]))
            print(n,kind,flush=True)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(dict(locks=locks,rows=rows),f,allow_nan=False,separators=(",",":"))
