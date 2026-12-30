"""Separate post-diagnostic residual veto, evaluated on fresh seeds only."""
from study import (context, np, math, softmax, StratifiedAttention, now,
                   median, top, mse, Path, sys, json, D, BUDGETS)


def evaluate(seed,kind):
    n = 4096
    x,v,qs = context(seed,n,kind)
    start = now()
    gate = StratifiedAttention(x,v,64,detect=True,thresholds=(.65,.8),residual_limit=.5)
    build = now()-start
    obs = []
    for f in BUDGETS:
        k = round(n*f/100)
        gate(qs[0],k)
        for i,q in enumerate(qs):
            t = q/math.sqrt(D)
            y = softmax(x@t)@v
            accept = bool(gate.alignment>=.8 and gate.strength(t)>=.65)
            laps = []
            for _ in range(5):
                start = now()
                z,used = gate(q,k,return_route=True)
                laps.append(now()-start)
            assert used==(accept and gate.max_residual<=.5)
            if not used:
                np.testing.assert_array_equal(y,z)
            old = gate._sparse(t,k) if accept else y
            obs.append([f,i,gate.strength(t),accept,bool(used),mse(old,y),mse(z,y),
                        mse(top(x,v,t,k),y),median(laps)])
    return dict(seed=seed,kind=kind,maxResidual=gate.max_residual,value=gate.alignment,
                build=build,obs=obs)


if __name__=="__main__":
    rows = [evaluate(seed,kind) for kind in
            ("hier","flat","perm","shuffle","mixed","irregular","noisy","shift")
            for seed in range(1001,1006)]
    with Path(sys.argv[1]).open("x") as f:
        json.dump(rows,f,allow_nan=False,separators=(",",":"))
