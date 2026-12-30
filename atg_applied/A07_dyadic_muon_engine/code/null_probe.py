"""Replay only step one and check a certificate using no singular values."""
from pathlib import Path
import hashlib, math, sys
import probes as p
from study import np
import study as s


def certificate(g,y,a):
    """Exact-real sufficient condition; binary64 diagnostic, not interval arithmetic."""
    d = g.shape[a]
    unit = np.ones(d)/math.sqrt(d)
    gv = (g if a else g.T)@unit
    yv = (y if a else y.T)@unit
    norm = np.linalg.norm(g)
    if not norm:
        raise ValueError("zero proposal")
    limit = max(g.shape)*2.**-23*norm/math.sqrt(min(g.shape))
    leak = float(np.linalg.norm(yv))
    eta = float(np.linalg.norm(gv)/limit)
    return dict(leak=leak,eta=eta,lower=leak*(leak-2*eta))


def run(out):
    rows = []
    for seed in range(501,506):
        net,opt,x = s.init("Alice","NoRank",seed,.064,1)
        gs = []
        opt.observe = gs.append
        s.update(net,opt,x[0])
        for j,g in enumerate(gs):
            y = p.polar(g,"E4M3",recover=False)
            rows.append(dict(seed=seed,block=j,
                digest=hashlib.sha256(g.astype("<f8").tobytes()).hexdigest(),
                **certificate(g,y,p.axis(j))))
    s.write(out,"nulls",rows)
    print("certified",sum(r["lower"]>0 for r in rows),"of",len(rows))


if __name__=="__main__":
    run(Path(sys.argv[1]))
