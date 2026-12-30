"""Matched-information quadratic interventions, including censored time to quality."""
from study import (PILOT, TEST, np, time, fit, factorize, cached, unit, json, hashlib,
                   PATH, save, sys, math)
from quadratics import tasks,grid,problem
from tt_shampoo import apply

ARMS=('Known','KnownRMS','Fit','FitRMS','Scaled')
SEEDS=tuple(range(401,411))


def trial(task,seed,method,lr,audit):
    action,metric,u,v,shampoo,spec=problem(task)
    x=np.random.default_rng(seed).normal(size=(len(u),len(v)))
    x/=np.linalg.norm(x)
    initial=(x*action(x)).sum()
    m=np.zeros_like(x)
    history=[]
    hit=clock=None
    elapsed=setup=solve_time=0.
    fitted=method.startswith('Fit')
    norm=method.endswith(('RMS','Unit'))
    momentum=method.endswith(('RMS','Mom'))
    scaled=method=='Scaled'
    if audit:
        h=np.stack([action(z.reshape(x.shape)).ravel() for z in np.eye(x.size)],axis=1)
    checks=[]
    for t in range(100):
        start=time()
        g=action(x)
        m=.9*m+g if momentum else g
        history.append(g)
        history=history[-8:]
        if t%8==0:
            tick=time()
            if scaled:
                # Dimensionless scalar fixing the balanced Shampoo direction.
                p=[(np.linalg.inv(shampoo[0])/math.sqrt(len(u)),np.linalg.inv(shampoo[1]))]
            else:
                p=fit(history)[1] if fitted else metric
            fac=factorize(p)
            setup+=time()-tick
        tick=time()
        y=cached(fac,m)
        solve_time+=time()-tick
        if t==0:
            first=solve_time
        if norm:
            y=unit(y,x.size)
        prev=x
        x=x-lr*y
        loss=float((x*action(x)).sum()/initial)
        elapsed+=time()-start
        if not math.isfinite(loss) or loss>1e20:
            return dict(loss=None,failed_at=t+1,hit=hit)
        if hit is None and loss<=1e-6:
            hit,clock=t+1,elapsed
        if audit and t in (0,8,48,96):
            l=np.linalg.cholesky(sum(np.kron(a,b) for a,b in p))
            inv=np.linalg.inv(l)
            e=np.linalg.eigvalsh(inv@h@inv.T)
            # Relative angular error of the frozen *gradient* solve vs Newton.
            d=cached(fac,g)
            err=None if not prev.any() or not d.any() else float(
                np.linalg.norm(unit(d,1)-unit(prev,1)))
            checks.append(dict(step=t+1,K=float(e[-1]/e[0]),error=err))
    return dict(loss=loss,hit=hit,clock=clock,seconds=elapsed,setup=setup,
                first=first,cached=(solve_time-first)/99,checks=checks)


def run(pilot):
    rows=[]
    if pilot:
        chosen={}
    else:
        raw=(PATH/'cross_pilot.json').read_bytes()
        chosen=json.loads(raw)['chosen']
    for task in tasks:
        if pilot:
            chosen[task]={}
        for method in ARMS:
            if method=='Scaled' and task not in tasks[:2]:
                continue
            for lr in grid if pilot else [chosen[task][method]]:
                for seed in PILOT if pilot else SEEDS:
                    r=trial(task,seed,method,lr,not pilot)
                    rows.append(dict(task=task,method=method,lr=lr,seed=seed,**r))
            if pilot:
                chosen[task][method]=min(grid,key=lambda lr:sum(
                    1e100 if r['loss'] is None else r['loss'] for r in rows
                    if (r['task'],r['method'],r['lr'])==(task,method,lr)))
        print(task,len(rows),sum(r['loss'] is None for r in rows),flush=True)
    if pilot:
        save('cross_pilot',dict(chosen=chosen,records=rows))
    else:
        save('cross_test',dict(pilot_sha=hashlib.sha256(raw).hexdigest(),records=rows))


if __name__=='__main__':
    run(sys.argv[1]=='pilot')
