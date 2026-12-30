"""Optional single-thread HiGHS checks; process times are not certificate inputs."""
import sys
from pathlib import Path
from time import process_time
from itertools import product
from importlib.util import module_from_spec, spec_from_file_location
import json
import warnings
from scipy import __version__, optimize

here = Path(__file__).resolve().parent
if (here/'strategies.py').is_file():
    spec = spec_from_file_location('arb_tensor_engine',here/'__init__.py',
                                   submodule_search_locations=[str(here)])
    pkg = module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
else:
    sys.path.insert(0,str(here if (here/'arb_tensor_engine').is_dir() else here.parent))
from arb_tensor_engine import placement as p, strategies as s


def lp(n,mat,rhs,bounds,allow_infeasible=False):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options.*threads',
                                category=optimize.OptimizeWarning)
        sol = optimize.linprog([0]*n+[-1],mat,rhs,bounds=bounds+[(None,None)],
                               method='highs',options={'threads':1})
    if allow_infeasible and sol.status==2:
        return float('-inf')
    if not sol.success:
        raise ValueError(sol.message)
    return -sol.fun


def generic(c,bills,limit=None):
    # Negative regret with a free epigraph; secondary solve pins the optimum.
    mat = [[float(w-g) for g in row]+[int(limit is None)]
           for w,_ in bills for row in c.gains]
    rhs = [(limit or 0)-float(off) for _,off in bills for row in c.gains]
    if limit is not None:
        mat.extend([float(c.charge-g) for g in row]+[1] for row in c.gains)
        rhs.extend([0]*len(c.gains))
    return lp(len(c.ids),mat,rhs,[(0,float(b)) for b in c.caps],limit is not None)


def mask_lp(item):
    # Generate covers directly from original state rows, not inferred gains.
    c,states,legs = item
    bids = [legs[j] for j in c.ids]
    masks = [m for m in product((0,1),repeat=len(bids))
             if all(any(q and row[l.event] for l,q in zip(bids,m)) for row in states)]
    # Include the empty decision even for uncovered menus.
    mat = [list(row)+[0] for row in zip(*masks)] if masks else [[0] for _ in bids]
    mat += [[float(sum((l.price+c.charge-row[l.event])*q for l,q in zip(bids,m)))
             for m in masks]+[1] for row in states]
    return lp(len(masks),mat,[l.capacity for l in bids]+[0]*len(states),
              [(0,None)]*len(masks))


def main():
    cases = [list(p.menu(*p.fixture(i))) for i in range(48)]
    cells = [(c,w) for cs in cases for c in cs for w in (c.charge,c.low,c.high,7)]
    times = {}
    def timed(label,data,fn):
        t = process_time()
        vals = [fn(x) for x in data]
        times[label] = round(process_time()-t,6)
        return vals
    exact = timed('box',cells,lambda x:x[0].optimize(x[1]).value)
    merge = timed('merge',cells,lambda x:p.compose(*x)[0])
    ref = timed('highs',cells,lambda x:generic(x[0],[(x[1],0)]))
    if merge!=exact:
        raise ArithmeticError('merge')
    errors = [abs(float(a)-b) for a,b in zip(exact,ref)]
    primary = timed('minimax',cases,p.minimax)
    polygon = timed('polygon',cases,p.polygon)
    for cs,(risk,_,_),(r,k,x) in zip(cases,primary,polygon):
        ends = [(generic(c,[(c.low,0)]),generic(c,[(c.high,0)])) for c in cs]
        opts = []
        for j,c in enumerate(cs):
            other = max(lo for h,(lo,_) in enumerate(ends) if h!=j)
            bills = [(w,max(y,other)) for w,y in zip((c.low,c.high),ends[j])]
            opts.append((-generic(c,bills),generic(c,bills,float(risk))))
        if risk!=r:
            raise ArithmeticError('polygon')
        errors.extend([abs(min(a for a,b in opts)-float(risk)),
                       abs(max(b for a,b in opts)-float(cs[k].payoff(x,cs[k].charge)))])
    grid = []
    for n in range(3,7):
        for i in range(24):
            states,legs,d = p.cycle_book(n,i)
            grid.extend((c,states,legs) for c in p.menu(states,legs,d))
    clusters = [x[0] for x in grid]
    box = timed('cycle_box',clusters,lambda c:c.optimize(c.charge).value)
    single = timed('cycle_single',clusters,lambda c:c.equal(c.charge)[0])
    mix = timed('cycle_pool',clusters,lambda c:p.pooled(c,c.charge)[0])
    plus = timed('cycle_augmented',clusters,lambda c:p.augmented(c)[0])
    generic_box = timed('cycle_highs',clusters,lambda c:generic(c,[(c.charge,0)]))
    generic_mix = timed('cycle_mask_highs',grid,mask_lp)
    if plus!=box or any(not a<=b<=d for a,b,d in zip(single,mix,box)):
        raise ArithmeticError('cycle grid')
    errors.extend(abs(float(a)-b) for a,b in zip(box+mix,generic_box+generic_mix))
    books = [s.snapshot(i) for i in range(1280)]
    exact_old = timed('legacy_lp',books,lambda v:s.route(v.states,v.legs,v.toll).value)
    formula = timed('legacy_direct',books,lambda v:min(l.capacity for l in v.legs)*
                    max(0,v.redemption-sum(l.cost()+v.toll for l in v.legs)))
    if exact_old!=formula or max(errors)>1e-7:
        raise ArithmeticError('independent LP check')
    print(json.dumps(dict(scipy=__version__,conditional=len(exact),regret=len(cases),
        lex=len(cases),cycle_boxes=len(box),cycle_pools=len(mix),max_error=max(errors),
        cpu_seconds=times,legacy_equal=len(books)),indent=2))


if __name__=='__main__':
    main()
