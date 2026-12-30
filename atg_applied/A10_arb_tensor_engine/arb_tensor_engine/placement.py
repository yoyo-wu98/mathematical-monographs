"""Single-cluster reservation, tariff uncertainty and matched placement controls."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from .polytope_arb import Leg, metric, width, solve, rat, checked_book, _tableau


@dataclass(frozen=True)
class Cluster:
    sites: tuple
    ids: tuple
    gains: tuple             # before placement
    caps: tuple
    low: F
    high: F
    charge: F

    def payoff(self,x,w):
        return min(sum(q*(g-w) for q,g in zip(x,row)) for row in self.gains)

    def optimize(self,w):
        return solve([[g-w for g in row] for row in self.gains],self.caps)

    def equal(self,w):
        """Best equal quantity on ANY nonempty column subset, or abstain."""
        n = len(self.ids)
        best,x = F(0),(F(0),)*n
        for k in range(1,n+1):
            for subset in combinations(range(n),k):
                q = min(self.caps[j] for j in subset)
                y = tuple(q if j in subset else F(0) for j in range(n))
                value = self.payoff(y,w)
                if value>best:
                    best,x = value,y
        return best,x


def menu(states,legs,dist):
    states,legs = checked_book(states,legs)
    sites = sorted({l.site for l in legs})
    if not sites or min(sites)<0 or max(sites)>=len(dist):
        raise ValueError('site')
    for k in range(1,4):
        for sub in combinations(sites,k):
            ids = tuple(j for j,l in enumerate(legs) if l.site in sub)
            edges = sorted(dist[i][j] for i,j in combinations(sub,2))
            gains = tuple(tuple(legs[j].sign*rat(row[legs[j].event])-legs[j].cost()
                                for j in ids) for row in states)
            yield Cluster(sub,ids,gains,tuple(rat(legs[j].capacity) for j in ids),
                          max(edges,default=F(0)),sum(edges[:2],F(0)),width(dist,sub))


def minimax(clusters,ends=None):
    """Static minimax-regret decision under rectangular cluster toll intervals.

    Return (worst regret, cluster index, local quantities). An extra column
    implements nonnegative row offsets; it can always be saturated.
    """
    clusters = tuple(clusters)
    if not clusters:
        raise ValueError('empty menu')
    if ends is None:
        ends = [(c.optimize(c.low).value,c.optimize(c.high).value) for c in clusters]
    ends = tuple(ends)
    if len(ends)!=len(clusters):
        raise ValueError("endpoints")
    shift = max(lo for lo,hi in ends)
    best = None
    for i,c in enumerate(clusters):
        other = max((lo for j,(lo,_) in enumerate(ends) if j!=i),default=F(0))
        rows = [[g-w for g in row]+[shift-max(other,value)]
                for w,value in zip((c.low,c.high),ends[i]) for row in c.gains]
        sol = solve(rows,c.caps+(1,))
        x = sol.amounts[:-1]
        regret = max(max(other,val)-c.payoff(x,w)
                     for val,w in zip(ends[i],(c.low,c.high)))
        if shift-sol.value!=regret:
            raise ArithmeticError('endpoint regret')
        if best is None or regret<best[0]:
            best = regret,i,x
    return best


def fixture(i):
    # A, B and C mutually exclusive. AB is a fourth claim on their union A or B.
    states = ((100,0,0,100),(0,100,0,100),(0,0,100,0))
    edges = [(0,1,4),(0,2,5+i%3),(1,2,7+i%4),(0,3,8+i%5),
             (1,3,6+i%3),(2,3,5+i%2)]
    legs = (Leg(0,0,1,19+i%4,1,2),Leg(1,1,1,20+i%3,1,2),
            Leg(0,3,1,40+i%9,1,1+i%2),Leg(2,2,1,26+i%13,1,3),
            Leg(3,2,1,24+(7*i)%15,1,4))
    return states,legs,metric(4,edges)


def decisions(cs):
    choices = {}
    ends = []
    for rule in ('width','diameter','tree','constant','lookup','equal'):
        best = None
        for j,c in enumerate(cs):
            w = {'width':c.charge,'lookup':(c.low+c.high)/2,'constant':F(7),
                 'diameter':c.low,'tree':c.high,'equal':c.charge}[rule]
            if rule=='equal':
                val,x = c.equal(w)
            else:
                z = c.optimize(w)
                val,x = z.value,z.amounts
            if rule=='diameter':
                ends.append([val])
            if rule=='tree':
                ends[j].append(val)
            if best is None or val>best[0]:
                best = val,j,x
        choices[rule] = best[1:]
    regret,j,x = minimax(cs,ends)
    choices['minimax'] = (j,x)
    risk,j,x = polygon(cs)
    if risk!=regret:
        raise ArithmeticError('polygon minimax')
    choices['lex'] = (j,x)
    values = [compose(c,c.charge) for c in cs]
    j = max(range(len(cs)),key=lambda j:values[j][0])
    choices['compose'] = (j,values[j][1])
    return choices,ends,regret


def benchmark():
    result = {}
    cases = []
    for i in range(48):
        cs = list(menu(*fixture(i)))
        choices,ends,regret = decisions(cs)
        row = {}
        local = []
        for c in cs:
            bills = (c.charge,c.low,c.high,F(7))
            merged = [compose(c,w) for w in bills]
            if any(v!=c.optimize(w).value for w,(v,_) in zip(bills,merged)):
                raise ArithmeticError('sorted comparator')
            if pooled(c,c.charge)[0]!=merged[0][0]:
                raise ArithmeticError('cover comparator')
            local.append([[str(v),list(map(str,x))] for v,x in merged])
        row['sorted_by_cluster'] = local
        for key,(j,x) in choices.items():
            c = cs[j]
            other = max(lo for h,(lo,_) in enumerate(ends) if h!=j)
            risk = max(max(other,v)-c.payoff(x,w)
                       for v,w in zip(ends[j],(c.low,c.high)))
            if risk<regret:
                raise ArithmeticError('regret optimum')
            row[key] = dict(sites=list(c.sites),columns=list(c.ids),amounts=list(map(str,x)),
                            regret=str(risk),width=str(c.payoff(x,c.charge)))
            z = result.setdefault(key,dict(width=0,diameter=0,tree=0,constant=0,
                                          regret=0,miss=0,loss=0,switch=0,unequal=0))
            z['regret'] += risk
            z['switch'] += int(c.sites!=cs[choices['width'][0]].sites)
            z['unequal'] += int(len(set(x)-{0})>1)
            for bill,w in [('diameter',c.low),('tree',c.high),('width',c.charge),
                           ('constant',F(7))]:
                value = c.payoff(x,w)
                z[bill] += value
                if bill=='width':
                    h,y = choices['width']
                    z['miss'] += int(value<cs[h].payoff(y,cs[h].charge))
                    z['loss'] += int(value<0)
        cases.append(row)
    return dict(cases=cases,totals={k:{t:round(float(x),6) for t,x in z.items()}
                                   for k,z in result.items()})


def strict_overlap():
    """No positive equal subset, even on the same four claims."""
    states = ((100,100,0,0),(100,0,100,0),(0,100,100,0),(0,0,0,100))
    legs = [Leg(0,j,1,price,1,cap) for j,(price,cap) in
            enumerate([(40,1),(40,1),(40,1),(35,2)])]
    c, = menu(states,legs,metric(1,[]))
    z = c.optimize(0)
    return dict(value=str(z.value),equal=str(c.equal(0)[0]),amounts=list(map(str,z.amounts)))


def incidence(c):
    """Binary 0/100 buys with both outcomes observable in every column."""
    base = tuple(min(col) for col in zip(*c.gains))
    support = tuple(tuple(int(g>b) for g,b in zip(row,base)) for row in c.gains)
    if any(set(col)!={b,b+100} or b>=0 for col,b in zip(zip(*c.gains),base)):
        raise ValueError('requires positive-price binary buys')
    return support,tuple(-b for b in base)


def _supplies(c,w):
    """Specific to the ordered A,B,AB,C2,C3 incidence, including missing legs."""
    shape = ((1,0,0),(0,1,0),(1,1,0),(0,0,1),(0,0,1))
    a,prices = incidence(c)
    if any(j not in range(5) or col!=shape[j] for j,col in zip(c.ids,zip(*a))):
        raise ValueError('not the two-list family')
    index = {j:k for k,j in enumerate(c.ids)}
    def offers(groups):
        out = []
        for ids in groups:
            if all(j in index for j in ids):
                legs = tuple(index[j] for j in ids)
                out.append((sum(prices[j]+w for j in legs),legs,
                            min(c.caps[j] for j in legs)))
        return sorted(out)
    return offers([(2,),(0,1)]),offers([(3,),(4,)])


def compose(c,w):
    """Merge increasing marginal costs. A unit uses one segment from EACH list."""
    left,right = _supplies(c,w)
    x = [F(0)]*len(c.ids)
    value = F(0)
    while left and right and left[0][0]+right[0][0]<100:
        step = min(left[0][2],right[0][2])
        value += step*(100-left[0][0]-right[0][0])
        for side in (left,right):
            cost,legs,cap = side[0]
            for j in legs:
                x[j] += step
            if cap==step:
                side.pop(0)
            else:
                side[0] = cost,legs,cap-step
    if value!=c.payoff(x,w) or any(q>b for q,b in zip(x,c.caps)):
        raise ArithmeticError('merge reconciliation')
    return value,tuple(x)


def polygon(cs):
    """LP-free minimax, then maximize midpoint cash. Only for fixture menus."""
    cs = tuple(cs)
    if not cs:
        raise ValueError('empty menu')
    ends = [(compose(c,c.low)[0],compose(c,c.high)[0]) for c in cs]
    candidates = []
    for i,c in enumerate(cs):
        left,right = _supplies(c,c.low)
        other = max((p[0] for j,p in enumerate(ends) if j!=i),default=F(0))
        a,b = (max(other,v) for v in ends[i])
        mcap = sum(d for _,legs,d in left if len(legs)==2)
        ucap = sum(d for _,legs,d in left if len(legs)==1)
        ccap = right[0][2] if right else F(0)
        if len(right)>1 and ccap<mcap+ucap:
            raise ValueError('second route may bind')
        # Lines A*m+B*u=C. Last is equality of the two endpoint regrets.
        d = c.high-c.low
        lines = [(1,0,0),(1,0,mcap),(0,1,0),(0,1,ucap),(1,1,ccap),(3*d,2*d,a-b)]
        for (r,s,t),(h,j,k) in combinations(lines,2):
            det = r*j-s*h
            if not det:
                continue
            m,u = F(t*j-s*k)/det,F(r*k-t*h)/det
            if not (0<=m<=mcap and 0<=u<=ucap and m+u<=ccap):
                continue
            x = [F(0)]*len(c.ids)
            for _,legs,_ in left:
                for col in legs:
                    x[col] = m if len(legs)==2 else u
            if right:
                x[right[0][1][0]] = m+u
            risk = max(a-c.payoff(x,c.low),b-c.payoff(x,c.high))
            candidates.append((risk,-c.payoff(x,c.charge),i,tuple(x)))
    regret,_,i,x = min(candidates)
    return regret,i,x


def pooled(c,w,extra=()):
    """All covering binary masks plus optional directions. Pool BEFORE marking."""
    A,_ = incidence(c)
    n = len(c.ids)
    masks = []
    for size in range(1,len(c.ids)+1):
        for sub in combinations(range(n),size):
            if all(any(row[j] for j in sub) for row in A):
                masks.append(tuple(F(j in sub) for j in range(n)))
    masks.extend(extra)
    if not masks:
        return F(0),(F(0),)*n,()
    if any(len(m)!=n or min(m)<0 or not any(m) for m in masks):
        raise ValueError('invalid direction')
    use = tuple(zip(*masks))
    gains = [[sum((g-w)*q for g,q in zip(row,m)) for m in masks] for row in c.gains]
    amounts,_,value,_ = _tableau(gains,use,c.caps)
    x = tuple(sum(v*q for v,q in zip(col,amounts)) for col in use)
    if value!=c.payoff(x,w) or any(q>b for q,b in zip(x,c.caps)):
        raise ArithmeticError('pool reconciliation')
    return value,x,tuple((m,q) for m,q in zip(masks,amounts) if q)


def cycle_book(n,i):
    """Extension grid fixed in extension.txt; two competing terminal quotes."""
    states = tuple(tuple(100*int(r==j or r==(j+1)%n) for j in range(n))+
                   (100*int(r==n),) for r in range(n+1))
    legs = tuple(Leg(j%2,j,1,120//n-6+2*(i%8)+(3*j+i)%5-2,1,1+(i+j)%3)
                 for j in range(n))
    legs += (Leg(2,n,1,24+5*i%15,1,1+i%4),Leg(3,n,1,21+7*i%19,1,1+(i+2)%4))
    links = [(0,1,2),(0,2,2+i%3),(1,2,3+i%2),(0,3,4+i%3),(1,3,2+i%4),(2,3,3)]
    return states,legs,metric(4,links)


def augmented(c):
    """On the cycle grid only: add the half-cycle with each terminal route."""
    n = len(c.gains)-1
    extra = []
    if n%2 and set(range(n)).issubset(c.ids):
        for k in c.ids:
            if k>=n:
                extra.append(tuple(F(1,2) if j<n else F(j==k) for j in c.ids))
    return pooled(c,c.charge,extra)


def cycles():
    out = {}
    for n in range(3,7):
        rows = []
        for i in range(24):
            cs = list(menu(*cycle_book(n,i)))
            options = {k:[] for k in ('lp','equal','pool','augmented')}
            for c in cs:
                w = c.charge
                opt = c.optimize(w)
                single = c.equal(w)
                mix = pooled(c,w)
                plus = augmented(c)
                if not 0<=single[0]<=mix[0]<=opt.value==plus[0]:
                    raise ArithmeticError('cycle dominance')
                for k,z in [('lp',(opt.value,opt.amounts)),('equal',single),
                            ('pool',mix),('augmented',plus)]:
                    options[k].append(z)
            case = {}
            for k,vals in options.items():
                j = max(range(len(cs)),key=lambda j:vals[j][0])
                c = cs[j]
                value,x,*parts = vals[j]
                case[k] = dict(sites=list(c.sites),ids=list(c.ids),value=str(value),
                    amounts=list(map(str,x)),binding=[t for t,q,b in zip(c.ids,x,c.caps) if q==b],
                    parts=[[list(map(str,m)),str(q)] for m,q in parts[0]] if parts else [],
                    local=[str(v[0]) for v in vals])
            rows.append(case)
        def vals(k):
            return [F(r[k]['value']) for r in rows]
        pairs = list(zip(vals('lp'),vals('pool')))
        out[str(n)] = dict(cases=rows,totals={k:str(sum(vals(k))) for k in options},
            wins=sum(x>y for x,y in pairs),ties=sum(x==y for x,y in pairs),
            losses=sum(x<y for x,y in pairs),both_zero=pairs.count((0,0)),
            opened=sum(x>0==y for x,y in pairs),
            binding=sum(bool(r['lp']['binding']) for r in rows),
            switches_positive=sum(r['lp']['sites']!=r['pool']['sites'] and y>0
                                  for r,(_,y) in zip(rows,pairs)))
    return out
