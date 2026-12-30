"""Fractional finite-state primal/dual LP. Rows are states, columns are actions."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product


def rat(x):
    return F(str(x)) if isinstance(x, float) else F(x)


def tick_price(price, tick, sign):
    p, d = rat(price), rat(tick)
    if d <= 0 or p < 0 or sign not in (-1, 1):
        raise ValueError('price, tick or direction')
    return -sign * ((-sign*p)//d) * d


def partition(k, cash=1):
    if k < 1:
        raise ValueError('empty partition')
    return tuple(tuple(rat(cash)*int(i == j) for j in range(k)) for i in range(k))


def implication(k, edges, cash=1):
    """Each edge means event i implies event j; supports DAGs and cycles."""
    edges = tuple(edges)
    if k < 1 or any(min(i,j)<0 or max(i,j)>=k for i,j in edges):
        raise ValueError('invalid event')
    return tuple(tuple(rat(cash)*x for x in bits)
                 for bits in product((0,1), repeat=k)
                 if all(bits[i] <= bits[j] for i,j in edges))


def metric(n, edges):
    """Symmetric shortest-path closure of positive per-unit costs."""
    if n < 1:
        raise ValueError('empty graph')
    d = [[F(0) if i == j else None for j in range(n)] for i in range(n)]
    for i,j,c in edges:
        c = rat(c)
        if not (0 <= i < n and 0 <= j < n) or c <= 0:
            raise ValueError('edge')
        if d[i][j] is None or c < d[i][j]:
            d[i][j] = d[j][i] = c
    for k,i,j in product(range(n), repeat=3):
        if d[i][k] is not None and d[k][j] is not None:
            v = d[i][k]+d[k][j]
            if d[i][j] is None or v < d[i][j]:
                d[i][j] = v
    if any(None in row for row in d):
        raise ValueError('disconnected')
    return tuple(map(tuple,d))


def width(dist, venues):
    """Normalized Euclidean mean width on a singleton, pair or metric triple."""
    u = sorted(set(venues))
    if not 1 <= len(u) <= 3:
        raise ValueError('need 1 to 3 sites')
    if len(u) == 1:
        return F(0)
    perimeter = sum(rat(dist[a][b]) for a,b in combinations(u,2))
    return perimeter if len(u) == 2 else perimeter/2


@dataclass(frozen=True)
class Leg:
    site: int
    event: int
    sign: int
    price: object
    tick: object
    capacity: object
    fee: object = 0
    rate: object = 0

    def __post_init__(self):
        if abs(rat(self.rate)) >= 1:
            raise ValueError('rate')

    def cost(self):
        px = tick_price(self.price, self.tick, self.sign)
        return (self.sign + rat(self.rate))*px + rat(self.fee)


@dataclass(frozen=True)
class Solution:
    value: F
    amounts: tuple
    weights: tuple
    rent: tuple


def solve(gains, capacities):
    """Maximize min(G x) on a box, returning checked primal and dual witnesses."""
    g = [list(map(rat,row)) for row in gains]
    b = list(map(rat,capacities))
    m,n = len(g),len(b)
    if not m or not n or min(b)<0 or any(len(row)!=n for row in g):
        raise ValueError('nonempty rectangular gain matrix, nonnegative caps')
    use = [[int(i==j) for j in range(n)] for i in range(n)]
    x,w,value,_ = _tableau(g,use,b)
    rent = tuple(max(F(0),sum(a*y for a,y in zip(col,w))) for col in zip(*g))
    if (not all(0<=y<=z for y,z in zip(x,b)) or min(w)<0 or sum(w)!=1 or
            value!=sum(a*y for a,y in zip(b,rent))):
        raise ArithmeticError('primal/dual discrepancy')
    return Solution(value,x,w,rent)


def _tableau(g,use,b):
    """Internal exact packing LP. Every column consumes a bounded resource."""
    # max t >= 0; t-Gx <= 0; use*x <= b. Slack basis feasible at zero.
    m,n = len(g),len(g[0])
    count = m+len(b)
    rows = [[-v for v in row]+[F(1)] for row in g]
    rows += [list(map(rat,row))+[F(0)] for row in use]
    basic = [n+1+i for i in range(count)]
    for i,row in enumerate(rows):
        row.extend(F(i==j) for j in range(count))
        row.append(F(0) if i<m else b[i-m])
    obj = [F(0)]*len(rows[0])
    obj[n] = F(-1)
    rows.append(obj)
    while True:
        col = next((j for j,v in enumerate(obj[:-1]) if v<0),None)
        if col is None:
            break
        _,_,i = min((r[-1]/r[col],basic[k],k) for k,r in enumerate(rows[:-1])
                    if r[col]>0)
        p = rows[i][col]
        rows[i] = [v/p for v in rows[i]]
        basic[i] = col
        for k,r in enumerate(rows):
            if k != i and r[col]:
                h = r[col]
                r[:] = [v-h*u for v,u in zip(r, rows[i])]
    primal = dict(zip(basic, (r[-1] for r in rows[:-1])))
    x = tuple(primal.get(j,F(0)) for j in range(n))
    raw = obj[n+1:n+1+m]
    if sum(raw)<1:
        raise ArithmeticError('state mass')
    w = tuple(v/sum(raw) for v in raw)
    rents = tuple(obj[n+1+m:-1])
    value = min(sum(a*y for a,y in zip(row,x)) for row in g)
    if (value!=obj[-1] or min(x+w+rents)<0 or sum(w)!=1
            or any(sum(a*y for a,y in zip(row,x))>cap for row,cap in zip(use,b))
            or sum(r*y for r,y in zip(rents,b))!=value
            or any(sum(p*y for p,y in zip(w,col))>sum(r*y for r,y in zip(rents,u))
                   for col,u in zip(zip(*g),zip(*use)))):
        raise ArithmeticError('packing duality')
    return x,w,value,rents


def checked_book(states,legs):
    states = tuple(tuple(row) for row in states)
    legs = tuple(legs)
    if not states or not states[0] or any(len(r)!=len(states[0]) for r in states):
        raise ValueError('nonempty rectangular states')
    if not legs or any(type(l.event) is not int or not 0<=l.event<len(states[0]) for l in legs):
        raise ValueError('unknown event')
    if any(rat(l.capacity)<0 for l in legs):
        raise ValueError('negative capacity')
    return states,legs


def route(states, legs, toll=0):
    """Independently accessible columns. No implicit within-book priorities."""
    states,legs = checked_book(states,legs)
    costs = [l.cost()+rat(toll) for l in legs]
    return solve([[l.sign*rat(s[l.event])-c for l,c in zip(legs,costs)]
                  for s in states], [l.capacity for l in legs])


def placed(states, legs, dist, max_sites=3):
    """One active cluster; return global winner and all conditional LP witnesses."""
    states,legs = checked_book(states,legs)
    sites = sorted({l.site for l in legs})
    if not sites or min(sites)<0 or max(sites)>=len(dist) or not 1<=max_sites<=3:
        raise ValueError('placement domain')
    certs = {}
    for size in range(1,min(len(sites),max_sites)+1):
        for s in combinations(sites,size):
            selected = tuple(i for i,l in enumerate(legs) if l.site in s)
            ans = route(states,[legs[i] for i in selected],width(dist,s))
            certs[s] = (selected,ans)
    return max(certs,key=lambda s:certs[s][1].value),certs


def triangle(rates):
    """Pre-funded conversions in cyclic order; unit input, no intermediate residue."""
    if len(rates)!=3 or min(map(rat,rates))<=0:
        raise ValueError('positive cyclic rates')
    a,b,c = map(rat,rates)
    return (F(1),a,a*b), a*b*c-1


def cycle_size(books, cap):
    """Three directed conversion bids as lists of sell Legs in input-depth order.

    Each net rate is output per unit of input. Include route charges in fee
    (output units). Fractional amounts; no stranded inventory or unfilled suffix.
    """
    if len(books)!=3 or rat(cap)<0:
        raise ValueError('cycle or cap')
    curves = []
    for book in books:
        row = []
        for leg in book:
            rate = -leg.cost()
            if (leg.sign!=-1 or rate<=0 or rat(leg.capacity)<=0 or
                    (row and rate>row[-1][0])):
                raise ValueError('positive descending bids required')
            row.append([rate,rat(leg.capacity)])
        curves.append(row)
    x = value = F(0)
    while all(curves) and x<rat(cap):
        (a,u),(b,v),(c,w) = (row[0] for row in curves)
        ratios,edge = triangle((a,b,c))
        if edge<=0:
            break
        step = min(rat(cap)-x,u,v/a,w/(a*b))
        x += step
        value += step*edge
        for row,r in zip(curves,ratios):
            row[0][1] -= r*step
            if not row[0][1]:
                row.pop(0)
    return x,value
