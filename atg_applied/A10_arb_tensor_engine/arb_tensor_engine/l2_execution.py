"""Offline discrete-event primitives. Price and cash units are caller-defined."""
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappop, heappush
from .polytope_arb import rat, tick_price


@dataclass(frozen=True)
class Fill:
    quantity: int
    cash: F                  # signed outflow including fee
    fee: F


class Book:
    """Finite displayed depth; quantities are integer lots."""
    def __init__(self, bids, asks, tick=1, taker=0, maker=0, rate=0):
        self.tick = rat(tick)
        self.taker, self.maker, self.rate = map(rat,(taker,maker,rate))
        if self.tick<=0 or abs(self.rate)>=1:
            raise ValueError('tick/rate')
        self.sides = {}
        for sign, levels in [(1,asks),(-1,bids)]:
            d = {}
            for p,q in levels:
                px = tick_price(p,self.tick,sign)
                if type(q)!=int or q<=0:
                    raise ValueError('depth')
                d[px] = d.get(px,0)+q
            self.sides[sign] = [[p,d[p]] for p in sorted(d, reverse=sign<0)]
        if bids and asks and self.sides[1][0][0]<=self.sides[-1][0][0]:
            raise ValueError('crossed snapshot')

    def levels(self, sign):
        return tuple(map(tuple,self.sides[sign]))

    def hit(self, sign, quantity, limit=None):
        if sign not in (-1,1) or type(quantity)!=int or quantity<0:
            raise ValueError('order')
        queue, filled, total = self.sides[sign], 0, F(0)
        while queue and filled<quantity:
            p,q = queue[0]
            if limit is not None and sign*(p-rat(limit))>0:
                break
            take = min(q,quantity-filled)
            filled += take
            total += take*p
            queue[0][1] -= take
            if not queue[0][1]:
                queue.pop(0)
        fee = self.taker*filled+self.rate*total
        return Fill(filled,sign*total+fee,fee)

    def post(self, sign, price, quantity):
        p = rat(price)
        if tick_price(p,self.tick,sign)!=p or type(quantity)!=int or quantity<=0:
            raise ValueError('resting order')
        if self.sides[sign] and sign*(self.sides[sign][0][0]-p)<=0:
            raise ValueError('would take')
        ahead = sum(q for v,q in self.sides[-sign] if sign*(v-p)>=0)
        return Resting(sign,p,ahead,quantity,self.maker)


@dataclass
class Resting:
    """One passive order, exogenous opposing flow reaching its limit or better."""
    sign: int
    price: F
    ahead: int
    remaining: int
    fee: F

    def flow(self, count):
        if type(count)!=int or count<0:
            raise ValueError('flow')
        before = min(count,self.ahead)
        self.ahead -= before
        qty = min(self.remaining,count-before)
        self.remaining -= qty
        return Fill(qty,(self.sign*self.price+self.fee)*qty,self.fee*qty)

    def cancel(self):
        self.remaining = 0


class Clock:
    """FIFO on ties. Commands only affect state when their callbacks arrive."""
    def __init__(self):
        self._busy = False
        self.now,self._seq,self._pending = 0,0,[]

    def at(self, time, fn, *args):
        if type(time)!=int or time<self.now:
            raise ValueError('past or nonintegral timestamp')
        self._seq += 1
        heappush(self._pending,(time,self._seq,fn,args))

    def advance(self, time):
        if type(time)!=int or time<self.now:
            raise ValueError('time reversal')
        if self._busy:
            raise RuntimeError('nested clock advancement')
        self._busy = True
        try:
            while self._pending and self._pending[0][0]<=time:
                self.now,_,fn,args = heappop(self._pending)
                fn(*args)
            self.now = time
        finally:
            self._busy = False


def tail_mean(distribution, alpha):
    """Upper CVaR of a nonnegative loss with atom splitting."""
    a = rat(alpha)
    seq = sorted(((rat(v),rat(p)) for v,p in distribution),reverse=True)
    if not 0<=a<1 or sum(p for v,p in seq)!=1 or any(min(v,p)<0 for v,p in seq):
        raise ValueError('loss law')
    left, area = 1-a,F(0)
    for v,p in seq:
        mass = min(left,p)
        area += mass*v
        left -= mass
    return area/(1-a)


def optimal_size(curves, redemption, cap, shocks=((0,1),), cvar=None):
    """Equal integer lots; each curve is (signed all-in outflow, incremental depth).
    Default maximin. cvar=(alpha,budget) maximizes mean subject to net-loss CVaR.
    Returns smallest maximizing quantity and its objective (not realized PnL).
    """
    if not curves or type(cap)!=int or cap<0:
        raise ValueError('empty or invalid size')
    law = [(rat(v),rat(p)) for v,p in shocks]
    tail_mean(law,0)
    objective = max(v for v,p in law if p)
    limit = None
    if cvar is not None:
        a, budget = cvar
        budget = rat(budget)
        if budget<0:
            raise ValueError('infeasible at zero')
        limit,objective = tail_mean(law,a),tail_mean(law,0)
    changes = {}
    depth = cap
    for levels in curves:
        n,prev = 0,None
        for unit,qty in levels:
            unit = rat(unit)
            if type(qty)!=int or qty<=0 or (prev is not None and unit<prev):
                raise ValueError('nonconvex or invalid depth')
            changes[n] = changes.get(n,F(0))+unit-(prev if prev is not None else 0)
            n += qty
            prev = unit
        depth = min(n,depth)
    cuts = sorted(k for k in changes if k < depth)+[depth]
    cost = gain = F(0)
    for left,right in zip(cuts,cuts[1:]):
        cost += changes[left]
        margin = rat(redemption)-cost
        if margin <= objective:
            return left, gain-left*objective
        if limit is not None and margin<limit:
            step = int((budget+gain-left*limit)//(limit-margin))
            if step<right-left:
                return left+step, gain-left*objective+step*(margin-objective)
        gain += (right-left)*margin
    return depth,gain-depth*objective


def buffer(outcomes, sigma_sqrt_tau, fixed=0):
    """Rows (probability, completed lots, known loss, adverse drift loading).
    Positive population Sharpe additionally needs positive finite variance.
    """
    rows = [tuple(map(rat,row)) for row in outcomes]
    if (sum(p for p,h,c,z in rows)!=1 or any(min(row)<0 for row in rows)
            or rat(sigma_sqrt_tau)<0 or rat(fixed)<0):
        raise ValueError('outcome law')
    volume = sum(p*h for p,h,c,z in rows)
    if not volume:
        raise ValueError('zero completed volume')
    return (rat(fixed)+sum(p*(c+z*rat(sigma_sqrt_tau)) for p,h,c,z in rows))/volume


def async_optimum(scenarios, cvar=None):
    """Exact finite-lot optimum with partial fills or queue discontinuities.

    Input (probability, realized PnL at 0,...,Q) rows must be ex ante scenarios,
    not a realized holdout suffix. No convexity needed. Budget on net loss.
    """
    data = [(rat(p),tuple(map(rat,v))) for p,v in scenarios]
    if (not data or sum(p for p,v in data)!=1 or
            any(p<=0 or not v or v[0]!=0 or len(v)!=len(data[0][1]) for p,v in data)):
        raise ValueError('invalid scenarios')
    best = (0,F(0))
    for q in range(len(data[0][1])):
        if cvar is None:
            value = min(v[q] for p,v in data)
        else:
            a,b = map(rat,cvar)
            if not 0<=a<1 or b<0:
                raise ValueError('tail budget')
            # Translation makes the loss values nonnegative for tail_mean.
            top = max(F(0),max(v[q] for p,v in data))
            risk = tail_mean([(top-v[q],p) for p,v in data],a)-top
            if risk>b:
                continue
            value = sum(p*v[q] for p,v in data)
        if value>best[1]:
            best = q,value
    return best
