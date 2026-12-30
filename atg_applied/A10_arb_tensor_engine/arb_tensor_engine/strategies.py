"""Fixed-design, paper-only replay. Prices in integer millionths of a cash unit."""
from dataclasses import dataclass
from .legacy import LABELS, TAPE
from decimal import Decimal, localcontext
from .polytope_arb import (Leg, metric, width, route, partition, implication, tick_price)
from .l2_execution import Clock, Book, optimal_size

KINDS = ('crypto','implication','partition','lag')
POLICIES = ('gross','fee','joint')
TRAIN, TEST, BLOCK = 256, 1024, 32
CAP, STOP = 12, 1_000_000    # peak gross lots, peak-to-trough cash per block
CASH = 1_000_000
# Public depth only: (messages, span ms, invalid, spread ppm, top quantity, gaps ms)
CALIBRATION = (
 (3864,89676.932,0,(2.194828,2.195194,2.195865),(.311,1.9,4.781),
  (8.080209,20.460958,39.117291)),
 (6050,59623.725,2155,(2.195537,2.19572,72.457006),(.000525,.508605,1.679862),
  (.003208,.011333,24.528666))
)


def draw(i, name, n):
    if not 0<=i<len(TAPE):
        raise ValueError('fixed replication tape; use scenarios.stream for transfer')
    value = TAPE[i][LABELS.index(name)]
    if not 0<=value<n:
        raise ValueError('unexpected range')
    return value


@dataclass(frozen=True)
class View:
    kind: str
    age: int
    states: tuple
    legs: tuple
    books: tuple             # immutable snapshots, no reference to scheduled events
    redemption: int
    toll: int
    step: int
    exit_loss: int


def snapshot(i):
    return make_view(i, draw, (draw(i,'edge',51)-10)*1000)


def make_view(i, field, edge, tops=None):
    kind = KINDS[i%4]
    crypto = kind=='crypto'
    d = round(CALIBRATION[0][3][1])*100 if crypto else (1000,10000)[field(i,'tick',2)]
    fee = 6000 if crypto else 2000
    step = 1600 if crypto else d
    age = 7_200_000 if kind=='lag' else 0
    if kind=='partition':
        signs,events = (1,1,1),(0,1,2)
        states,red = partition(3,CASH),CASH
        prices = (301400,328100,370500-edge)
    else:
        signs = (1,-1)
        if kind=='implication':
            states,events = implication(2,[(0,1)],CASH),(1,0)
        else:
            states,events = ((0,),(200*CASH if crypto else CASH,)),(0,0)
        price = 100*CASH if crypto else 456700
        prices,red = (price,price+edge),0
    k = len(signs)
    # Symmetric reference costs: transport latency, funding and reserve impact.
    costs = (200+100+100 if crypto else 100+100+100+600*int(bool(age)))
    graph = metric(k,[(a,b,costs) for a in range(k) for b in range(a)])
    toll = int(width(graph,range(k)))
    legs,books = [],[]
    for j,(s,e,p) in enumerate(zip(signs,events,prices)):
        top = (max(1,round(CALIBRATION[0][4][field(i,'top%d'%j,3)]/.5))
               if crypto else 1+field(i,'top%d'%j,4))
        if tops is not None:
            top = tops[j]
        px = int(tick_price(p,d,s))
        levels = ((px,top),(px+s*step,2),(px+3*s*step,3))
        other = ((px-s*d,top),)
        books.append((other,levels) if s==1 else (levels,other))
        legs.append(Leg(j,e,s,p,d,top,fee))
    return View(kind,age,states,tuple(legs),tuple(books),red,toll,step,10000+step)


def validate(v):
    """Restricted integer replay, not the general fractional Leg/Book API."""
    if any(l.rate != 0 or type(l.fee) is not int or l.fee < 0 for l in v.legs):
        raise ValueError('replay requires integer fixed fees and zero rates')
    if any(type(x) is not int for x in (v.toll,v.redemption,v.exit_loss,v.step)) or any(
            type(p) is not int or type(q) is not int or q <= 0 or p % l.tick
            for l,b in zip(v.legs,v.books) for side in b for p,q in side):
        raise ValueError('integer replay grid')


def curves(view):
    validate(view)
    return [[(l.sign*p+l.fee+view.toll,q) for p,q in book[1 if l.sign==1 else 0]]
            for l,book in zip(view.legs,view.books)]


def choose(v, policy, radius=0, room=STOP):
    """No RNG, episode index or tape suffix is available to a decision."""
    validate(v)
    k = len(v.legs)
    if policy not in POLICIES:
        raise ValueError('unknown policy')
    gross = v.redemption-sum(l.sign*l.price for l in v.legs)
    # Limits stop at the third original level. Any orphan costs at most exit_loss.
    loss = sum(l.fee+v.toll+3*v.step+v.exit_loss for l in v.legs)
    cap = min(CAP//k,max(0,room//loss))
    if not cap:
        return 0
    if policy!='joint':
        hurdle = 0 if policy=='gross' else sum(l.fee for l in v.legs)
        return min(4,cap) if k==2 and gross>hurdle else 0
    if route(v.states,v.legs,v.toll).value<=0:
        return 0
    return optimal_size(curves(v),v.redemption,cap,[(radius,1)])[0]


@dataclass(frozen=True)
class Result:
    pnl: int
    ordered: int
    filled: int
    orphan: int
    adverse: int
    fees: int
    completed: int
    last_ms: int


def execute(v, qty, i, latency=1, stress=False):
    """IOC child orders; independent book per leg, common decision time."""
    validate(v)
    if not qty:
        return Result(0,0,0,0,0,0,0,0)
    if type(latency)!=int or latency<0:
        raise ValueError('latency')
    clock, fills = Clock(), {}
    clock.advance(v.age)
    last = v.age
    for j,(l,(b,a)) in enumerate(zip(v.legs,v.books)):
        book = Book(b,a,l.tick,taker=l.fee)
        key = str(j)
        jitter = draw(i,'j'+key,11)
        wait = latency*(3+j*6+jitter)
        # Update process independent of treatment. Lag venues can reprice on release.
        gap = round(CALIBRATION[0][5][draw(i,'g'+key,3)])
        at = v.age+gap
        size = draw(i,'size'+key,5)
        if v.age and j==1 and draw(i,'release',2):
            at,size = v.age+7,7
        if stress and j==1:
            at,size = v.age,100
        clock.at(at,book.hit,l.sign,size)     # ties: sweep before orders
        last = max(last,v.age+wait)
        limit = book.levels(l.sign)[-1][0]
        def arrive(idx,ob,s,px):
            fills[idx] = ob.hit(s,qty,px)
        clock.at(v.age+wait,arrive,j,book,l.sign,limit)
    clock.advance(last)
    match = min(r.quantity for r in fills.values())
    fee = out = adverse = filled = 0
    for j,(l,(b,a)) in enumerate(zip(v.legs,v.books)):
        r = fills[j]
        filled += r.quantity
        fee += r.fee
        ref = Book(b,a,l.tick,taker=l.fee).hit(l.sign,r.quantity)
        adverse += r.cash-ref.cash
        out += r.cash+v.toll*r.quantity
        # Unmatched trades flatten at the observed decision touch less a haircut.
        touch = tick_price(l.price,l.tick,l.sign)
        out -= (r.quantity-match)*(l.sign*touch-v.exit_loss)
    orphan = filled-len(v.legs)*match
    pnl = v.redemption*match-out
    return Result(int(pnl),qty*len(v.legs),filled,orphan,
                  int(adverse+v.exit_loss*orphan),int(fee),match,last-v.age)


def fit():
    costs = {k:[] for k in KINDS}
    for i in range(TRAIN):
        v = snapshot(i)
        costs[v.kind].append(execute(v,1,i).adverse)
    return {k:sorted(x)[(len(x)-1)*3//4] for k,x in costs.items()}


def stats(rows):
    n = len(rows)
    total = lambda key: sum(getattr(x,key) for x in rows)
    pnl = total('pnl')
    ss = n*sum(r.pnl**2 for r in rows)-pnl*pnl
    equity = peak = dd = 0
    for r in rows:
        equity += r.pnl
        peak = max(equity,peak)
        dd = max(dd,peak-equity)
    # Mean / sample sd, unannualized, includes abstentions.
    with localcontext() as ctx:
        ctx.prec = 40
        sr = (None if not ss else float(round(Decimal(pnl)*
              (Decimal(n-1)/(n*ss)).sqrt(),6)))
    return dict(n=n,pnl=pnl,sharpe=sr,dd=dd,orders=sum(bool(r.ordered) for r in rows),
                ordered=total('ordered'),filled=total('filled'),fees=total('fees'),
                fill=round(total('filled')/total('ordered'),6) if total('ordered') else None,
                adverse=total('adverse'),orphan=total('orphan'),losses=sum(r.pnl<0 for r in rows))


def replay(policy, radii, latency=1, stress=False, start=TRAIN, count=TEST):
    if start<TRAIN:
        raise ValueError('overlaps calibration')
    rows, kinds = [],{k:[] for k in KINDS}
    for i in range(start,start+count):
        if (i-start)%BLOCK==0:
            peak = equity = 0
        v = snapshot(i)
        qty = choose(v,policy,radii[v.kind],STOP-peak+equity)
        result = execute(v,qty,i,latency,stress)
        equity += result.pnl
        peak = max(peak,equity)
        if peak-equity>STOP or result.ordered>CAP:
            raise ArithmeticError('block risk limit')
        rows.append(result)
        kinds[v.kind].append(result)
    return rows,kinds


def benchmark():
    radii = fit()
    out = dict(radii=radii, regimes={}, sensitivity={}, blocks={})
    for label,mult,stress in [('instant',0,False),('base',1,False),
                              ('slow',4,False),('wipe',1,True)]:
        out['sensitivity'][label] = {}
        for pol in POLICIES:
            rows,kinds = replay(pol,radii,mult,stress)
            out['sensitivity'][label][pol] = stats(rows)
            if label=='base':
                out['regimes'][pol] = {k:stats(v) for k,v in kinds.items()}
                out['blocks'][pol] = [sum(r.pnl for r in rows[j:j+BLOCK])
                                      for j in range(0,TEST,BLOCK)]
    return out
