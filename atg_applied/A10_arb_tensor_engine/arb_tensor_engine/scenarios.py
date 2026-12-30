"""Frozen prefix controls, independent lot oracle and synthetic inventory stress."""
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import prod
from statistics import mean, stdev

from . import strategies as s

M = s.CASH
FRONTIER = {'full':(12,1210, M), 'small':(4,2,M//4), 'medium':(8,301,M//2),
            'fund':(12,301,M), 'stop':(12,1210,M//4)}
RULES = ('gross','fee','joint','cap4','one','fixed4','no_partition','zero',
         'ignore_toll','empirical','emp4','tail')
EXITS = ('facility','reverse','unprotected','reserved')


def lots(v):
    s.validate(v)
    return tuple(tuple(l.sign*p for p,n in b[int(l.sign==1)] for _ in range(n))
                 for l,b in zip(v.legs,v.books))


def legacy_cuts(v,i,mult=1,wipe=False):
    """Actual pre-IOC removals including zeros, from timestamps not Book.hit."""
    result = []
    for j,a in enumerate(lots(v)):
        t = mult*(3+6*j+s.draw(i,'j%d'%j,11))
        gap = (8,20,39)[s.draw(i,'g%d'%j,3)]
        n = s.draw(i,'size%d'%j,5)
        if v.age and j==1 and s.draw(i,'release',2):
            gap,n = 7,7
        if wipe and j==1:
            gap,n = 0,100
        result.append(min(len(a),n) if gap<=t else 0)
    return tuple(result)


def train():
    hist = {k:Counter() for k in s.KINDS}
    for i in range(s.TRAIN):
        v = s.snapshot(i)
        hist[v.kind][legacy_cuts(v,i)] += 1
    if any(sum(h.values())!=64 for h in hist.values()):
        raise ArithmeticError('prefix length')
    return hist


def cash(v,a,q,cuts):
    """Signed touch cancellation form; charges apply to all fills."""
    s.validate(v)
    return _cash(v,a,q,cuts)


def _cash(v,a,q,cuts):
    filled = [row[d:d+q] for row,d in zip(a,cuts)]
    h = min(map(len,filled))
    return (h*(v.redemption-sum(row[0] for row in a)) -
            sum(sum(x)-len(x)*row[0]+len(x)*(l.fee+v.toll)
                +(len(x)-h)*v.exit_loss for l,row,x in zip(v.legs,a,filled)))


def empirical_scores(v,a,hist,Q):
    # Sorted lower quarter of cash = negative upper quarter of net loss.
    s.validate(v)
    means,tails = [0],[0]
    for q in range(1,Q+1):
        law = sorted((_cash(v,a,q,d),f) for d,f in hist.items())
        gain = sum(y*f for y,f in law)
        left,bottom = 16,0
        for y,f in law:
            bottom += y*min(left,f)
            left -= min(left,f)
        means.append(gain)
        tails.append(gain if bottom >= -16*20000 else None)
    return means,tails


@lru_cache(None)
def design_cuts(j,lag):
    # Independent uniform fields, common denominator 330 including release bit.
    return Counter((7 if active else n) if (7 if active else g)<=3+6*j+z else 0
                   for z,g,n,r in product(range(11),(8,20,39),range(5),range(2))
                   for active in [lag and j==1 and r])


def design_score(v,a,q):
    """Generator-law comparator, NOT trained. Integer multiple of expected cash."""
    s.validate(v)
    survival = [[0]*q for row in a]
    amount = 0
    for j,(row,l) in enumerate(zip(a,v.legs)):
        for d,f in design_cuts(j,bool(v.age)).items():
            x = row[d:d+q]
            amount += f*(len(x)*(row[0]-v.exit_loss-l.fee-v.toll)-sum(x))
            for r in range(len(x)):
                survival[j][r] += f
    matched = sum(prod(t) for t in zip(*survival))
    return (amount*330**(len(a)-1) +
            matched*(v.redemption-sum(row[0] for row in a)+len(a)*v.exit_loss))


def limits(v,a,exit_rule):
    # Prefund buys at limit and shorts at max liability; no reuse of proceeds.
    s.validate(v)
    funded = risk = 0
    for l,row in zip(v.legs,a):
        h = [l.sign*int(state[l.event]) for state in v.states]
        funded += l.fee+v.toll+(row[-1] if l.sign==1 else -min(h))
        loss = v.exit_loss
        if exit_rule in ('reverse','reserved'):
            loss = max(loss,50000,3*l.tick+l.fee)
        if exit_rule=='reserved':
            loss = max(loss,row[0]-min(h))
        risk += l.fee+v.toll+3*v.step+loss
    return funded,risk


class Decision:
    """View and training data only. No seed, episode number or realized cuts."""
    def __init__(self,v,hist,radius,design=False):
        a = self.a = lots(v)
        self.v = v
        self.k = k = len(a)
        self.gross = v.redemption-sum(l.sign*l.price for l in v.legs)
        self.fees = sum(l.fee for l in v.legs)
        Q = s.CAP//k
        self.score = {}
        # No package can profit from a nonpositive raw edge under these exits.
        if self.gross<=0:
            return
        for rule,r,w in [('joint',radius,v.toll),('zero',0,v.toll),
                         ('ignore_toll',radius,0)]:
            self.score[rule] = [q*(v.redemption-self.fees-k*w-r)
                                -sum(sum(row[:q]) for row in a)
                                for q in range(min(Q,*map(len,a))+1)]
        self.score['empirical'],self.score['tail'] = empirical_scores(v,a,hist,Q)
        if design:
            self.score['law'] = [design_score(v,a,q) for q in range(Q+1)]

    def order(self,rule,cap):
        if rule not in RULES+('law',):
            raise ValueError(rule)
        if not cap or self.gross<=0:
            return 0
        if rule in ('gross','fee'):
            return min(cap,4) if self.k==2 and (rule=='gross' or self.gross>self.fees) else 0
        if rule=='no_partition' and self.k!=2:
            return 0
        if rule in ('cap4','emp4'):
            cap = min(cap,4)
        key = {'emp4':'empirical','one':'zero','fixed4':'joint',
               'cap4':'joint','no_partition':'joint'}.get(rule,rule)
        score = self.score[key]
        best = max((q for q,x in enumerate(score[:1+cap]) if x is not None),
                   key=score.__getitem__)
        if rule=='fixed4':
            return min(cap,4) if best else 0
        return int(best>0) if rule=='one' else best


@dataclass(frozen=True)
class Shock:
    cuts: tuple
    reverse: tuple = ()  # quantities at one and three ticks at exit arrival
    state: int = 0


def settle(v,a,q,shock,exit_rule):
    """Return Result, reversed lots, residual lots, realized exit loss vs touch."""
    s.validate(v)
    if exit_rule not in EXITS:
        raise ValueError(exit_rule)
    fills = [x[d:d+q] for x,d in zip(a,shock.cuts)]
    h = min(map(len,fills))
    fees = paid = n = adverse = closed = held = mark = 0
    for j,(l,x,row) in enumerate(zip(v.legs,fills,a)):
        m = len(x)
        n += m
        fees += m*l.fee
        paid += sum(x)+m*(l.fee+v.toll)-(m-h)*row[0]
        adverse += sum(x)-sum(row[:m])
        rem = m-h
        if exit_rule=='facility':
            mark += rem*v.exit_loss
            continue
        for ticks,depth in zip((1,3),shock.reverse[j]):
            fill = min(rem,depth)
            mark += fill*(ticks*l.tick+l.fee)
            fees += fill*l.fee
            closed += fill
            rem -= fill
        held += rem
        if exit_rule=='reverse':
            mark += rem*50000
        else:
            mark += rem*(row[0]-l.sign*int(v.states[shock.state][l.event]))
    r = s.Result(v.redemption*h-paid-mark,q*len(a),n,n-h*len(a),
                 adverse+mark,fees,h,0)
    return r,closed,held,mark


def summarize(rows):
    z = s.stats(rows)
    z.update(completed=sum(r.completed for r in rows),
             worst=min(r.pnl for r in rows),
             block_dd=max(s.stats(rows[i:i+s.BLOCK])['dd']
                          for i in range(0,len(rows),s.BLOCK)))
    return z


def original(hist,radii):
    policies = RULES+('law',)
    out = {}
    for treatment,m,wipe,extra in [('base',1,False,0),('instant',0,False,0),
                                   ('slow',4,False,0),('wipe',1,True,0),
                                   ('haircut',1,False,50000),('surprise',1,False,50000)]:
        names = policies if treatment=='base' else ('joint','empirical','tail','fee')
        rows = {key:[] for key in names}
        short = Counter()
        for i in range(s.TRAIN,s.TRAIN+s.TEST):
            if (i-s.TRAIN)%s.BLOCK==0:
                dd = Counter()
            v = s.snapshot(i)
            original_view = v
            if extra:
                v = replace(v,exit_loss=v.exit_loss+extra)
            forecast = original_view if treatment=='surprise' else v
            dec = Decision(forecast,hist[v.kind],radii[v.kind],treatment=='base')
            shock = Shock(legacy_cuts(v,i,m,wipe))
            risk = limits(v,dec.a,'facility')[1]
            for key in names:
                room = s.STOP-dd[key]
                q = dec.order(key,min(s.CAP//dec.k,room//risk))
                r = settle(v,dec.a,q,shock,'facility')[0]
                if key=='joint':
                    if q!=s.choose(v,'joint',radii[v.kind],room):
                        raise ArithmeticError('direct reduction')
                    rem = [min(q,len(x)-d)-r.completed for x,d in zip(dec.a,shock.cuts)]
                    missing = sum(max(0,n-b[int(l.sign<0)][0][1])
                                  for n,l,b in zip(rem,v.legs,v.books))
                    short['lots'] += missing
                    short['episodes'] += int(bool(missing))
                dd[key] = max(0,dd[key]-r.pnl)
                if dd[key]>s.STOP:
                    raise ArithmeticError('block')
                rows[key].append(r)
        if treatment=='haircut':
            announced = rows
        out[treatment] = {key:summarize(r) for key,r in rows.items()}
        out[treatment]['reverse_shortfall'] = dict(short)
        for key,r in rows.items():
            z = out[treatment][key]
            if treatment=='surprise':
                z['changed_vs_announced'] = sum(x.ordered!=y.ordered for x,y in zip(announced[key],r))
            z['changed'] = sum(x.ordered!=y.ordered for x,y in zip(rows['joint'],r))
            z['wins_vs_joint'] = sum(sum(x.pnl-y.pnl for x,y in zip(
                r[i:i+s.BLOCK],rows['joint'][i:i+s.BLOCK]))>0
                for i in range(0,s.TEST,s.BLOCK))
            if treatment=='base':
                z['families'] = {k:s.stats(r[j::4]) for j,k in enumerate(s.KINDS)}
    return out


def stream(generator,seed):
    """Domain-separated tapes. Latent state and shocks never enter Decision."""
    if generator not in ('sparse','burst'):
        raise ValueError(generator)
    hot = False
    for i in range(128):
        def field(idx,name,n):
            b = ('queue:%s:%d:%d:%s'%(generator,seed,idx,name)).encode()
            return int.from_bytes(sha256(b).digest()[:8],'big')%n
        def u(name,n):
            return field(i,name,n)
        burst = generator=='burst'
        hot = burst and u('switch',10)<(8 if hot else 2)
        active = u('sign',10)<(9 if hot else 4 if burst else 2)
        edge = (1+u('up',45) if active else -u('down',16))*1000
        tops = tuple(1+u('n%d'%j,2 if hot else 7) for j in range(3))
        v = s.make_view(i,field,edge,tops)
        # One cross-book shock, plus asymmetric leg cancellations. Opposite
        # touch can withdraw and a deeper queue can replenish by +20 ms.
        common = burst and u('common',10)<(7 if hot else 1)
        cuts,rev = [],[]
        for j,l in enumerate(v.legs):
            d = u('flow%d'%j,4) if u('early%d'%j,10)<(3+j) else 0
            if common:
                d += 2+int(edge>=20000)*2+u('run%d'%j,5)
            if v.age and j==1 and u('news',4)==0:
                d += 6
            cuts.append(min(tops[j]+5,d))
            touch = max(0,tops[j]-u('pull%d'%j,4))
            deeper = u('refill%d'%j,4)
            rev.append((0,0) if common else (touch,deeper))
        yield v, Shock(tuple(cuts),tuple(rev),u('state',len(v.states)))


# Nearest binary64 to the positive root of I_{15/(15+t^2)}(15/2,1/2)=.05.
T15 = 2.1314495455597755


def compare(totals):
    if any(len(totals[k])!=16 for k in ('joint','empirical')):
        raise ValueError('paired band needs 16 seeds')
    delta = [(x-y)/M for x,y in zip(totals['joint'],totals['empirical'])]
    mid = mean(delta)
    half = T15*stdev(delta)/4
    prior = 2.131*stdev(delta)/4
    return dict(wins=sum(x>0 for x in delta),ties=delta.count(0),
                prior_band=[round(mid-prior,6),round(mid+prior,6)],
                mean=round(mid,6),band=[round(mid-half,6),round(mid+half,6)])


def fresh(hist,radii):
    out = {}
    for gen in ('sparse','burst'):
        configs = [(x,'full') for x in (EXITS if gen=='burst' else EXITS[:1])]
        configs += [('facility',k) for k in FRONTIER if k!='full']
        groups = {(ex,k):{rule:[] for rule in RULES} for ex,k in configs}
        log = {key:{r:Counter() for r in RULES} for key in groups}
        positive = 0
        for seed in range(16):
            for j,(v,shock) in enumerate(stream(gen,seed)):
                if j%s.BLOCK==0:
                    dd = Counter()
                d = Decision(v,hist[v.kind],radii[v.kind])
                positive += int(d.gross>0)
                cache = {}
                for (ex,level),grp in groups.items():
                    gross,fund,stop = FRONTIER[level]
                    unit,bound = limits(v,d.a,ex)
                    for rule,rows in grp.items():
                        key = (ex,level,rule)
                        cap = min(gross//d.k,fund*M//unit,max(0,(stop-dd[key])//bound))
                        q = d.order(rule,cap)
                        if (ex,q) not in cache:
                            cache[ex,q] = settle(v,d.a,q,shock,ex)
                        r,closed,held,mark = cache[ex,q]
                        dd[key] = max(0,dd[key]-r.pnl)
                        if ex!='unprotected' and (dd[key]>stop or r.pnl < -q*bound):
                            raise ArithmeticError('reserve')
                        rows.append(r)
                        z = log[ex,level][rule]
                        z['peak_capital'] = max(z['peak_capital'],q*unit)
                        z['reverse_filled'] += closed
                        z['residual'] += held
                        z['exit_loss'] += mark
                        z['zero_cap'] += int(cap==0)
                        z['overrun'] += int(dd[key]>stop)
        for (ex,level),grp in groups.items():
            totals = {k:[sum(x.pnl for x in rows[j:j+128]) for j in range(0,2048,128)]
                      for k,rows in grp.items()}
            summary = {k:dict(summarize(rows),**log[ex,level][k]) for k,rows in grp.items()}
            out['/'.join((gen,ex,level))] = dict(positive=positive,summary=summary,
                  paired=compare(totals),by_seed=totals,
                  paired_fee=compare(dict(joint=totals['joint'],empirical=totals['fee'])))
    return out


def exit_sensitivity(hist,radii):
    """Fixed-order diagnostic vs adaptive paths with independent risk ledgers."""
    groups = {(mode,key):[] for mode in ('reserved','worst','repriced')
              for key in ('joint','empirical')}
    marks = {key:[F(0),F(0),F(0)] for key in ('joint','empirical')}
    gross,fund,stop = FRONTIER['full']
    for seed in range(16):
        for j,(v,shock) in enumerate(stream('burst',seed)):
            if j%s.BLOCK==0:
                dd = Counter()
            d = Decision(v,hist[v.kind],radii[v.kind])
            announced = Decision(replace(v,exit_loss=50000),hist[v.kind],radii[v.kind])
            for (mode,key),rows in groups.items():
                ex = 'reverse' if mode=='repriced' else 'reserved'
                unit,risk = limits(v,d.a,ex)
                cap = min(gross//d.k,fund*M//unit,(stop-dd[mode,key])//risk)
                q = (announced if mode=='repriced' else d).order(key,cap)
                if mode=='repriced':
                    r = settle(v,d.a,q,shock,ex)[0]
                else:
                    paths = [settle(v,d.a,q,replace(shock,state=h),ex)[0]
                             for h in range(len(v.states))]
                    if mode=='worst':
                        r = min(paths,key=lambda x:x.pnl)
                    else:
                        r = paths[shock.state]
                        uniform = F(sum(x.pnl for x in paths),len(paths))
                        two = F(paths[0].pnl+paths[-1].pnl,2)
                        marks[key][0] += uniform
                        marks[key][1] += two if v.kind=='implication' else uniform
                        marks[key][2] += two
                dd[mode,key] = max(0,dd[mode,key]-r.pnl)
                if dd[mode,key]>stop or r.pnl < -q*risk:
                    raise ArithmeticError('sensitivity reserve')
                rows.append(r)
    out = {}
    for mode in ('reserved','worst','repriced'):
        rows = {key:r for (m,key),r in groups.items() if m==mode}
        totals = {k:[sum(x.pnl for x in r[j:j+128]) for j in range(0,2048,128)]
                  for k,r in rows.items()}
        out[mode] = dict(summary={k:summarize(r) for k,r in rows.items()},
                         by_seed=totals,paired=compare(totals))
    out['fixed_orders'] = {k:dict(uniform=str(x),implication_endpoints=str(y),
                                   first_last_all=str(z)) for k,(x,y,z) in marks.items()}
    return out


def study():
    hist,radii = train(),s.fit()
    return dict(prefix={k:[[list(d),n] for d,n in sorted(h.items())]
                        for k,h in hist.items()},
                original=original(hist,radii),fresh=fresh(hist,radii),
                diagnostics=exit_sensitivity(hist,radii))
