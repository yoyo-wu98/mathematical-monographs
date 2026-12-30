"""Independent exact identities, regressions and adversarial clock cases."""
import unittest
import sys
import gzip
import json
import tempfile
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from importlib.util import module_from_spec, spec_from_file_location

# Direct pytest from an arbitrary cwd, including a basename-only extraction.
HERE = Path(__file__).resolve().parent
if (HERE/'strategies.py').is_file():
    spec = spec_from_file_location('arb_tensor_engine',HERE/'__init__.py',
                                    submodule_search_locations=[str(HERE)])
    pkg = module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
elif not sys.flags.no_site:
    sys.path.insert(0,str(HERE.parent))

from arb_tensor_engine import strategies as s, placement as pl, scenarios as sc
from fractions import Fraction as F
from itertools import combinations, product
from arb_tensor_engine.polytope_arb import (
    Leg, implication, partition, placed, solve, route, tick_price, metric, width, triangle, cycle_size)
from arb_tensor_engine.l2_execution import Book, Clock, optimal_size, tail_mean, buffer, async_optimum
from arb_tensor_engine.strategies import (
    TRAIN, TEST, CAP, STOP, snapshot, execute, choose, fit, replay, stats, Result)


class Geometry(unittest.TestCase):
    def test_ask(self):
        self.assertEqual(tick_price(.301,.01,1),F(31,100))

    def test_bid(self):
        self.assertEqual(tick_price(.309,.01,-1),F(3,10))

    def test_dyadic(self):
        self.assertEqual(tick_price(.17,F(1,16),1),F(3,16))

    def test_bad_tick(self):
        for args in [(1,0,1),(-1,1,-1),(1,1,0)]:
            with self.assertRaises(ValueError):
                tick_price(*args)

    def test_metric(self):
        d = metric(3,[(0,1,2),(1,2,3),(0,2,6)])
        self.assertEqual(d[2][0],5)
        self.assertEqual(width(d,[0,1,2]),5)

    def test_width(self):
        d = metric(3,[(0,1,1),(1,2,1),(0,2,1)])
        self.assertEqual(width(d,[1,0,2,1]),F(3,2))
        self.assertEqual(width(d,[0,2]),1)
        self.assertEqual(width(d,[0]),0)

    def test_disconnected(self):
        with self.assertRaises(ValueError):
            metric(2,[])

    def test_triangle(self):
        self.assertEqual(triangle([2,3,.17]),((1,2,6),F(1,50)))
        self.assertEqual(triangle([2,3,F(1,6)])[1],0)

    def test_cycle_depth(self):
        books = [[Leg(0,0,-1,2,1,2)], [Leg(1,0,-1,3,1,8)],
                 [Leg(2,0,-1,.189,.01,3,.01),Leg(2,0,-1,.16,.01,20)]]
        self.assertEqual(cycle_size(books,3),(F(1,2),F(1,100)))

    def test_cycle_rejects_inversion(self):
        with self.assertRaises(ValueError):
            cycle_size([[Leg(0,0,-1,2,1,1),Leg(0,0,-1,3,1,2)]]*3,3)

    def test_chain(self):
        self.assertEqual(len(implication(3,[(0,1),(1,2)])),4)

    def test_implication(self):
        legs = [Leg(0,0,-1,.65,.01,3,.01),Leg(1,1,1,.6,.01,2,.01)]
        self.assertEqual(route(implication(2,[(0,1)]),legs).value,F(6,100))
        self.assertEqual(route(implication(2,[]),legs).value,0)

    def test_ternary_not_binary(self):
        legs = [Leg(i,i,1,30,1,2,1) for i in range(3)]
        dist = metric(3,[(0,1,1),(1,2,1),(0,2,1)])
        key,certs = placed(partition(3,100),legs,dist)
        self.assertEqual(key,(0,1,2))
        self.assertEqual(certs[key][1].value,5)
        self.assertTrue(all(x.value==0 for s,(_,x) in certs.items() if len(s)<3))

    def test_bid_ask_band(self):
        legs = [Leg(0,0,1,.407,.01,2,.01),Leg(1,0,-1,.439,.01,2,.01)]
        self.assertEqual(route([[0],[1]],legs).value,0)

    def test_proportional(self):
        self.assertEqual(Leg(0,0,-1,100,1,2,1,.05).cost(),-94)

    def test_all_l2_columns(self):
        legs = [Leg(0,0,1,40,1,1),Leg(0,0,1,55,1,3),Leg(1,0,-1,50,1,3)]
        sol = route([[0],[100]],legs)
        self.assertEqual((sol.value,sol.amounts),(10,(1,0,1)))

    def test_dual_separation(self):
        sol = solve([[2,-1],[-2,1]],[4,6])
        self.assertEqual(sol.weights,(F(1,2),F(1,2)))
        self.assertEqual(sol.value,0)

    def test_dual_identity(self):
        for a,b in product(range(-2,3),repeat=2):
            g = [[a,2],[-1,b]]
            z = solve(g,[3,2])
            self.assertEqual(sum(z.weights),1)
            self.assertEqual(z.value,3*z.rent[0]+2*z.rent[1])
            self.assertTrue(all(sum(x*y for x,y in zip(row,z.amounts))>=z.value
                                for row in g))
            self.assertGreaterEqual(z.value,max(min(a*i+2*j,-i+b*j)
                                             for i in range(4) for j in range(3)))

    def test_fractional(self):
        ans = solve([[1,0],[-1,1]],[2,1])
        self.assertEqual((ans.value,ans.amounts),(F(1,2),(F(1,2),1)))

    def test_zero_cap(self):
        self.assertEqual(solve([[2]],[0]).value,0)

    def test_malformed(self):
        for g,b in [([],[]),([[1]],[-1]),([[1],[1,2]],[1])]:
            with self.assertRaises(ValueError):
                solve(g,b)


class Depth(unittest.TestCase):
    def setUp(self):
        self.b = Book([(98,3),(99,2)],[(104,5),(101,1)],1,2,-1)

    def test_walk(self):
        r = self.b.hit(1,3)
        self.assertEqual((r.cash,r.fee),(315,6))
        self.assertEqual(self.b.levels(1),((104,3),))

    def test_sell(self):
        self.assertEqual(self.b.hit(-1,3).cash,-290)

    def test_ioc(self):
        self.assertEqual(self.b.hit(1,5,101).quantity,1)
        self.assertEqual(self.b.hit(-1,9).quantity,5)
        self.assertEqual(self.b.hit(-1,1).quantity,0)

    def test_cross(self):
        with self.assertRaises(ValueError):
            Book([(2,1)],[(2,1)])

    def test_maker(self):
        o = self.b.post(1,99,3)
        self.assertEqual(o.flow(1).quantity,0)
        self.assertEqual(o.flow(3).cash,196)
        o.cancel()
        self.assertEqual(o.flow(10).quantity,0)

    def test_cancel_race(self):
        for first in (True,False):
            c,out,o = Clock(),[],self.b.post(-1,101,2)
            trade = lambda: out.append(o.flow(2).quantity)
            c.at(5,trade if first else o.cancel)
            c.at(5,o.cancel if first else trade)
            c.advance(4)
            self.assertEqual(out,[])
            c.advance(5)
            self.assertEqual(out,[int(first)])

    def test_rewind(self):
        c = Clock()
        c.advance(6)
        with self.assertRaises(ValueError):
            c.at(5,int)
        with self.assertRaises(ValueError):
            c.advance(2)

    def test_post_only(self):
        with self.assertRaises(ValueError):
            self.b.post(1,101,3)

    def test_merge(self):
        self.assertEqual(Book([],[(1.1,2),(1.2,3)]).levels(1),((2,5),))

    def test_trade_fee(self):
        self.assertEqual(Book([],[(100,1)],rate=.02).hit(1,1).fee,2)

    def test_cvar_atom(self):
        self.assertEqual(tail_mean([(0,.9),(5,.1)],.75),2)

    def test_bad_law(self):
        with self.assertRaises(ValueError):
            tail_mean([(0,.9)],.9)

    def test_size(self):
        self.assertEqual(optimal_size([[(1,2),(4,1)],[(-3,3)]],0,8), (2,4))

    def test_empty(self):
        self.assertEqual(optimal_size([[]],1,1),(0,0))

    def test_threshold(self):
        self.assertEqual(optimal_size([[(1,3)]],5,4,[(4,1)]),(0,0))

    def test_cvar_budget(self):
        self.assertEqual(optimal_size([[(1,5)]],5,5,[(0,.8),(6,.2)],(.8,5)),
                         (2,F(28,5)))

    def test_brute(self):
        law = [(0,F(3,4)),(4,F(1,4))]
        for price,cap,budget in product(range(3,11),range(7),range(5)):
            g = [price*q-sum([1,1,3,5,5][:q]) for q in range(min(cap,5)+1)]
            for cv in (True,False):
                good = [q for q,x in enumerate(g) if not cv or 4*q-x<=budget]
                obj = lambda q:g[q]-q*(1 if cv else 4)
                best = max(good,key=obj)
                self.assertEqual(optimal_size([[(1,2),(3,1),(5,2)]],price,cap,law,
                                              (.8,budget) if cv else None),(best,obj(best)))

    def test_nonconvex(self):
        with self.assertRaises(ValueError):
            optimal_size([[(3,1),(1,1)]],9,2)

    def test_two_error(self):
        self.assertEqual(buffer([(.5,2,4,1),(.5,0,2,3)],2,1),8)

    def test_async_discontinuity(self):
        law = [(.75,[0,1,10,9]),(.25,[0,1,-4,2])]
        self.assertEqual(async_optimum(law),(3,2))
        self.assertEqual(async_optimum(law,(.75,3)),(3,F(29,4)))

    def test_async_budget(self):
        law = [(.75,[0,3,10]),(.25,[0,0,-4])]
        self.assertEqual(async_optimum(law,(.75,4)),(2,F(13,2)))
        self.assertEqual(async_optimum(law,(.75,0)),(1,F(9,4)))

    def test_no_volume(self):
        with self.assertRaises(ValueError):
            buffer([(1,0,1,2)],3)


class Tape(unittest.TestCase):
    def test_disjoint(self):
        with self.assertRaises(ValueError):
            replay('gross',fit(),start=TRAIN-1)

    def test_prefix(self):
        a,_ = replay('joint',fit(),count=16)
        b,_ = replay('joint',fit(),count=32)
        self.assertEqual(a,b[:16])

    def test_limits(self):
        for p in ('gross','fee','joint'):
            for i in range(32):
                v = snapshot(i)
                self.assertEqual(choose(v,p,room=0),0)
                self.assertLessEqual(len(v.legs)*choose(v,p),CAP)

    def test_wipe(self):
        v = snapshot(0)
        r = execute(v,2,0,0,True)
        self.assertEqual(r.completed,0)
        self.assertGreater(r.orphan,0)
        self.assertLess(r.pnl,0)

    def test_no_delay(self):
        for i in range(32):
            self.assertEqual(execute(snapshot(i),2,i,0).adverse,0)

    def test_lag(self):
        self.assertEqual(snapshot(3).age,7200000)

    def test_no_op(self):
        self.assertIsNone(stats([execute(snapshot(2),0,2)])['sharpe'])

    def test_drawdown(self):
        rows = [Result(v,1,1,0,0,0,1,0) for v in (2,-3,-4,5)]
        self.assertEqual(stats(rows)['dd'],7)

    def test_worst_case_at_touch(self):
        for i in range(64):
            v = snapshot(i)
            q = choose(v,'joint')
            if q:
                self.assertGreater(execute(v,q,i,0).pnl,0)

    def test_pair_scope(self):
        self.assertEqual(choose(snapshot(2),'gross'),0)

    def test_failure_mode(self):
        self.assertTrue(any(choose(snapshot(i),'gross') and
            execute(snapshot(i),choose(snapshot(i),'gross'),i).pnl<0 for i in range(64)))



class Contracts(unittest.TestCase):
    def test_clock_nested(self):
        c,seen = Clock(),[]
        c.at(5,c.advance,10)
        c.at(9,lambda:seen.append(c.now))
        with self.assertRaises(RuntimeError):
            c.advance(5)
        self.assertEqual(c.now,5)
        c.at(6,c.at,6,lambda:seen.append(c.now))
        c.advance(10)
        self.assertEqual(seen,[6,9])

    def test_priority(self):
        legs = [Leg(0,0,1,100,1,1,rate=.02),Leg(0,0,1,101,1,1)]
        self.assertEqual(route([[101.5]],legs).amounts,(0,1))
        with self.assertRaises(ValueError):
            optimal_size([[(l.cost(),1) for l in legs]],101.5,2)

    def test_rates(self):
        for x in (-1,1,2):
            with self.assertRaises(ValueError):
                Leg(0,0,1,100,1,1,rate=x)
            with self.assertRaises(ValueError):
                Book([],[],rate=x)
        v = snapshot(24)
        for kw in [dict(rate=F(1,10000)),dict(fee=F(1,3))]:
            bad = replace(v,legs=tuple(replace(l,**kw) for l in v.legs))
            for fn,args in [(s.curves,()),(choose,('joint',)),(execute,(1,24)),
                            (sc.lots,())]:
                with self.assertRaises(ValueError):
                    fn(bad,*args)

    def test_sell_rate(self):
        r = Book([(100,2)],[],rate=F(1,20)).hit(-1,2)
        self.assertEqual((r.cash,r.fee),(-190,10))

    def test_zero_cycle(self):
        self.assertEqual(cycle_size([[Leg(0,0,-1,1,1,2)]]*3,1),(0,0))

    def test_batch(self):
        path = HERE/'calibrate.py'
        if not path.is_file():
            path = HERE.parent/'code/calibrate.py'
        if not path.is_file():
            path = HERE.parent/'calibrate.py'
        spec = spec_from_file_location('extractor',path)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        data = dict(symbol='BTC/USD',bids=[dict(price=1,qty=4)],asks=[dict(price=2,qty=5)])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'sample.gz'
            with gzip.open(p,'wt') as f:
                for t,items in [(0,[data]),(2,[dict(symbol='other'),data,data]),(5,[data])]:
                    msg = dict(channel='book',type='update' if t else 'snapshot',data=items)
                    print(json.dumps(dict(mono_ns=t*1000000,payload=msg)),file=f)
            z = mod.summary(p,False)
            self.assertEqual((z['messages'],z['interarrival_ms']),(4,[0,2,2]))
            with gzip.open(p,'wt') as f:
                for i,(typ,q) in enumerate([('snapshot',1),('update',0),('snapshot',3)]):
                    msg = dict(topic='orderbook.50.BTCUSDT',type=typ,
                               data=dict(b=[[2,q]],a=[[3,4]]))
                    print(json.dumps(dict(mono_ns=i,payload=msg)),file=f)
            self.assertEqual(mod.summary(p,True)['invalid'],1)


class Ledger(unittest.TestCase):
    def test_hand_cash(self):
        # Two completed, paid 2*460 and received 2*470 before 20k depletion.
        self.assertEqual(execute(snapshot(269),2,269),
                         Result(-9200,4,4,0,20000,8000,2,11))
        # Five matched, one orphan; 11 local fees and 11 placement debits.
        self.assertEqual(execute(snapshot(261),6,261),
                         Result(-47300,12,11,1,14000,22000,5,16))

    def test_release(self):
        self.assertEqual(execute(snapshot(275),4,275),
                         Result(-55600,8,4,4,44000,8000,0,15))
        self.assertEqual(execute(snapshot(306),4,306).pnl,104600)
        self.assertEqual(execute(snapshot(307),6,307).pnl,-94400)

    def test_hurdles(self):
        v = snapshot(0)
        def edge(e):
            a,b = v.legs
            return replace(v,legs=(a,replace(b,price=a.price+e)))
        self.assertEqual(choose(edge(0),'gross'),0)
        self.assertEqual(choose(edge(1),'gross'),4)
        self.assertEqual(choose(edge(12000),'fee'),0)
        self.assertEqual(choose(edge(12001),'fee'),4)

    def test_rank(self):
        with patch.object(s,'execute',side_effect=lambda v,q,i:
                          Result(0,0,0,0,63-i//4,0,0,0)) as fn:
            self.assertEqual(fit(),dict.fromkeys(s.KINDS,47))
            self.assertEqual([(c.args[1],c.args[2]) for c in fn.call_args_list],
                             [(1,i) for i in range(256)])
        self.assertEqual(list(fit().values()),[0,0,3000,20000])

    def test_sample(self):
        self.assertEqual(stats([Result(y,0,0,0,0,0,0,0) for y in (0,2)])['sharpe'],
                         .707107)

    def test_block_reset(self):
        rooms = []
        with patch.object(s,'choose',side_effect=lambda v,p,r,u:rooms.append(u) or 1),              patch.object(s,'execute',return_value=Result(-1,2,2,0,0,0,1,0)):
            replay('joint',dict.fromkeys(s.KINDS,0),count=33)
        self.assertEqual(rooms,[STOP-i for i in range(32)]+[STOP])

    def test_independent(self):
        for i in range(256,288):
            v = snapshot(i)
            a = sc.lots(v)
            for mult,wipe in [(0,False),(1,False),(4,False),(1,True)]:
                d = sc.legacy_cuts(v,i,mult,wipe)
                for q in (1,4):
                    r = execute(v,q,i,mult,wipe)
                    self.assertEqual(sc.cash(v,a,q,d),r.pnl)
                    self.assertEqual(sc.settle(v,a,q,sc.Shock(d),'facility')[0],
                                     replace(r,last_ms=0))

    def test_tail_translation(self):
        self.assertEqual(async_optimum([(.5,[0,4]),(.5,[0,-2])],(0,0)),(1,1))

    def test_prefix_vectors(self):
        with patch.object(s,'snapshot',wraps=snapshot) as fn:
            h = sc.train()
            self.assertEqual([c.args[0] for c in fn.call_args_list],list(range(256)))
        self.assertEqual([len(z) for z in h.values()],[12,10,21,16])
        for k,z in h.items():
            self.assertEqual(sum(z.values()),64)
            self.assertIn((0,)*(3 if k=='partition' else 2),z)

    def test_design_law(self):
        for i in (5,6,7):
            v = snapshot(i)
            a = sc.lots(v)
            hist = [sc.design_cuts(j,bool(v.age)) for j in range(len(a))]
            for q in (1,4):
                total = 0
                for cuts in product(*hist):
                    n = 1
                    for k,z in zip(cuts,hist):
                        n *= z[k]
                    total += n*sc.cash(v,a,q,cuts)
                self.assertEqual(total,sc.design_score(v,a,q))

    def test_reverse_exit(self):
        v = snapshot(307)
        a = sc.lots(v)
        shock = sc.Shock((0,100),((1,2),(0,0)),0)
        r,closed,held,cost = sc.settle(v,a,6,shock,'reverse')
        self.assertEqual((closed,held,cost),(3,3,3000+2*5000+3*50000))
        self.assertEqual(r.pnl,-94400+6*11000-cost)
        t = sc.settle(v,a,6,shock,'reserved')[0]
        self.assertEqual(t.pnl,r.pnl+150000-3*457000)
        self.assertLessEqual(-t.pnl,6*sc.limits(v,a,'reserved')[1])
        self.assertGreater(-t.pnl,6*sc.limits(v,a,'unprotected')[1])

    def test_blind_choice(self):
        v = snapshot(307)
        h = sc.train()
        with patch.object(s,'draw',side_effect=AssertionError):
            d = sc.Decision(v,h[v.kind],20000)
            self.assertEqual(d.order('joint',6),6)
            for key in sc.RULES:
                self.assertLessEqual(d.order(key,4),4)


class Placement(unittest.TestCase):
    def test_no_equal(self):
        self.assertEqual(pl.strict_overlap(),
                         dict(value='10',equal='0',amounts=['1','1','1','2']))

    def test_multiple_routes(self):
        cs = list(pl.menu(*pl.fixture(0)))
        self.assertEqual(len(cs),14)
        choices,ends,risk = pl.decisions(cs)
        i,x = choices['width']
        self.assertEqual((cs[i].sites,x,risk),((0,1,2),(2,2,1,3),14))
        self.assertEqual(cs[i].payoff(x,cs[i].charge),40)
        self.assertEqual(choices['lookup'],(i,x))

    def test_regret(self):
        # One unit earning 3-w, w in [2,4]. Balance 1-x and x.
        c = pl.Cluster((0,1,2),(0,),((F(3),),),(F(1),),F(2),F(4),F(3))
        self.assertEqual(pl.minimax([c]),(F(1,2),0,(F(1,2),)))


    def test_generator_menu(self):
        expected = (14,10,(2,2,1,3))
        self.assertEqual(pl.minimax(pl.menu(*pl.fixture(0))),expected)
        with self.assertRaises(ValueError):
            pl.minimax(iter(()))

    def test_event_domain(self):
        for rows,event in [(((0,100),),-1),(((0,100),),2),(((0,100),(0,)),0),
                           ((),0),(((),),0),(((0,100),),0.5)]:
            legs = [Leg(0,event,1,10,1,1)]
            with self.assertRaises(ValueError):
                list(pl.menu(rows,legs,metric(1,[])))
            with self.assertRaises(ValueError):
                placed(rows,legs,metric(1,[]))
            with self.assertRaises(ValueError):
                route(rows,legs)

    def test_full_mask_equal(self):
        c, = pl.menu(partition(3,100),[Leg(0,j,1,30,1,2) for j in range(3)],metric(1,[]))
        self.assertEqual(c.equal(0),(20,(2,2,2)))
    def test_full_mask_pool(self):
        c, = pl.menu(partition(3,100),[Leg(0,j,1,30,1,2) for j in range(3)],metric(1,[]))
        self.assertEqual(pl.pooled(c,0)[:2],(20,(2,2,2)))

    def test_merge(self):
        c = list(pl.menu(*pl.fixture(0)))[10]
        self.assertEqual(pl.compose(c,8),(40,(2,2,1,3)))
        self.assertEqual(pl.compose(replace(c,caps=(2,2,1,F(3,2))),8),
                         (F(47,2),(F(1,2),F(1,2),1,F(3,2))))
        self.assertEqual(pl.compose(c,50)[0],0)

    def test_midpoint_tie(self):
        cs = list(pl.menu(*pl.fixture(4)))
        self.assertEqual(pl.polygon(cs),(8,10,(2,2,1,3)))
        r,j,x = pl.minimax(cs)
        self.assertEqual((r,cs[j].payoff(x,cs[j].charge)),(8,14))

    def test_lex_total(self):
        cash = regret = misses = 0
        for i in range(48):
            cs = list(pl.menu(*pl.fixture(i)))
            r,j,x = pl.polygon(cs)
            y = cs[j].payoff(x,cs[j].charge)
            cash += y
            regret += r
            misses += y<max(pl.compose(c,c.charge)[0] for c in cs)
        self.assertEqual((cash,regret,misses),(F(2035,2),F(245,2),2))

    def test_pool_gap(self):
        cs = list(pl.menu(*pl.cycle_book(5,0)))
        c = cs[11]
        value,x,parts = pl.pooled(c,c.charge)
        self.assertEqual((value,x,len(parts)),(28,(1,2,3,1,2,3),2))
        self.assertEqual(c.equal(c.charge)[0],18)
        self.assertEqual(pl.augmented(c)[0],49)
        self.assertEqual(c.optimize(c.charge).value,49)

    def test_cycle_even(self):
        for c in pl.menu(*pl.cycle_book(4,0)):
            self.assertEqual(pl.pooled(c,c.charge)[0],c.optimize(c.charge).value)


class Mechanics(unittest.TestCase):
    def test_fee_boundary(self):
        for i in (0,307):
            v = snapshot(i)
            a = sc.lots(v)
            for change in (dict(rate=F(1,100)),dict(fee=F(1,3)),dict(fee=-1)):
                bad = replace(v,legs=tuple(replace(l,**change) for l in v.legs))
                for fn,args in [(sc.cash,(1,(0,0))),(sc.limits,('facility',)),
                                (sc.settle,(1,sc.Shock((0,0)),'facility')),
                                (sc.design_score,(1,)),(sc.empirical_scores,({(0,0):64},1))]:
                    with self.assertRaises(ValueError):
                        fn(bad,a,*args)

    def test_frequency(self):
        v = snapshot(264)
        h = sc.train()[v.kind]
        d = sc.Decision(v,h,0)
        self.assertEqual(d.score['empirical'],[0,644800,1200000,1583200,1656800,1562800,1410400])
        self.assertEqual(d.order('empirical',6),4)

    def test_tail_cut(self):
        v = snapshot(307)
        means,tail = sc.empirical_scores(v,sc.lots(v),{(0,0):48,(0,100):16},2)
        self.assertEqual((means[1],tail[1],tail[2]),(1179200,1179200,None))
        self.assertGreater(means[2],means[1])

    def test_split_atom(self):
        v = snapshot(307)
        # 15 losses, followed by 49 identical gains: use precisely one gain.
        # At q=1 the 16-row sum is 29200-15*(fee+toll+loss).
        for loss,accepted in [(20380,True),(20381,False)]:
            w = replace(v,exit_loss=loss)
            means,tail = sc.empirical_scores(w,sc.lots(w),{(0,0):49,(0,100):15},1)
            self.assertEqual(tail[1],means[1] if accepted else None)

    def test_common(self):
        v,x = list(sc.stream('burst',0))[9]
        self.assertEqual((x.cuts,x.reverse),((4,5),((0,0),(0,0))))

    def test_terminal(self):
        v = snapshot(307)
        a = sc.lots(v)
        for cuts,delta in [((0,100),1000000),((100,0),-1000000)]:
            pts = [sc.settle(v,a,1,sc.Shock(cuts,((0,0),(0,0)),k),'reserved')[0].pnl
                   for k in (0,1)]
            self.assertEqual(pts[1]-pts[0],delta)

    def test_limit_price(self):
        v = snapshot(307)
        self.assertEqual(sc.limits(v,sc.lots(v),'reserved'),(1465800,976800))

    def test_cut_tie(self):
        v = snapshot(0)
        with patch.object(s,'draw',side_effect=lambda i,k,n:5 if k[0]=='j' else int(k[0]=='s')):
            self.assertEqual(sc.legacy_cuts(v,0),(1,1))

    def test_band(self):
        r = sc.compare(dict(joint=[0]*15+[16000000],empirical=[0]*16))
        self.assertEqual(r['band'],[-1.13145,3.13145])
        self.assertEqual(r['prior_band'],[-1.131,3.131])

    def test_extractor_fixture(self):
        path = next(p for p in [HERE/'calibrate.py',HERE.parent/'code/calibrate.py',
                                 HERE.parent/'calibrate.py'] if p.is_file())
        spec = spec_from_file_location('extractor',path)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td)/'demo.gz'
            with gzip.open(f,'wt') as stream:
                for ms,b,a in [(0,1,5),(4,0,5),(6,7,3),(9,2,6)]:
                    msg = dict(topic='orderbook.50.BTCUSDT',type='update' if ms else 'snapshot',
                               data=dict(b=[[99,b]],a=[[101,a]]))
                    print(json.dumps(dict(mono_ns=ms*1000000,payload=msg)),file=stream)
            self.assertEqual(mod.summary(f,True),dict(messages=4,invalid=1,span_ms=9,
                spread_ppm=[20000]*3,top_qty=[1,3,6],interarrival_ms=[2,3,3]))


if __name__ == '__main__':
    unittest.main()
