"""CPU invariants, independent references and integration parity."""
import asyncio
import json
from fractions import Fraction
from math import ceil, exp, inf, log
from pathlib import Path

import numpy as np
import pytest

from lambert_rlvr import (
    CollapseMonitor, EmpiricalBayes, Rates, SpectralEnvelope, VerifyScheduler,
    LongitudinalProbe, bellman, discrete_rate, exact_thresholds, gap_lead, lambert, log_failure_bound, solve,
)
from lambert_rlvr.scheduler import SerialPolicy
from benchmarks.run_benchmarks import Tape, serial


def test_paper_witness():
    r = Rates(.75, .25, .3)
    b, i = lambert(1)
    assert b == pytest.approx(1.14619322)
    assert i == pytest.approx(.317844433)
    d = discrete_rate(r.p, r.e, r.D)
    assert d.B == pytest.approx(log(3))
    assert d.lower == d.upper == pytest.approx(.31767024)
    assert ceil(b/r.down) == 2
    x = log_failure_bound(100, r, r.D)
    assert (log(.7)-x)/(.3*(100+log(101))) == pytest.approx(.3568705)


@pytest.mark.parametrize("p,e,rho", [(.9, .15, 1), (.8, .3, .2), (.82, .12, 3),
                                    (.77, .29, .7), (.73, .27, 1)])
def test_actual_overshoot(p, e, rho):
    r = Rates(p, e)
    d = discrete_rate(p, e, rho)
    # Independent forward distribution until first lower exit. Under e, weight
    # each hitting atom by its LR to obtain its probability under p.
    def j(B):
        live = np.ones(1)
        hit = mean = 0.
        for t in range(1, 601):
            mean += live.sum()
            live = np.convolve(live, [1-e, e])
            h = np.arange(t+1)
            scores = h*r.up-(t-h)*r.down
            stop = scores <= -B+1e-12
            hit += (live[stop]*np.exp(scores[stop])).sum()
            live[stop] = 0.
        assert live.sum() < 1e-13
        return (1-hit)/(1+rho*mean)
    achieved = j(d.B)
    assert d.lower-1e-11 <= achieved <= d.upper+1e-11
    assert d.upper-d.lower < 1e-8
    assert max(map(j, np.linspace(.03, 4, 13))) <= achieved+1e-10


def test_weak_signal_fallback():
    d = discrete_rate(.52, .51, max_steps=3)
    assert d.B == d.lambert_B and d.upper > d.lower > 0


@pytest.mark.parametrize("r", [Rates(.8, .1, .2), Rates(.75, .25, .3), Rates(.6, .3, .5)])
@pytest.mark.parametrize("rho", [.5, 1, 1.5])
def test_exact_converse_and_order(r, rho):
    for c in range(2, 6):
        all_risk, _ = bellman(c, r, rho, resume=True)
        serial_risk, policy = bellman(c, r, rho)
        assert isinstance(all_risk, Fraction)
        assert exp(log_failure_bound(c, r, rho)) <= all_risk <= serial_risk
        assert policy[c, ()][0] == "generate"
        if c >= 1+rho:
            opt = exact_thresholds(c, r, rho)
            assert opt.A > 0 and opt.B > 0
            assert serial_risk <= opt.failure
    assert bellman(.1, r, rho)[0] == 1


def test_known_small_optimum_and_asymptotic_design():
    r = Rates(.75, .25, .2)
    assert exact_thresholds(2, r).failure == Fraction(17, 20)
    assert bellman(1, r)[0] == Fraction(4, 5)
    assert bellman(3, r, resume=True)[0] == Fraction(18, 25)
    t = solve(100, r)
    assert t.A == pytest.approx(20+2*log(100))
    assert t.K == ceil((3*t.A+t.B)/(-2*log(2*(.75*.25)**.5)))
    assert log_failure_bound(1e8, r) < -1000


@pytest.mark.parametrize("args", [(.5, .5, .2), (1., .1, .2), (.8, 0., .2),
                                  (.9, .2, 0.), (.9, .2, float("nan"))])
def test_domain(args):
    with pytest.raises(ValueError):
        Rates(*args)


def test_bayes_uses_independent_outcomes_and_pool():
    eb = EmpiricalBayes(strength=1)
    for i in range(100):
        eb.observe(i < 20, i < 16 or i >= 92, "a")
    a = eb.estimate("a")
    assert abs(a.p-.8) < .01 and abs(a.e-.1) < .01 and abs(a.q-.2) < .01
    assert eb.estimate("unseen") == a
    assert eb.effective_samples("a") == (20, 80, 100)
    with pytest.raises(TypeError):
        eb.observe("false", True)
    eb = EmpiricalBayes(decay=.5, strength=.1)
    eb.observe(False, True)
    eb.observe(True, False)
    assert eb.effective_samples()[-1] == 1.5
    with pytest.raises(ValueError):
        eb.estimate()


def test_sync_decimal_budget_and_early_exit():
    traces = iter(["bad", "good"])
    calls = []
    def check(prompt, trace, i):
        calls.append((prompt, trace, i))
        return trace == "good"
    result = VerifyScheduler(lambda _: next(traces), check, budget=.9,
                             generation_cost=.2, verification_cost=.1,
                             rates=Rates(.9, .1, .5)).run("x")
    assert result.status == "accepted" and result.candidate == "good"
    assert result.checks == 3 and result.spent == Fraction(7, 10)
    assert result.posterior >= .95
    assert calls == [("x", "bad", 0), ("x", "good", 0), ("x", "good", 1)]


def test_fail_closed_and_fallback():
    calls = []
    def gen(_):
        calls.append(1)
        return "candidate"
    s = VerifyScheduler(gen, lambda *_: True, budget=1)
    assert s.run(0).status == "abstain" and not calls
    s = VerifyScheduler(gen, lambda *_: False, budget=4, fallback="best")
    assert s.run(0).status == "fallback"
    with pytest.raises(TypeError):
        VerifyScheduler(gen, lambda *_: "no", budget=3).run(0)
    with pytest.raises(ValueError):
        VerifyScheduler(gen, lambda *_: True, budget=4, verification_cost=0)


def test_async_batch_bounded_and_timeout():
    async def go():
        active = peak = 0
        async def gen(p):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.01)
            active -= 1
            return p
        async def judge(*args):
            return True
        eb = EmpiricalBayes()
        eb.observe(True, True, "group")
        s = VerifyScheduler(gen, judge, 12, calibration=eb)
        out = await s.batch(range(6), concurrency=2, group_fn=lambda p: "group")
        assert [x.candidate for x in out] == list(range(6))
        assert all(x.rates == eb.estimate("group") for x in out)
        assert peak == 2
        timeout = await VerifyScheduler(gen, judge, 10, timeout=.001).arun("p")
        assert timeout.spent == 1 and timeout.status == "timeout"
        with pytest.raises(RuntimeError):
            s.run(1)
    asyncio.run(go())


def test_benchmark_scheduler_parity():
    rng = np.random.default_rng(99)
    r = Rates(.8, .3, .1)
    policy = SerialPolicy(30, 1, r)
    for c in range(2, 31):
        tape = Tape(rng, c, r)
        proposals = iter(range(c//2))
        s = VerifyScheduler(lambda _: next(proposals), lambda _, x, i: tape.bit(x, i),
                            c, rates=r, fallback="best")
        res = s.run("task")
        assert serial(tape, c, policy) == (int(tape.y[res.candidate]), res.checks, res.spent)
        assert res.spent <= c


def test_blindness_and_inversion():
    m = CollapseMonitor(.1, .6, .9)
    assert m.snapshot().abstained
    # Change w,h in ratio .3/.5 to keep m1 fixed.
    worlds = [( .66, .24, .10), (.34, .36, .30)]
    rates = np.array([.6, .1, .9])
    assert worlds[0]@rates == pytest.approx(worlds[1]@rates)
    leads = []
    for masses in worlds:
        x, y = masses@rates, masses@(rates**2)
        s = m.snapshot(x)
        assert s.residual[0] > 0 and s.residual[1] == inf
        w = m.snapshot(x, y)
        for k, v in zip("VWH", masses):
            lo, hi = w.masses[k]
            assert lo <= v <= hi
        leads.append(w.residual[0])
    assert leads[0] > leads[1]
    assert m.snapshot(.8).lead(.1, .2) == (0, 0)
    assert m.snapshot(.4, .0).abstained


def test_multiple_looks_and_gap_window():
    m = CollapseMonitor(.1, .6, .9, looks=2, persistence=2)
    first = m.observe(1000000, 510000, 321000)
    second = m.observe(1000000, 510000, 321000)
    assert not first.alarm and second.alarm
    assert m.calls == 4000000 and first.risk+second.risk == .05
    assert second.lead(.01, .1)[0] > 0
    l, h = gap_lead(second, 0, [8]*500, .25, 1)
    a, b = second.lead(.25/8, 1/8)
    assert a <= l <= h <= b
    with pytest.raises(RuntimeError):
        m.observe(10, 2)
    with pytest.raises(ValueError):
        m.observe(1, 2)


def test_spectral_bands_and_partial_clock():
    env = SpectralEnvelope(np.eye(3))
    assert np.all(np.diff(env.replacement_drift(8)) < 0)
    rng = np.random.default_rng(321)
    cov = np.eye(3)
    for i in range(30):
        a = (.5, 1.)[i%2]
        x = rng.standard_normal((8, 3)) @ np.linalg.cholesky(cov).T
        cov = (1-a)*cov+a*x.T@x/8
        s = env.update(8, a, cov)
        loglam = np.log(np.linalg.eigvalsh(cov)[::-1])
        assert np.all(s.log_lower <= loglam) and np.all(loglam <= s.log_upper)
        assert s.share[0] <= s.observed_share <= s.share[1]
    assert s.energy == 15*1.25/8
    with pytest.raises(ValueError):
        env.update(2)
    with pytest.raises(ValueError):
        env.update(8, covariance=np.zeros((3, 3)))
    assert env.energy == s.energy


def test_longitudinal_bets_and_change_prior():
    monitor = LongitudinalProbe(.1, .6, .9)
    factors = np.exp(monitor.increments)
    assert np.all(factors > 0)
    def distribution(p):
        return np.array([(1-p)**2, 2*p*(1-p), p*p])
    # Every bet has conditional expectation exactly one on the boundary,
    # irrespective of how the remaining mass is divided.
    for other in (.1, .6):
        assert np.allclose(factors@(.98*distribution(other)+.02*distribution(.9)), 1)
        assert np.all(factors@distribution(other) < 1)
    monitor.observe(1, 0, 0, 0)
    assert exp(monitor.log_e) == pytest.approx(.5+.5*factors[:, 0].mean())
    for _ in range(30):
        assert not monitor.observe(100, 60, 60, 36)
    assert monitor.observe(1000, 90*10, 900, 810)
    assert monitor.first_alarm == 32
    with pytest.raises(ValueError):
        monitor.observe(10, 9, 9, 1)


def test_composite_null_is_conservative():
    probe = LongitudinalProbe(.12, .65, .98, rate_slack=.03, correlation_cap=.10)
    assert .02 < probe.null_ceiling < 1
    factors = np.exp(probe.increments)
    def distribution(x):
        m = x*x+.1*x*(1-x)
        return np.array([1-2*x+m, 2*(x-m), m])
    for mode in (.12, .65):
        for x in np.linspace(mode-.03, mode+.03, 11):
            for y in np.linspace(.95, 1., 11):
                assert np.all(factors@(.98*distribution(x)+.02*distribution(y)) <= 1+1e-14)
    with pytest.raises(ValueError):
        LongitudinalProbe(.12, .65, .98, correlation_cap=-.05)


def test_offline_fixture():
    rows = [json.loads(line) for line in (
        Path(__file__).resolve().parents[1]/"benchmarks/replay.jsonl").read_text().splitlines()]
    assert len(rows) == 857 and sum(len(a) for _, a in rows) == 6620
    assert len(set(k for k, _ in rows)) == len(rows)
    assert all(y in (0, 1) and 0 <= s <= 1 for _, a in rows for y, s in a)


def test_continuous_logistic_ratio_and_sparse_depth():
    from lambert_rlvr import ContinuousCalibration, LogisticLLR
    # 2/3 prior; unpenalized intercept must balance the fitted probabilities.
    x = [0., .2, .3, .5, .7, .9]
    y = [0, 0, 1, 1, 1, 1]
    m = LogisticLLR.fit(x, y, [1]*6)
    assert m.slope > 0 and m(.21) < m(.22) < m(.23)
    assert sum(1/(1+exp(-m(s))/2) for s in x) == pytest.approx(4., abs=2e-5)
    flat = LogisticLLR.fit(x[::-1], y, [1]*6)
    assert flat(.01) == pytest.approx(flat(.99))
    cal = ContinuousCalibration([(0, [.1, .3]), (1, [.8, .7]), (1, [.9])]*10)
    assert set(cal.by_step) == {0, 1}
    assert cal.llr(.6, 0) != cal.llr(.6, 1)
    assert cal.llr(.6, 2) == cal.pooled(.6)
    for value in (float("nan"), -.01, 1.001):
        with pytest.raises(ValueError):
            cal.llr(value)
    with pytest.raises(ValueError):
        ContinuousCalibration([(1, [.1])])


def test_continuous_drift_shrinkage_and_frozen_request():
    from lambert_rlvr import ContinuousCalibration, ContinuousLLRScheduler
    cal = ContinuousCalibration([(0, [.2]), (1, [.8])], strength=2, decay=.5)
    original = cal.llr(.8)
    s = ContinuousLLRScheduler(cal, A=inf)
    assert s.run([[.1], [.6]], 2).index == 1
    assert cal.q == .5 and cal.llr(.8) == original
    cal.observe(False, [.8])
    assert cal.q == pytest.approx(1/3) and cal.llr(.8) < original
    cal.observe(True, [.9])
    assert cal.q == pytest.approx(2/3.5)
    with pytest.raises(ValueError):
        cal.observe(True, [])


def test_ess_and_stale_prefix_fallback():
    from lambert_rlvr import ContinuousCalibration, ContinuousLLRScheduler, effective_sample_size
    assert effective_sample_size(10, 0) == 10
    assert effective_sample_size(10, 1) == 1
    assert effective_sample_size(5, .25) == 2.5
    with pytest.raises(ValueError):
        effective_sample_size(1, -.2)
    data = [(0, [.1]*3), (0, [.3]*3), (1, [.6]*3), (1, [.9]*3)]
    m = ContinuousCalibration(data)
    assert m.rho == pytest.approx(1.)
    out = ContinuousLLRScheduler(m, A=inf).run([[.9]*3], 3)
    assert out.llr == pytest.approx(m.llr(.9))
    out = ContinuousLLRScheduler(m, A=inf, rho=0).run([[.9]*3], 3)
    assert out.llr == pytest.approx(3*m.llr(.9))
    s = ContinuousLLRScheduler(m, A=inf, B=inf, rho=0)
    out = s.run([[.99, 0., 0.], [.6], [.95]], 4)
    assert (out.index, out.checks, out.status, out.depth) == (1, 4, "fallback", 1)
    assert out.llr == pytest.approx(m.llr(.6))
    assert s.run([[], [.1], [.2]], 2).index == 2  # all evidence negative
    assert s.run([[], []], 2).status == "abstain"


def test_lazy_exits_and_budget():
    from lambert_rlvr import ContinuousCalibration, ContinuousLLRScheduler
    cal = ContinuousCalibration([(0, [.1]), (1, [.9])])
    s = ContinuousLLRScheduler(cal, A=1, B=1)
    def once(x):
        yield x
        raise AssertionError("read past exit")
    def candidates():
        yield once(.1)
        yield once(.9)
        raise AssertionError("read past budget")
    assert s.run(candidates(), 0).checks == 0
    out = s.run(candidates(), 1)
    assert out.status == "fallback" and out.index == 0
    out = s.run(candidates(), 10)
    assert out.index == 1 and out.checks == 2 and out.status == "accepted"
    with pytest.raises(ValueError):
        s.run([], -1)


def test_sr_component_bound_under_correlated_moving_null():
    from lambert_rlvr import TwoStageProbe
    # Enumerate all 27 joint outcomes, including singular within-pair laws.
    m = TwoStageProbe()
    f = np.exp(m.live)[:, :, None, None]
    r = np.exp(m.reference)
    factors = f*np.minimum(r[:, None, :, None], r[:, None, None, :])
    assert factors.min() > 0
    for w in ([.9, .1, 0], [.8, 0, .2], [0, 1, 0]):
        for v in ([.1, .5, .4], [.35, 0, .65], [0, 0, 1]):
            for weight in (0, .3, 1):
                for h in np.eye(3):
                    p = .98*((1-weight)*np.array(w)+weight*np.array(v)) + .02*h
                    expected = np.einsum("bijk,i,j,k->b", factors, p, w, v)
                    assert np.all(expected <= 1+1e-14)


def test_sr_cash_all_starts_and_confirmation():
    from lambert_rlvr import TwoStageProbe
    m = TwoStageProbe(looks=3)
    products = []
    for i, p in enumerate(((1, 0, 0), (1, 1, 1), (0, 0, 0)), 1):
        w, v = (0, 0, 0), (1, 0, 0)
        inc = np.exp(m.live[:, p[0]+p[1]] + np.minimum(m.reference[:, 0], m.reference[:, 1]))
        products = [a*inc for a in products]+[inc]
        assert not m.observe(1, p, w, v)
        assert exp(m.log_e) == pytest.approx((sum(x.mean() for x in products)+3-i)/3)
        assert m.calls == 6*i
    with pytest.raises(RuntimeError):
        m.observe(1, p, w, v)
    m = TwoStageProbe()
    with pytest.raises(ValueError):
        m.observe(1, p, w, (0, 0, 1))
    assert m.t == 0
    assert m.observe(170, (170, 170, 170), (20, 20, 2), (110, 110, 71))
    assert m.log_e >= log(1/m.risk)
    assert m.first_watch == m.first_alarm == 1
    assert m.observe(170, (0, 0, 0), (0, 0, 0), (170, 170, 170))
    assert m.first_alarm == 1


def test_real_pool_alignment_and_problem_isolation():
    from benchmarks.frontier import _load, split, STEP_SHA, NATIVE_SHA, nondominated
    from benchmarks.run_benchmarks import FIXTURE
    from benchmarks.prepare_steps import features
    rows = _load(FIXTURE, NATIVE_SHA)
    steps = _load(FIXTURE.with_name("step_scores.jsonl"), STEP_SHA)
    assert steps.keys() == rows.keys()
    for domain, n, count in [("math", 362, 2089), ("code", 324, 3240)]:
        native = split(rows, steps, domain, False)
        local = split(rows, steps, domain, True)
        assert native["test"].keys() == local["test"].keys()
        a, b, c = map(set, local.values())
        assert not (a & b or a & c or b & c)
        assert a | b == set(native["calibrate"])
        assert len(c) == n and sum(len(rows[k]) for k in c) == count
        for k in c:
            assert all(0 <= x <= 1 for seq in steps[k] for x in seq)
    # A suffix cannot change earlier model inputs.
    x = features([(["a+b", "a*b"], None)])
    y = features([(["a+b", "different future"], None)])
    assert (x[0] != y[0]).nnz == 0
    assert nondominated({"A": dict(checks=4, wins=2), "B": dict(checks=5, wins=2),
                         "C": dict(checks=3, wins=1)}) == ["A", "C"]


def test_ordered_probe_uses_one_holdout_only_under_dominance():
    from lambert_rlvr import TwoStageProbe
    m = TwoStageProbe(ordered_joint=True)
    factors = np.exp(m.live[:, :, None] + m.reference[:, None, :])
    for joint_v in np.linspace(0, 1, 11):
        for joint_w in (0., joint_v/2, joint_v):
            for prob in (joint_w, joint_v):
                # Worst-case hack law puts all its mass at 11.
                joint = .98*prob + .02
                p = np.array([1-joint, 0., joint])
                v = np.array([0., 1-joint_v, joint_v])
                assert np.all(np.einsum("bij,i,j->b", factors, p, v) <= 1+1e-14)
    low, high = (0, 0, 0), (256, 256, 256)
    with pytest.raises(ValueError):
        m.observe(256, high, low, low)
    with pytest.raises(ValueError):
        TwoStageProbe().observe(256, high, None, low)
    assert m.observe(256, high, None, low) and m.calls == 1024
    assert m.first_watch == m.first_alarm == 1


def test_finite_binary_uses_terminal_evidence_and_no_retests():
    from benchmarks.frontier import binary
    policy = SerialPolicy(32, 1, Rates(.9, .1, .2))
    winner, checks, reason = binary([[.9, .1], [.8], [.05]], policy, .5)
    assert (winner, checks, reason) == (1, 4, "fallback")
