"""Inspect a step table or validate the structure of a Project C trial ledger."""
import argparse
from fractions import Fraction
import json
import math
from numbers import Rational
from pathlib import Path
import numpy as np
from .schedules import he_jiang, hj_degree, inspect_table, count, real


def require(ok, message="invalid ledger"):
    if not ok:
        raise ValueError(message)


def nonnegative(x):
    require(real(x) >= 0, "negative metric")


def seed_id(n):
    require(not isinstance(n, (bool, np.bool_, np.timedelta64))
            and isinstance(n, (int, np.integer)) and n >= 0,
            "expected a nonnegative integer")
    return int(n)


def rate_key(x):
    v = real(x, positive=True)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, Rational):
        return Fraction(int(x.numerator), int(x.denominator))
    return v


def unique(values, check):
    require(isinstance(values, list) and values)
    out = [check(v) for v in values]
    require(len(out) == len(set(out)), "duplicate design value")
    return set(out)


def _guard_trace(r, accepted, retained, extra, prefix, width):
    """Constrain first hits and return the minimum fixed-base suffix.

    The saved HJ unit and its retry have the same point, charge and
    deterministic guard score. Only a sampled retry draws a new gradient.
    'extra' counts later trial queries, excluding accepted retries.
    """
    e, hit = r["epochs"], r["hit"]
    refused = r["rejections"]-accepted
    moves = retained+accepted
    traced = r["task"] in ("factor", "rosen")
    # Bases and retry scores are mandatory here. A successful retry
    # cannot follow a scored, value-rejected copy of the same unit:
    # allow failures, unscored invalid endpoints and later trial steps.
    skipped = 2*e+r["retries"]-r["failed_tests"]-r["value_calls"]
    require(accepted <= r["failed_tests"]+skipped+extra,
            "accepted value-rejected unit")
    qualifies = traced and real(r["loss"]) <= .1*real(r["initial"], positive=True)
    if not extra:
        # With one trial query per attempt a refusal fixes every later
        # decision, including after a failed (noisy) cross test. A last
        # omission belongs to this suffix even if its score is unknown.
        # Only the single distinct refused point could exceed the
        # initial loss. If that point is itself the hit it cannot do so.
        if traced and (not refused or hit == 2+moves+accepted):
            require(r["peak"] == 1., "impossible peak in forced repeated tail")
        if hit is not None:
            if qualifies:
                # i earlier retained trials and j earlier accepted retries
                # consume i+2j calls. The hit must start another move.
                prior = hit-2
                least = max(0, (prior-retained+1)//2, prior-moves+1)
                possible = least <= min(accepted, prior//2)
            else:
                possible = refused and hit == 2+moves+accepted
            require(possible, "first hit in a forced repeated tail or retained unit")
        return refused

    if retained:
        # A later multi-step trial could pass even after a unit refusal.
        return 0

    # All trials rejected: accepted retries must come first. Once the
    # saved unit fails its guard no later retry from this base can pass.
    # Locate calls without assuming a particular distribution of clips.
    if hit is not None:
        def bounds(j):
            # Lower/upper number of later trial queries in attempts [0,j).
            before, after = min(j, prefix), max(0, prefix-j)
            lo = max(0, r["clips"]-after, extra-after*(width-1))
            hi = min(extra, before*(width-1), extra-max(0, r["clips"]-before))
            return lo, hi

        def contains(start, stop, interval):
            # Both ends are monotone in the attempt index. Find the
            # first interval ending at/after hit, even for huge counts.
            lo, hi = start, stop
            while lo < hi:
                mid = (lo+hi)//2
                if interval(mid)[1] < hit:
                    lo = mid+1
                else:
                    hi = mid
            return lo < stop and interval(lo)[0] <= hit

        def unit(i):
            first = 2+2*i
            lo, hi = bounds(i)
            return first+lo, first+hi

        def later(i):
            first = 2+i+min(i, accepted)
            return first+bounds(i)[0]+1, first+bounds(i+1)[1]

        def possible():
            # Successful retries retain the first trial point. Only
            # the first unit at the final base is new. Later trial
            # calls may be discarded before that base is established.
            if qualifies:
                return (contains(0, accepted, unit) or
                        contains(0, min(prefix, accepted-1), later))
            return (contains(accepted, accepted+int(bool(refused)), unit) or
                    contains(0, prefix, later))

        require(possible(), "first hit in a forced repeated tail or retained retry")
    return refused


def _hj_completed(r, spectral, halvings, width, omitted, budget):
    """Joint work and trace constraints at budget or tolerance."""
    e, single, clips = r["epochs"], r["single"], r["clips"]
    rejected, failed = r["rejections"], r["failed_tests"]
    retained = e-rejected
    surplus = r["gradients"]-1-e
    plain = r["policy"] == "plain"
    hit, ratio = r["hit"], r["ratio"]
    tolerance = r["status"] == "tolerance"
    # A restoration cannot establish tolerance. A separate refreshed
    # entry can stop only while another gradient call remains.
    entry = int(tolerance and r["gradients"] < budget and spectral)
    traced = r["task"] in ("factor", "rosen")
    qualifies = traced and real(r["loss"]) <= .1*real(r["initial"], positive=True)
    guarded_trace = not plain and traced

    # Every extra query is a later trial step or an accepted retry.
    # After K failures the first unit charge exhausts the cap; only the
    # first e-failed+K attempts can possibly use a second trial step.
    prefix = min(e, e-failed+halvings)
    slots = min(e-single, prefix)
    least = max(0, surplus-slots*(width-1), int(ratio != 1.)-retained)
    most = min(r["retries"], surplus-clips)
    unit = surplus == 0 or single == e
    if unit:
        least = max(least, surplus)

    # Repeating the saved sample fixes the unit point and its value,
    # not a freshly drawn endpoint gradient in S + 2C. Only deterministic
    # failures repeat. Independently, if every available slot clipped,
    # attempt prefix MUST be the Kth failure: all other nonfailures
    # preceded it, since after K no further clips are possible.
    deterministic = r["task"] != "mini" and not r["sigma"]
    saturated = failed >= halvings and clips == prefix
    # At most surplus failures could have used a second query.
    # A deterministic failed unit repeats forever as beta decreases.
    unit_failure = deterministic and failed > min(surplus, halvings, e-single)
    forced_tail = not retained or saturated or unit_failure
    # Both historical and cached guards require strict progress for
    # every retained update of the traced objective. Intersect the move
    # count with the *loss*, not its rounded ratio or a held-out score.
    if guarded_trace:
        if r["loss"] == r["initial"]:
            require(not retained, "retained a trial without strict guarded progress")
            most = min(most, 0)
        else:
            least = max(least, 1-retained)
        if not surplus and not rejected:
            require(r["peak"] == 1. and (hit is None or qualifies),
                    "all observations retained by guard")
    # Terminal work does not depend on how often the chart was
    # factored. A restored base already failed its entry test. With
    # no retained trials, a refused retry fixes all later retries.
    if tolerance:
        if plain:
            require(not forced_tail, "failed suffix cannot establish tolerance")
        elif not retained:
            least = max(least, e)
    cached_guard = False
    if spectral:
        solves = r["solves"]
        require(1 <= solves <= e+entry, "invalid HJ chart count")
        if not plain:
            least = max(least, 1-omitted-retained)
        if solves < e:  # Legacy factors every attempt (+ possible entry).
            if plain:
                if tolerance:
                    require(retained <= solves <= retained+entry,
                            "restored attempts cannot establish tolerance")
                else:
                    require(retained+int(forced_tail) <= solves <= retained+1,
                            "inconsistent retained HJ charts")
            else:
                cached_guard = True
                pinned = solves-retained-omitted
                least, most = max(least, pinned-entry), min(most, pinned)
    require(least <= most, "impossible accepted retry count")

    # A refused deterministic retry cannot pass later at the same
    # sample. With no retained trials accepted retries form a prefix.
    # In a unit guard history, even with noisy failures, a nonfailed
    # value rejection fixes a terminal run of refused unit points.
    suffix = 0
    # Historical retries can round differently. With no failed tests
    # and no sampled retries, the unit trace depends only on trials.
    forced_units = not plain and not failed and not surplus
    if (cached_guard or forced_units) and least == most:
        suffix = _guard_trace(r, most, retained, surplus-most, prefix, width)
        require(not tolerance or not suffix, "restored tail cannot establish tolerance")
    elif not retained:
        suffix = e-most
    elif plain:
        if saturated:
            suffix = e-prefix+1
        elif deterministic:
            suffix = max(0, rejected-min(surplus, halvings, e-single))
    elif unit:
        suffix = max(0, rejected-failed-most)
    if not retained and not most:
        require(ratio == 1., "all attempts restored the start")

    # The suffix has one degree/gate category. If nonsingle, it must
    # fit *together* with the clips outside it, not just independently.
    # At most max(0, prefix-(e-suffix)) clipped positions can overlap it.
    gated = r["gated"]
    outside = max(0, clips-max(0, prefix-(e-suffix)))
    require(max(gated, single-gated) >= suffix or e-single >= suffix+outside,
            "restored degree or gate changed")

    latest = r["gradients"]
    if unit and (not plain or deterministic or not retained):
        # Each successful retry uses two calls; even if historical trial
        # and retry rounded differently the final retained point is known.
        last_move = 1+retained+2*most
        latest = last_move + int(rejected > most and not qualifies)
        if not retained and not most:
            require(hit != 2 or r["peak"] == 1., "sole trial contradicts peak")
        if not retained or not failed or plain:
            require(hit != last_move or qualifies, "hit contradicts retained point")
    elif not retained:
        # Account for the next new base after the final retry. If the
        # last multi-step trial already starts there its first call repeats.
        latest = 1+surplus+max(prefix, most+1)
        if qualifies:
            latest = min(latest, 1+surplus+most)
        if not most and deterministic:
            # Every single-call attempt repeats call 2 deterministically and
            # cannot precede a multi-call attempt; at most min(surplus, prefix)
            # attempts can take two or more calls.
            latest = min(latest, 1+surplus+min(surplus, prefix))
        if not most and clips == surplus:
            # Every multi-step attempt has exactly two calls. At a fixed
            # base a unit exhausts every later (nonincreasing) cap, so
            # these attempts come first. Their first trials are identical,
            # and every attempt after the clipped prefix repeats call 2.
            latest = min(latest, 1+2*clips)
            if hit is not None:
                require(hit == 2 or hit % 2, "duplicate first trial in a forced repeated tail")
    elif plain and saturated:
        # The final clipped failure already queried the repeated unit
        # point. A qualifying retained base was observed even earlier:
        # the discarded clip used at least two calls after that base.
        latest = 1+surplus+prefix
        if qualifies:
            latest -= 2
    elif plain and deterministic:
        latest = 1+surplus+prefix+1
    require(hit is None or hit <= latest, "first hit in a forced repeated tail")
    if omitted and qualifies:
        require(hit is not None and hit < r["gradients"],
                "restored loss was already observed before the last query")


def _unfinished(r, updates, capacity, halvings):
    """Check an unfinished refreshed spectral attempt on the caching harness.

    The last chart has been entered, but that attempt did not finish.
    Every restoration therefore has a successor; no chart follows the
    partial attempt. The driver guards HJ only, whose retry is the same
    already-certified first unit, so a refusal here is a trial proposal.
    """
    completed = r["epochs"]-1
    # One initial chart and one per completed move, never per restoration.
    accepted = r["solves"]-(r["epochs"]-r["rejections"])
    require(0 <= accepted <= r["retries"], "impossible unfinished chart count")
    trial = updates-accepted
    require(completed+r["clips"] <= trial < capacity, "invalid partial trial work")
    if completed and r["solves"] == 1:
        # Every completed attempt restored the same certified HJ unit.
        # Halving changes the cap, not the first proposal. Only a later
        # coefficient can now fail, after at least one new observation.
        # Every earlier failure must have reached at least step two:
        # a failure after just the unit proves exhaustion. Its charge
        # is fixed at this base, and the cap can only shrink. Clips and
        # failures may coincide. No fresh endpoint cross can undo this.
        failed = r["failed_tests"]
        require(not r["single"] and failed < halvings and
                trial >= completed+max(failed, r["clips"])+1,
                "restored first proposal already certified or exhausted")


def accounting(r, budget):
    """Necessary relations for the benchmark harness, not a trajectory replay."""
    method, status, policy = r["method"], r["status"], r["policy"]
    hj = method in ("HeJiangGD", "IdentityHJRelative", "FrozenHJAbsolute", "EpochSpectralHJ")
    na = method in ("NACCGD", "EpochSpectralNACC")
    spectral = method in ("FrozenHJAbsolute", "EpochSpectralHJ", "EpochSpectralNACC")
    raw = method == "NaivePolarVarStep"
    muon = method == "PolarMuon"
    gd = method in ("EuclideanGD", "GD")
    require(hj or na or gd or raw or muon or method == "AdamW", "unknown method")
    n, e, s, solves = (r[k] for k in ("gradients", "epochs", "single", "solves"))
    rejected, failed, retries = (r[k] for k in ("rejections", "failed_tests", "retries"))
    values = r["value_calls"]
    unresolved = status == "numerical_unresolved"
    require(unresolved or status in ("budget", "tolerance", "radius", "nonfinite", "stalled"))
    if unresolved:
        # Every refusal leaves an unfinished, unrejected attempt. Only
        # refreshed methods must have entered a chart before proposing.
        require(n < budget and rejected < e and (not spectral or solves > 0),
                "invalid numerical refusal")
    require(status != "budget" or n == budget)
    early = unresolved or status in ("radius", "stalled", "nonfinite")
    require(status not in ("radius", "stalled") or n < budget)
    missed = unresolved or status in ("radius", "stalled")
    require(not r["gated"] or (policy == "gate" and r["sigma"] > 0), "unexpected gate")
    if r["task"] in ("full", "mini"):
        require(r["hit"] is None and r["peak"] == 1, "digits have no loss trace")
    else:
        require(r["hit"] is None or r["hit"] >= 2, "initial loss cannot be a hit")
        require(n > 1 or r["peak"] == 1, "only the initial loss was observed")
        require(not (n == 2 and r["hit"] == 2) or r["peak"] == 1,
                "two-call hit contradicts peak")
    require(r["peak"] <= 1e100, "uncapped peak")
    if method in ("HeJiangGD", "FrozenHJAbsolute"):
        # Degree is fixed by the harness. A one-update epoch is not m=1.
        smooth = {"factor":5., "rosen":400., "full":3., "mini":3.}[r["task"]]
        degree = min(8, hj_degree(smooth/real(r["rate"],positive=True), 1e-7, 1e-9))
        require(s == (e if degree == 1 else 0), "impossible absolute HJ degree")
    require(not r["clips"] or ((hj or na) and r["clips"] <= e-s), "impossible clips")
    require(not failed or hj, "unexpected HJ tests")
    if hj:
        # A <= 49; B/G² <= 49 beta/2 times (3/4)² for relative HJ
        # or 1 for absolute HJ. Once this is < 1 the unclippable unit
        # step exhausts B. Each failing attempt halves beta permanently.
        halvings = 4 if method in ("IdentityHJRelative", "EpochSpectralHJ") else 5
        require(r["clips"] <= e-failed+halvings, "too many clips after HJ halvings")
    no_retry = 0
    if policy == "plain":
        require(not values and not retries and rejected == failed, "unexpected guard work")
        require(not (status == "tolerance" and e and rejected == e),
                "restored attempts cannot establish tolerance")
    else:
        no_retry = rejected-retries
        require(method == "EpochSpectralHJ" and failed <= rejected)
        require(0 <= no_retry <= int(n == budget and status != "tolerance"),
                "only a last rejection at budget may omit a retry")
        # Every attempt scores the base. Nonrejected trials and completed
        # nonfailed clips score their endpoints. HJ retries repeat the first
        # unit proposal: only a terminal invalid proposal can skip its score.
        # Even a value-rejected single needs its endpoint score. An invalid
        # unit proposal cannot be rescued by the identical unit retry.
        scored_singles = max(0, s-int(early))
        # An omitted retry pins its rejection to the last paid call.
        # No later invalid proposal can intervene at budget. Unless a
        # failed cross can explain it, that trial also scored. Singles
        # and clips may be the very same endpoints, so take the max.
        mandatory = e-rejected-int(unresolved)+max(0, no_retry-failed)
        endpoints = max(mandatory, scored_singles+r["clips"]-failed)
        retry_scores = max(0, retries-int(early and not unresolved))
        extra_base = int(status == "nonfinite" and n < budget)
        require(e+endpoints+retry_scores <= values <= 2*e-failed+retries+extra_base-int(unresolved),
                "impossible value calls")
        require(not missed or unresolved or rejected > 0, "unguarded operational exit")
    if method == "AdamW":
        require(not e and not solves and status in ("budget", "radius", "nonfinite"),
                "AdamW has no epoch history")
        return

    # n includes the initial gradient. Only a terminal operational failure
    # can add an attempt without a gradient; accepted retries also cost calls.
    updates = n-1
    # Neither HJ nor m=4,8 NACC can clip the first update. A terminal
    # invalid proposal may add an attempt, never a clip or failed HJ test.
    extra = int(early and n < budget)
    require(e+r["clips"] <= updates+extra and max(failed, r["clips"]) <= updates,
            "too few updates for attempts and clips")
    require(not missed or (e > 0 and max(failed, r["clips"]) < e),
            "missing terminal attempt")
    if status == "tolerance" and e and rejected == e:
        require(updates >= e+r["clips"]+1, "no call for an accepted retry")
    width = 8 if na else len(he_jiang(8))
    if method in ("HeJiangGD", "FrozenHJAbsolute"):
        width = len(he_jiang(degree))
    capacity = s+(e-s)*width
    require(updates+int(missed) <= capacity+retries, "too few attempts")
    if unresolved and spectral:
        _unfinished(r, updates, capacity, halvings if hj else 0)
    if na:
        # Reaching step m without contraction makes its full charge > 2D
        # (>= 2D suffices). Thus every sampled eighth step requires a clip.
        require(updates <= s+7*(e-s)+r["clips"], "missing final NACC clips")
    if gd or muon or raw:
        # A missed proposal has already used its step (and polar SVD)
        # but has not queried a gradient. Nonfinite can also follow a query.
        lo = updates + int(missed)
        hi = updates + int(early and n < budget)
        if raw:
            require(not s and lo <= solves <= hi and e == (solves+width-1)//width,
                    "invalid raw schedule work")
        else:
            require(lo <= e <= hi and s == e, "invalid single-step work")
            if muon:
                # Zero buffers skip the SVD, never first or consecutively.
                # A numerical refusal also requires a nonzero last buffer.
                require((e+1+int(unresolved))//2 <= solves <= e, "invalid momentum work")
    if hj and spectral and status in ("radius", "stalled"):
        # The last attempt entered its chart but did not retain a
        # move. All completed restorations have a successor. A guarded
        # terminal attempt rejected its trial and refused its retry.
        guarded = int(policy != "plain")
        base = e-rejected+guarded
        accepted_max = min(retries-guarded, updates-(e-1)-r["clips"])
        require(accepted_max >= 0 and (solves == e or base <= solves <= base+accepted_max),
                "invalid terminal HJ chart count")
        return
    if hj and e and status in ("budget", "tolerance"):
        _hj_completed(r, spectral, halvings, width, no_retry, budget)
        if spectral:
            return
    if spectral:
        # Legacy ledgers factor on every attempt; a restored base can now
        # reuse one chart. A refreshed entry may itself terminate the run.
        extra = int((status in ("tolerance", "nonfinite") and n < budget) or not e)
        # Every retained move before another attempt needs a new chart.
        # An omitted retry pins the last attempt to a restoration. Excess
        # gradient calls also imply accepted retries, even at equal loss.
        moves = e-rejected + max(0, updates-capacity)
        if not early and r["ratio"] != 1.:
            moves = max(moves, 1)
        minimum = max(int(bool(e) or status == "budget"), moves+no_retry)
        require(minimum <= solves <= e+extra, "invalid chart work")
    elif not (raw or muon):
        require(not solves, "unexpected factorization")


def audit(b):
    require(isinstance(b,dict) and isinstance(b["rows"],list) and b["rows"])
    budget = count(b["budget"])
    val = unique(b["validation"],seed_id)
    test = unique(b["evaluation"],seed_id)
    require(not val & test, "overlapping streams")
    grid = unique(b["grid"],rate_key)
    groups = {}
    failures = 0
    for r in b["rows"]:
        require(isinstance(r,dict))
        stage = r["stage"]
        require(stage in ("val","test"), "bad stage")
        seed = seed_id(r["seed"])
        rate = rate_key(r["rate"])
        require(seed in (val if stage=="val" else test) and rate in grid)
        require(r["task"] in ("factor","rosen","full","mini"))
        require(isinstance(r["method"],str) and r["method"].strip())
        require(r["policy"] in ("plain","guard","gate"))
        for k in ("ms","sigma","peak"):
            nonnegative(r[k])
        require(r["peak"] >= 1)
        key = (r["task"],count(r["k"]),r["method"],r["sigma"],r["policy"])
        seen = groups.setdefault(key, set())
        identity = (stage,seed,rate if stage=="val" else None)
        require(identity not in seen, "duplicate trial")
        seen.add(identity)
        for k in ("gradients","epochs","single","gated","retries","solves","value_calls",
                  "clips","short_clips","failed_tests","rejections"):
            require(type(r[k]) is int and r[k]>=0, "bad count: "+k)
        n = count(r["gradients"])
        require(n<=budget and (r["hit"] is None or count(r["hit"])<=n))
        require(r["short_clips"]<=r["clips"]<=r["epochs"]<=n)
        require(r["gated"]<=r["single"]<=r["epochs"])
        require(r["retries"]<=r["rejections"]<=r["epochs"] and r["failed_tests"]<=r["epochs"])
        accounting(r, budget)
        initial = real(r["initial"],positive=True)
        if r["status"] not in ("budget","tolerance"):
            require(r["ratio"] is r["loss"] is r["accuracy"] is None)
            failures += 1
        else:
            nonnegative(r["ratio"])
            nonnegative(r["loss"])
            require(math.isclose(r["loss"]/initial,r["ratio"],rel_tol=1e-12))
            if r["task"] in ("full","mini"):
                require(0<=real(r["accuracy"])<=1)
            else:
                require(r["accuracy"] is None)
                # These matrix arms report the same objective that the
                # guard scores. Digits report held-out, not training loss.
                if r["policy"] != "plain":
                    require(r["loss"] <= initial and r["ratio"] <= 1.,
                            "guarded retained loss increased")
                require(r["loss"] > .1*initial or r["hit"] is not None, "missing loss hit")
                # Guarded rejections at the final gradient cannot
                # retry. A retry itself samples only on acceptance.
                discarded = (r["status"] == "budget" and r["rejections"] > r["retries"])
                if r["hit"] == n and not discarded:
                    require(r["loss"] <= .1*initial,
                            "last hit contradicts retained endpoint")
                require(min(r["ratio"], 1e100) <= r["peak"]*(1+1e-12), "peak below endpoint")
                if n == 2 and not r["rejections"]:
                    if r["loss"] <= initial:
                        require(r["peak"] == 1., "two-call retained endpoint contradicts peak")
                    else:
                        require(math.isclose(r["peak"], min(r["ratio"], 1e100), rel_tol=1e-12),
                                "two-call retained endpoint contradicts peak")
    expected = {("val",s,a) for s in val for a in grid} | {("test",s,None) for s in test}
    require(all(seen==expected for seen in groups.values()), "incomplete trial group")
    return dict(rows=len(b["rows"]),budget=budget,failures=failures,groups=len(groups))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="varstep-geo-opt")
    sub = parser.add_subparsers(dest="cmd",required=True)
    s = sub.add_parser("schedule")
    s.add_argument("family",choices=("hj","nacc"))
    s.add_argument("degree",type=int)
    a = sub.add_parser("audit",help="schema, work and coverage within supplied groups; not full design or tuning")
    a.add_argument("path",type=Path)
    opt = parser.parse_args(argv)
    try:
        if opt.cmd == "schedule":
            output = inspect_table(opt.degree,opt.family)
        else:
            output = audit(json.loads(opt.path.read_text(),parse_constant=reject_constant))
        print(json.dumps(output,indent=2,allow_nan=False))
    except (ValueError,TypeError,KeyError,OverflowError,OSError) as exc:
        parser.error(str(exc))


def reject_constant(token):
    raise ValueError("nonfinite JSON value: "+token)


if __name__=="__main__":
    main()
