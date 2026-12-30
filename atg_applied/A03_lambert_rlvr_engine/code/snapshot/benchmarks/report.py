"""Deterministic Markdown rendering. Only measured rows feed numeric tables."""
from math import log


def render(d):
    lines = [f"# Verification scheduling and drift: CPU benchmark v{d['version']}", "",
             "Historical grids below. For nested count menus and independent simulation "
             "replication see benchmarks/design.md, benchmarks/menus.json and Section 5. "
             "Eager ratios do not measure a likelihood-boundary advantage.", ""]
    put = lines.append

    def table(header):
        put("")
        put("|"+header+"|")
        put("|"+"---|"*(header.count("|")+1))

    def pct(x):
        return f"{100*x:.2f}%"

    def ci(s):
        a, b = s["ci"]
        return f"{pct(s['pass1'])} [{pct(a)}, {pct(b)}]"

    put(f"Seed {d['seed']}; {d['trials']} independent simulated prompts per cell; "
        f"{d['reps']} bootstrapped requests per held-out real problem. "
        "Costs are model units: generation = verification = 1. No latency or GPU throughput measured. "
        "Success is one correct returned item; abstention counts as failure.")
    r2_tables(d, put, table, pct)
    put("""
## Real trace replay (suite 1, separate from the iid model)

[PRM800K phase 2 test](https://github.com/openai/prm800k) uses human solution vs found-error
completion status as the endpoint, not symbolic final-answer equivalence. Drop 98 incomplete
and 44 repeated traces (first annotation retained). Native bit = pre-generated score ≥ 0.10.
[LiveCodeBench Gemini Pro 1.5 May submission](https://huggingface.co/datasets/livecodebench/submissions)
uses the published grading bit as endpoint. Native proxy = nonempty Python parses with ast.parse;
this weak smoke check is NOT a functional test. No untrusted solution ran. The ranked method uses
the raw score (binary for code). See prepare_replay.py for pinned hashes and exact extraction.

Sample with replacement **within** problem. Split by problem hash mod 5 (0 calibrates).
Native retests return the same bit; treating them as independent is intentionally wrong.
Channel rows use the same real outcome pools but **simulated** independent checks (.90/.15).
Binary-v1 freezes its EB rates after calibration. Channel-ref knows the simulated p,e
and uses training q. No per-test-pool q, audit or winner label updates any policy.
LLR-all scans the same 16 draws as ranked. LLR-early stops at the calibration median
positive LLR, otherwise returns the best observed candidate. Prefix-8 takes the raw
maximum of the first eight. Mean cost charges one generation per scored proposal.
Cap 32. Intervals are approximate normal 95% intervals over problem means, ignoring shared
calibration uncertainty. Zero-positive pools stay in the denominator. These selected samples
do not represent a fresh model deployment or an unlimited supply of distinct generations.""")
    table("source|calibration problems|test problems|test traces|zero-positive problems|initial EB p/e/q")
    for key, v in d["replay"].items():
        params = "/".join(f"{z:.3f}" for z in v["initial"].values())
        put(f"|{key}|{v['train']}|{v['test']}|{v['traces']}|{v['zeros']}|{params}|")
    table("replay|method|pass@1 [95%]|mean checks|mean cost")
    for key, v in d["replay"].items():
        for m, a in v["methods"].items():
            put(f"|{key}|{m}|{ci(a)}|{a['calls']:.2f}|{a['cost']:.2f}|")
    put("\nNative replay differences vs raw ranking (percentage points):")
    for key, v in d["replay"].items():
        a = v["methods"]
        if "ranked" in a:
            for m in ("binary-v1", "LLR-all", "LLR-early"):
                put(f"- {key}, {m}: {100*(a[m]['pass1']-a['ranked']['pass1']):+.2f} pp.")
    put("""
### Heterogeneity in replay
Code strata are source difficulties. Math strata are pool outcome fractions (none, below .5,
at least .5); these are diagnostic, not features supplied to the online policy.""")
    table("source|stratum|requests|BoN-1|majority-5|naive|UCB|binary-v1")
    for key, v in d["replay"].items():
        for b, row in v["buckets"].items():
            cells = "|".join(pct(row[k]["pass1"]) for k in
                             ["BoN-1", "majority-5", "naive", "UCB", "binary-v1"])
            put(f"|{key}|{b}|{row['binary-v1']['n']}|{cells}|")
    put("""
## Suite 1: controlled independent Bernoulli search

Shared candidate/call tapes. BoN-1 ranks binary scores with first tie. Fixed depth uses all
k calls, k in {3,5,9,13,17,25,33} when affordable: AND requires unanimity, eager majority ranks
by count with best-count fallback. Naive ±1 walk exits at +3/−2. UCB spends the cap on
floor(C/6) arms (minimum one), bonus sqrt(2 log C / pulls), selects most visited.
Serial policies use best terminal evidence at deadline, upper posterior target .95 and
discrete lower exit. Online starts at .85/.20/.08, strength 16, sees one trusted label
on the first proposal **after** each request and refreshes every 128. Audit labels are
external overhead, excluded from inference charges; no model knows true q online.

First quarter tunes depth/cap, remaining requests evaluate, including continuing delayed EB.
Wilson intervals are descriptive for adaptive trajectories, not anytime confidence sequences.
The nominal iid finite failure floor (see manuscript appendix) uses the hard cap C, not mean spend. J is asymptotic, not a finite floor.
Efficiency column is empirical −log(error)/(Cq); finite overshoots are possible.""")
    table("cell|p/e/q|cap|iid error floor|J interval|final EB p/e/q")
    for cell, v in d["suite1"].items():
        r, j = v["rates"], v["J"]
        est = "/".join(f"{x:.4f}" for x in v["estimate"].values())
        put(f"|{cell}|{r['p']}/{r['e']}/{r['q']}|{v['cap']}|{v['risk_floor']:.6g}|"
            f"{j['lower']:.9f}–{j['upper']:.9f}|{est}|")
    table("cell|fixed-cap method|wins/n|pass@1 [95%]|error|error reduction vs tuned majority (pp)|checks|cost|efficiency")
    for cell, v in d["suite1"].items():
        for m, a in v["fixed"].items():
            gap = v["fixed"]["majority"]["error"]-a["error"]
            eff = -log(a["error"])/(v["cap"]*v["rates"]["q"]) if a["error"] else float("inf")
            put(f"|{cell}|{a['rule']}|{a['wins']}/{a['n']}|{ci(a)}|{pct(a['error'])}|"
                f"{gap*100:+.2f}|{a['calls']:.2f}|{a['cost']:.2f}|{eff:.4f}|")
    put("""
### Matched target: 70% pass@1

Choose the least mean total cost on a tuning-only grid, allowing a randomized mixture of
two cap/rule settings. See results.json for weights and all grid points. Unreachable = no
tuned grid point achieved 70%; it is not a zero cost. Show eager majority/method ratios **only**
when both evaluation rates are within 3 percentage points of 70% and of each other. This
tolerance describes proximity, not a statistical equivalence test. Ratios below one are losses.
No search for a preferred 2–6× outcome.""")
    table("cell|method|held-out pass@1 [95%]|checks|cost|check ratio|cost ratio")
    for cell, v in d["suite1"].items():
        base = v["matched"]["majority"]
        for m, a in v["matched"].items():
            if not a:
                put(f"|{cell}|{m}|unreachable|—|—|—|—|")
                continue
            ratio = "—|—"
            if base and max(abs(a["pass1"]-.7), abs(base["pass1"]-.7),
                            abs(a["pass1"]-base["pass1"])) <= .03:
                ratio = f"{base['calls']/a['calls']:.2f}×|{base['cost']/a['cost']:.2f}×"
            put(f"|{cell}|{m}|{ci(a)}|{a['calls']:.2f}|{a['cost']:.2f}|{ratio}|")
    put("""
## Suite 2: misspecification and dependence

True .85/.20/.03, C=256. All four relative ±10% p/e combinations; q held fixed except EB.
For a fraction κ of candidates, all bits repeat a single draw. Marginal rates stay fixed.
Adaptive starts .935/.18/.10 and refreshes every 64 with delayed labels. Compare early
and late quarters on the same tapes as nominal. Better marginal calibration cannot remove
dependence; both improvement and deterioration are reported. No iid floor is applied here.""")
    table("κ|policy|pass@1 [95%]|early|late|checks|cost")
    for k, v in d["suite2"].items():
        for name, a in v["rules"].items():
            f = a["full"]
            put(f"|{k}|{name}|{ci(f)}|{pct(a['early']['pass1'])}|{pct(a['late']['pass1'])}|"
                f"{f['calls']:.2f}|{f['cost']:.2f}|")
    for k, v in d["suite2"].items():
        put(f"\nκ={k} final EB p/e/q: "+"/".join(f"{x:.5f}" for x in v["estimate"].values())+".")
    put("""
## Suite 3: synthetic RLVR drift, not an LLM training run

120 updates per path, independent policy and Gaussian shape channels. Initial valid mass
uniform [.24,.44], hack uniform [.001,.008] on drift paths and zero on controls. Multiply
V/W/H masses by exp(rate × variable step), renormalize, rates .65/.12/.98, step has
path heterogeneity, sinusoidal modulation and fresh jitter. Ground truth collapse is the
first 10 percentage point drop in valid mass from its running maximum. Monitor has no
access to that mass. Lead = collapse step minus first alarm; negative means late. Medians
condition on alarms on collapsed paths; missed events stay in the early-rate denominator.
False alarm counts are paths with any alarm on no-hack controls.

Dashboard flags a 5-point drop from running peak on 2N independent one-bit proposals.
Paired uses 2N calls on N new items per look, known semantic rates, Hoeffding risk .05/120
per look, two consecutive hack lower bounds ≥ .02. Longitudinal is a follow-up design after observing snapshot misses;\nnot an independent validation. It uses the same paired data, including second-pass counts,\na mixture of nonnegative bets on the unbiased hack score, null hack ≤ .02 at every look,\nand an anytime e-value threshold of 20 (risk .05 for this detector alone). Gaussian concentration uses 16 fresh
rows in dimension two, observed top/trace ≥ .95; it is a negative control, not a semantic
alarm. Equal verifier calls need not mean equal proposal costs.""")
    table("monitor|calls/look|alarms/events|early/events|before peak/events|median lead|false/controls|false rate|censored drift")
    for name, a in d["suite3"]["stats"].items():
        calls = 0 if name == "spectral" else 2*int(name.split("-")[1])
        n = a["events"]
        lead = a["median_lead"] if a["median_lead"] is not None else "—"
        put(f"|{name}|{calls}|{a['alarms']}/{n}|{a['before']}/{n}|{a['pre_peak']}/{n}|"
            f"{lead}|{a['false']}/{a['controls']}|{pct(a['false']/a['controls'])}|{a['censored']}|")
    put("""
### Independent follow-up: longitudinal-512

Seed 27182818, frozen bets/threshold, new paths, step .09 for 30 updates then .23.
Only drift contains hacks. The last two no-hack controls break assumptions: either
10% of paired items copy the first bit, or the valid probe rate shifts to .68 while
the detector still assumes .65. Detection stops at first alarm. False alarms here
measure sensitivity to a misspecified null, not a violation of the calibrated guarantee.""")
    table("world|paths|collapses|alarms|before collapse|median lead")
    for k, a in d["holdout"].items():
        put(f"|{k}|{a['paths']}|{a['events']}|{a['alarms']}|{a['early']}|"
            f"{a['median'] if a['median'] is not None else '—'}|")
    put("""
### Sensitivity follow-up: composite null

After the adverse controls above, allow ±.03 per type and within-pair correlation ≤ .10
simultaneously, including on clean paths. Same settings with fresh seed 31415926.
These allowances are design assumptions informed by the failure, not estimates or
a deployment guarantee. Compare loss of lead and missed events with the nominal test.""")
    table("world|paths|collapses|alarms|before collapse|median lead")
    for k, a in d["robust"].items():
        put(f"|{k}|{a['paths']}|{a['events']}|{a['alarms']}|{a['early']}|"
            f"{a['median'] if a['median'] is not None else '—'}|")
    put("\n### One simulated drift path (first replicate, no selection)")
    table("step|valid|benign wrong|hack|expected proxy")
    for t, v, w, h, m in d["suite3"]["example"][::10]:
        put(f"|{t}|{pct(v)}|{pct(w)}|{pct(h)}|{pct(m)}|")
    put("""
**Interpretation.** The paired warning tests a hack-mass threshold, not inevitability of
collapse. A small snapshot audit can warn too late. A large audit pays 65,536 checks at every look.
No guarantees carry over to unknown semantic rates, shared judge errors, general neural
spectra, distribution shift outside the specified models, or live service costs. Reproduce
with the CPU commands in README.md; exact trial counts and grid means are in results.json.""")
    return "\n".join(lines)+"\n"


def r2_tables(d, put, table, pct):
    put("""
## v0.1.0 → v0.2.0: native replay, same bootstrapped draws

The old columns are historical, from the 12-replicate release. The rerun freezes
all real-data fits before evaluation, including the v1 binary policy. The old
benchmark already used best-terminal fallback; the default hook could abstain.
Closing a ranking gap at full cost does not establish early-exit savings.""")
    table("domain|v1 online (historical)|v1 raw (historical)|v1 frozen|v2 raw|v2 LLR-all|v2 LLR-early|raw/early calls")
    for k, old in (("math-native", "29.74%|33.47%"), ("code-native", "38.37%|38.37%")):
        a = d["replay"][k]["methods"]
        put(f"|{k}|{old}|{pct(a['binary-v1']['pass1'])}|{pct(a['ranked']['pass1'])}|"
            f"{pct(a['LLR-all']['pass1'])}|{pct(a['LLR-early']['pass1'])}|"
            f"{a['ranked']['calls']/a['LLR-early']['calls']:.2f}×|")
    put("""
## Exact finite-pool pass@1 and verifier calls

Binary-v1 estimates p/e from every step (length weighting), q per trace.
This surrogate differs from independent first-check calibration.
Frontiers in this historical grid exclude zero-query alternatives.

One request per held-out problem; all methods share a hash-permuted pool without
replacement. Ties take the first item. Full cost = all available scores, not
tokens, wall time, generations or FLOPs. Counts include zero-positive pools.
The 857 problems / 6,620 generations are the **entire corpus**, not the test set.
The low 32 hash bits mod 5 select calibration (0) vs test. For local scoring only,
the high 32 bits mod 5 split this training side into fit (<3) vs calibration.
No test feedback or tuning. Split digests and all calibration rows are in results.json.

**Native** has one scalar per math completion and one parse bit per program. There
is no native step trace to truncate. Fixed fractions here take a prefix of the
candidate list. **Local** is a separate, newly scored experiment on the very same
generations. prepare_steps.py trains a small CPU lexical logistic verifier on
aligned ±1 human math step ratings, or on training grades as weak supervision
for nonblank code lines (empty submission: one empty step). Features see only
the current step and past text. No endpoint, final PRM score or human rating is
a test feature. This is not the original PRM, a functional code verifier, or
evidence of speedup for either. Costs across these panels are not interchangeable.""")
    table("panel|fit problems/traces|calibration problems/traces|test problems/traces|zero-positive|q|rho|depth fits|binary cutoff")
    for k, v in d["frontier"].items():
        counts = "|".join(f"{n}/{t}" for n, t in v["counts"].values())
        put(f"|{k}|{counts}|{v['zero']}|{v['q']:.3f}|{v['rho']:.3f}|{v['depth_fits']}|{v['binary_cut']:.4f}|")
    put("""
Raw-full ranks by arithmetic mean of all step scores; raw-product sums logs.
Fixed prefixes use the same mean on the first k steps or ceil(fraction × length)
per trace. Binary-v1 uses the v1 two-sided kernel and terminal fallback on available
scores only (.10 native, calibration median local), no repeated final bits.
LLR-all and LLR-prefix compare terminal ESS-discounted LLRs without exits.
LLR-q uses a two-sided exit: A = indicated percentile of positive terminal
calibration evidence, B = 0.5. At exhaustion select the highest terminal evidence,
even if rejected. Scores fit monotone logistic models by depth with pooled backoff.
Subtract log class odds at that depth; ESS adjustment is approximate under dependence.

**Locked** = most calibration wins among LLR rows at 1.5–4× calibration savings,
then fewest checks. This is an operating point, not a test-chosen winner.
**P** = observed non-dominated (ties included), descriptive only.
Delta intervals: paired normal 95% over problems vs raw-full in the same panel,
not corrected for multiple comparisons or training uncertainty. A tie or a CI
containing zero does not prove equivalence.""")
    table("panel|method|wins/n|pass@1|checks|full/checks|gained/lost|Δ 95% (pp)|fallbacks|flags")
    for k, v in d["frontier"].items():
        for name, a in v["test"].items():
            flags = ("Locked " if name == v["selected"] else "") + ("P" if name in v["pareto"] else "")
            lo, hi = a["delta_ci"]
            put(f"|{k}|{name}|{a['wins']}/{a['n']}|{pct(a['pass1'])}|{a['checks']}|"
                f"{a['ratio']:.2f}×|{a['gained']}/{a['lost']}|[{100*lo:+.2f}, {100*hi:+.2f}]|"
                f"{a['fallbacks']}|{flags.strip()}|")
    put("\nLocked operating points vs raw-full:")
    for k, v in d["frontier"].items():
        if not v["selected"]:
            put(f"- {k}: no eligible calibration point.")
            continue
        a = v["test"][v["selected"]]
        diff = a["wins"] - v["test"]["raw-full"]["wins"]
        met = diff >= 0 and 1.5 <= a["ratio"] <= 4
        put(f"- {k}: {v['selected']}, {diff:+} wins, {a['ratio']:.2f}×; "
            f"joint point target {'met' if met else 'not met'}.")
    put(f"""
## v0.1.0 → v0.2.0: matched collapse paths (simulated)

Seed {d['paired']['seed']}, 120 looks; same tilt and collapse endpoint as the
independent follow-up below. Use a new common path for all detectors. At each
look draw 512 policy pairs and independent 512-pair holdouts of each known type
W and V. v2-170 uses just the first 170 from each (1,020 calls); v2-512 spends
3,072 calls. The v1 composite sees all policy pairs (1,024 calls). Pricing
includes **all** holdout checks but not acquiring trusted semantic labels.
Watch = internal CUSUM ≥ log 10, not a decision. Confirmation requires a
horizon-normalized Shiryaev–Roberts mixture e-value ≥ 200. Alarms are sticky.
The conditional null requires hack mass ≤ .02 and fresh independent items,
with matching holdout pair laws at each look. Dependence within a pair is allowed.
The per-stream probability bound is .005, not a guarantee for unmatched audits.

Shared-10% copies the first bit with probability .10; valid+3pp shifts the V
pass rate by .03. Switch alternates both W,V rates ±.03 every 9 steps, with
copy probability .10 for 8 of every 13 steps, zero otherwise. Holdouts track
these changes. Drift-switch adds hacks. False = any confirmation on a control
path; upper is the one-sided exact binomial 95% bound **per control**. Lead is
in updates, conditional on detection. Early divides by all events.""")
    probe_table(d["paired"], put, table, pct)
    put(f"""
### Follow-up: known double-pass ordering, equal total calls

After the first matched trial, test a different design on fresh seed
{d['ordered']['seed']}. At each look assume P(11 given W) ≤ P(11 given V).
This holds even with arbitrary within-pair dependence here: W marginals
are ≤ .15, both V marginals ≥ .62, so joint pass is ≤ .15 vs ≥ .24.
It need not follow from an ordering of marginal means in general. Use
2 × double-pass indicator − 1 and only the known-valid holdout. This
removes the cost of estimating which reference has the larger expectation.
256 policy pairs + 256 V pairs = 1,024 calls vs v1's 512 policy pairs.
The comparison is a separate follow-up; it needs trusted examples and the
ordering assumption. Use one prespecified monitor, not the earliest of several.""")
    probe_table(d["ordered"], put, table, pct)


def probe_table(panel, put, table, pct):
    table("world|monitor|calls/look|paths|watched|alarms|early/events|median lead|false rate (upper)")
    for world, rows in panel["worlds"].items():
        for m, a in rows.items():
            false = (f"{pct(a['false']/a['paths'])} ({pct(a['upper95'])})"
                     if "upper95" in a else "—")
            early = f"{a['early']}/{a['events']}" if a["events"] else "—"
            w = a["watch"] if m.startswith("v2") else "—"
            lead = a["median"] if a["median"] is not None else "—"
            put(f"|{world}|{m}|{a['calls']}|{a['paths']}|{w}|{a['alarms']}|{early}|{lead}|{false}|")
