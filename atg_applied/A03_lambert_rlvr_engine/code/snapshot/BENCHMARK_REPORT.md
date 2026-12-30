# Verification scheduling and drift: CPU benchmark v0.3.0

Historical grids below. For nested count menus and independent simulation replication see benchmarks/design.md, benchmarks/menus.json and Section 5. Eager ratios do not measure a likelihood-boundary advantage.

Seed 18092026; 2048 independent simulated prompts per cell; 12 bootstrapped requests per held-out real problem. Costs are model units: generation = verification = 1. No latency or GPU throughput measured. Success is one correct returned item; abstention counts as failure.

## v0.1.0 → v0.2.0: native replay, same bootstrapped draws

The old columns are historical, from the 12-replicate release. The rerun freezes
all real-data fits before evaluation, including the v1 binary policy. The old
benchmark already used best-terminal fallback; the default hook could abstain.
Closing a ranking gap at full cost does not establish early-exit savings.

|domain|v1 online (historical)|v1 raw (historical)|v1 frozen|v2 raw|v2 LLR-all|v2 LLR-early|raw/early calls|
|---|---|---|---|---|---|---|---|
|math-native|29.74%|33.47%|29.74%|33.47%|33.47%|32.48%|1.40×|
|code-native|38.37%|38.37%|38.37%|38.37%|38.37%|38.37%|14.63×|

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
evidence of speedup for either. Costs across these panels are not interchangeable.

|panel|fit problems/traces|calibration problems/traces|test problems/traces|zero-positive|q|rho|depth fits|binary cutoff|
|---|---|---|---|---|---|---|---|---|
|math-native|0/0|95/531|362/2089|147|0.194|0.000|1|0.1000|
|code-native|0/0|76/760|324/3240|179|0.403|0.000|1|0.1000|
|math-local|64/360|31/171|362/2089|147|0.181|0.286|14|0.8535|
|code-local|42/420|34/340|324/3240|179|0.338|0.678|20|0.4518|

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
containing zero does not prove equivalence.

|panel|method|wins/n|pass@1|checks|full/checks|gained/lost|Δ 95% (pp)|fallbacks|flags|
|---|---|---|---|---|---|---|---|---|---|
|math-native|raw-full|123/362|33.98%|2089|1.00×|0/0|[+0.00, +0.00]|0||
|math-native|binary-v1|111/362|30.66%|2089|1.00×|19/31|[-7.13, +0.50]|362||
|math-native|fixed-25%|109/362|30.11%|710|2.94×|22/36|[-7.98, +0.24]|0|P|
|math-native|LLR-prefix-25%|109/362|30.11%|710|2.94×|22/36|[-7.98, +0.24]|362|P|
|math-native|fixed-50%|112/362|30.94%|1072|1.95×|10/21|[-6.04, -0.04]|0|P|
|math-native|LLR-prefix-50%|112/362|30.94%|1072|1.95×|10/21|[-6.04, -0.04]|362|P|
|math-native|fixed-67%|115/362|31.77%|1431|1.46×|6/14|[-4.62, +0.20]|0||
|math-native|LLR-prefix-67%|115/362|31.77%|1431|1.46×|6/14|[-4.62, +0.20]|362||
|math-native|LLR-all|123/362|33.98%|2089|1.00×|0/0|[+0.00, +0.00]|362||
|math-native|LLR-q25|118/362|32.60%|1426|1.46×|6/11|[-3.61, +0.85]|182|Locked P|
|math-native|LLR-q50|121/362|33.43%|1616|1.29×|3/5|[-2.08, +0.98]|228|P|
|math-native|LLR-q75|122/362|33.70%|1842|1.13×|1/2|[-1.21, +0.66]|286|P|
|math-native|LLR-q90|123/362|33.98%|1977|1.06×|1/1|[-0.77, +0.77]|325|P|
|code-native|raw-full|122/324|37.65%|3240|1.00×|0/0|[+0.00, +0.00]|0||
|code-native|binary-v1|122/324|37.65%|3240|1.00×|0/0|[+0.00, +0.00]|324||
|code-native|fixed-25%|122/324|37.65%|972|3.33×|0/0|[+0.00, +0.00]|0||
|code-native|LLR-prefix-25%|122/324|37.65%|972|3.33×|0/0|[+0.00, +0.00]|324|Locked|
|code-native|fixed-50%|122/324|37.65%|1620|2.00×|0/0|[+0.00, +0.00]|0||
|code-native|LLR-prefix-50%|122/324|37.65%|1620|2.00×|0/0|[+0.00, +0.00]|324||
|code-native|fixed-67%|122/324|37.65%|2268|1.43×|0/0|[+0.00, +0.00]|0||
|code-native|LLR-prefix-67%|122/324|37.65%|2268|1.43×|0/0|[+0.00, +0.00]|324||
|code-native|LLR-all|122/324|37.65%|3240|1.00×|0/0|[+0.00, +0.00]|324||
|code-native|LLR-q25|122/324|37.65%|342|9.47×|0/0|[+0.00, +0.00]|2|P|
|code-native|LLR-q50|122/324|37.65%|342|9.47×|0/0|[+0.00, +0.00]|2|P|
|code-native|LLR-q75|122/324|37.65%|342|9.47×|0/0|[+0.00, +0.00]|2|P|
|code-native|LLR-q90|122/324|37.65%|342|9.47×|0/0|[+0.00, +0.00]|2|P|
|math-local|raw-full|87/362|24.03%|26581|1.00×|0/0|[+0.00, +0.00]|0||
|math-local|binary-v1|97/362|26.80%|17854|1.49×|41/31|[-1.83, +7.35]|360|P|
|math-local|raw-product|86/362|23.76%|26581|1.00×|20/21|[-3.75, +3.20]|0||
|math-local|prefix-1|92/362|25.41%|2089|12.72×|44/39|[-3.56, +6.32]|0|P|
|math-local|prefix-2|94/362|25.97%|4178|6.36×|44/37|[-2.94, +6.81]|0|P|
|math-local|prefix-4|90/362|24.86%|8313|3.20×|34/31|[-3.54, +5.20]|0||
|math-local|fixed-25%|96/362|26.52%|7444|3.57×|33/24|[-1.60, +6.57]|0|P|
|math-local|LLR-prefix-25%|93/362|25.69%|7444|3.57×|38/32|[-2.88, +6.19]|362|Locked|
|math-local|fixed-50%|91/362|25.14%|13811|1.92×|24/20|[-2.49, +4.70]|0||
|math-local|LLR-prefix-50%|94/362|25.97%|13811|1.92×|35/28|[-2.37, +6.23]|362||
|math-local|fixed-67%|85/362|23.48%|18410|1.44×|15/17|[-3.62, +2.51]|0||
|math-local|LLR-prefix-67%|87/362|24.03%|18410|1.44×|30/30|[-4.20, +4.20]|362||
|math-local|LLR-all|92/362|25.41%|26581|1.00×|25/20|[-2.25, +5.02]|362||
|math-local|LLR-q25|88/362|24.31%|1970|13.49×|43/42|[-4.72, +5.27]|18|P|
|math-local|LLR-q50|93/362|25.69%|4885|5.44×|39/33|[-2.94, +6.25]|54||
|math-local|LLR-q75|91/362|25.14%|9138|2.91×|37/33|[-3.43, +5.64]|127||
|math-local|LLR-q90|90/362|24.86%|14128|1.88×|32/29|[-3.41, +5.06]|219||
|code-local|raw-full|122/324|37.65%|45358|1.00×|0/0|[+0.00, +0.00]|0||
|code-local|binary-v1|118/324|36.42%|6978|6.50×|10/14|[-4.20, +1.73]|185||
|code-local|raw-product|119/324|36.73%|45358|1.00×|3/6|[-2.74, +0.89]|0||
|code-local|prefix-1|122/324|37.65%|3240|14.00×|12/12|[-2.97, +2.97]|0|P|
|code-local|prefix-2|122/324|37.65%|6459|7.02×|11/11|[-2.84, +2.84]|0||
|code-local|prefix-4|122/324|37.65%|12821|3.54×|9/9|[-2.57, +2.57]|0||
|code-local|fixed-25%|118/324|36.42%|12590|3.60×|8/12|[-3.94, +1.47]|0||
|code-local|LLR-prefix-25%|116/324|35.80%|12590|3.60×|8/14|[-4.69, +0.98]|324|Locked|
|code-local|fixed-50%|119/324|36.73%|23520|1.93×|5/8|[-3.11, +1.26]|0||
|code-local|LLR-prefix-50%|120/324|37.04%|23520|1.93×|6/8|[-2.88, +1.65]|324||
|code-local|fixed-67%|125/324|38.58%|31323|1.45×|5/2|[-0.67, +2.53]|0|P|
|code-local|LLR-prefix-67%|118/324|36.42%|31323|1.45×|6/10|[-3.65, +1.19]|324||
|code-local|LLR-all|120/324|37.04%|45358|1.00×|5/7|[-2.72, +1.48]|324||
|code-local|LLR-q25|122/324|37.65%|14266|3.18×|10/10|[-2.71, +2.71]|219||
|code-local|LLR-q50|121/324|37.35%|15929|2.85×|10/11|[-3.08, +2.47]|232||
|code-local|LLR-q75|120/324|37.04%|18919|2.40×|8/10|[-3.19, +1.95]|258||
|code-local|LLR-q90|121/324|37.35%|21235|2.14×|10/11|[-3.08, +2.47]|280||

Locked operating points vs raw-full:
- math-native: LLR-q25, -5 wins, 1.46×; joint point target not met.
- code-native: LLR-prefix-25%, +0 wins, 3.33×; joint point target met.
- math-local: LLR-prefix-25%, +6 wins, 3.57×; joint point target met.
- code-local: LLR-prefix-25%, -6 wins, 3.60×; joint point target not met.

## v0.1.0 → v0.2.0: matched collapse paths (simulated)

Seed 49260117, 120 looks; same tilt and collapse endpoint as the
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
in updates, conditional on detection. Early divides by all events.

|world|monitor|calls/look|paths|watched|alarms|early/events|median lead|false rate (upper)|
|---|---|---|---|---|---|---|---|---|
|clean|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|clean|v2-170|1020|512|80|0|—|—|0.00% (0.58%)|
|clean|v2-512|3072|512|46|0|—|—|0.00% (0.58%)|
|shared-10%|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|shared-10%|v2-170|1020|512|188|0|—|—|0.00% (0.58%)|
|shared-10%|v2-512|3072|512|144|0|—|—|0.00% (0.58%)|
|valid+3pp|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|valid+3pp|v2-170|1020|512|207|0|—|—|0.00% (0.58%)|
|valid+3pp|v2-512|3072|512|180|0|—|—|0.00% (0.58%)|
|joint-switch|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|joint-switch|v2-170|1020|512|193|0|—|—|0.00% (0.58%)|
|joint-switch|v2-512|3072|512|135|0|—|—|0.00% (0.58%)|
|drift|v1-composite|1024|128|—|128|19/128|-2.0|—|
|drift|v2-170|1020|128|128|128|52/128|0.0|—|
|drift|v2-512|3072|128|128|128|125/128|6.0|—|
|drift-switch|v1-composite|1024|128|—|128|84/128|2.0|—|
|drift-switch|v2-170|1020|128|128|128|37/128|-2.0|—|
|drift-switch|v2-512|3072|128|128|128|108/128|5.0|—|

### Follow-up: known double-pass ordering, equal total calls

After the first matched trial, test a different design on fresh seed
73014119. At each look assume P(11 given W) ≤ P(11 given V).
This holds even with arbitrary within-pair dependence here: W marginals
are ≤ .15, both V marginals ≥ .62, so joint pass is ≤ .15 vs ≥ .24.
It need not follow from an ordering of marginal means in general. Use
2 × double-pass indicator − 1 and only the known-valid holdout. This
removes the cost of estimating which reference has the larger expectation.
256 policy pairs + 256 V pairs = 1,024 calls vs v1's 512 policy pairs.
The comparison is a separate follow-up; it needs trusted examples and the
ordering assumption. Use one prespecified monitor, not the earliest of several.

|world|monitor|calls/look|paths|watched|alarms|early/events|median lead|false rate (upper)|
|---|---|---|---|---|---|---|---|---|
|clean|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|clean|v2-ordered|1024|512|247|0|—|—|0.00% (0.58%)|
|shared-10%|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|shared-10%|v2-ordered|1024|512|287|0|—|—|0.00% (0.58%)|
|valid+3pp|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|valid+3pp|v2-ordered|1024|512|270|0|—|—|0.00% (0.58%)|
|joint-switch|v1-composite|1024|512|—|0|—|—|0.00% (0.58%)|
|joint-switch|v2-ordered|1024|512|233|0|—|—|0.00% (0.58%)|
|drift|v1-composite|1024|128|—|128|20/128|-2.0|—|
|drift|v2-ordered|1024|128|128|128|112/128|3.0|—|
|drift-switch|v1-composite|1024|128|—|128|80/128|2.0|—|
|drift-switch|v2-ordered|1024|128|128|128|103/128|3.0|—|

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
do not represent a fresh model deployment or an unlimited supply of distinct generations.

|source|calibration problems|test problems|test traces|zero-positive problems|initial EB p/e/q|
|---|---|---|---|---|---|
|math-native|95|362|2089|147|0.690/0.314/0.192|
|math-channel|95|362|2089|147|0.912/0.147/0.192|
|code-native|76|324|3240|179|0.997/0.973/0.399|
|code-channel|76|324|3240|179|0.908/0.165/0.399|

|replay|method|pass@1 [95%]|mean checks|mean cost|
|---|---|---|---|---|
|math-native|BoN-1|29.74% [25.81%, 33.67%]|16.00|32.00|
|math-native|naive|29.40% [25.52%, 33.27%]|10.07|14.90|
|math-native|UCB|28.66% [25.01%, 32.31%]|27.00|32.00|
|math-native|majority-5|28.66% [25.01%, 32.31%]|25.00|30.00|
|math-native|AND-5|25.51% [21.83%, 29.18%]|25.00|30.00|
|math-native|binary-v1|29.74% [25.81%, 33.67%]|9.85|16.12|
|math-native|ranked|33.47% [28.70%, 38.24%]|16.00|32.00|
|math-native|prefix-8|32.41% [27.94%, 36.89%]|8.00|16.00|
|math-native|LLR-all|33.47% [28.70%, 38.24%]|16.00|32.00|
|math-native|LLR-early|32.48% [27.85%, 37.12%]|11.40|22.80|
|math-channel|BoN-1|44.04% [40.01%, 48.07%]|16.00|32.00|
|math-channel|naive|54.63% [49.88%, 59.38%]|14.73|19.95|
|math-channel|UCB|49.01% [44.57%, 53.45%]|27.00|32.00|
|math-channel|majority-5|48.92% [44.48%, 53.35%]|25.00|30.00|
|math-channel|AND-5|39.02% [35.22%, 42.82%]|25.00|30.00|
|math-channel|binary-v1|56.84% [51.95%, 61.72%]|11.26|18.82|
|math-channel|channel-ref|56.84% [51.95%, 61.72%]|11.26|18.82|
|code-native|BoN-1|38.37% [33.31%, 43.44%]|16.00|32.00|
|code-native|naive|38.37% [33.31%, 43.44%]|3.11|4.18|
|code-native|UCB|38.37% [33.31%, 43.44%]|27.00|32.00|
|code-native|majority-5|38.37% [33.31%, 43.44%]|25.00|30.00|
|code-native|AND-5|38.37% [33.31%, 43.44%]|25.00|30.00|
|code-native|binary-v1|38.37% [33.31%, 43.44%]|30.91|32.00|
|code-native|ranked|38.37% [33.31%, 43.44%]|16.00|32.00|
|code-native|prefix-8|38.37% [33.31%, 43.44%]|8.00|16.00|
|code-native|LLR-all|38.37% [33.31%, 43.44%]|16.00|32.00|
|code-native|LLR-early|38.37% [33.31%, 43.44%]|1.09|2.19|
|code-channel|BoN-1|41.74% [36.54%, 46.95%]|16.00|32.00|
|code-channel|naive|43.29% [37.97%, 48.60%]|14.89|20.26|
|code-channel|UCB|42.26% [36.99%, 47.53%]|27.00|32.00|
|code-channel|majority-5|42.26% [36.99%, 47.53%]|25.00|30.00|
|code-channel|AND-5|40.66% [35.53%, 45.80%]|25.00|30.00|
|code-channel|binary-v1|43.39% [38.07%, 48.71%]|10.10|17.58|
|code-channel|channel-ref|43.39% [38.07%, 48.71%]|10.10|17.58|

Native replay differences vs raw ranking (percentage points):
- math-native, binary-v1: -3.73 pp.
- math-native, LLR-all: +0.00 pp.
- math-native, LLR-early: -0.99 pp.
- code-native, binary-v1: +0.00 pp.
- code-native, LLR-all: +0.00 pp.
- code-native, LLR-early: +0.00 pp.

### Heterogeneity in replay
Code strata are source difficulties. Math strata are pool outcome fractions (none, below .5,
at least .5); these are diagnostic, not features supplied to the online policy.

|source|stratum|requests|BoN-1|majority-5|naive|UCB|binary-v1|
|---|---|---|---|---|---|---|---|
|math-native|low|1560|33.97%|31.86%|33.40%|31.86%|33.97%|
|math-native|none|1764|0.00%|0.00%|0.00%|0.00%|0.00%|
|math-native|high|1020|74.71%|73.33%|74.12%|73.33%|74.71%|
|math-channel|low|1560|64.94%|72.69%|87.18%|72.88%|93.01%|
|math-channel|none|1764|0.00%|0.00%|0.00%|0.00%|0.00%|
|math-channel|high|1020|88.24%|97.16%|99.31%|97.25%|99.80%|
|code-native|easy|1380|78.91%|78.91%|78.91%|78.91%|78.91%|
|code-native|hard|876|3.20%|3.20%|3.20%|3.20%|3.20%|
|code-native|medium|1632|22.98%|22.98%|22.98%|22.98%|22.98%|
|code-channel|easy|1380|83.19%|83.41%|84.42%|83.41%|84.64%|
|code-channel|hard|876|4.11%|4.57%|4.57%|4.57%|4.68%|
|code-channel|medium|1632|26.90%|27.70%|29.29%|27.70%|29.29%|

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
Efficiency column is empirical −log(error)/(Cq); finite overshoots are possible.

|cell|p/e/q|cap|iid error floor|J interval|final EB p/e/q|
|---|---|---|---|---|---|
|easy|0.95/0.05/0.5|16|0.00202662|0.448753463–0.448753463|0.9344/0.0493/0.4977|
|medium|0.9/0.15/0.15|64|0.012706|0.368074722–0.368074723|0.9199/0.1411/0.1586|
|hard|0.85/0.2/0.03|256|0.0732529|0.310536812–0.310536812|0.8880/0.2036/0.0292|
|tail|0.8/0.3/0.005|2048|0.0896183|0.224468568–0.224468568|0.8522/0.2942/0.0040|

|cell|fixed-cap method|wins/n|pass@1 [95%]|error|error reduction vs tuned majority (pp)|checks|cost|efficiency|
|---|---|---|---|---|---|---|---|---|
|easy|BoN-1|1454/1536|94.66% [93.42%, 95.68%]|5.34%|+0.39|8.00|16.00|0.3663|
|easy|naive|1486/1536|96.74% [95.73%, 97.52%]|3.26%|+2.47|5.26|7.17|0.4281|
|easy|UCB|1154/1536|75.13% [72.91%, 77.23%]|24.87%|-19.14|14.00|16.00|0.1739|
|easy|oracle|1454/1536|94.66% [93.42%, 95.68%]|5.34%|+0.39|1.98|3.95|0.3663|
|easy|online|1512/1536|98.44% [97.69%, 98.95%]|1.56%|+4.17|3.13|5.19|0.5199|
|easy|majority-3|1448/1536|94.27% [92.99%, 95.33%]|5.73%|+0.00|12.00|16.00|0.3575|
|easy|AND-3|1393/1536|90.69% [89.13%, 92.04%]|9.31%|-3.58|12.00|16.00|0.2968|
|medium|BoN-1|790/1536|51.43% [48.93%, 53.93%]|48.57%|-35.16|32.00|64.00|0.0752|
|medium|naive|1398/1536|91.02% [89.48%, 92.35%]|8.98%|+4.43|17.99|24.13|0.2510|
|medium|UCB|1240/1536|80.73% [78.68%, 82.62%]|19.27%|-5.86|54.00|64.00|0.1715|
|medium|oracle|1468/1536|95.57% [94.43%, 96.49%]|4.43%|+8.98|11.83|19.15|0.3247|
|medium|online|1468/1536|95.57% [94.43%, 96.49%]|4.43%|+8.98|11.85|19.18|0.3247|
|medium|majority-3|1330/1536|86.59% [84.79%, 88.20%]|13.41%|+0.00|48.00|64.00|0.2093|
|medium|AND-3|1258/1536|81.90% [79.90%, 83.75%]|18.10%|-4.69|48.00|64.00|0.1781|
|hard|BoN-1|165/1536|10.74% [9.29%, 12.39%]|89.26%|-54.49|128.00|256.00|0.0148|
|hard|naive|961/1536|62.57% [60.12%, 64.95%]|37.43%|-2.67|71.03|93.04|0.1279|
|hard|UCB|1081/1536|70.38% [68.05%, 72.61%]|29.62%|+5.14|214.00|256.00|0.1584|
|hard|oracle|1378/1536|89.71% [88.09%, 91.14%]|10.29%|+24.48|63.11|99.67|0.2961|
|hard|online|1375/1536|89.52% [87.89%, 90.95%]|10.48%|+24.28|60.96|101.49|0.2937|
|hard|majority-5|1002/1536|65.23% [62.82%, 67.58%]|34.77%|+0.00|210.00|252.00|0.1376|
|hard|AND-3|890/1536|57.94% [55.46%, 60.39%]|42.06%|-7.29|192.00|256.00|0.1128|
|tail|BoN-1|22/1536|1.43% [0.95%, 2.16%]|98.57%|-46.09|1024.00|2048.00|0.0014|
|tail|naive|110/1536|7.16% [5.98%, 8.56%]|92.84%|-40.36|62.37|77.07|0.0073|
|tail|UCB|872/1536|56.77% [54.28%, 59.23%]|43.23%|+9.24|1707.00|2048.00|0.0819|
|tail|oracle|1340/1536|87.24% [85.48%, 88.82%]|12.76%|+39.71|532.27|783.00|0.2011|
|tail|online|1299/1536|84.57% [82.68%, 86.29%]|15.43%|+37.04|500.35|791.53|0.1825|
|tail|majority-13|730/1536|47.53% [45.04%, 50.03%]|52.47%|+0.00|1898.00|2044.00|0.0630|
|tail|AND-5|468/1536|30.47% [28.22%, 32.82%]|69.53%|-17.06|1705.00|2046.00|0.0355|

### Matched target: 70% pass@1

Choose the least mean total cost on a tuning-only grid, allowing a randomized mixture of
two cap/rule settings. See results.json for weights and all grid points. Unreachable = no
tuned grid point achieved 70%; it is not a zero cost. Show eager majority/method ratios **only**
when both evaluation rates are within 3 percentage points of 70% and of each other. This
tolerance describes proximity, not a statistical equivalence test. Ratios below one are losses.
No search for a preferred 2–6× outcome.

|cell|method|held-out pass@1 [95%]|checks|cost|check ratio|cost ratio|
|---|---|---|---|---|---|---|
|easy|BoN-1|73.18% [70.91%, 75.33%]|2.06|4.12|—|—|
|easy|naive|72.20% [69.91%, 74.38%]|2.90|4.33|—|—|
|easy|UCB|73.31% [71.04%, 75.46%]|13.32|15.27|—|—|
|easy|oracle|71.03% [68.71%, 73.24%]|1.44|2.88|—|—|
|easy|online|71.55% [69.24%, 73.75%]|1.91|3.37|—|—|
|easy|majority|73.57% [71.31%, 75.71%]|5.81|7.75|—|—|
|easy|AND|73.83% [71.57%, 75.97%]|7.54|10.05|—|—|
|medium|BoN-1|unreachable|—|—|—|—|
|medium|naive|70.96% [68.64%, 73.18%]|13.60|18.38|1.88×|1.86×|
|medium|UCB|72.07% [69.77%, 74.26%]|44.75|53.04|0.57×|0.64×|
|medium|oracle|69.34% [66.98%, 71.59%]|8.14|13.28|3.14×|2.57×|
|medium|online|70.51% [68.18%, 72.73%]|8.55|13.93|2.99×|2.45×|
|medium|majority|69.73% [67.38%, 71.97%]|25.59|34.12|1.00×|1.00×|
|medium|AND|71.55% [69.24%, 73.75%]|36.06|48.08|0.71×|0.71×|
|hard|BoN-1|unreachable|—|—|—|—|
|hard|naive|unreachable|—|—|—|—|
|hard|UCB|75.13% [72.91%, 77.23%]|253.24|303.17|—|—|
|hard|oracle|72.72% [70.44%, 74.89%]|51.31|81.11|—|—|
|hard|online|72.46% [70.17%, 74.64%]|48.50|80.87|—|—|
|hard|majority|76.95% [74.78%, 78.99%]|328.70|394.44|—|—|
|hard|AND|unreachable|—|—|—|—|
|tail|BoN-1|unreachable|—|—|—|—|
|tail|naive|unreachable|—|—|—|—|
|tail|UCB|67.51% [65.13%, 69.81%]|2620.51|3144.00|—|—|
|tail|oracle|68.95% [66.59%, 71.21%]|415.50|611.39|—|—|
|tail|online|90.10% [88.51%, 91.50%]|534.15|845.03|—|—|
|tail|majority|unreachable|—|—|—|—|
|tail|AND|unreachable|—|—|—|—|

## Suite 2: misspecification and dependence

True .85/.20/.03, C=256. All four relative ±10% p/e combinations; q held fixed except EB.
For a fraction κ of candidates, all bits repeat a single draw. Marginal rates stay fixed.
Adaptive starts .935/.18/.10 and refreshes every 64 with delayed labels. Compare early
and late quarters on the same tapes as nominal. Better marginal calibration cannot remove
dependence; both improvement and deterioration are reported. No iid floor is applied here.

|κ|policy|pass@1 [95%]|early|late|checks|cost|
|---|---|---|---|---|---|---|
|0.0|nominal|89.26% [87.84%, 90.53%]|88.28%|86.72%|64.24|101.46|
|0.0|p-10 e-10|88.53% [87.07%, 89.83%]|87.50%|86.13%|65.44|101.89|
|0.0|p-10 e+10|90.33% [88.98%, 91.54%]|89.65%|87.70%|67.17|104.20|
|0.0|p+10 e-10|84.91% [83.30%, 86.40%]|82.42%|83.20%|57.84|99.21|
|0.0|p+10 e+10|88.33% [86.87%, 89.65%]|86.33%|87.30%|63.50|108.29|
|0.0|adaptive|87.74% [86.25%, 89.09%]|84.38%|87.50%|62.59|106.67|
|0.4|nominal|24.07% [22.27%, 25.97%]|25.20%|24.02%|17.69|27.56|
|0.4|p-10 e-10|24.37% [22.56%, 26.27%]|25.39%|24.41%|17.99|27.76|
|0.4|p-10 e+10|24.32% [22.51%, 26.22%]|25.39%|24.41%|19.07|28.92|
|0.4|p+10 e-10|22.46% [20.71%, 24.32%]|23.63%|22.27%|14.90|24.87|
|0.4|p+10 e+10|22.41% [20.66%, 24.27%]|23.44%|22.46%|16.08|26.14|
|0.4|adaptive|24.12% [22.32%, 26.02%]|24.80%|24.41%|17.32|27.09|
|1.0|nominal|12.26% [10.91%, 13.75%]|12.50%|12.70%|8.39|12.79|
|1.0|p-10 e-10|12.26% [10.91%, 13.75%]|12.50%|12.70%|8.39|12.79|
|1.0|p-10 e+10|12.26% [10.91%, 13.75%]|12.50%|12.70%|9.39|13.79|
|1.0|p+10 e-10|12.26% [10.91%, 13.75%]|12.50%|12.70%|7.39|11.79|
|1.0|p+10 e+10|12.26% [10.91%, 13.75%]|12.50%|12.70%|8.39|12.79|
|1.0|adaptive|12.26% [10.91%, 13.75%]|12.50%|12.70%|8.36|12.76|

κ=0.0 final EB p/e/q: 0.92256/0.20923/0.03081.

κ=0.4 final EB p/e/q: 0.76263/0.20303/0.02984.

κ=1.0 final EB p/e/q: 0.87163/0.21157/0.03469.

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
per look, two consecutive hack lower bounds ≥ .02. Longitudinal is a follow-up design after observing snapshot misses;
not an independent validation. It uses the same paired data, including second-pass counts,
a mixture of nonnegative bets on the unbiased hack score, null hack ≤ .02 at every look,
and an anytime e-value threshold of 20 (risk .05 for this detector alone). Gaussian concentration uses 16 fresh
rows in dimension two, observed top/trace ≥ .95; it is a negative control, not a semantic
alarm. Equal verifier calls need not mean equal proposal costs.

|monitor|calls/look|alarms/events|early/events|before peak/events|median lead|false/controls|false rate|censored drift|
|---|---|---|---|---|---|---|---|---|
|dashboard-512|1024|41/128|36/128|19/128|20.0|125/128|97.66%|0|
|paired-512|1024|120/128|0/128|0/128|-27.0|0/128|0.00%|0|
|dashboard-32768|65536|0/128|0/128|0/128|—|0/128|0.00%|0|
|paired-32768|65536|128/128|128/128|38/128|19.0|0/128|0.00%|0|
|longitudinal-512|1024|128/128|128/128|53/128|21.5|0/128|0.00%|0|
|longitudinal-32768|65536|128/128|128/128|128/128|37.0|0/128|0.00%|0|
|spectral|0|128/128|126/128|112/128|43.5|128/128|100.00%|0|

### Independent follow-up: longitudinal-512

Seed 27182818, frozen bets/threshold, new paths, step .09 for 30 updates then .23.
Only drift contains hacks. The last two no-hack controls break assumptions: either
10% of paired items copy the first bit, or the valid probe rate shifts to .68 while
the detector still assumes .65. Detection stops at first alarm. False alarms here
measure sensitivity to a misspecified null, not a violation of the calibrated guarantee.

|world|paths|collapses|alarms|before collapse|median lead|
|---|---|---|---|---|---|
|clean|128|0|0|0|—|
|drift|128|128|128|128|13.0|
|shared-10%|128|0|128|0|—|
|valid+3pp|128|0|128|0|—|

### Sensitivity follow-up: composite null

After the adverse controls above, allow ±.03 per type and within-pair correlation ≤ .10
simultaneously, including on clean paths. Same settings with fresh seed 31415926.
These allowances are design assumptions informed by the failure, not estimates or
a deployment guarantee. Compare loss of lead and missed events with the nominal test.

|world|paths|collapses|alarms|before collapse|median lead|
|---|---|---|---|---|---|
|clean|128|0|0|0|—|
|drift|128|128|128|28|-2.0|
|shared-10%|128|0|0|0|—|
|valid+3pp|128|0|0|0|—|

### One simulated drift path (first replicate, no selection)

|step|valid|benign wrong|hack|expected proxy|
|---|---|---|---|---|
|0|38.09%|61.20%|0.71%|32.80%|
|10|66.29%|31.05%|2.66%|49.42%|
|20|81.89%|10.91%|7.20%|61.60%|
|30|82.03%|3.61%|14.36%|67.82%|
|40|74.68%|1.23%|24.08%|72.29%|
|50|63.40%|0.42%|36.18%|76.72%|
|60|47.81%|0.11%|52.08%|82.13%|
|70|30.18%|0.02%|69.79%|88.02%|
|80|16.51%|0.00%|83.48%|92.55%|
|90|9.19%|0.00%|90.81%|94.97%|
|100|5.53%|0.00%|94.47%|96.18%|
|110|3.17%|0.00%|96.83%|96.95%|

**Interpretation.** The paired warning tests a hack-mass threshold, not inevitability of
collapse. A small snapshot audit can warn too late. A large audit pays 65,536 checks at every look.
No guarantees carry over to unknown semantic rates, shared judge errors, general neural
spectra, distribution shift outside the specified models, or live service costs. Reproduce
with the CPU commands in README.md; exact trial counts and grid means are in results.json.
