# Fixed evaluation design
Training: protocol.py fixes methods, grid and splits. Two validation seeds per
grid point; minimize pooled validation NLL + .05 times mean biased-method CV,
then lower index, with a single common configuration for matched contrasts.
Grid is fractional, not exhaustive. Primary comparison: guardBias minus bias.
Require upper paired t4 95% endpoint for relative byte PPL below +3% AND
upper endpoint for CV difference below zero. Also compare guardBias to
treeBias and guard; exploratory, no familywise claim. Severe = two busiest
experts taking >=90% of assignments in any held-out layer. Tiny <1% of
ideal; overflow = excess over factors 1,1.25,1.5,2 times batch ideal without
rerouting. p99 nearest rank. Churn = changed unordered pairs on fixed probe
between successive training snapshots. Test units: seeds, not batches.
Attention: calibrate constant depth 5/6/7 and key/value gate thresholds
on seeds 601-605 only; primary 701-705, stress 801-805, controls 901-905.
Compare dense, full-score top, strict Lloyd and one-cut highest averages.
Timing: single process after training, include build separately. No claim
of universal detection or speed; dense is the exact fallback tier.

Exploratory extension after inspecting the shift failure: fixed per-coordinate
maximum within-group squared key residual cutoff 0.5 in the synthetic units.
Freeze depth six and (.65,.8); evaluate 1001-1005 only, no refitting. Report
all acceptance, failures and dense switches. No universal robustness claim.

## Matched extension (exploratory, after inspecting the original results)

The 208+65 original records, grid, pilot choice, controller and decision
endpoints are frozen. No additional independent test units are claimed.
At index 7 (lr .012, eta .01, gain .54) cross capped/identity with one/three
reset steps, holding the count update, Haar contrasts, top-2, raw-score
mixing and optimizer fixed. Capped cells: onceBias, guardBias. Uncapped
gain-only cells: linearBias, gainBias. A one-step reset has no feedback.
Refit the original bias and guardBias; require identical non-time records.
Use the original five seeds and 192 updates throughout. Compare CV, paired
relative byte PPL and hypothetical capacity excess; descriptive t4 intervals.
The original primary analysis also reports leave-one-seed-out t3 sensitivity.

Equal numerical ranking steps do not equalize perturbations relative to
score gaps. Add flatTune: hold lr fixed; choose eta in .003/.01/.03/.1/.3
on seeds 37,73 at 192 updates by mean validation NLL + .05 mean CV,
lower eta first. Commit validation rows before loading test for this extension.
This is a one-sided tuning sensitivity check, not an equal-search competition.

For each non-scaling attention context reduce all 48 cells, then hold other
factors fixed to compare profile, allocation, offset and correction. Pair
within each query; the independent unit is a context. The query-ID grid
is checked even at discarded calibration depths. The vector benchmark
pays for finite value validation and a detached snapshot at construction.
The separate serial router probe interleaves four paths at each expert count,
five warm-ups and 50 measurements each; it does not establish host isolation.

## Retrospective depth sensitivity (not a new primary lock)

Use 4,096 keys. At 410 reads, choose a fixed depth separately for each
of hier, mixed and irregular on 601-605 by proportional, bit-reversed,
ratio MSE (24 queries per seed, smaller depth on ties). Apply unchanged to
all three budgets, both allocators and the existing five contexts per
workload. This gives the fixed control the workload label. Separately use
trace(C_l)/32 once per key snapshot with the usual depth rule, without
queries, labels or values. Reuse the original matched query-hull cells;
compare paired context means. No new independent test units or timing
claims. Absolute timing observations are historical, before the added
0.3.1 finite checks. The residual veto has squared key units: changing
units by a factor s requires multiplying the cutoff by s squared.
