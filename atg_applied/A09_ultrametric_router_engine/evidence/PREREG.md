# Locked CPU decision experiments | 0.4.0

Prospective for the following new fits, not a timestamp service. Existing single-book
splits and earlier results are known. No new independent corpus claim. Retain all
arms, no threshold or sample-size adaptation. Record SHA-256 of this file in outputs.
All fits use the same four-layer byte model, CPU, deterministic training, 192 AdamW
updates, batch 8, LR .012, tree gain .54 when applicable, as in configuration 7.

## A: deployment screen

Train fresh plain models at N=128,256, each seeds 8101 and 8102. Use disjoint
contiguous raw-byte chunks of N+16 per split within each length (train all chunks,
test first 24); learned positions through N+15 inputs, no extrapolation. No tuning.
Each test chunk is a frozen prefix of N, with R=16 teacher-forced next-byte
predictions starting at the last prefix query. Intervene at layer 1 or 4 separately,
all four heads together. Score all 16 predictions through remaining LM, including
downstream effects. Dense everywhere else. Use a common FP64 dense attention
reference on intervened rows; compare to native dense too. At row j=0..15 add
exact recent rows [N,N+j) to the estimated prefix totals before dividing.
Strict read cap refers to prefix only: k=N/8 (primary), N/4 (sensitivity);
report prefix-only output MSE as well as combined-output MSE. Rejections use
full dense attention and never count as strict successes.

Order each prefix by stable sort of highest-variance key coordinate. Compare
fixed floor(log2(N)/2)+1, key trace hull and query hull at identical proportional
counts, balanced bit offsets and ratio expansion. Gate separately at chosen cut:
unmodified .65 key and .80 value thresholds, no veto. Record accepted head-queries,
gated errors and gated LM loss even if coverage is zero. Measure elapsed and
process CPU ns with ordering, construction, trace, detector as applicable, and
all 16 calls; no sharing builds between methods. Time the whole inference as
well as the affected head path (build plus calls per query), single process,
interleaved method order per chunk, warm up before collection. Costs are
observations, not portable bounds.

Decision per N x layer x budget, equally weighted over seeds and chunks:
require mean combined MSE <= .01 per coordinate (RMS .1), mean next-byte
NLL increase <= .02 nats (about 2% PPL); gated operation additionally requires
>=50% actual sparse head-queries. To displace dense require lower mean full
elapsed AND CPU time than matched dense. Among qualifying options minimize
elapsed time, prefer fixed then trace then query on ties. If prefix cap is
mandatory, compare only strict quality-feasible options by elapsed time,
report infeasible if none. Compare query minus fixed and trace by chunk
(average paired seeds before descriptive t23 intervals). No claim that a
mean limit protects every query, that lengths are independent, or that
this small model or its clock generalizes.

## B: matched controller search

FlatTune, onceBias, guardBias, guardSwitch. Each uses exactly the grid
.003, .01, .03, .1, .3 for its active controller strength (centered count
step for the first three, auxiliary-loss coefficient for Switch, no bias).
No extra effective knob. Use the historical 65-byte block protocol, validation
seeds 6101,6102; independently minimize mean NLL + .05 mean layer CV across
both seeds, smallest coefficient on ties. Persist selections before opening
test. All 20 fresh paired test seeds 7101..7120, common initial parameters
and training order within seed. No early stopping or seed replacement.

Primary: guardBias minus onceBias, CV difference and per-seed PPL ratio
minus one. Materiality bands +/- .03 CV and +/- .02 relative PPL.
Report paired mean, two-sided 95% Student t19 intervals and strict wins on
each metric. Call joint practical equivalence only if both intervals lie
strictly inside bands. Recommend feedback only if CV upper endpoint < -.03
and relative PPL upper endpoint < .02. Otherwise distinguish harm from
unresolved effects; never infer equality from non-significance. Also report
distribution-free paired median intervals [6th,15th] (coverage >=95.86%
under independent continuous pairs), ties and individual data. Secondary
contrasts: each tree minus flat, guardSwitch minus guardBias; same summaries,
no multiplicity adjustment. Compare tuned policies, not a causal isolation
of recurrence when strengths differ. Inference conditional on selection,
model and data, seeds as units, not layers, tokens or batches.
