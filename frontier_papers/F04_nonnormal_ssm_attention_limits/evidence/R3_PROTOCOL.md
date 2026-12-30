# R3 | Fixed paired angular attribution (CPU, float64)
Frozen before fresh evaluation. The historical R2 plan is reproduced below;
its two S3 cohorts remain exploratory relative to this new experiment.
No outcomes, replacements, retuning, or stopping decisions enter this plan.

fresh_paired_seeds = [3001,3002,3003,3004,3005,3006,3007,3008,3009,3010]
Treatments in order: base (B), shift_only_dp (S), common_nominal (N),
concentrated_warm (W). Fit all 11 S3 arms in each cell; no Block refit.
The single schedule vector comes from the original S3 **base** development
selection on 701,702 using the rule below. In order GLA, Signed, Cayley,
Gated, DP2, DP3, HC, CH, CKDA, HC-unit, HC-shift the initial rates x1000
are [35,70,35,70,70,70,70,70,70,35,35]. Multiply by 4/35 after step 400.
Keep the two-rate Z5 replication separate: this is a coarse search, not
evidence of optimal tuning. No model or treatment is selected from replays.

### Joint draws and maps
Use NumPy default_rng(SeedSequence([seed,c,role])) with roles as below.
Role 0 draws 2x6 iid N(0,.19^2), clips each to [-.42,.42], then draws
a 4xc iid N(0,.2^2) readout without clipping. Share both across arms and
conditions. Use the same training minibatches (including order), evaluation
words, gradient-check draws and second generator in every seed quartet.
No further clipping of initial coordinates. Row x=(x0,...,x5) is per
symbol j=0,1. Let d=1 only for S3 generator s (j=1), else 0. Set
b(y)=1-cos(y), a(x)=cos(.1x)^2, k(t)=(cos t,sin t), H(t,y)=I-b(y)kk^T.
R(z) rotates rows by 2 atan(z). Unused padded entries never affect a map.
- Commuting GLA: diag(cos^2 x0,cos^2 x1); Signed: diag(cos x0,cos(x1+d*pi)).
- Symmetric Gated: a(x0) H(x2+j*pi/2,x1+d*pi).
- Pure Cayley: R(z); Z5 Tied uses the first row x0 and its negative.
- HC/CH: a(x2) times H(j*pi/2,x1+d*pi) R(z) or reversed; HC-unit drops
  a. HC-shift always keeps z=x0 and strength 1+tanh(x1-2.5), no offset.
- DP2: H(u,x1+pi) H(w,x3+(1+d)*pi); the second is near off on s.
  DP3: H(u,x1+pi) H(w,x3+pi) H(x4,x5+d*pi); third near off except on s.
  Near off is not identity in general. u=x0 throughout.
- CKDA: diag(cos(x2+(1-d)*pi),cos x3) H(t,x1+pi).
- Block reuses HC. Base and all non-r rows: (z,w,t)=(x0,x2,x0).
  For S,N,W on S3 r only: z=1+x0 (except HC-shift). S and W set
  t=x0+pi/4; N sets t=atan(1+x0). S sets w=x2+pi/4, N sets
  w=x0+atan(1+x0), W sets w=x0+pi/4+x2/4 (the R2 warm rule).
  S changes only the center for DP relative to B; other informed arms
  follow W so S vs W changes only the DP sampling law. With v=Var(x0),
  Var(w-u) is 2v in B,S and v/16 in W (ratio 1/32); W shares x0,
  N is a deterministic nonlinear coupling. Nominal turn 2(w-u) for two
  ideal reflectors is not the spectral phase. N matches the nominal
  Cayley turn, not matrices, strengths, or the mean angle exactly.

### Readouts and contrasts
Tabulate initial determinant, singular values and polar angle by arm
and treatment for r; log both generators (for negative determinant
report orientation of first polar row, not a proper turn). Use SVD Q=UV^T,
atan2(Q12,Q11) in radians. Separate the commuting and symmetric controls.
Report every final count at 64,128,256,512, pairs both correct for
the 512 length-510 prefixes extended by rs vs sr, and two stress counts:
r^j for j=1..512 and r^j s r^(511-j) for j=0..511. Report Frobenius
residuals R^3-I, F^2-I, FRFR-I. Primary endpoint: number correct at
512 per fit (not a binomial sample). For each arm compute all six
later-minus-earlier paired contrasts, retain individual differences and
linear 25/50/75 percentiles over ten fits. Focus on S-B (center shift),
W-S (concentration plus coupling for DP), N-S (common nominal law).
No standalone causal attribution to variance apart from coupling, no
architecture ranking, no pooling with R2. Retain all failures.

### Historical protocol (unchanged)
#### R2 | CPU protocol fixed before evaluation
Independent development seeds 701,702. For each task and arm choose one schedule
by mean final length-64 validation CE (512 fresh words per development seed);
LR .035 or .070 for 400 updates, then .004 or .008 respectively for 100.
Adam, 32 words/step, all prefixes, 100 steps each at 4,8,16,32,64.
Paired final seeds 17,41,83,109,127,151,179,197,223,251. No early stopping,
checkpoint selection or replacements. Independent split keys (seed,group size,
0 init,1 train,2 validation,3 test,4 gradient). Nested length 64..512 test,
512 words per seed; same-count S3 suffix swap. Report pooled and seed
quartiles, paired SE vs GatedDeltaNet; retain failures. Shared 2x2 state,
bias-free readout, generator-type determinant initialization where possible
(r,+/- Z5: orientation preserving; s: reversing), plus uninformed shifted HC,
HC unit-alpha retrain, pure planar, Z5 inverse-tied, frozen phase/decay
diagnostics only. Hybrid-Block = HC with exact prefix-free four-symbol
chunk operator memoization (first 8 of 16 codes); no free label lookup.
Recall: same ten seeds and non-overlapping RNG namespaces. Static R1
frame/sphere grid (M=8,16,24,32; 0/2 stale passes), paired coordinate
static and signed quarter-turn task at M=16, token MQAR (24 pairs, 8
symbols, sphere codebook). Fit 24 transition candidates per arm and their
scalar gains on 32 train episodes, evaluate once on 64 independent episodes.
Report mean per query, paired episode traces, offline miss projection vs
exact-hit streaming using a prefix of IDs (half or overload budget),
cost curves; no future values used by recurrent predictors. Separately cross
both signs and zero, both orders and geometries on the original seed-17
orthogonal R1 frame diagnostic, retaining the original train/test sizes.
Switching: fixed matrices with analytic forward and reverse norms. No
production implementation, task-independent initialization or priority claim.

Secondary diagnostic, specified AFTER observing the initial S3 pilot failures.
Do not pool or replace the first experiment. Fresh dev seeds 1701,1702 and
ten fresh evaluation seeds (original list +1000), same schedule grid and rule.
For rotation-capable probes initialize the r generator near a quarter-turn
(not the target third-turn); preserve determinant hints, the readout draw and
other generators. GLA, signed GLA and symmetric controls use their original
initialization distributions. Assess sensitivity to the initial angular basin,
not unbiased discovery. HC-shift retains its no-hint initialization.
