# Open byte LM: R2 intervention plan (separate from legacy r2/)
Lock before new fits. No independent timestamp or external preregistration.
Public-domain US text sources and edition credits: Lewis Carroll, Alice's Adventures
in Wonderland, https://www.gutenberg.org/ebooks/11 (DiBianca and Widger);
L. Frank Baum, The Wonderful Wizard of Oz, https://www.gutenberg.org/ebooks/55.
Plain UTF-8 editions, normalize line endings to LF, take 139266 and 4097 bytes
from "Alice was beginning" and "Dorothy lived" respectively; no metadata.
Alice train [0,131072), validation [131072,135169), test [135169,139266).
Oz all test, never in development. Each 4097-byte span has 4096 targets.
Independent of legacy TeX, not proof of generalization across domains.
CPU FP32, deterministic PyTorch 2.16.0, Python 3.13.5, numpy 2.5.5,
one intra/inter-op and BLAS thread per process, up to four concurrent fits.
Width 48, two heads, six blocks (transfer to twelve), 512 updates,
4 x 64 next bytes sampled with replacement by the legacy generator. Fixed
training probe uses seed+98765. Development 211/223, held out 307/331/353.
Choose lowest final mean Alice validation CE across both complete seeds,
smaller rate breaks ties: QK init 1 Adam [.002,.004], unscaled L6 Muon
[.01,.04], scaled Raw [.04,.16,.64]. Share winners throughout each family;
no per-arm or target tuning. Adam uses 512 context for validation and test;
others 64. Auxiliary AdamW .004. Nonfinite/solver errors count as failures.

* A: QK and smooth fold at g=1 and 8. At 8 add simple hard clip at
  a_safe*u, smooth compression only, cap only, hard switch at mid-ramp,
  smooth with fixed 0.95 replacing the root, and a per-count table
  matching initial effective gain exactly with a learned additive offset
  and full cap. At 2.65 compare no/hard/smooth cap with identical compression
  to exercise the ramp. Count last-eighth strict majorities across heads
  and layers. Success vs QK8 requires halving pooled events with mean test
  CE penalty <=0.02 nat/byte, separately on each book. Compare every simple
  control; no claim of a unique calibration from passing the threshold.
* D: unscaled L6 reference, L12 exponent 0 (Muon), .25, .5, .75, 1;
  repeat .5 at constant shrink and with exact SVD. Measure transported
  first-step branch effects excluding decay/auxiliary on the fixed probe.
* E: scaled Raw at selected rate and .64 (.16 if .64 chosen). At both
  rates cross joint same-batch vs joint cross-step with full vs smooth;
  identical initial same-batch estimate, .95 EMA, no cosine, zero floor.
  Evaluate both estimators for equal work; record components and occupancy.
  Repeat same-batch pair at 2.56 to challenge saturation.
* Every 64 updates score validation and (held-out fits only) both test
  spans. No selection by test. First validation CE <=2.60 time/targets,
  misses censored at 512. Compare last checkpoint affordable at minimum
  terminal cumulative training time within seed/family (D excludes L6).
  Record warm step mean (drop first eight), total training incl. startup
  steps, setup, probes, scoring, RSS high water, and separate observer and
  chunked diagnostics. Descriptive paired differences and sample SD over
  three seeds. Retain all starts, no replacement of bad outcomes.
* Replay numerical fields at abs/rel 1e-6 with identical discrete fields
  and digests on the reference stack. Timings and memory are observations,
  not deterministic replay targets.
