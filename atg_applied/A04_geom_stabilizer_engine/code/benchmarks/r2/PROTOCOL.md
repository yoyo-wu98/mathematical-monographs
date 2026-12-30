# R2 CPU evaluation lock

- Validation seeds 17, 29, 43; unseen initialization and batch seeds 101, 137, 173.
  Never use held-out seeds to tune, even on validation tokens. Score all arms.
  Fixed steps, width, betas, optimizer settings, init and batch generator as in source.
  The original seeds are development evidence, including the raw and local secant pilots.
- Use L6 validation CE alone to choose each depth base per architecture; smaller LR
  wins ties; any failure disqualifies the cell. frozen.json was written from the
  complete 240 original controls plus 96 new reference runs. No retuning at targets.
  Primary comparison test CE at each depth vs matched Muon and raw polar; signed Gram drift.
- Normal context: 2048-byte test PPL vs QK-Norm and fixed guard. Stress is an
  overlapping re-split (2047 validation + 2048 test targets recur per document) (last two 4097-byte spans per paper instead of 2049); high
  init = 8 for both learned arms, nominal = 1. Same inputs for every length within
  split. At 4096 compare PPL, any/first key > 0.5 incidence and entropy; no claim
  of prevention if events remain. No length-dependent tuning or winner selection.
- EoS: all six LRs. Measure equality of full train, probe and score traces to polar
  when off. Evaluate test CE, last-50 probe reversals and peak/median norm; failures
  are nonfinite values, linear algebra errors or overflow, not high finite loss.
  No claim of dominance unless paired evidence supports it on all relevant measures.
- Validation rows use validation spans only. The heldout stage cannot change the
  frozen depth settings. No pilot rows count toward denominators. No GPU or MPS.
