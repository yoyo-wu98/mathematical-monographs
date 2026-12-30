# Secondary transfer check, frozen before scoring
Separate exploratory check at a second scale and head geometry, not part of the primary protocol.
SmolLM2-135M base, CPU FP32 SDPA, 30 layers. Use the same first training article (256 tokens)
and 12 fixed test articles (96 targets after 32), retokenized without specials.
No refit on the test set. Compare FP, RTN, Smooth, Had, Joint, orientation, cap, Safe, bounded,
no grid, no model selection. Include all results and paired document losses.
