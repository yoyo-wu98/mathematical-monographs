# Depth-menu replication protocol (v0.3.0)

Fixed before drawing the new streams, after seeing the medium reversal on
61032027. Local prospective specification, not an external registration.
Keep the historical shortcut and all 16 streams/cell of 61032027. Replay
nested pruned menus on those same potential tapes (sensitivity only).
Independent simulation replication: SeedSequence([93475031, cell index,
replicate]) in easy/medium/hard/tail order, replicates 0..15. Same data
law, prices, cap grid, 128-request blocks, 512 labeled tuning requests,
1536 evaluation requests, EB prior, tune-only 70% minimum-cost hull and
shared test uniforms. No rerolls, no exclusions. If infeasible choose
maximum tuning pass then least cost. Report both feasible and test-hit
counts, including failures in the means. No recycling. Check first-winner
equality for every eligible cap and count depth on every request.

Menus: old (3,5,9,13,17,25,33), plus 2 only, plus 1 and 2 (Short).
Compare with live discrete D (one first-proposal audit/request), frozen D,
Sign, Walk (+3/-1), doubled-upper Sign and frozen LR (none in evaluation).
All use offline tuning labels. Both D variants follow the same tuning
path. Frozen D uses rates at the split. Cost = births + bits before audit
price; at price a add a to live D only. Holding all first audits available
and charging them equally instead leaves the zero-price differences.
Peak allowance 2C, not matched realized peaks or equal menu sizes.

Primary: medium fresh Short minus live D mean cost before audits; report
paired pass in pp too. Report Short minus frozen D and Sign at zero
evaluation audits and the other cells/menus as secondary diagnostics.
Use pointwise two-sided t(15) 95% half-widths across complete paired
streams. Do not pool requests or claim multiplicity control. Interpret
cost at comparable accuracy only with both families feasible in all
16 tunes and the paired pass interval strictly inside +/-2 pp; require
a cost interval excluding zero for a directional cost result. No promise
of 70% on test. A crossing of zero is unresolved, not proof of equality.
