# Historical 0.2.0 CPU benchmark — not the 0.4.0 result

**Strict wins against all three baselines: C-noisy.** A win requires lower held-out loss in each paired comparison after Holm correction. Timing is a separate outcome. Lower loss is better throughout.

| Task | Lowest mean loss | Fastest mean step | Cheby vs Raw time | Cheby lower vs | Cheby higher vs |
|---|---|---|---|---|---|
| A | Raw | AdamW | +9.7% | AdamW | Raw, Soft |
| B | AdamW | AdamW | +19.3% | — | AdamW |
| C-noisy | Cheby | AdamW | +50.2% | AdamW, Raw, Soft | — |
| C-clean | Raw, Cheby | AdamW | +54.8% | AdamW, Soft | — |
| A-low | Raw | AdamW | +19.1% | AdamW | Raw |
| B-noisy | AdamW | AdamW | +13.3% | Soft | AdamW, Raw |

Raw = Nesterov Muon with Jordan NS-5; Soft = shifted cubic NS-5; Cheby = adaptive optimizer. The lowest sample mean alone is not evidence of superiority. Unresolved does not mean equivalent. Tied means are listed jointly.

## v0.1.0 → v0.2.0: what changed

| Task | Cheby loss v0.1 → v0.2 | Raw loss v0.1 → v0.2 | Cheby MP calls % v0.1 → v0.2 | Cheby ms/step v0.1 → v0.2 |
|---|---|---|---|---|
| A | 2.402539 → 2.414798 | 2.354565 → 2.354915 | 100.00 → 85.18 | 30.534 → 11.738 |
| B | 2.310206 → 2.309707 | 2.306840 → 2.309747 | 99.67 → 97.85 | 14.412 → 23.385 |
| C-noisy | 0.136248 → 0.129453 | 0.168108 → 0.168558 | 100.00 → 93.24 | 0.796 → 2.802 |
| C-clean | 0.001089 → 0.000058 | 0.000062 → 0.000058 | 88.98 → 0.00 | 0.782 → 2.039 |
| A-low | new → 2.051450 | new → 2.044241 | new → 99.90 | new → 19.478 |
| B-noisy | new → 2.350240 | new → 2.349045 | new → 9.70 | new → 31.013 |

Historical means are from the [archived seed records](results/v0.1.0/heldout.jsonl). Different seeds, LR grids, stochastic microbatch execution and host load: these are descriptive, not paired version effects. New tasks have no v0.1.0 comparator.

**Clean full batch: 0/4500 MP calls; 4500/4500 pure NS-5 updates.** Identical logged loss curves to Raw: 10/10. This used automatic two-moment estimation with no split or deterministic override. A general deterministic dense gradient can have the same spectrum as a white draw. Use `noise_estimator='full_batch'` when determinism is known.

Relative final loss, Cheby vs Raw (negative favors Cheby): A +2.543%; B -0.002%; C-noisy -23.200%; C-clean +0.000%; A-low +0.353%; B-noisy +0.051%. Use the paired comparisons for inference; timing is descriptive.

**Speed:** adaptive mean step time exceeded Raw in 6/6 tasks. Matching the clean loss does not establish speed parity or Pareto dominance. For a known clean task, raw mode skips the trace fit and telemetry.

## Held-out validation and training cost

Seed means ± sample SE over 10 paired runs per cell. A/B and variants: nats per byte. C: clean-response MSE. Step time includes batch sampling, zeroing, schedule, forward, backward and optimizer; opt time includes assembling the Cheby split mapping and step(). All stochastic arms use identical two-half forward/backward work; this does not measure overhead vs unsplit baselines. Pretraining, data probes, model construction, validation and logging are excluded. No validation early stopping.

| Task | Method | LR | Final loss | ms/step | opt ms | Hits | Step if hit | ms if hit |
|---|---|---|---|---|---|---|---|---|
| A | AdamW | 0.012 | 2.477077 ± 0.014364 | 9.424 ± 0.901 | 1.304 ± 0.119 | 10/10 | 10.0 ± 0.0 | 104.8 ± 11.4 |
| A | Raw | 0.05 | 2.354915 ± 0.005200 | 10.702 ± 0.887 | 2.834 ± 0.211 | 10/10 | 20.0 ± 0.0 | 227.0 ± 24.2 |
| A | Soft | 0.1 | 2.376338 ± 0.005702 | 11.304 ± 1.057 | 2.811 ± 0.346 | 10/10 | 13.0 ± 1.5 | 152.1 ± 39.6 |
| A | Cheby | 0.2 | 2.414798 ± 0.011289 | 11.738 ± 0.846 | 3.979 ± 0.260 | 10/10 | 19.0 ± 1.8 | 220.4 ± 27.4 |
| B | AdamW | 0.012 | 2.305585 ± 0.001776 | 18.707 ± 1.835 | 0.568 ± 0.065 | 10/10 | 23.0 ± 3.0 | 416.8 ± 69.1 |
| B | Raw | 0.012 | 2.309747 ± 0.001874 | 19.599 ± 1.895 | 0.990 ± 0.106 | 10/10 | 28.0 ± 4.2 | 550.1 ± 104.9 |
| B | Soft | 0.025 | 2.308191 ± 0.002090 | 19.911 ± 1.424 | 1.340 ± 0.142 | 10/10 | 31.0 ± 4.1 | 604.5 ± 92.2 |
| B | Cheby | 0.05 | 2.309707 ± 0.001868 | 23.385 ± 2.271 | 4.158 ± 0.567 | 10/10 | 37.0 ± 4.5 | 936.8 ± 177.6 |
| C-noisy | AdamW | 0.006 | 0.133197 ± 0.001536 | 1.232 ± 0.131 | 0.474 ± 0.124 | 10/10 | 55.0 ± 1.7 | 59.1 ± 9.7 |
| C-noisy | Raw | 0.05 | 0.168558 ± 0.001988 | 1.865 ± 0.202 | 0.892 ± 0.055 | 10/10 | 91.0 ± 2.3 | 161.0 ± 20.7 |
| C-noisy | Soft | 0.05 | 0.135053 ± 0.001770 | 1.717 ± 0.131 | 0.941 ± 0.118 | 10/10 | 51.0 ± 1.0 | 95.2 ± 10.7 |
| C-noisy | Cheby | 0.05 | 0.129453 ± 0.001538 | 2.802 ± 0.155 | 1.960 ± 0.132 | 10/10 | 50.0 ± 0.0 | 153.2 ± 23.4 |
| C-clean | AdamW | 0.025 | 0.001118 ± 0.000037 | 0.839 ± 0.191 | 0.362 ± 0.098 | 10/10 | 10.0 ± 0.0 | 2.2 ± 0.3 |
| C-clean | Raw | 0.05 | 0.000058 ± 0.000008 | 1.317 ± 0.157 | 0.859 ± 0.116 | 10/10 | 40.0 ± 0.0 | 58.9 ± 7.5 |
| C-clean | Soft | 0.1 | 0.000357 ± 0.000014 | 1.237 ± 0.224 | 0.819 ± 0.149 | 10/10 | 20.0 ± 0.0 | 33.3 ± 12.4 |
| C-clean | Cheby | 0.05 | 0.000058 ± 0.000008 | 2.039 ± 0.119 | 1.400 ± 0.098 | 10/10 | 40.0 ± 0.0 | 79.2 ± 14.1 |
| A-low | AdamW | 0.00075 | 2.058058 ± 0.001138 | 14.033 ± 0.888 | 2.151 ± 0.213 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| A-low | Raw | 0.006 | 2.044241 ± 0.001843 | 16.353 ± 1.125 | 4.356 ± 0.407 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| A-low | Soft | 0.006 | 2.050716 ± 0.001610 | 15.258 ± 1.263 | 3.861 ± 0.366 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| A-low | Cheby | 0.012 | 2.051450 ± 0.001719 | 19.478 ± 1.290 | 7.007 ± 0.471 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| B-noisy | AdamW | 0.012 | 2.342469 ± 0.001810 | 24.307 ± 1.500 | 1.607 ± 0.299 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| B-noisy | Raw | 0.00075 | 2.349045 ± 0.000765 | 27.378 ± 1.697 | 3.019 ± 0.425 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| B-noisy | Soft | 0.00075 | 2.350771 ± 0.000714 | 26.774 ± 1.506 | 2.720 ± 0.373 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| B-noisy | Cheby | 0.00075 | 2.350240 ± 0.000745 | 31.013 ± 2.222 | 5.966 ± 0.622 | 10/10 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Targets are common within each task: 80% of the improvement from mean initial pilot loss to the best mean final pilot loss. First validation ≤ target on the 0,10,…,150 grid. Misses are right-censored, not set to 150. Conditional hit times cannot be ranked without hit counts. A step-0 hit reflects a split shift or an initially easy target, not a training speedup.

| Task | Pilot initial | Frozen target | MP calls % | Mean MP weight % | Nonzero % of MP | K on MP | Bulk estimate % |
|---|---|---|---|---|---|---|---|
| A | 5.686740 | 3.220408 | 85.18 ± 0.57 | 74.35 ± 0.77 | 100.00 ± 0.00 | 1.02 ± 0.00 | 82.85 ± 0.53 |
| B | 2.373409 | 2.339806 | 97.85 ± 0.12 | 85.15 ± 0.53 | 60.77 ± 0.61 | 1.18 ± 0.00 | 88.96 ± 0.23 |
| C-noisy | 1.035589 | 0.310468 | 93.24 ± 0.85 | 77.57 ± 0.85 | 100.00 ± 0.00 | 1.00 ± 0.00 | 84.51 ± 0.46 |
| C-clean | 1.035589 | 0.207170 | 0.00 ± 0.00 | 0.00 ± 0.00 | — | — | 0.00 ± 0.00 |
| A-low | 2.366024 | 2.343561 | 99.90 ± 0.07 | 95.20 ± 0.37 | 100.00 ± 0.00 | 1.06 ± 0.00 | 94.08 ± 0.24 |
| B-noisy | 2.373409 | 2.379727 | 9.70 ± 1.41 | 3.34 ± 0.57 | 97.92 ± 0.74 | 1.01 ± 0.00 | 29.90 ± 0.88 |

MP calls include any positive weight, including blends. Nonzero counts positive calibrated amplitude, not residual updates. K includes misses and degree zero. Telemetry averages matrix steps then seeds; clipped bulk energy is not a count of modes.

### Did continued training improve the checkpoint?

| Task | Step-0 loss | AdamW Δ vs step 0 | Raw Δ vs step 0 | Soft Δ vs step 0 | Cheby Δ vs step 0 |
|---|---|---|---|---|---|
| A-low | 2.100132 | -0.042074 ± 0.001138 | -0.055891 ± 0.001843 | -0.049416 ± 0.001610 | -0.048683 ± 0.001719 |
| B | 2.359434 | -0.053849 ± 0.001776 | -0.049686 ± 0.001874 | -0.051243 ± 0.002090 | -0.049726 ± 0.001868 |
| B-noisy | 2.359434 | -0.016965 ± 0.001810 | -0.010389 ± 0.000765 | -0.008663 ± 0.000714 | -0.009194 ± 0.000745 |

Descriptive only; negative means improvement vs the unchanged checkpoint. In B-noisy even the best final pilot mean exceeded initial pilot loss. Its target is **worse** than initialization. A target hit there is not evidence of learning. The shared grid was not extended on endpoint selections.

## Measured low-SNR coverage

A-low continues full-model training on Python code from the shared checkpoint. B-noisy trains rank-4 LoRA on email code with 15% input-byte replacement and clean targets. Both use four sequences per step. No synthetic matrix noise is added. At fixed checkpoints of the held-out Cheby runs, use 32 fresh training batches to fit a leading pair u,v by 12 power iterations, then 32 independent training batches for the signed projection uᵀ mean(G) v and ν² = sum of sample entry variances / m. ρ = projection / (ν γ^¼). Near means 0.75 ≤ ρ ≤ 1.25, fixed before pilots.

| Task | Step | Median ρ | Near / measured | Below | Above | Undefined |
|---|---|---|---|---|---|---|
| A-low | 0 | 0.687 | 28/90 | 53 | 9 | 0 |
| A-low | 75 | 1.116 | 42/90 | 12 | 36 | 0 |
| A-low | 150 | 0.398 | 7/90 | 82 | 1 | 0 |
| B-noisy | 0 | 1.819 | 7/40 | 0 | 33 | 40 |
| B-noisy | 75 | 1.802 | 8/80 | 3 | 69 | 0 |
| B-noisy | 150 | 1.480 | 22/80 | 6 | 52 | 0 |

These are layer × seed counts, not independent replicates. Zero-gradient LoRA down matrices at initialization have undefined ratios. Projection error can lower the estimate. The measurements use raw stochastic gradients, not momentum; correlated, multispike gradients need not obey white MP theory. Proximity to its reference is not evidence of a BBP phase transition.

**A-low:** 77/270 (28.5%) measurable probes in band across the three checkpoints.

**B-noisy:** 37/200 (18.5%) measurable probes in band across the three checkpoints.

## Paired comparisons

Final-loss difference = Cheby minus baseline. Two-sided exact paired sign flips (1,024 assignments, exchangeability under the null), Holm family across all 18 contrasts, adjusted p < .05. Conditional on this corpus, split, backbone, rate selection and recipe; no pilot-selection or population-level uncertainty is included.

| Task | Baseline | Δ mean ± SE | p | Holm p | Result |
|---|---|---|---|---|---|
| A | AdamW | -0.062279 ± 0.010387 | 0.0020 | 0.0352 | Cheby lower |
| A | Raw | 0.059883 ± 0.008541 | 0.0020 | 0.0352 | Cheby higher |
| A | Soft | 0.038460 ± 0.009093 | 0.0039 | 0.0352 | Cheby higher |
| B | AdamW | 0.004122 ± 0.000691 | 0.0020 | 0.0352 | Cheby higher |
| B | Raw | -0.000040 ± 0.000472 | 0.9219 | 1.0000 | unresolved |
| B | Soft | 0.001516 ± 0.000549 | 0.0234 | 0.0938 | unresolved |
| C-noisy | AdamW | -0.003744 ± 0.000554 | 0.0020 | 0.0352 | Cheby lower |
| C-noisy | Raw | -0.039105 ± 0.001236 | 0.0020 | 0.0352 | Cheby lower |
| C-noisy | Soft | -0.005600 ± 0.000681 | 0.0020 | 0.0352 | Cheby lower |
| C-clean | AdamW | -0.001060 ± 0.000039 | 0.0020 | 0.0352 | Cheby lower |
| C-clean | Raw | 0.000000 ± 0.000000 | 1.0000 | 1.0000 | unresolved |
| C-clean | Soft | -0.000299 ± 0.000013 | 0.0020 | 0.0352 | Cheby lower |
| A-low | AdamW | -0.006608 ± 0.001212 | 0.0020 | 0.0352 | Cheby lower |
| A-low | Raw | 0.007209 ± 0.000911 | 0.0020 | 0.0352 | Cheby higher |
| A-low | Soft | 0.000734 ± 0.000671 | 0.2969 | 0.8906 | unresolved |
| B-noisy | AdamW | 0.007770 ± 0.002095 | 0.0059 | 0.0352 | Cheby higher |
| B-noisy | Raw | 0.001195 ± 0.000168 | 0.0020 | 0.0352 | Cheby higher |
| B-noisy | Soft | -0.000532 ± 0.000076 | 0.0020 | 0.0352 | Cheby lower |

## Selection and denominators

Pilots [2101, 2102, 2103]; evaluation [9101, 9102, 9103, 9104, 9105, 9106, 9107, 9108, 9109, 9110]. Pilot runs: 576 (0 failed); held-out runs: 240 (0 failed). Selected only among rates with all three pilots valid. Minimum final mean, ties to smaller LR. An endpoint remains a tuning limitation.

| Task | Method | Tried LRs | Selected | Pilot mean ± SE | Endpoint |
|---|---|---|---|---|---|
| A | AdamW | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.012 | 2.696569 ± 0.015662 | no |
| A | Raw | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.05 | 2.603825 ± 0.011021 | no |
| A | Soft | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.1 | 2.620830 ± 0.026394 | no |
| A | Cheby | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.2 | 2.624558 ± 0.011762 | yes |
| B | AdamW | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.012 | 2.331405 ± 0.001460 | no |
| B | Raw | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.012 | 2.332651 ± 0.001549 | no |
| B | Soft | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.025 | 2.333678 ± 0.001864 | no |
| B | Cheby | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.05 | 2.333832 ± 0.001713 | no |
| C-noisy | AdamW | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.006 | 0.131309 ± 0.001784 | no |
| C-noisy | Raw | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.05 | 0.168949 ± 0.001014 | no |
| C-noisy | Soft | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.05 | 0.130131 ± 0.002056 | no |
| C-noisy | Cheby | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.05 | 0.129188 ± 0.000821 | no |
| C-clean | AdamW | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.025 | 0.001356 ± 0.000268 | no |
| C-clean | Raw | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.05 | 0.000065 ± 0.000004 | no |
| C-clean | Soft | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.1 | 0.000389 ± 0.000032 | no |
| C-clean | Cheby | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.05 | 0.000065 ± 0.000004 | no |
| A-low | AdamW | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.00075 | 2.341993 ± 0.000282 | yes |
| A-low | Raw | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.006 | 2.337945 ± 0.001269 | no |
| A-low | Soft | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.006 | 2.341617 ± 0.000907 | no |
| A-low | Cheby | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.012 | 2.343296 ± 0.000695 | no |
| B-noisy | AdamW | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.012 | 2.382650 ± 0.003183 | no |
| B-noisy | Raw | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.00075 | 2.383174 ± 0.000347 | yes |
| B-noisy | Soft | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.00075 | 2.381307 ± 0.000145 | yes |
| B-noisy | Cheby | 0.00075, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2 | 0.00075 | 2.381991 ± 0.000308 | yes |

## Controlled filter check (not a training win)

Independent CPU draws, seeds 8201–8232, Y = x e₁e₁ᵀ + N(0,1/256) in 128×256. The hard passage filter is supplied ν=1 and the full cap. BBP reference ≈0.841. Shown: signed Frobenius cosine with e₁e₁ᵀ (zero on abstention); x=0 has no true direction. No optimizer residual, momentum or tuning. Nonzero responses at x=0 expose finite-sample false activations.

| x | Input | Raw | Soft | MP | MP crossing | Nonzero | K |
|---|---|---|---|---|---|---|---|
| 0.0 | -0.0002 ± 0.0009 | -0.0003 ± 0.0009 | -0.0003 ± 0.0009 | 0.0007 ± 0.0008 | 4/32 | 2/32 | 22.34 ± 0.81 |
| 0.6 | 0.0528 ± 0.0009 | 0.0392 ± 0.0007 | 0.0486 ± 0.0007 | 0.0040 ± 0.0033 | 6/32 | 3/32 | 21.53 ± 0.95 |
| 1.6 | 0.1398 ± 0.0008 | 0.0793 ± 0.0005 | 0.0966 ± 0.0003 | 0.7058 ± 0.0044 | 32/32 | 32/32 | 3.00 ± 0.00 |

### Actual auto router, not the oracle

Independent half means, variance 2/256 each, same geometry, seeds 8301–8332. No oracle noise passed. Single update, momentum and decay zero, residual on. Cosine includes the optimizer residual; at x=0 it is only a null coordinate.

| Source | x | Mean entry variance | MP calls | Mean K | Crossing | Nonzero | Update cosine |
|---|---|---|---|---|---|---|---|
| split | 0.000 | 0.0039144 ± 0.0000049 | 32/32 | 22.84 ± 0.60 | 4/32 | 1/32 | -0.0008 ± 0.0010 |
| split | 0.841 | 0.0039144 ± 0.0000049 | 32/32 | 18.69 ± 1.25 | 12/32 | 10/32 | 0.0758 ± 0.0018 |
| split | 1.600 | 0.0039144 ± 0.0000049 | 32/32 | 3.00 ± 0.00 | 32/32 | 32/32 | 0.2446 ± 0.0017 |
| bulk | 0.000 | 0.0039112 ± 0.0000054 | 32/32 | 23.56 ± 0.44 | 2/32 | 1/32 | -0.0008 ± 0.0010 |
| bulk | 0.841 | 0.0039323 ± 0.0000053 | 32/32 | 19.41 ± 1.17 | 11/32 | 8/32 | 0.0753 ± 0.0017 |
| bulk | 1.600 | 0.0039884 ± 0.0000053 | 32/32 | 3.06 ± 0.04 | 32/32 | 32/32 | 0.2443 ± 0.0017 |

### Cost of detecting clean gradients

Median µs for three rank-4 gradients per step, 16 warmups and 80 timed samples, rotated order. Declared uses full_batch; Auto computes moments. All use the same raw NS-5 kernel.

| Shape | Raw | Declared | Auto | Auto vs Raw |
|---|---|---|---|---|
| 64×64 | 222.1 | 241.0 | 281.3 | +26.6% |
| 128×256 | 1050.7 | 1083.4 | 1263.5 | +20.2% |

## Batched GEMM check

Median µs per optimizer step on eight same-shaped matrices, 80 timed repetitions per setting after 16 warm-ups. Identical fresh Gaussian gradients, no momentum, LR 0. The default bucket also limits total stacked elements; it need not be faster at every size.

| Matrix | One at a time | Default bucket | Serial / default |
|---|---|---|---|
| 48×48 | 1620.8 | 991.1 | 1.64× |
| 4×48 | 1496.5 | 662.2 | 2.26× |
| 64×64 | 2800.2 | 1119.5 | 2.50× |
| 128×256 | 6963.1 | 7051.4 | 0.99× |

## Seed-level final losses

| Task | Seed | AdamW | Raw | Soft | Cheby |
|---|---|---|---|---|---|
| A | 9101 | 2.436526 | 2.350954 | 2.387316 | 2.425290 |
| A | 9102 | 2.523311 | 2.371901 | 2.405912 | 2.445857 |
| A | 9103 | 2.557988 | 2.361782 | 2.374203 | 2.479521 |
| A | 9104 | 2.532656 | 2.368441 | 2.373022 | 2.413345 |
| A | 9105 | 2.428932 | 2.326274 | 2.355533 | 2.352589 |
| A | 9106 | 2.445233 | 2.358231 | 2.371938 | 2.423667 |
| A | 9107 | 2.437577 | 2.356168 | 2.369208 | 2.387955 |
| A | 9108 | 2.470881 | 2.373080 | 2.401314 | 2.436332 |
| A | 9109 | 2.462322 | 2.327777 | 2.348260 | 2.393396 |
| A | 9110 | 2.475338 | 2.354543 | 2.376671 | 2.390025 |
| B | 9101 | 2.303570 | 2.307473 | 2.303010 | 2.305884 |
| B | 9102 | 2.311597 | 2.310024 | 2.310748 | 2.311640 |
| B | 9103 | 2.304437 | 2.307659 | 2.307464 | 2.309916 |
| B | 9104 | 2.300204 | 2.306211 | 2.303742 | 2.305631 |
| B | 9105 | 2.312891 | 2.321776 | 2.322735 | 2.320587 |
| B | 9106 | 2.310172 | 2.315075 | 2.311667 | 2.315252 |
| B | 9107 | 2.294293 | 2.299369 | 2.299257 | 2.299163 |
| B | 9108 | 2.307379 | 2.308129 | 2.307197 | 2.309736 |
| B | 9109 | 2.307690 | 2.312858 | 2.312227 | 2.312685 |
| B | 9110 | 2.303619 | 2.308901 | 2.303864 | 2.306581 |
| C-noisy | 9101 | 0.132174 | 0.169536 | 0.133780 | 0.125531 |
| C-noisy | 9102 | 0.127495 | 0.158437 | 0.128169 | 0.124238 |
| C-noisy | 9103 | 0.141363 | 0.173082 | 0.142840 | 0.136453 |
| C-noisy | 9104 | 0.131456 | 0.162898 | 0.132326 | 0.128373 |
| C-noisy | 9105 | 0.127215 | 0.166286 | 0.129413 | 0.122508 |
| C-noisy | 9106 | 0.137633 | 0.176069 | 0.141140 | 0.134275 |
| C-noisy | 9107 | 0.139160 | 0.178801 | 0.142692 | 0.136277 |
| C-noisy | 9108 | 0.132482 | 0.170206 | 0.137296 | 0.129882 |
| C-noisy | 9109 | 0.129072 | 0.163257 | 0.129651 | 0.128615 |
| C-noisy | 9110 | 0.133922 | 0.167010 | 0.133223 | 0.128381 |
| C-clean | 9101 | 0.000973 | 0.000057 | 0.000360 | 0.000057 |
| C-clean | 9102 | 0.001106 | 0.000037 | 0.000408 | 0.000037 |
| C-clean | 9103 | 0.001356 | 0.000051 | 0.000379 | 0.000051 |
| C-clean | 9104 | 0.001060 | 0.000043 | 0.000290 | 0.000043 |
| C-clean | 9105 | 0.001061 | 0.000062 | 0.000350 | 0.000062 |
| C-clean | 9106 | 0.001221 | 0.000061 | 0.000410 | 0.000061 |
| C-clean | 9107 | 0.001116 | 0.000026 | 0.000330 | 0.000026 |
| C-clean | 9108 | 0.001033 | 0.000057 | 0.000293 | 0.000057 |
| C-clean | 9109 | 0.001031 | 0.000114 | 0.000398 | 0.000114 |
| C-clean | 9110 | 0.001224 | 0.000074 | 0.000351 | 0.000074 |
| A-low | 9101 | 2.061062 | 2.045218 | 2.053015 | 2.057216 |
| A-low | 9102 | 2.057312 | 2.047345 | 2.052271 | 2.053163 |
| A-low | 9103 | 2.058440 | 2.038252 | 2.046098 | 2.046954 |
| A-low | 9104 | 2.059843 | 2.043128 | 2.049503 | 2.045835 |
| A-low | 9105 | 2.054435 | 2.038310 | 2.045621 | 2.046431 |
| A-low | 9106 | 2.056462 | 2.047946 | 2.052743 | 2.053047 |
| A-low | 9107 | 2.053863 | 2.043437 | 2.048933 | 2.050675 |
| A-low | 9108 | 2.066150 | 2.056737 | 2.062606 | 2.063140 |
| A-low | 9109 | 2.056602 | 2.037048 | 2.045419 | 2.048225 |
| A-low | 9110 | 2.056414 | 2.044990 | 2.050952 | 2.049812 |
| B-noisy | 9101 | 2.337502 | 2.352107 | 2.354067 | 2.353557 |
| B-noisy | 9102 | 2.345889 | 2.345022 | 2.346837 | 2.346192 |
| B-noisy | 9103 | 2.343696 | 2.345402 | 2.347298 | 2.346503 |
| B-noisy | 9104 | 2.343595 | 2.348985 | 2.351480 | 2.350631 |
| B-noisy | 9105 | 2.347517 | 2.350386 | 2.351170 | 2.351000 |
| B-noisy | 9106 | 2.337599 | 2.349380 | 2.350320 | 2.350084 |
| B-noisy | 9107 | 2.335506 | 2.349883 | 2.352124 | 2.351726 |
| B-noisy | 9108 | 2.335757 | 2.347457 | 2.350341 | 2.349514 |
| B-noisy | 9109 | 2.344781 | 2.351825 | 2.352868 | 2.352448 |
| B-noisy | 9110 | 2.352850 | 2.350000 | 2.351207 | 2.350743 |

## Reproduction and limits

macOS-15.7.3-arm64-arm-64bit-Mach-O; Python 3.13.5, PyTorch 2.16.0, 1 CPU thread. B, A-low and B-noisy use one shared 400-step pretrain, first and last training CE 5.747 → 2.320. Order is randomized within pilot stages and held-out seed blocks. This is a shared host, not an isolated timing rig; wall clocks can vary independently of loss. The models are small. No large-scale throughput, asymptotic BBP transition, cusp elimination or deployment claim follows.

The live library implements v0.4.0. The v0.2.0 protocol digests identify earlier sources, not a v0.4.0 replay. See Appendix C for the new study. Render historical records with `python tools/report.py results --output historical.md`.

Raw records: [design](results/design.json), [pilots](results/pilot.jsonl), [frozen choices](results/selection.json), [evaluation](results/heldout.jsonl), [hashes and environment](results/protocol.json), [kernel draws](results/kernels.json). The renderer verifies seed coverage, selection, the historical protocol digest, initialization pairing, checkpoints, and hit calculations before printing.
