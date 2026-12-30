> Historical report, editorial copy. The opening cap label, warm-logit scope, internal labels and links have been corrected. Timings are not deployment estimates. See holdout.json for the adverse earlier validation trace.

# kv_geom_cache v0.2.0 — Qwen2.5-0.5B on CPU

**No blanket Pareto win.** In the interleaved 128-call test Geom4 missed the joint mean/median target: 131.39 / 56.04 ms vs KIVI4 158.66 / 55.55 ms. At caps of 448 (512-token prompts) and 896 (1024-token prompts), SafeEvict recovered 6/6 old and 12/12 fresh keys. Its matched PPL was 9.64479 vs 10.45368 previously and 7.86197 without eviction. With the same optimized backend KIVI4 took 110.55 / 52.68 ms. On the separate cold continuations, PPL was 16.36280 for Geom4, 16.29309 for SafeEvict and 16.27914 for KIVI4. Short runs also had multi-second stalls. Use uncapped Geom4 when memory permits; its reserved storage and shared workspace cost extra bytes.

## Before and after: original WikiText test passages

| Method | Matched PPL v0.1 → v0.2 | Old keys v0.1 → v0.2 | Mean / median ms v0.1 → v0.2 | Cold keys v0.2 |
| --- | --- | --- | --- | --- |
| FP16 | 7.85891 → 7.85891 | 6/6 → — | 69.00 / 65.33 → 60.20 / 58.31 | 12/12 |
| Naive4 | 8.73940 → 8.73940 | 6/6 → — | 90.03 / 85.65 → 75.66 / 73.99 | 12/12 |
| KIVI4 | 7.87634 → 7.87634 | 6/6 → — | 77.83 / 72.40 → 298.70 / 95.79 | 12/12 |
| H2O | 13.65657 → 13.65657 | 6/6 → — | 49.05 / 48.11 → 90.11 / 79.37 | 12/12 |
| Geom4 | 7.86197 → 7.86197 | 6/6 → 6/6 | 105.57 / 55.65 → 1691.45 / 68.83 | 12/12 |
| Geom+evict → SafeEvict | 10.45368 → 9.64479 | 2/6 → 6/6 | 67.46 / 62.28 → 121.68 / 52.31 | 12/12 |

Two 512-token prefills at test offsets 0 and 2048. Each receives 16 individual teacher-forced tokens then 15 chunks of 16. Score the next 256 labels (relative 513–768); PPL = exp(sum NLL / 512). These are regression cases, not blind evidence. Dashes mean the six-key suite was not repeated for that control. All 24 layers ran in FP32 with 14 query heads, two physical KV heads and width 64. FP16 denotes stored state. Timings include logits and cache work. No outlier removal; these short sequential timings are sensitive to process order and host contention.

## Cold continuation and retrieval

| Method | Cold PPL | Exact keys | Allocated MB 512 → 768 | Prefill ms/tok | Mean / median ms/tok |
| --- | --- | --- | --- | --- | --- |
| FP16 | 16.29766 | 12/12 | 6.291 → 9.437 | 5.441 | 101.36 / 63.05 |
| Naive4 | 18.36025 | 12/12 | 1.960 → 2.796 | 5.773 | 114.71 / 72.08 |
| KIVI4 | 16.27914 | 12/12 | 2.236 → 3.219 | 2.955 | 90.95 / 87.00 |
| H2O | 18.20877 | 12/12 | 2.230 → 2.230 | 5.657 | 128.90 / 84.11 |
| KIVI4+CPU | 16.27914 | — | 2.630 → 4.170 | 2.806 | 87.12 / 78.29 |
| Geom4 | 16.36280 | 12/12 | 2.630 → 4.170 | 4.968 | 833.41 / 60.30 |
| Geom+SafeEvict | 16.29309 | 12/12 | 2.206 → 2.206 | 2.498 | 66.12 / 56.24 |

Test offsets 16384 and 18432 have the same 512-label protocol, separate from the original passages, calibration and passkey backgrounds. Compare across methods **within** a column, not PPL across passages. KIVI4+CPU is the unrefined matched-backend timing and PPL control. No retrieval run for this extra control.

Twelve new four-digit keys, six per length, depths measured in filler tokens. The middle depth is replicated. Non-overlapping test backgrounds start at 20480; the original keys use the old 4096–7167 region. Each secret appears twice. The 24-layer causal prompt trace is shared within each weight configuration: feed the real rotated Q/K and V into a fresh cache per layer, then run the model on the separate question and greedily decode up to six tokens or four visible characters. Exact stripped match only. Correct answers do not establish that every needle row survived in every head.

| Length | Depth | Key | FP16 | KIVI4 | Geom4 | SafeEvict |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 10% | 2839 | 2839 | 2839 | 2839 | 2839 |
| 512 | 30% | 1760 | 1760 | 1760 | 1760 | 1760 |
| 512 | 50% | 0285 | 0285 | 0285 | 0285 | 0285 |
| 512 | 70% | 9314 | 9314 | 9314 | 9314 | 9314 |
| 512 | 90% | 6540 | 6540 | 6540 | 6540 | 6540 |
| 512 | 50% | 5197 | 5197 | 5197 | 5197 | 5197 |
| 1024 | 10% | 4078 | 4078 | 4078 | 4078 | 4078 |
| 1024 | 30% | 8956 | 8956 | 8956 | 8956 | 8956 |
| 1024 | 50% | 3671 | 3671 | 3671 | 3671 | 3671 |
| 1024 | 70% | 0532 | 0532 | 0532 | 0532 | 0532 |
| 1024 | 90% | 7418 | 7418 | 7418 | 7418 | 7418 |
| 1024 | 50% | 6295 | 6295 | 6295 | 6295 | 6295 |

## End-to-end serial latency and tile boundaries

**Severe short-run stalls.** Maxima on regression / cold calls: KIVI4 3096.52 / 207.53 ms; Geom4 11502.02 / 8143.23 ms. Host load was uncontrolled, with one-minute load averages over 200 and some concurrent test work. These delays are real observations. Their cause was not isolated; do not read a speedup ratio from the short-run table. The separate interleaved run below is the principal latency comparison.

| Method | Mean / median ms | p95 | Max | Boundary mean (4) | Other mean (124) | Process CPU mean / median |
| --- | --- | --- | --- | --- | --- | --- |
| KIVI4 | 158.66 / 55.55 | 210.89 | 4137.78 | 86.35 | 160.99 | 74.55 / 43.13 |
| KIVI4+CPU | 110.55 / 52.68 | 176.87 | 5371.83 | 76.35 | 111.65 | 54.00 / 37.55 |
| Geom4 | 131.39 / 56.04 | 131.49 | 2926.59 | 92.75 | 132.64 | 60.96 / 37.30 |

Two 64-step serial continuations, identical tokens for all methods. Rotate the method order per step and reverse on passage two; separate attention weights, shared read-only MLPs, norms and embedding. Count every step including promotions 32 and 64. P95 is nearest-rank. No exclusive CPU reservation. Four boundary observations cannot prove tail elimination. In v0.1.0 the 16 timed calls did not even cross a complete tile: the large mean–median gap alone did not identify repacking as its cause.

Arenas allocate separate contiguous packed bytes, FP16 endpoints and a fixed FP16 window. When full, grow by at least four tiles or a quarter of capacity, copying packed bytes only. At promotion quantize only newly completed rows. The exact path decodes both lanes in a compiled loop, appends the current token and calls standard SDPA with one shared FP32 workspace. No full-history append re-encoding; promotion temporaries, dense memory traffic and SDPA costs remain. The optional low-scratch path uses Q × per-channel K scale and probability × per-token V scale with additive offsets. A single post-output V multiplier would be wrong. Its different accumulation order is why the exact path was separately measured.

## Validation MSE and actual allocated bytes

Fresh WikiText validation offsets 9216–17423. One real 8208-token forward; three equally weighted layers (0, 11, 23). For each N, compare the 16 following rotated queries against only the stored prefix, not intervening tokens. FP64 softmax and V product on the FP32 trace are the reference. Restore value gauges before measuring coordinate MSE. No probes enter selection, scoring or the cache before measurement. Prefixes are nested, not four independent experiments.

| N | FP16 | Naive4 | KIVI4 | H2O | Geom4 | Geom+SafeEvict |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 4.408428e-08 | 0.006529269 | 0.0007402562 | 0.01364582 | 0.0004394912 | 0.0004438939 |
| 2048 | 4.379707e-08 | 0.007403435 | 0.0006570392 | 0.01746764 | 0.0004121435 | 0.001398742 |
| 4096 | 3.347794e-08 | 0.005908547 | 0.0007537252 | 0.01511271 | 0.0004968501 | 0.0005370618 |
| 8192 | 8.838131e-08 | 0.009655229 | 0.001651629 | 0.01679816 | 0.0005972926 | 0.0009427083 |

Geom4 had lower validation MSE than KIVI4 at 4/4 lengths; SafeEvict did at 3/4. The 2048-row capped result is worse than KIVI4. The three layer means do not establish per-head dominance.

## Cache and single-query attention on validation traces

| N | KIVI4 | KIVI4+CPU | Geom4 | Geom+SafeEvict |
| --- | --- | --- | --- | --- |
| 512 | 0.7586 / 0.5873 | 0.4696 / 0.2967 | 0.2968 / 0.2415 | 0.9687 / 0.5917 |
| 2048 | 1.8622 / 1.5543 | 0.8188 / 0.5225 | 0.7265 / 0.4428 | 2.4817 / 1.3792 |
| 4096 | 4.5370 / 4.0963 | 1.0445 / 0.7275 | 1.6532 / 1.2589 | 4.8287 / 2.9148 |
| 8192 | 7.9479 / 7.1186 | 1.9131 / 1.5213 | 1.6391 / 1.4581 | 21.6591 / 6.2829 |

Mean / median wall ms per layer including cache update and attention, 16 steps × three layers, projections excluded. These start on aligned lengths and do not measure a full 32-row promotion cycle. Timings include system pauses.

## Matched test-layer comparison (regression only)

| N | Method | Kept | MSE v0.1 → v0.2 | Prefill bytes v0.1 → v0.2 | Ratio | Bytes after 16 steps |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | KIVI4 | 512 | 0.00148035 → 0.00148035 | 93184 → 93184 | 2.81× | 101376 |
| 512 | Geom4 | 512 | 0.00103596 → 0.00103596 | 93184 → 109572 | 2.39× | 666628 |
| 512 | Geom+SafeEvict | 448 | 0.00120051 → 0.00102242 | 90112 → 91904 | 2.85× | 94656 |
| 2048 | KIVI4 | 2048 | 0.000453787 → 0.000453787 | 338944 → 338944 | 3.09× | 347136 |
| 2048 | Geom4 | 2048 | 0.000387635 → 0.000387635 | 338944 → 355332 | 2.95× | 2485252 |
| 2048 | Geom+SafeEvict | 1792 | 0.000404458 → 0.000904246 | 337920 → 333824 | 3.14× | 336576 |
| 4096 | KIVI4 | 4096 | 0.000335178 → 0.000335178 | 666624 → 666624 | 3.15× | 674816 |
| 4096 | Geom4 | 4096 | 0.000295008 → 0.000295008 | 666624 → 683012 | 3.07× | 4910084 |
| 4096 | Geom+SafeEvict | 3616 | 0.000324442 → 0.000714513 | 664576 → 662144 | 3.17× | 664896 |
| 8192 | KIVI4 | 8192 | 0.000958516 → 0.000958516 | 1321984 → 1321984 | 3.17× | 1330176 |
| 8192 | Geom4 | 8192 | 0.000452098 → 0.000452098 | 1321984 → 1338372 | 3.13× | 9759748 |
| 8192 | Geom+SafeEvict | 7264 | 0.000420805 → 0.00150697 | 1317888 → 1318784 | 3.18× | 1321536 |

The model workspace grows on demand for single-token calls. The final 16-token chunks do not force a resize; another single-token call can. The one-layer replay charges the entire reusable workspace after first use. Full-model numbers count it once across 24 layers. MB = 1,000,000 bytes. Storage includes slack, FP16 windows, codes, extrema, score state, positions and retained scratch. It excludes the allocator, model, Python objects and transient tensors. In this run the maximum first-step absolute error vs the same materialized PyTorch SDPA was 0. Fold-only last-position maximum over the vocabulary on one 128-token warm prefill: 5.627e-05. Process peak RSS 2521.0 MB is not attributable to any one cache.

## Selection, failed pilot and limitations

The first train-only fit used one natural continuation and selected 16 sinks / 256 recent. This preserved pilot (failed records) reached 12/12 on its separate new set but **11.81333** on the old PPL passages. Its low-scratch Geom4 PPL was 7.86227; paired mean / median 46.76 / 43.56 ms vs 43.25 / 41.13 ms. Neither the pilot nor the historical cases are held out for the final design.

After that failure the final selection kept the same four candidates and added a delayed-copy stress case using **train only**. Gauge fit: train 0–511, value-mode selection 512–1023. Natural continuation 1024:1793; separately prefill 1793:2305 and replay its first 257 tokens. Both use 16 chunks of 16 and 256 scored labels; minimize the combined NLL. This evaluates retention of earlier content directly. The replay is a constructed selection probe, not a test result. No secret or test passage was in the objective. The winning policy and cache source hashes were frozen before the new evaluation. No claims of corpus-level or distribution-independent wins.

| Sinks | Recent | Peak weight | Norm fraction | Natural NLL | Replay NLL | Sum |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 64 | 0.5 | 0.0625 | 878.5582 | 78.3855 | 956.9437 |
| 8 | 128 | 1.0 | 0.125 | 875.2621 | 106.6282 | 981.8903 |
| 12 | 192 | 2.0 | 0.125 | 877.7162 | 139.5060 | 1017.2221 |
| 16 | 256 | 1.0 | 0.0625 | 865.6924 | 197.1299 | 1062.8223 |

Frozen mix: [8, 64, 0.5, 0.0625]. We separate early sinks from rare marks and monitor shared-head loss and value leverage. These are design motivations, not a future-recall theorem. The middle score is cumulative attention mass / sharing heads plus weighted historical peak over all causal queries and sharing heads. Reserve a fraction of middle slots by the larger of K and V squared norms normalized by their middle means. Protect the recent window before ranking. At 512, store 448 survivors, including 8 FP16 sinks and at least 64 recent rows (of which at least 24 are FP16). A full aligned SafeEvict row costs 160 compressed or 512 FP16 bytes, plus 20 bytes for two heads' FP32 mass, FP16 peak and int32 position. Geo eviction prunes in batches on single-step overflow and may re-encode survivors. Caps are post-update row limits, not peak memory limits.

Local baselines: KIVI4 uses channel K across 32 rows, V across 32 features with FP16 endpoints; Naive4 uses symmetric per-row grids. H2O stores FP16 heavy hitters plus recent rows. Geom4 uses a folded RoPE-compatible lift and selected value maps, four sinks, 28 residual rows and one endpoint refinement. No comparisons with vendor kernels. Only unpadded CPU inference was tested.

## Reproduction and provenance

macOS-15.7.3-arm64-arm-64bit-Mach-O; torch 2.16.0; Transformers 5.27.1; one intra-op and one inter-op thread, OMP_NUM_THREADS=1, CUDA_VISIBLE_DEVICES empty, CPU tensors only. See the reviewer guide · [selection](selection.json) · [full model](r2_model.json) · [paired](r2_paired.json) · [validation](r2_validation.json) · [test-layer replay](r2_test.json).

- Model SHA-256: `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`
- Train: `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`
- Test: `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`
- Validation: `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c`
- Frozen selection: `2f0e70c5ad15b00cf2f8a3e87a98e7438cd0d966b15737f4ebcd19a5dc4dc2ee`
- Local kernel: `a9cd432ab54f6ebcba8342d5cb79f1c3d3895316bc23b2e8470285a3e8de03e1`
