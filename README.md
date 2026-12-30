# Mathematical Monographs & Arithmetic Tensor Geometry

**Shuang (Yoyo) Wu (吴双), Bank of China (中国银行)**  
[wushuang.nji@gmail.com](mailto:wushuang.nji@gmail.com) · [https://yoyo-wu98.github.io](https://yoyo-wu98.github.io)

**Release v3.0.0** · 43 standalone peer-audited manuscripts (1,018 pages) across five collections and 11 production Python engines in [`wheels/`](wheels/). Each manuscript includes a signed PDF, LaTeX source, a local source archive and verification material.

## Ready-to-Use Production Engines (`wheels/`)

Use Python 3.11+ for the full set. In a virtual environment, run `pip install wheels/*.whl` from this repository or use [the installer](wheels/install_all.sh) to check hashes before installation. The direct commands target the v3.0.0 GitHub Release assets once published. See [SHA-256 hashes and tested Python imports](wheels/README.md).

| Paper | Engine · source | Version | Direct installation |
| --- | --- | --- | --- |
| F01 | [`bw_precond`](frontier_papers/F01_bures_wasserstein_unified/bw_precond/bw_precond/) | 3.10.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/bw_precond-3.10.0-py3-none-any.whl` |
| A01 | [`kv_geom_cache`](atg_applied/A01_kv_geom_cache_engine/code/kv_geom_cache/) | 0.4.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/kv_geom_cache-0.4.0-py3-none-any.whl` |
| A02 | [`cheby_muon`](atg_applied/A02_cheby_muon_engine/code/cheby_muon/) | 0.4.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/cheby_muon-0.4.0-py3-none-any.whl` |
| A03 | [`lambert_rlvr`](atg_applied/A03_lambert_rlvr_engine/code/snapshot/lambert_rlvr/) | 0.3.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/lambert_rlvr-0.3.0-py3-none-any.whl` |
| A04 | [`geom_stabilizer`](atg_applied/A04_geom_stabilizer_engine/code/geom_stabilizer/) | 0.3.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/geom_stabilizer-0.3.0-py3-none-any.whl` |
| A05 | [`skip_cayley_ssm`](atg_applied/A05_skip_cayley_ssm_engine/code/skip_cayley_ssm/) | 0.3.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/skip_cayley_ssm-0.3.0-py3-none-any.whl` |
| A06 | [`tri_quant`](atg_applied/A06_tri_quant_engine/tri_quant/) | 0.2.1 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tri_quant-0.2.1-py3-none-any.whl` |
| A07 | [`dyadic_muon`](atg_applied/A07_dyadic_muon_engine/dyadic_muon/) | 0.3.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/dyadic_muon-0.3.0-py3-none-any.whl` |
| A08 | [`tt_shampoo`](atg_applied/A08_tt_shampoo_engine/tt_shampoo/) | 0.3.3 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/tt_shampoo-0.3.3-py3-none-any.whl` |
| A09 | [`ultrametric_router`](atg_applied/A09_ultrametric_router_engine/ultrametric_router/) | 0.4.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/ultrametric_router-0.4.0-py3-none-any.whl` |
| A10 | [`arb_tensor_engine`](atg_applied/A10_arb_tensor_engine/arb_tensor_engine/) | 0.3.0 | `pip install https://github.com/yoyo-wu98/mathematical-monographs/releases/download/v3.0.0/arb_tensor_engine-0.3.0-py3-none-any.whl` |

## Manuscripts

Select a title for the signed PDF, **Source** for the local pdfLaTeX archive or a verification scope for the corresponding checker or certificate. **Showcase** points to the companion website. Page counts refer to the signed PDFs.

### Core Monographs 01–09

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| P01 | [Volume-rank profiles, variance envelopes and changes of optimizer](papers/01_volume_rank_profiles/volume_rank_profiles.pdf) | 59 | [Showcase](https://yoyo-wu98.github.io/papers/paper01.html) · [Source](papers/01_volume_rank_profiles/volume_rank_profiles_arxiv.tar.gz) | [Interval covers, variance bounds and price checks](papers/01_volume_rank_profiles/anc/verify_paper1.py) |
| P02 | [Fixed-Step Gradient Descent Minimax Recovery: Reversed Gram Cones, Finite-Horizon Chain 2…201, and an Unconditional Asymptotic Window \[0.5317, 0.53691\]](papers/02_fixed_step_minimax_recovery/fixed_step_minimax_recovery.pdf) | 25 | [Showcase](https://yoyo-wu98.github.io/papers/paper02.html) · [Source](papers/02_fixed_step_minimax_recovery/fixed_step_minimax_recovery_arxiv.tar.gz) | [Finite-horizon recovery certificates (ZIP)](papers/02_fixed_step_minimax_recovery/zenodo_paper2_certificates.zip) |
| P03 | [When to Stop Gaussian Selection: Matched Weights and Polynomial Certificates](papers/03_gaussian_selection_sos/gaussian_selection_sos.pdf) | 28 | [Showcase](https://yoyo-wu98.github.io/papers/paper03.html) · [Source](papers/03_gaussian_selection_sos/gaussian_selection_sos_arxiv.tar.gz) | [Gaussian selection and spherical certificates](papers/03_gaussian_selection_sos/anc/verify_paper3.py) |
| P04 | [Gaussian Characterization by One-Step Logistic Deferral](papers/04_gaussian_logistic_deferral/gaussian_logistic_deferral.pdf) | 15 | [Showcase](https://yoyo-wu98.github.io/papers/paper04.html) · [Source](papers/04_gaussian_logistic_deferral/gaussian_logistic_deferral_arxiv.tar.gz) | [Logistic deferral identities and counterchecks](papers/04_gaussian_logistic_deferral/anc/verify_paper4.py) |
| P05 | [What Does Optimal Posterior Covariance Identify? Spectral Floors in Multi-Sender Persuasion](papers/05_posterior_covariance_persuasion/posterior_covariance_persuasion.pdf) | 25 | [Showcase](https://yoyo-wu98.github.io/papers/paper05.html) · [Source](papers/05_posterior_covariance_persuasion/posterior_covariance_persuasion_arxiv.tar.gz) | [Exact posterior-covariance witnesses](papers/05_posterior_covariance_persuasion/anc/verify_paper5.py) |
| P06 | [Affine fourth moments of polygons and simplex face cuts](papers/06_affine_thin_shell_variance/affine_thin_shell_variance.pdf) | 18 | [Showcase](https://yoyo-wu98.github.io/papers/paper06.html) · [Source](papers/06_affine_thin_shell_variance/affine_thin_shell_variance_arxiv.tar.gz) | [Polygon moments and simplex-cut certificates](papers/06_affine_thin_shell_variance/anc/verify_paper6.py) |
| P07 | [Freezing and two concentration windows in shrinking-power ℓ_{p_d}^d balls: Poisson–Dirichlet fragmentation, surface area and stretched-exponential ensembles](papers/07_nonconvex_highdim_geometry/nonconvex_highdim_geometry.pdf) | 12 | [Showcase](https://yoyo-wu98.github.io/papers/paper07.html) · [Source](papers/07_nonconvex_highdim_geometry/nonconvex_highdim_geometry_arxiv.tar.gz) | [Shrinking-power boundary diagnostics](papers/07_nonconvex_highdim_geometry/anc/verify_nonconvex_geometry.py) |
| P08 | [Affine thin shells at the simplex: local stability and boundary geometry](papers/08_highdim_thinshell_push/highdim_thinshell_push.pdf) | 14 | [Showcase](https://yoyo-wu98.github.io/papers/paper08.html) · [Source](papers/08_highdim_thinshell_push/highdim_thinshell_push_arxiv.tar.gz) | [Simplex stability and boundary checks](papers/08_highdim_thinshell_push/anc/verify_highdim_thinshell.py) |
| P09 | [Eventwise Adaptive Spectral Collapse, Non-Monotone Goodhart Reversals and Verification Budget Thresholds in Recursive Learning](papers/09_rsi_spectral_collapse_limits/rsi_spectral_collapse_theory.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/paper09.html) · [Source](papers/09_rsi_spectral_collapse_limits/rsi_spectral_collapse_theory_arxiv.tar.gz) | [Spectral collapse and budget simulations](papers/09_rsi_spectral_collapse_limits/anc/verify_rsi_limits.py) |

### Short Papers S01–S04

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| S01 | [Half-Interleavings of Floor Extensions: Summand Deletion and Cochain Rank Erosion](short_papers/01_cochain_interleaving/cochain_interleaving.pdf) | 14 | [Showcase](https://yoyo-wu98.github.io/papers/short01.html) · [Source](short_papers/01_cochain_interleaving/cochain_interleaving_arxiv.tar.gz) | [Exact cochain and rank calculations](short_papers/01_cochain_interleaving/verify_short1.py) |
| S02 | [Sharp Invariant-Graph Thresholds and Hidden-Return Horizons for Block Non-Normal Flows](short_papers/02_block_nonnormal_horizons/block_nonnormal_horizons.pdf) | 10 | [Showcase](https://yoyo-wu98.github.io/papers/short02.html) · [Source](short_papers/02_block_nonnormal_horizons/block_nonnormal_horizons_arxiv.tar.gz) | [Integer minors and hidden-return horizons](short_papers/02_block_nonnormal_horizons/verify_short2.py) |
| S03 | [Counting Extrema Under Fixed-Ranking Selection and Refresh](short_papers/03_rotating_simplex_reversals/rotating_simplex_reversals.pdf) | 11 | [Showcase](https://yoyo-wu98.github.io/papers/short03.html) · [Source](short_papers/03_rotating_simplex_reversals/rotating_simplex_reversals_arxiv.tar.gz) | [Exact three-type reversal certificates](short_papers/03_rotating_simplex_reversals/verify_short3.py) |
| S04 | [Three-Mode Heat Varentropy Reversals on the Two-Sphere](short_papers/04_sphere_heat_entropy_reversals/sphere_heat_entropy_reversals.pdf) | 5 | [Showcase](https://yoyo-wu98.github.io/papers/short04.html) · [Source](short_papers/04_sphere_heat_entropy_reversals/sphere_heat_entropy_reversals_arxiv.tar.gz) | [Whole-cell heat-flow bounds](short_papers/04_sphere_heat_entropy_reversals/verify_short4.py) |

### Frontier & Nonconvex Theory F01–F10

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| F01 | [Bures–Wasserstein transport for microscaled bilinear maps](frontier_papers/F01_bures_wasserstein_unified/unified_flagship.pdf) | 27 | [Showcase](https://yoyo-wu98.github.io/papers/f01.html) · [Source](frontier_papers/F01_bures_wasserstein_unified/unified_flagship_arxiv.tar.gz) | [Metric, codec and interval certificates](frontier_papers/F01_bures_wasserstein_unified/anc/verify_unified.py) |
| F02 | [Attention error under compression: Fisher variation, rotary symmetries and finite cache budgets](frontier_papers/F02_kv_cache_attention_geometry/kv_attention_geometry.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/f02.html) · [Source](frontier_papers/F02_kv_cache_attention_geometry/kv_attention_geometry_arxiv.tar.gz) | [Fisher error and rotary cache constraints](frontier_papers/F02_kv_cache_attention_geometry/anc/verify_kv_theory.py) |
| F03 | [Spectral descent under noise: bulk alignment and the BBP transition](frontier_papers/F03_spectral_muon_dynamics/spectral_muon_theory.pdf) | 57 | [Showcase](https://yoyo-wu98.github.io/papers/f03.html) · [Source](frontier_papers/F03_spectral_muon_dynamics/spectral_muon_theory_arxiv.tar.gz) | [Bulk identities, SVD and noise controls](frontier_papers/F03_spectral_muon_dynamics/anc/verify_muon_rmt.py) |
| F04 | [What a contractive state can remember: Non-normal products, selective erasure and known-mask routing](frontier_papers/F04_nonnormal_ssm_attention_limits/ssm_attention_limits.pdf) | 49 | [Showcase](https://yoyo-wu98.github.io/papers/f04.html) · [Source](frontier_papers/F04_nonnormal_ssm_attention_limits/ssm_attention_limits_arxiv.tar.gz) | [State products, leakage and masking](frontier_papers/F04_nonnormal_ssm_attention_limits/anc/verify_ssm_theory.py) |
| F05 | [Symmetric thin-shell variance: quadratic stability of the cross-polytope and linear stability of the cube](frontier_papers/F05_symmetric_thinshell_crosspolytope/symmetric_thinshell_crosspolytope.pdf) | 16 | [Showcase](https://yoyo-wu98.github.io/papers/f05.html) · [Source](frontier_papers/F05_symmetric_thinshell_crosspolytope/symmetric_thinshell_crosspolytope_arxiv.tar.gz) | [Symmetric-body stability screens](frontier_papers/F05_symmetric_thinshell_crosspolytope/anc/verify_symmetric_thinshell.py) |
| F06 | [Verification compute and the timing of reward hacking](frontier_papers/F06_rlvr_verification_spectral_collapse/rlvr_verification_spectral_collapse.pdf) | 34 | [Showcase](https://yoyo-wu98.github.io/papers/f06.html) · [Source](frontier_papers/F06_rlvr_verification_spectral_collapse/rlvr_verification_spectral_collapse_arxiv.tar.gz) | [Verification thresholds and timing](frontier_papers/F06_rlvr_verification_spectral_collapse/anc/verify_rlvr_collapse.py) |
| F07 | [Tikhonov-damped polar descent under noise: The bulk cost and a sharp polynomial degree threshold](frontier_papers/F07_bures_muon_spectral_snr/bures_muon_spectral_snr.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/f07.html) · [Source](frontier_papers/F07_bures_muon_spectral_snr/bures_muon_spectral_snr_arxiv.tar.gz) | [Polar damping and spectral thresholds](frontier_papers/F07_bures_muon_spectral_snr/anc/verify_bures_muon.py) |
| F08 | [Spectral selection and curvature drift in damped polar descent](frontier_papers/F08_nonconvex_polar_landscape_eos/nonconvex_polar_landscape_eos.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/f08.html) · [Source](frontier_papers/F08_nonconvex_polar_landscape_eos/nonconvex_polar_landscape_eos_arxiv.tar.gz) | [Curvature drift and mode selection](frontier_papers/F08_nonconvex_polar_landscape_eos/anc/verify_nonconvex_polar.py) |
| F09 | [Attention sinks under learned gain: freezing, optimizer clocks and the soft-cap fold](frontier_papers/F09_nonconvex_attention_sink_bifurcation/nonconvex_attention_sink_bifurcation.pdf) | 20 | [Showcase](https://yoyo-wu98.github.io/papers/f09.html) · [Source](frontier_papers/F09_nonconvex_attention_sink_bifurcation/nonconvex_attention_sink_bifurcation_arxiv.tar.gz) | [Gain, sink and fold diagnostics](frontier_papers/F09_nonconvex_attention_sink_bifurcation/anc/verify_attention_sink.py) |
| F10 | [Polar descent on deep matrix products: First passage, balance and the geometry of a two-step return](frontier_papers/F10_nonconvex_deep_residual_muon_dynamics/nonconvex_deep_residual_muon_dynamics.pdf) | 19 | [Showcase](https://yoyo-wu98.github.io/papers/f10.html) · [Source](frontier_papers/F10_nonconvex_deep_residual_muon_dynamics/nonconvex_deep_residual_muon_dynamics_arxiv.tar.gz) | [First passage and two-step returns](frontier_papers/F10_nonconvex_deep_residual_muon_dynamics/anc/verify_deep_residual_muon.py) |

### Arithmetic Tensor Geometry — Theory T01–T10

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| T01 | [All-Orders Orbit Floors for Multi-Mode Matrix Chains: The Local 1/4 Bures–Riccati Sweep Rate at Depth Three and a Four-Term Transport Hierarchy with Holonomy](atg_theory/T01_bures_strassen_3way_quant/T01_bures_strassen_3way_quant.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/t01.html) · [Source](atg_theory/T01_bures_strassen_3way_quant/T01_bures_strassen_3way_quant_arxiv.tar.gz) | [Orbit floors and transport sweeps](atg_theory/T01_bures_strassen_3way_quant/anc/verify_t01.py) |
| T02 | [Two-Error Arithmetic Dynamics: Rounding-Induced Cycles, Polar Steps and the Precision of Exact Replay](atg_theory/T02_two_error_arithmetic_dynamics/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/t02.html) · [Source](atg_theory/T02_two_error_arithmetic_dynamics/paper_arxiv.tar.gz) | [Finite rounding and cycle replay](atg_theory/T02_two_error_arithmetic_dynamics/anc/verify_t02.py) |
| T03 | [Mean Width of Random Placed Tensors: A Thin-Shell Transition and a Geometric–Spectral Bridge](atg_theory/T03_random_placed_tensor_thinshell/paper.pdf) | 21 | [Showcase](https://yoyo-wu98.github.io/papers/t03.html) · [Source](atg_theory/T03_random_placed_tensor_thinshell/paper_arxiv.tar.gz) | [Tensor width and shell witnesses](atg_theory/T03_random_placed_tensor_thinshell/anc/verify_t03.py) |
| T04 | [Joint Rank Expansion of Kronecker Powers under a Shared Coordinate Cache](atg_theory/T04_causal_placed_tensor_ssm/paper.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/t04.html) · [Source](atg_theory/T04_causal_placed_tensor_ssm/paper_arxiv.tar.gz) | [Joint ranks and cache witnesses](atg_theory/T04_causal_placed_tensor_ssm/anc/verify_t04.py) |
| T05 | [Spectral Envelopes, Vector Budget Transport, and Coordination Gaps in Multi-Agent Verification and Information Design](atg_theory/T05_tensor_spectra_multiagent_rlvr/T05_tensor_spectra_multiagent_rlvr.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/t05.html) · [Source](atg_theory/T05_tensor_spectra_multiagent_rlvr/T05_tensor_spectra_multiagent_rlvr_arxiv.tar.gz) | [Budget transport and coordination](atg_theory/T05_tensor_spectra_multiagent_rlvr/anc/verify_t05.py) |
| T06 | [Rectangular Krylov Windows, Conditional-Sphere Half-Degree Laws, and Sub-BBP Restart Exponents for Spiked Random Tensors](atg_theory/T06_spiked_random_tensors_strassen/paper.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/t06.html) · [Source](atg_theory/T06_spiked_random_tensors_strassen/paper_arxiv.tar.gz) | [Krylov filtering and restart checks](atg_theory/T06_spiked_random_tensors_strassen/anc/verify_t06.py) |
| T07 | [Heterogeneous Byzantine Frontiers, Finite-Memory Error Feedback, and Exact Aggregation Tradeoffs in Distributed Optimization](atg_theory/T07_local_global_distributed_opt/T07_local_global_distributed_opt.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/t07.html) · [Source](atg_theory/T07_local_global_distributed_opt/T07_local_global_distributed_opt_arxiv.tar.gz) | [Aggregation and error-feedback bounds](atg_theory/T07_local_global_distributed_opt/anc/verify_t07.py) |
| T08 | [Quenched Prefix Information in Capped Gaussian Trees: Tied Bottlenecks and Sharp List Coverage in Ultrametric Attention](atg_theory/T08_tropical_ultrametric_attention/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/t08.html) · [Source](atg_theory/T08_tropical_ultrametric_attention/paper_arxiv.tar.gz) | [Gaussian-tree prefix coverage](atg_theory/T08_tropical_ultrametric_attention/anc/verify_t08.py) |
| T09 | [Kronecker and Tensor-Train Preconditioning Obstructions: Bond-2 Transitions, Marginal-Power Envelopes, and Rank–Bit Frontiers](atg_theory/T09_kronecker_tt_precond_obstructions/paper.pdf) | 17 | [Showcase](https://yoyo-wu98.github.io/papers/t09.html) · [Source](atg_theory/T09_kronecker_tt_precond_obstructions/paper_arxiv.tar.gz) | [Product metrics and rank–bit bounds](atg_theory/T09_kronecker_tt_precond_obstructions/anc/verify_t09.py) |
| T10 | [Finite-Precision Polar Iteration: Observation Thresholds, Rounded Cycles and Exact Replay With Sharp Error Bounds for Second-Kind Chebyshev Filters](atg_theory/T10_arithmetic_bit_complexity_solvers/paper.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/t10.html) · [Source](atg_theory/T10_arithmetic_bit_complexity_solvers/paper_arxiv.tar.gz) | [Polar iteration and Chebyshev error](atg_theory/T10_arithmetic_bit_complexity_solvers/verify_t10.py) |

### Arithmetic Tensor Geometry — Applied & Tool Optimization A01–A10

| ID | Manuscript (PDF) | Pages | Links | Verification scope |
| --- | --- | --- | --- | --- |
| A01 | [What survives a four-bit KV cache? A CPU study of scaling, eviction and sparse reads](atg_applied/A01_kv_geom_cache_engine/paper/paper.pdf) | 25 | [Showcase](https://yoyo-wu98.github.io/papers/a01.html) · [Source](atg_applied/A01_kv_geom_cache_engine/paper_arxiv.tar.gz) | [Compression, eviction and cache traces](atg_applied/A01_kv_geom_cache_engine/code/verify_a01.py) |
| A02 | [ChebySoftPolarMuon: Routing with a Split-Half Variance Estimate — Signal Scale, Residuals and the Cost of Chebyshev Filtering in Matrix Optimization](atg_applied/A02_cheby_muon_engine/paper/paper.pdf) | 26 | [Showcase](https://yoyo-wu98.github.io/papers/a02.html) · [Source](atg_applied/A02_cheby_muon_engine/paper_arxiv.tar.gz) | [Split-gradient filtering and residuals](atg_applied/A02_cheby_muon_engine/code/verify_a02.py) |
| A03 | [Lambert-RLVR: When Does Another Check Pay? Serial Search, Prefix Ranking and Reference Alarms](atg_applied/A03_lambert_rlvr_engine/paper/paper.pdf) | 23 | [Showcase](https://yoyo-wu98.github.io/papers/a03.html) · [Source](atg_applied/A03_lambert_rlvr_engine/paper_arxiv.tar.gz) | [Search budgets and reference alarms](atg_applied/A03_lambert_rlvr_engine/code/verify_a03.py) |
| A04 | [geom_stabilizer: Fold-Safe Learned QK-Norm, Momentum Depth-Scaled Polar Optimization, and Soft-Triggered Edge-of-Stability Damping for Deep Transformers](atg_applied/A04_geom_stabilizer_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a04.html) · [Source](atg_applied/A04_geom_stabilizer_engine/paper_arxiv.tar.gz) | [Gain guards, damping and trace checks](atg_applied/A04_geom_stabilizer_engine/code/verify_a04.py) |
| A05 | [Skip-Cayley-SSM: When Should a Cache Admission Freeze Recurrent Memory? Conditional Risk and Fixed-Budget Tests](atg_applied/A05_skip_cayley_ssm_engine/paper/paper.pdf) | 28 | [Showcase](https://yoyo-wu98.github.io/papers/a05.html) · [Source](atg_applied/A05_skip_cayley_ssm_engine/paper_arxiv.tar.gz) | [Memory admission and paired risk tests](atg_applied/A05_skip_cayley_ssm_engine/code/verify_a05.py) |
| A06 | [When a Balanced Basis Fails at Four Bits: Tracing Decoder Error to Value and Output Projections](atg_applied/A06_tri_quant_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a06.html) · [Source](atg_applied/A06_tri_quant_engine/paper_arxiv.tar.gz) | [Four-bit projection error and balances](atg_applied/A06_tri_quant_engine/code/verify_a06.py) |
| A07 | [What Does Wide Polar Repair Buy? A Two-Store Audit of Low-Precision Muon](atg_applied/A07_dyadic_muon_engine/paper/paper.pdf) | 22 | [Showcase](https://yoyo-wu98.github.io/papers/a07.html) · [Source](atg_applied/A07_dyadic_muon_engine/paper_arxiv.tar.gz) | [Momentum and weight-store audits](atg_applied/A07_dyadic_muon_engine/code/verify_a07.py) |
| A08 | [tt_shampoo: Two-Product Solves, Spectral Diagnostics, and the Limits of Learning a Second Channel](atg_applied/A08_tt_shampoo_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a08.html) · [Source](atg_applied/A08_tt_shampoo_engine/paper_arxiv.tar.gz) | [Tensor-train solves and diagnostics](atg_applied/A08_tt_shampoo_engine/code/verify.py) |
| A09 | [Sparse Reads and Expert Balance: What Does Binary Routing Add?](atg_applied/A09_ultrametric_router_engine/paper/paper.pdf) | 24 | [Showcase](https://yoyo-wu98.github.io/papers/a09.html) · [Source](atg_applied/A09_ultrametric_router_engine/paper_arxiv.tar.gz) | [Prefix routing and expert balance](atg_applied/A09_ultrametric_router_engine/code/verify_a09.py) |
| A10 | [When a Complete Hedge Does Not Fill: Finite-State Placement, Tariff Uncertainty and Inventory Risk on Displayed Books](atg_applied/A10_arb_tensor_engine/paper/paper.pdf) | 28 | [Showcase](https://yoyo-wu98.github.io/papers/a10.html) · [Source](atg_applied/A10_arb_tensor_engine/paper_arxiv.tar.gz) | [Finite-state placement and book replay](atg_applied/A10_arb_tensor_engine/code/verify.py) |

## Quick local verification

Run from the repository root. The first check needs Python 3.11+; the S02 checker uses only the standard library. The [wheel guide](wheels/README.md) includes a live API smoke test for all eleven packages.

```bash
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONDONTWRITEBYTECODE=1 COPYFILE_DISABLE=1
./wheels/install_all.sh --local --check
python3 -m json.tool .zenodo.json >/dev/null
python3 -B short_papers/02_block_nonnormal_horizons/verify_short2.py
```

### Rebuild F01 (R4b, 27 pages)

This uses pdfLaTeX with AMS packages, geometry and array, plus Poppler’s `pdfinfo`. Both passes run in a temporary directory. The two figure PDFs are inputs, not additional manuscripts.

```bash
(
  set -eu
  work=$(mktemp -d "${TMPDIR:-/tmp}/f01.XXXXXXXX")
  trap 'rm -rf "$work"' EXIT
  tar -xzf frontier_papers/F01_bures_wasserstein_unified/unified_flagship_arxiv.tar.gz -C "$work"
  cd "$work"
  for pass in 1 2; do
    pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode unified_flagship.tex
    if grep -Ei '^!|warning:|undefined (references|citations)' unified_flagship.log; then exit 1; fi
  done
  pdfinfo unified_flagship.pdf | grep -E '^Pages:[[:space:]]+27[[:space:]]*$'
)
```

### Replay the F01 engine certificate

Use a CPU environment with PyTorch, NumPy, mpmath and pytest. The locked R12 verifier expects its original directory names. The ZIP supplies the matching source snapshot; this command reconstructs that layout temporarily and checks 533 predicates.

```bash
(
  set -eu
  engine=frontier_papers/F01_bures_wasserstein_unified/bw_precond
  work=$(mktemp -d "${TMPDIR:-/tmp}/bw_r12.XXXXXXXX")
  trap 'rm -rf "$work"' EXIT
  mkdir "$work/track_c_engine"
  cp -R "$engine/evidence" "$work/"
  cp "$engine"/bw_precond-3.10.0* "$work/track_c_engine/"
  python3 -B -m zipfile -e "$engine/bw_precond-3.10.0.zip" "$work/track_c_engine"
  python3 -B "$work/evidence/verify_r12.py" --engine-only
)
```

### What the checks cover

The release checks compare PDF hashes, author lines and page counts, rebuild the 43 archives with two pdfLaTeX passes and test imports from the installed wheels. The table links describe the scope of each research verifier. Some original certificates bind review-only files, historical logs or project-relative inputs, including F01’s full research replay. Those inputs are not all part of the public archives. The checks above do not rerun training or establish the analytic proofs.

## License

[MIT](LICENSE) for code, engines and verifiers. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for manuscripts, LaTeX sources and PDFs.
