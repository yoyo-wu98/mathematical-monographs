# bw_mlx 0.3.0

A local Apple Silicon decoder and native MLX weight-only quantizer for Qwen2.5 and Llama 3.2. The runtime depends only on MLX and Python ≥3.11. It does not import Torch, NumPy, Transformers or a tokenizer extension. No model downloads.

## NVFP4 v0.3.0

See the [matched NVFP4 tables](benchmarks/NVFP4_OPT.md), [raw NVFP4 measurements](benchmarks/nvfp4_opt_results.json) and [NVFP4 chart](benchmarks/nvfp4_opt_chart.svg).

```sh
SRC=../02_mxfp4_rotation/.cache/scale_models/qwen2.5-3b
python3 -B -m bw_mlx quantize --model "$SRC" --mode nvfp4 --method nvfp4_e4m3_clip --out q3_nvfp4_e4m3
python3 -B -m bw_mlx generate --model q3_nvfp4_e4m3 --prompt "The three main differences between a river and a lake are" --max-tokens 128
```

* **Root finding in native MLX 0.32.1 NVFP4:** MLX stores raw per-16-weight FP8 `E4M3` scales (`0..127`, non-NaN `0.0..480.0`) without an outer per-tensor scale. Over 95% of blocks in Qwen2.5-0.5B and 3B land in the `E4M3` subnormal ramp (`u = 1..7`), and `3.63%` of 3B blocks (`5.96%` in `gate_proj`, `7.39%` in `up_proj`) underflow to exact zero (`u = 0`).
* **`nvfp4_e4m3_clip` (recommended for NVFP4; `Max κ = 1.0`, zero coordinate fold, zero runtime overhead, exact `1.74 GB` weights on 3B):** searches discrete FP8 `E4M3` scale offsets `{-8..-1, 0, +1, +2}` (plus explicit `0`) per 16-weight block under activation-energy weighting on Metal. On Qwen2.5-3B (`5.5 s` build), it rescues **6.67M / 6.99M** (`95.4%`) zero-wiped blocks, cuts WikiText-2 PPL from **`15.708 → 14.709`** (`+50.1%` gap closed, `8/8` windows won, `0/8` reversals) and Python from **`2.540 → 2.420`** (`+52.1%` gap closed, `7/8` won, `0/8` reversals) — beating both Apple MLX default NVFP4, SmoothQuant (`15.744`), and even larger `1.93 GB` Affine 4-bit (`bw_fold`, `15.065` WT2). On Qwen2.5-0.5B (`1.4 s` build), WT2 drops from **`30.133 → 26.257`** (`+50.4%`) and Python from **`4.116 → 3.600`** (`+52.3%`), `8/8` wins and `0/8` reversals on both domains.
* **Honest controls:** `nvfp4_lift` (exact bit-for-bit power-of-two scalar fold, `0.0` pre-pack BF16 drift, `Max κ = 1.0`) eliminates subnormals but worsens 3B WT2 (`15.708 → 16.048`) because peak-fitting normal `E4M3` scales removes accidental subnormal clipping. `nvfp4_e4m3` (adding 16-column block-local damped Hessian feedback) takes 3× longer (`16.4 s`) and degrades 3B WT2 (`14.709 → 15.241`), confirming pure diagonal `E4M3` search generalizes better on 128 calibration tokens.

## MXFP4 v0.2.0

See the [matched tables](benchmarks/MXFP4_OPT.md), [raw measurements](benchmarks/mxfp4_opt_results.json), [chart](benchmarks/mxfp4_opt_chart.svg) and [layer diagnostics](benchmarks/mxfp4_fold_diagnostic.json). The older tables and demo below are v0.1.0 history. Use a fresh destination.

```sh
SRC=../02_mxfp4_rotation/.cache/scale_models/qwen2.5-3b
python3 -B -m bw_mlx quantize --model "$SRC" --method mxfp4_e8m0_clip --out q3_steps
python3 -B -m bw_mlx benchmark --model "$SRC" --modes mxfp4 --method mxfp4_e8m0 --out q3_local.json
# Experimental only: CPU BF16 equivalence failed.
python3 -B -m bw_mlx quantize --model "$SRC" --method bw_mxfp4_opt --allow-bf16-drift --out q3_experiment
```

All new methods require MXFP4. The exponent search runs offline on Metal. Models use native MLX uint32 packed weights and uint8 scales; the decoder has no rotation, Hessian or fold kernels. A second head increases storage, not the number of projection operations. The Python conversion API is low-level; the CLI requires explicit opt-in for both experimental rotations.

* `mxfp4_rot`: deterministic column signs (seed 41), then normalized Walsh–Hadamard blocks of 128 for width 896 or 2048 for width 2048. For row activations, E becomes EQ, the RMS gain g moves into each consumer as W diag(g) Q, and residual writers become Qᵀ W with bias b Q. Output uses a separate (E diag(g_final)) Q when tied. Keeping EQ tied would be incorrect for nonuniform final gains. The serialized configuration records the untie.
* `mxfp4_e8m0_clip`: take the actual native exponent and packed codes and score offsets 0, −1, −2 and +1 per row-group. Use mean squared calibration activations as weights. In [MLX 0.32.1 Metal](https://github.com/ml-explore/mlx/blob/v0.32.1/mlx/backend/metal/kernels/fp_quantized.h#L2007-L2037), for ordinary nonzero blocks the maximum magnitude divided by 6 goes to [rounded log2](https://github.com/ml-explore/mlx/blob/v0.32.1/mlx/backend/metal/kernels/fp8.h#L47-L63), not ceiling. A peak of 6.05 still has scale 1. The next FP32 boundary is 6√2. Testing +1 matters when native rounding already saturates the largest weights. E2M1 saturates at ±6 and rounds ties to even. Code 0 scales retain the native result.
* `mxfp4_e8m0`: after that diagonal screen, perform sequential 32-column feedback at the selected scale. H = XᵀX/n + λI within each group; λ = 0.1 × max(mean diagonal, 1e−12). For UᵀU = H⁻¹, subtract (current − quantized) × U[i,j]/U[i,i] from all remaining columns j. Compare native, screened and feedback candidates by exact damped block quadratic; ties favor native. No inter-block feedback or global Hessian optimum is claimed. Tied embeddings are scored as output heads; standalone input lookup tables use native packing.
* `bw_mxfp4_opt`: rotation, then the native-projection-error grid on V→O and up→down with dyadic multipliers {½,1,2}, then the guarded E8M0 + GPTQ pass. Calibration runs on the corresponding dense rotated blocks, using folded inputs for the affected consumers. Max/min ≤ 4 on each inserted diagonal and ‖Qv‖₂ = ‖v‖₂ in exact arithmetic. Neither bound controls pretrained gains, activation Jacobians, or final PPL. The legacy `bw_fold` still uses ±6 log2 limits and is **not** a κ ≤ 4 method.
* `sq_cap4` is a diagnostic: leave the four continuous `sq_fold` directions unchanged and clip each to [c/2,2c] around the nearest power of two to its geometric mean. If X becomes XD and W becomes WD⁻¹, a packed weight error Δ produces XDΔᵀ. A high scale ratio can combine large activation multipliers with severe rounding of small columns. The cap bounds relative stretch, but it does not ensure a good exponent choice. The separate layer diagnostic fixes the dense embedding, evaluates one block at a time with the same dense input, and also propagates packed outputs. It does not reproduce the separate Track E full/low-rank experiment.

**Preflight failure:** before quantization the original seven-token probe on CPU had BF16 max |Δlogit| 2.73046875 / 1.375 (0.5B / 3B). FP32 controls using the same checkpoint values were 0.000392437 / 0.002191782. The 0.02 BF16 gate fails both. FP32 tests the algebra, not the BF16 promise. Non-dyadic mixing and absorbing gains move rounding boundaries. The experimental rows are retained for diagnosis, not certified exports.

### Reproduce v0.2

```sh
mkdir -p .work
export TMPDIR="$PWD/.work" HF_HOME="$PWD/.work/hf" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python3 -B tests/rotation_audit.py .work/preflight.json  # nonzero on BF16 failure
# Inspect failures. Only for explicit diagnostic replication after the FP32 controls pass:
python3 -B benchmarks/mxfp4_opt.py --research --audit .work/preflight.json --out .work/replay.json
python3 -B -m unittest discover -s tests -v
```

The measured matrix uses all nine methods per checkpoint, including the two extra controls. Source hashes are checked on resume. The report renderer and fold diagnostic read the shipped results path. Serialization uses a temporary directory when free space permits; the benchmark can use an in-memory safetensors stream if a temporary export would consume the 18 GB reserve. Such rows are identified by `serialization` in JSON. No background jobs or online calibration are required.

## Try it on this Mac

From `/Users/yoyow/Documents/New project 3/industry_projects/bw_mlx`:

```sh
/opt/homebrew/bin/python3 -m bw_mlx generate --model demo_qwen25_3b_mxfp4_bw --prompt "The three main differences between a river and a lake are" --max-tokens 128
/opt/homebrew/bin/python3 -m bw_mlx chat --model demo_qwen25_3b_mxfp4_bw --max-tokens 128 --temperature 0.7 --top-p 0.9 --seed 42
```

These are **base checkpoints**, not instruction-tuned assistants. Chat uses a simple User/Assistant text transcript and re-prefills history at the next turn. It can invent subsequent turns. Use `/reset` or `/quit`. For code use generate with a prefix. Greedy is the default.

```sh
/opt/homebrew/bin/python3 -m bw_mlx quantize --model ../02_mxfp4_rotation/.cache/replay --mode affine --method bw_fold --out q05_affine
/opt/homebrew/bin/python3 -m bw_mlx quantize --model ../02_mxfp4_rotation/.cache/scale_models/qwen2.5-3b --mode nvfp4 --method bw_fold --out q3_nvfp4
/opt/homebrew/bin/python3 -m bw_mlx benchmark --model ../02_mxfp4_rotation/.cache/replay --modes mxfp4,nvfp4,affine --out q05_new.json
/opt/homebrew/bin/python3 -m bw_mlx benchmark --model ../02_mxfp4_rotation/.cache/scale_models/qwen2.5-3b --modes mxfp4,nvfp4,affine --out q3_new.json
```

Point `--cache` at the local corpus root if not an ancestor of the dense checkpoint. Output paths must be new. For 0.5B use `replay` for weights, not the partial checkpoint in `qwen`; only the latter's tokenizer files are used. Single-file and indexed sharded HF safetensors are supported. The exported folder uses an MLX-specific layout, not a Transformers quantization format. Keep its JSON files together with model.safetensors.

## What runs

- Byte-level BPE from the supplied tokenizer JSON. Unicode category splitting follows the two cached split patterns. By default `encode` does not insert special tokens; generation adds the Llama BOS. Qwen's NFC normalization can change decomposed input. Streaming uses incremental UTF-8 decoding.
- Dense and packed paths share the decoder: RMSNorm, non-interleaved RoPE (including Llama 3 frequency scaling), causal GQA via MLX SDPA, SwiGLU, optional biases and tied embeddings. Cache grows in 128-token increments. Every packed variant includes an embedding and a tied or separate output head. Every Linear uses the same native QuantizedLinear or Linear as its respective baseline. No scale tensor or activation transform is read from the search audit at inference.
- 4 bits only: MXFP4 groups of 32, NVFP4 groups of 16, affine groups of 32. The model stores packed uint32 plus native scale arrays, affine group offsets and original projection biases. Staging nn.quantize by block avoids simultaneous full packed and dense copies. Reload constructs a matching graph and strictly replaces the parameters with mx.load tensors. Timed reload includes materialization, not tokenizer construction or interpreter startup.
- No training. The four fold edges are input norm → Q/K/V, post-attention norm → gate/up, up → down, V → O. With activation multiplier s, the producer's output rows and bias multiply by s and consumer columns divide by s. In GQA the same KV-head/channel scale is repeated across its associated contiguous query heads. K/Q are not transformed at the V → O edge. The up edge is linear through multiplication by the unchanged SiLU gate.

### Scale direction matters

The literal specification places D = sqrt(activation statistic / weight statistic) on **activations**. `sq_fold` uses absolute peaks and `bw_cs_diag` uses RMS, with s = D. For the latter, D is the fourth root of a ratio of diagonal second moments. The local bw_precond/solvers.py and layers.py instead define D as a **weight** multiplier. We therefore also measure `sq_weight` (classic SmoothQuant α=0.5) and `cs_weight` (CS direction) with s = 1/D. The second set is supplemental, not substituted for the first. Continuous folds are algebraically equivalent before quantization, but BF16 rounding can change logits. The direct continuous methods are not recommended defaults.

### What the calibration guarantee covers

For each block collect dense inputs from the identical two calibration sequences. For each shared site, pool moments across consumers and GQA replicas. The BW search uses the centered, BF16-exact dyadic projection of (act_rms / weight_rms)^γ, γ = 0, −¼, −½, ¼, ½; round log2 scales to integers limited to ±6. Identity is explicit. This is a finite tied-exponent grid, not unconstrained optimization. It includes both directions. The read-only bw_precond law is implemented in MLX, not loaded via Torch.

First choose downstream scales, then evaluate the upstream producers including their proposed row multipliers. Score each scale using the actual mode's mx.quantize/dequantize and the full FP32 squared projected output error on captured inputs, undoing any producer row multiplier when comparing in original coordinates. After the grid, screen independent row-group clips at 1, 0.875 and 0.75 of the group absolute maximum by activation-energy-weighted quantization error. Accept each resulting row only if its actual projected error improves. Revert both sites when either guarded site would exceed its untouched baseline. Clipping is lossy and is deliberately excluded from dry fold equality tests.

This guards **local linear projection MSE** for the measured inputs. It does not certify end-to-end attention/MLP error, perplexity, quality on other samples, a globally optimal scale/clip combination, or identical wall-clock latencies. The folded inference graph has no additional operations. Timing differences between same-format methods include noise, scheduling and thermal effects.

## Reproduce v0.1 protocol

```sh
mkdir -p .work
TMPDIR="$PWD/.work" HF_HOME="$PWD/.work/hf" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3 -m unittest discover -s tests -v
/opt/homebrew/bin/python3 benchmarks/run.py --out new_benchmarks --demo new_demo
/opt/homebrew/bin/python3 benchmarks/report.py new_benchmarks
TMPDIR="$PWD/.work" ../.venv/bin/python -B -c "from setuptools.build_meta import build_wheel; print(build_wheel('dist'))"
```

Use the local .venv interpreter for Transformers reference creation only (override with HF_PYTHON), and Homebrew Python with MLX 0.32.1 for inference. The CPU reference is an unmodified eager Transformers forward with BF16 parameters and activations. Default dense MLX CPU forward mirrors the ARM BF16 dot reduction using 32 FP32 lanes, a wide RMS sum and explicit mixed-precision attention. This slower validation path is separate from cached decoding and Metal. The strict test compares every logit on a fixed seven-token sequence with a threshold of 0.01. The stock fast CPU kernel path is measured separately and did **not** meet that tolerance (0.34375 max); FP32 is never counted as a BF16 pass. Do not extrapolate one sequence to every length, backend or Torch build. Run `python3 tests/fold_audit.py` for pre-clip, pre-quantization full-vocabulary drift, including continuous baselines.

See [measured tables and verbatim examples](benchmarks/RESULTS.md), [raw JSON](benchmarks/m4pro_real_results.json) and [chart](benchmarks/mlx_benchmark_chart.svg). Each primary run includes three timed greedy traces of 63 post-prefill tokens after six warm-up tokens, no EOS stopping for timing. Report median synchronous tokens/s, not mean instantaneous rates. The first token is charged to prefill; text rendering is excluded. No concurrency with another variant; gc.collect and mx.clear_cache between runs. Memory is decimal GB from MLX allocator counters, not process RSS or total system usage. Build time includes dense calibration, search and packing but excludes loading the source and writing the output. Every packed row was serialized; transient exports other than the demo are discarded.

Calibration: first 64 Qwen tokens each from WikiText-2 raw train and code.json's first eligible Python file. Evaluation: first 8 non-overlapping 256-token windows of the raw test stream plus eight distinct-repository files from code900.json, one 256-token prefix per file. No shared calibration/eval token 16-grams. Windows reset context; teacher-forced cross-entropy uses 255 targets per window. This is a small prefix benchmark (2,040 targets per domain), not full-corpus PPL, and does not establish absence from pretraining. All source IDs, split hashes, per-window losses, calibration decisions and completions are in the JSON. Code samples can include comments and license headers. No generated code was executed.
