# bw_mlx 0.1.0

A local Apple Silicon decoder and native MLX weight-only quantizer for Qwen2.5 and Llama 3.2. The runtime depends only on MLX and Python ≥3.11. It does not import Torch, NumPy, Transformers or a tokenizer extension. No model downloads.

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
- Dense and packed paths share the decoder: RMSNorm, non-interleaved RoPE (including Llama 3 frequency scaling), causal GQA via MLX SDPA, SwiGLU, optional biases and tied embeddings. Cache grows in 128-token increments. The quantized embedding and tied output head are included in every packed variant. Every Linear uses the same native QuantizedLinear or Linear as its respective baseline. No scale tensor or activation transform is read from the search audit at inference.
- 4 bits only: MXFP4 groups of 32, NVFP4 groups of 16, affine groups of 32. The model stores packed uint32 plus native scale arrays, affine group offsets and original projection biases. Staging nn.quantize by block avoids simultaneous full packed and dense copies. Reload constructs a matching graph and strictly replaces the parameters with mx.load tensors. Timed reload includes materialization, not tokenizer construction or interpreter startup.
- No training. The four fold edges are input norm → Q/K/V, post-attention norm → gate/up, up → down, V → O. With activation multiplier s, the producer's output rows and bias multiply by s and consumer columns divide by s. In GQA the same KV-head/channel scale is repeated across its associated contiguous query heads. K/Q are not transformed at the V → O edge. The up edge is linear through multiplication by the unchanged SiLU gate.

### Scale direction matters

The literal specification places D = sqrt(activation statistic / weight statistic) on **activations**. `sq_fold` uses absolute peaks and `bw_cs_diag` uses RMS, with s = D. For the latter, D is the fourth root of a ratio of diagonal second moments. The local bw_precond/solvers.py and layers.py instead define D as a **weight** multiplier. We therefore also measure `sq_weight` (classic SmoothQuant α=0.5) and `cs_weight` (CS direction) with s = 1/D. The second set is supplemental, not substituted for the first. Continuous folds are algebraically equivalent before quantization, but BF16 rounding can change logits. The direct continuous methods are not recommended defaults.

### What the calibration guarantee covers

For each block collect dense inputs from the identical two calibration sequences. For each shared site, pool moments across consumers and GQA replicas. The BW search uses the centered, BF16-exact dyadic projection of (act_rms / weight_rms)^γ, γ = 0, −¼, −½, ¼, ½; round log2 scales to integers limited to ±6. Identity is explicit. This is a finite tied-exponent grid, not unconstrained optimization. It includes both directions. The read-only bw_precond law is implemented in MLX, not loaded via Torch.

First choose downstream scales, then evaluate the upstream producers including their proposed row multipliers. Score each scale using the actual mode's mx.quantize/dequantize and the full FP32 squared projected output error on captured inputs, undoing any producer row multiplier when comparing in original coordinates. After the grid, screen independent row-group clips at 1, 0.875 and 0.75 of the group absolute maximum by activation-energy-weighted quantization error. Accept each resulting row only if its actual projected error improves. Revert both sites when either guarded site would exceed its untouched baseline. Clipping is lossy and is deliberately excluded from dry fold equality tests.

This guards **local linear projection MSE** for the measured inputs. It does not certify end-to-end attention/MLP error, perplexity, quality on other samples, a globally optimal scale/clip combination, or identical wall-clock latencies. The folded inference graph has no additional operations. Timing differences between same-format methods include noise, scheduling and thermal effects.

## Reproduce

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
