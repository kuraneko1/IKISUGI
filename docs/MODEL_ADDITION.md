# Adding a model family

Mandatory checklist for adding or porting a model family (new architecture, new checkpoint
format, or a new CUDA kernel path). The short rules live in [AGENTS.md](../AGENTS.md);
this file is the detailed procedure. Read both before writing code.

## 1. Identity and isolation

- One family = `engine/src/<model>/` + one dedicated binary (e.g. `strata-mistral5`).
  Do not extend another family's engine path with architecture branches.
- The converter stamps `general.architecture = "<model>"` in GGUF metadata; the loader
  verifies it and rejects mismatches with a clear error. Never infer the model from the
  file name or directory name.
- **No model discrimination inside kernels.** Kernels never branch on model identity;
  they receive shape constants from checkpoint metadata. Discrimination lives only in
  the loader (architecture verification) and the launcher (family selection). Shared
  code under `engine/src/kernels/` etc. must be used by at least two families, or it
  moves into the owning family's directory.
- Architecture constants come from checkpoint metadata embedded in the file
  (e.g. `mistral5.params_json`), so Nano/Flash-style variants are distinguished by data,
  not by separate code paths or name checks.

## 2. Weight conversion

- Publish the conversion table in `docs/<MODEL>.md`: per tensor class, source dtype ->
  stored dtype, and what is dropped (e.g. FP8 qscales unused by the FP16 path).
- Native-precision tensors stay unconverted (Mistral 5 routed experts remain MXFP4,
  pre-packed 17-byte/32-element blobs). Requantized experts are a different variant and
  must be labelled as such everywhere.
- Dense matrices: BF16 -> FP16 is lossless for weights (BF16 mantissa 7 bits < FP16
  10 bits); the only risk is exponent range, so assert max |weight| < 65504 at convert time.
- Small vectors (norms, biases, conv1d, A_log, dt_bias, residual logits) stay FP32.
  They are a few MB total; FP16 would save nothing measurable and risks precision
  (exp() paths, 70+ layer accumulation).
- Verify converted weights against the official checkpoint hashes before benchmarking.

## 3. CUDA kernel rules

- Target archs are explicit in CMake (`CMAKE_CUDA_ARCHITECTURES`). Volta sm_70 requires
  CUDA 12.x (dropped in CUDA 13); document the toolkit constraint in the model doc.
- No arch-specific intrinsic (mma.sync shapes, cp.async, TMA, FP8/FP4 tensor cores)
  without a fallback path or a build-time gate that fails with a clear message.
- FP16 tensor-core GEMM/GEMV with FP32 accumulation is the Volta baseline. Activations
  that need range (wide residual, norm I/O, router logits, final logits, recurrent
  state) stay FP32; scaled-FP16 packing must document its scale range.
- Every kernel change states its exactness: bit-identical, mathematically equivalent
  (different FP addition order), or approximate. Approximate kernels are flag-gated
  and recorded separately; they never become the default silently.
- Illegal-memory-access fixes must name the root cause (buffer sizing, stage sharing,
  OOB index) in the commit message, not just the symptom.

## 4. Exactness and benchmarking

- Record a greedy baseline output on the standard benchmark before optimizing; every
  optimization PR reports byte-identity against it (or the exact divergence point).
- Follow [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md): fixed prompt and token counts,
  prefill and decode reported separately, MTP/speculative settings, context length,
  expert cache hit rate, GPU model and count. Matched conditions or it does not count.
- Report the bandwidth/compute ceiling when claiming a target is unreachable exactly
  (bytes/token, effective GB/s), instead of silently switching to approximation.

## 5. Documentation in the same PR

- `AGENTS.md`: family list and any rule change.
- `docs/AI_REFERENCE.md`: model families table.
- `docs/<MODEL>.md`: status, conversion table, build/run commands, current measured
  speed with date and conditions, remaining work. Keep numbers current; a stale
  benchmark in the doc is worse than none.
- Do not paste another repository's PR/Issue URL into PR bodies or docs without
  checking first: GitHub creates a cross-reference on the other side and notifies
  its subscribers, and deleting the link does not remove that event. Reference by
  repository name + number as plain text instead.

## Serving: upstream terminal/serve compliance (mandatory)

All model families serve through the upstream Strata serving stack.
No standalone HTTP servers in engine code.

- The engine binary implements the upstream stdin/stdout token protocol
  (`--serve` resident process; boundary is
  `Engine.generate(prompt_ids, ...) -> token ids`) so that
  `terminal/serve/server.py` (`StrataEngine`) can launch it.
- OpenAI / Anthropic APIs, the WebUI, JSON `/metrics`
  (live / series / requests), and Prometheus `/metrics` all come from
  the common Python server. An engine must not ship its own HTTP
  server, its own `/metrics`, or a stub metrics payload.
- A family is not "implemented" until it runs through
  `terminal/serve` with WebUI metrics populated from real values
  (tok/s, prefill rate, ctx, VRAM, expert hit rate, MTP accept rate).
- Existing standalone servers (e.g. mistral5) are migration debt:
  port them to the protocol and delete the standalone path.
