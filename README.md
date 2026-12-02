# IKISUGI

[English](README.md) | [日本語](README.ja.md) · [Papers & Algorithms](docs/PAPERS.md) ([日本語](docs/PAPERS.ja.md)) · [Credits](CREDITS.md) · [Upstream Strata README](README_STRATA_UPSTREAM.md) · [License](LICENSE)

**IKISUGI** is a fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License) engineered for high-throughput, long-context native CUDA inference of **Qwen3.8-27B QSA v2** (48 Gated DeltaNet + 16 QSA v2 Sparse Attention layers) and **QSA-MLA** on **single NVIDIA Volta (`sm_70`, Tesla V100 / PG500-216 32GB)** and newer GPUs — complete with **built-in MTP (`blk.64`)**, **Tencent DFly2**, **FoRE 2-branch tree speculative decoding**, **training-free Hybrid Teacher-GQA layer swap**, and an **Obsidian Minimalist PWA WebUI** with disconnect-safe background inference.

> Upstream Strata documentation is preserved in [`README_STRATA_UPSTREAM.md`](README_STRATA_UPSTREAM.md) and [`docs/paper/Strata-Paper.pdf`](docs/paper/Strata-Paper.pdf), and the original MIT License is preserved in [`LICENSE`](LICENSE). Detailed paper citations and algorithm mappings are maintained in **[`docs/PAPERS.md`](docs/PAPERS.md)** ([日本語版](docs/PAPERS.ja.md)).

---

## Key Highlights (Single Tesla V100 32GB `sm_70`)

| Capability / Scenario | Measured Result (Single V100 32GB) | Notes & Condition |
| --- | --- | --- |
| **Volta `HMMA.884` Prefill (`p=512` / `p=2048`)** | **750.8 tok/s** (`+30.5%` vs `llama.cpp` 575.2) · **970.2 tok/s** | QSA v2 GQA, `ctx=32768`, `--chunk 1024`; Dense MLA `p=1024`: **930.9 tok/s** |
| **32K Greedy Decode (MLA B4)** | Plain **40.46** → DFly2 p5 **53.96** → **FoRE 1b 61.66** → MTP Q8 **67.59 tok/s** | Up to **74.9 tok/s** (`--mtp`) on short-ctx GQA; **100% bit-exact** (`256/256`) |
| **14-Prompt Multi-Domain Mean (`ctx=8192`)** | **55.75 tok/s** (`FoRE 1b`, `1.38×` vs Plain `40.43`, backoff **-72%**) | **70/70** runs (`17,920/17,920` tokens) exact match vs Plain |
| **256K Full-Fill Pure MLA (`FoRE 2a-mtp`)** | **48.69 tok/s** (`10.12 GiB` VRAM free, `mtp1=0.77 ms`) | `prompt=256,000`, `ctx=262,144`, `blk.64` Sink+Window Ring (`S=64, W=2048`) |
| **256K Full-Fill Hybrid `top5_q8` (`FoRE 2a-mtp`)** | **50.20 tok/s** (`8.05 GiB` VRAM free, `mean_tau=2.739`) | 11 MLA + 5 Teacher GQA `Q8_0`; `dev20 med_kl=0.00269`, Top-1 **100%** |
| **256K Full-Fill Hybrid `top13_q8` (`FoRE 2a-mtp`)** | **53.18 tok/s** (`4.77 GiB` VRAM free, `mean_tau=3.000`) | 3 MLA + 13 Teacher GQA `Q8_0`; `dev20 med_kl=0.00149`, Top-1 **100%** |
| **1M Context Resident (`ctx=1,048,576`)** | **61.22 tok/s** (`FoRE 1b`, `3.23 GiB` free) · **57.8 tok/s** (`--serve` DFly2-Q8) | **7.88 KiB/tok** MLA KV (`Q4_0` `c_kv` + `Q8_0` `k_rope`) + `idx_k_pre` ring (`-3.98 GiB`) |
| **128K NIAH Passkey (`130,087` tokens)** | **100% passkey hit** (`"84927105"`), **32/32** match vs dense | Sparse `top5_q8` runs **5.4×** faster prefill / **1.64×** faster decode than `dense_top5` |
| **Volta `sm_70` Kernel & Memory Hygiene** | **0 bytes register spills** (`162/162` kernel entries) | `compute-sanitizer` (`racecheck`/`synccheck`/`memcheck`) **0 errors** |

### Branch Availability

| Feature Group | `main` | `feat/fore-mtp-dfly2` | `feat/262k-accuracy-speed` |
| --- | :---: | :---: | :---: |
| Volta `HMMA.884` GDN/Attn Prefill, QSA v2, Native MTP (`blk.64`), DFly2-Q8, Native QSA-MLA (`7.88 KiB/tok`), Variable Ranks `{256,384,512}`, `1M` Context, `--serve` | Yes | Yes | Yes |
| Lossless GPU Speculative Sampling, Split-K=32 WMMA MLA (`ranks 256/384/512`), Persistent Indexer Decode & Long-Ctx CUDA Graphs | — | Yes | Yes |
| **IKISUGI Obsidian Minimalist PWA WebUI** (`/api/jobs*`, Web Push, Telemetry Curve, `start_ikisugi_webui.sh`) | — | Yes | Yes |
| Phase 0 MTP KV Quant/Flash-Decode & **FoRE 2-Branch Tree (`1a/1b/2a/2a-mtp`)** | — | Yes | Yes |
| Phase 1–3 **Full FP32 GDN State**, **Indexer `Pin548`**, **`blk.64` Sink+Window Ring**, **`RRSw2` Sampled FoRE**, **Hybrid Teacher-GQA (`--teacher-gguf`, `--gqa-layers`)** & `--dense-layers` | — | — | Yes |

---

## 1. Engine Architecture & Features (`strata-qsa27b`)

Source implementation: [`engine/src/qsa27b/qsa27b_engine.cu`](engine/src/qsa27b/qsa27b_engine.cu), [`engine/src/qsa27b/qsa27b_kernels.cuh`](engine/src/qsa27b/qsa27b_kernels.cuh), [`engine/src/qsa27b/dfly2_drafter.cuh`](engine/src/qsa27b/dfly2_drafter.cuh).

### Volta (`sm_70`) Tensor Core Prefill & Low-Latency Decode
- **Chunked Tensor Core GDN Prefill (`HMMA.884`)**: 16-token chunked WY Gated DeltaNet prefill via `wmma::mma_sync` (`192`-CTA recurrence) + parallel 4-tap causal Conv1D / SiLU / QK-L2Norm across all 48 GDN layers.
- **Dense & Sparse Flash-MLA Prefill**: `cublasGemmStridedBatchedEx` FP16 Tensor Core dense causal prefill (`p0 + T <= 2052`), Volta WMMA Shared-KV Dense MLA prefill (**930.9 tok/s** at `PP1024`), Shared-KV Sparse Flash-MLA prefill, and tiled indexer scoring.
- **Low-Latency Decode & Verify (`T=1..8`)**: Fork F4 Interleaved MMVQ (`native_mmvq_il`, `STRATA_SM70_TABLE=1` enabled by default), fused `SwiGLU + Q8_1` (decode) and `SwiGLU -> FP16` (prefill), cross-layer `Add + RMSNorm` fusion, opt-in `HMMA.884` verify GEMM (`--hmma`), Split-K=32 Shared-KV WMMA MLA decode/verify (`ranks ∈ {256, 384, 512}`), and 160-CTA persistent indexer scoring.
- **GDN State Precision & Overlap**:
  - `main` / `feat/fore-mtp-dfly2`: BF16 linear GDN state (`72 MB`) with FP32 internal recurrence, `__ldcs` streaming reads, and async side-stream `st_gdn` overlapping `commit_verify` behind next-round drafting.
  - `feat/262k-accuracy-speed` (Phase 1): Upgrades GDN state to **Full FP32** (`144 MiB` total = `3.00 MiB/layer`, context-length independent) to eliminate BF16 rounding drift at 128K–262K horizons while keeping `0` register spills.
- **Short & Long-Context CUDA Graphs**: Single CUDA Graph capture for target decode/verify (`T=1..8`) and DFly2 MLA backbone/slot execution (`graph_dec_long`, `graph_ver_long`, `graph_bb_mla`, `graph_slot_mla` for `>2K` contexts).

### Native QSA-MLA & 1M Context on Single 32GB V100
- **Native QSA-MLA (`dr=4`)**: Compresses the 16 QSA attention layers with per-layer variable latent ranks (`{256, 384, 512}`, e.g. avg rank `384.0`) and **Exact pre-quant FP32 KNorm** (`mla_k_inv_rms`).
- **Role-Aware KV Quantization**: Separates content latent `c_kv` (`Q4_0` default, `--mla-kv-q8` for `Q8_0`) from rotary key `k_rope` (`Q8_0` default via `--mla-krope-q8`, `--mla-krope-fp16` fallback), reducing MLA KV footprint to **`7.88 KiB/tok`** (**`1.97 GiB`** for 16 MLA layers at `ctx=262144`).
- **`idx_k_pre` Ring Buffer**: Replaces full-context indexer pre-key allocation with a bounded ring buffer, reclaiming **`-3.98 GiB`** at `ctx=1,048,576` (`1M`).

### 262K Long-Context Accuracy & Training-Free Hybrid Teacher-GQA (`feat/262k-accuracy-speed`)
- **QSA Indexer Pinning (`Pin548`)**: Additive disjoint pinning of **Sink `4` blocks (`16` tokens)** + **Recent `32` blocks (`128` tokens)** + **Top-`512` interior blocks** with recency-first tie-breaking (`--idx-pin-sink`, `--idx-pin-recent`, `--no-idx-pin`). Eliminates the `<|im_start|>` 8-repeat stutter observed in 128K NIAH without pinning.
- **`blk.64` MTP Sink+Window Ring (`S=64, W=2048`)**: Replaces `O(L)` dense KV allocation/scan in native MTP (`blk.64`) with a fixed `2,120`-slot Sink+Window ring (`4.40 MiB` constant KV, integrated into `StateCheckpoint` for `--serve RESUME`), cutting 256K `mtp1` latency from `11.88 ms` to **`0.72–0.77 ms`** (`15.4×`) and freeing **`+420 MiB`** VRAM at `256K` (**`+2.12 GiB`** at `1M`).
- **Training-Free Hybrid Teacher-GQA (`--teacher-gguf`)**: Swaps sensitivity-ranked QSA layers from the student MLA GGUF to the teacher GQA GGUF at load time (with `Q8_0/Q8_0` default KV, or `--gqa-kv-fp16|q8|k8v4|q4`), keeping zero register spills. Built-in presets:
  - `top3` (`27,47,35`), `top5` (`27,47,35,43,31`), `top6` (`27,47,35,43,31,63`), `top8` (`27,47,35,43,31,39,63,23`), `top13` / `non-dfly2` (all 13 non-DFly2 QSA layers, preserving DFly2 paired layers `51,55,59` as MLA), `all`.
- **Diagnostic Dense Attention Override (`--dense-layers`)**: Forces dense attention on specified QSA layers for sparse-vs-dense ablation; empirical 256K testing confirmed sparse QSA is **5.4×–9.59× faster** on prefill and **1.64×–2.81× faster** on decode with `32/32` identical 128K NIAH output.

### Lossless Speculative Decoding Suite
- **Built-in Qwen3.8 MTP (`blk.64`, `--mtp`, `--mtp-k 1..5`)**: Zero external drafter files (`+330 MB` `Q6_K/Q8_0` weights, `--mtp-kv-q8|k8v4|q4|fp16`), Flash-Decode Split-K=64, and exact `mtp_kv_only` prefill sync.
- **Tencent DFly2 (`--dfly2`, `--dfly2-q8|q4|q4k`)**: Block-parallel drafter sharing target sparse KV & Top-k indices on QSA layers `51/55/59` (zero private drafter KV cache, zero drafter prefill), on-load `Q8_0` quantization (`2.62 → 1.39 GiB`), 48K vocabulary shortlist (`--draft-vocab-file` / `--draft-vocab`), `hy4_spec` adaptive cost-model verify controller + exponential backoff (`--no-adaptive-spec`), and DSpark confidence threshold (`--draft-thresh`).
- **FoRE 2-Branch Tree Speculative Decoding (`--fore`, `--fore-mode 1a|1b|2a|2a-mtp`)**:
  - `1b`: Uses `blk.64` MTP-1 for the high-accuracy first token (`-72%` plain-decode backoffs across 14 prompts) and DFly2 for parallel fill-in slots `2..γ`.
  - `2a` / `2a-mtp`: Splits into a second branch when `p1 < --fore-fork-p1` (`0.65`) and `p2 >= --fore-fork-p2` (`0.15`), optionally using `--fore-vis` and `--fore-mtp-shortlist`.
  - **Lossless Sampled Verification (`RRSw2`)**: Exact without-replacement 2-branch sequential rejection sampling + non-fork linear fast path (`--fore-sampled-fork-p1`, default `0.0f`), preserving exact target distribution for both greedy and sampled decoding (`--temperature`, `--top-p`, `--top-k`, `--min-p`, penalties, `--seed`).
  - Built-in correctness self-tests: `--fore-self-test` (16 phases across ring/chunk boundaries) and `--rrsw-self-test` (5 sampling regimes).

### Resident `--serve` Mode
- Line-oriented stdin/stdout server consumed by [`terminal/serve/server.py`](terminal/serve/server.py):
  - Prefix snapshot cache (`StateCheckpoint`, up to 8 snapshots) with automatic `RESUME <pos>` across turns and past `blk.64` ring wraps.
  - Per-request sampling parameters (`temperature`, `top_p`, `top_k`, `min_p`, `penalty_repeat`, `penalty_freq`, `penalty_present`, `penalty_last_n`, `seed`).
  - `LOGITS <out_path> <token_ids>` diagnostic command for exact teacher-reference KL/NLL evaluation.

---

## 2. IKISUGI Obsidian Minimalist PWA WebUI & API Server

Available on `feat/fore-mtp-dfly2` (and `feat/262k-accuracy-speed`), built on [`terminal/serve/server.py`](terminal/serve/server.py) + [`ikisugi.js`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/web/ikisugi.js) + [`bg_jobs.py`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/bg_jobs.py) + [`webpush.py`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/webpush.py) + [`sw.js`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/terminal/serve/web/sw.js).

### WebUI Highlights
- **Obsidian Minimalist Aesthetic**: Default dark palette (`#09090b` canvas, `#111114` surface, `#34d399` emerald accent, `#38bdf8` telemetry cyan) with light-theme toggle, frosted-glass header, mobile bottom navigation bar (`Chat`, `Jobs`, `Monitor`, `Settings`), and 10 UI locales (`de`, `en`, `es`, `fr`, `he`, `ja`, `ko`, `pt`, `ru`, `zh`).
- **Chat Experience**: Thinking effort selector (`Off` / `Low` / `Medium` / `High`), collapsible thinking blocks, offline math rendering, file attachments, message editing/rewinding, saved chat list & Markdown export/import, and optional MCP server tool integration.
- **Disconnect-Safe Background Inference (`/api/jobs*`)**:
  - WebUI prompts submit to `POST /api/jobs` and stream via `GET /api/jobs/<id>/stream?after=<seq>` with a bounded **8,192-event SSE replay ring** and persistent disk state in `IKISUGI_STATE_DIR/jobs/` (retains up to 50 jobs by default).
  - Closing the browser tab, locking a phone screen, or dropping Wi-Fi **never aborts** the generation; reopening the PWA resumes live streaming from the exact sequence offset, and the dedicated **Jobs** tab inspects live prompt/thinking/output, decode speed, tokens, and elapsed time.
  - Standard API routes (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) keep **cancel-on-disconnect** semantics so external API clients never waste GPU compute.
- **Live Telemetry & Monitor (`/api-monitor`, `/metrics/prometheus`)**:
  - **Interactive SVG Telemetry Curve** in the Monitor tab plotting `Decode tok/s`, `Prefill tok/s`, `GPU Load %`, `VRAM GB`, `Temp °C`, and `Power W` with selectable `EMA Off / 5 / 15` smoothing and hover tooltips.
  - **Context Fill Gauge** (`Cached`, `Reading`, `Answer`, `Free`), recent requests table, conversation cache memory readout, and Prometheus metrics export.
- **Installable PWA & RFC 8291/8292 Web Push**:
  - Serves `/manifest.webmanifest`, `/site.webmanifest`, `/sw.js` (offline shell caching + push click focus/deep-linking), `/icon-192.png`, `/icon-512.png`, `/favicon.svg`, and an in-app iOS Safari "Add to Home Screen" guide.
  - Optional encrypted **Web Push** (`aes128gcm` + `VAPID ES256`, `/api/push/*`) for background job completion/error alerts; degrades gracefully (`supported: false`) if `cryptography` is not installed.

### HTTP / API Endpoints

| Endpoint | Purpose |
| --- | --- |
| `/v1/chat/completions`, `/v1/responses`, `/v1/models` | OpenAI-compatible chat, responses, and model listing (cancel-on-disconnect) |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic-compatible messages & token counting (cancel-on-disconnect) |
| `/api/jobs`, `/api/jobs/<id>`, `/api/jobs/<id>/stream`, `.../cancel`, `.../delete` | Persistent background WebUI inference jobs + SSE sequence replay |
| `/api/push/vapid-key`, `subscribe`, `prefs`, `clear-all`, `test` | Web Push VAPID keys, subscription management, and notification preferences |
| `/health`, `/status`, `/v1/status`, `/v1/telemetry`, `/metrics`, `/metrics/prometheus`, `/api-monitor` | Health (`app: "ikisugi"`, `background_jobs: true`), GPU telemetry, and Prometheus metrics |
| `/v1/load`, `/v1/unload`, `/v1/vram`, `/slots`, `/settings`, `/config`, `/api/expert-heat` | Engine lifecycle, parked KV slots, live config editor, and expert heat |

### Launching the WebUI

Use [`scripts/start_ikisugi_webui.sh`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/scripts/start_ikisugi_webui.sh) (on `feat/fore-mtp-dfly2` / `feat/262k-accuracy-speed`) to start on an isolated port without disturbing existing services:

```bash
./scripts/start_ikisugi_webui.sh \
  --config path/to/ikisugi-qsa27b-config.json \
  --port 8081 \
  --gpu 0 \
  --no-api-key
```

Key script options: `--config`, `--port` (default `8081`), `--gpu` (`CUDA_VISIBLE_DEVICES`, default `0`), `--host` (default `0.0.0.0`), `--python`, `--state-dir` (default `~/.cache/ikisugi-webui`), `--no-api-key`, `--public` (`cloudflared` quick tunnel), and `--stop`. Automatically prints Local, LAN, Tailscale, MagicDNS, and Tailscale HTTPS URLs when detected.

---

## 3. Measured Benchmarks & Evaluation Data

All benchmarks below were measured on **single-GPU NVIDIA Tesla V100-PCIE-32GB / Tesla PG500-216 32GB (`sm_70`)** running **Qwen3.8-27B QSA v2** (`UD-Q4_K_M`, 48 GDN + 16 QSA layers + native `blk.64` MTP).

### 3.1 Baseline Prefill & Decode vs `llama.cpp` (QSA v2 GQA, `ctx=32768`)

| Metric | `llama.cpp` (QSA v2, MTP OFF) | IKISUGI (`strata-qsa27b`, DFly2 OFF) | Delta |
| :--- | :--- | :--- | :--- |
| **Prefill `p=512`** | 575.2 tok/s | **750.8 tok/s** (`681.9 ms`) | **+30.5%** |
| **Prefill `p=2048` (`--chunk 1024`)** | — | **970.2 tok/s** (`2,110.9 ms`) | — |
| **Decode (short, `T=1`)** | 36.21 tok/s | **38.20 tok/s** | **+5.5%** |
| **Decode (`--dfly2`, Phase 4 ckpt)** | — | **42.66 avg / up to 53.32 tok/s** (`tau=3.00`) | **+12% avg / +40% peak** |
| **Decode (`--mtp-k 3`, Built-in `blk.64`)** | — | **57.08 avg / up to 67.53 tok/s** (`tau=3.58`) | **+51% avg / +78% peak** |

<details>
<summary>6-Prompt Speculative Decoding Suite (QSA v2 GQA, ctx=8192, Tesla PG500-216 sm_70)</summary>

| Prompt | Plain Decode | DFly2 (Phase 4) | Built-in MTP (`k=2`) | Built-in MTP (`k=3`) |
| :--- | :---: | :---: | :---: | :---: |
| **Code (BinSearch 128t)** | 38.04 tok/s | 53.32 (`tau=3.00`) | 65.33 (`tau=2.84`) | **67.53 tok/s** (`tau=3.58`, **1.78x**) |
| **Math (`<think>` 96t)** | 38.15 tok/s | 48.34 (`tau=2.85`) | 59.23 (`tau=2.75`) | **61.49 tok/s** (`tau=3.38`, **1.61x**) |
| **Reasoning Prime (`<think>` 96t)** | 37.94 tok/s | 39.02 (`tau=1.67`) | 55.39 (`tau=2.31`) | **55.45 tok/s** (`tau=2.62`, **1.46x**) |
| **Japanese Tech (NoThink 128t)** | 37.66 tok/s | 37.36 (`tau=1.42`) | **46.90 tok/s** (`tau=1.98`, **1.25x**) | 45.31 (`tau=2.04`) |
| **Japanese Python (NoThink 128t)** | 37.86 tok/s | 39.71 (`tau=1.72`) | 54.99 (`tau=2.37`) | **55.39 tok/s** (`tau=2.69`, **1.46x**) |
| **Japanese Culture (`<think>` 128t)** | 37.89 tok/s | 38.22 (`tau=1.63`) | 55.92 (`tau=2.33`) | **57.31 tok/s** (`tau=2.63`, **1.51x**) |
| **6-Prompt Mean** | **37.92 tok/s** | **42.66 tok/s (1.12x)** | **56.29 tok/s (1.48x)** | **57.08 tok/s (1.51x)** |

</details>

### 3.2 FoRE Multi-Domain 14-Prompt Suite (QSA-MLA B4, `ctx=8192`, Greedy `n=256`)

Archived on `feat/fore-mtp-dfly2` ([`2026-12-02-v100-fore-mtp-dfly2`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/README.md) · [`domain_summary.csv`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/domain_summary.csv)):

| Domain (Prompts) | Plain | DFly2 p4 Q8 | DFly2 p5 Q8 | **FoRE 1b (p5)** | FoRE 2a-mtp (p5) | FoRE 2a (p5) | `FoRE 1b` vs `p5` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ja_think` (3) | 40.44 | 43.55 (`1.581`) | 44.44 (`1.650`) | **50.04** (`1.946`) | 49.43 (`1.932`) | 48.36 (`2.001`) | **+12.6%** |
| `math_think` (2) | 40.43 | 50.06 (`2.014`) | 53.27 (`2.143`) | **58.91** (`2.421`) | 57.41 (`2.444`) | 55.10 (`2.409`) | **+10.6%** |
| `code_think` (3) | 40.45 | 54.85 (`2.194`) | 59.31 (`2.461`) | **62.01** (`2.582`) | 61.30 (`2.649`) | 59.63 (`2.646`) | **+4.6%** |
| `en_think` (3) | 40.42 | 43.28 (`1.531`) | 45.32 (`1.665`) | **49.93** (`1.876`) | 49.83 (`1.949`) | 46.07 (`1.898`) | **+10.2%** |
| `ja_nothink` (2) | 40.45 | 46.20 (`1.661`) | 45.20 (`1.664`) | **54.23** (`2.058`) | 44.79 (`1.681`) | 45.70 (`1.865`) | **+20.0%** |
| `ja_python` (1) | 40.41 | 54.03 (`2.108`) | 64.11 (`2.685`) | **68.27** (`2.865`) | 58.39 (`2.495`) | 62.68 (`2.723`) | **+6.5%** |
| **OVERALL (14)** | **40.43** (`1.000`) | **47.97** (`1.812`) | **50.59** (`1.973`) | **55.75** (`2.217`) | **53.18** (`2.167`) | **51.89** (`2.208`) | **+10.2%** (`1.38×`) |

- Numbers in parentheses denote `mean_tau`. **Total backoff tokens across all 14 prompts**: `DFly2 p4` `1,198` → `DFly2 p5` `1,059` → `FoRE 1b (p5)` **`298`** (**`-72%`**).
- **Greedy bit-parity**: **70/70** speculative runs (`17,920/17,920` tokens) matched Plain identically.

### 3.3 Context-Length Scaling (`32K` → `64K Filled` → `1M Allocated`, QSA-MLA B4)

Archived in [`runs_longctx.csv`](https://github.com/kuraneko1/IKISUGI/blob/feat/fore-mtp-dfly2/docs/bench-results/2026-12-02-v100-fore-mtp-dfly2/runs_longctx.csv) (`feat/fore-mtp-dfly2`, `p5` drafter unless noted; `p4` for `Plain` & `MTP Q8`):

| Scenario | Plain | MTP Q8 | DFly2 p4 | DFly2 p5 | **FoRE 1b (p5)** | **FoRE 2a-mtp (p5)** | FoRE 2a (p5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **32K Greedy** (`n=256`) | 40.46 | **67.59** (`3.263`) | 50.74 (`2.000`) | 53.96 (`2.247`) | **61.66** (`2.583`) | **61.63** (`2.612`) | 57.04 (`2.557`) |
| **32K Sampled** (`T=1.0`, `n=256`) | 40.24 | **64.19** (`3.413`) | 44.65 (`1.873`) | 47.83 (`2.179`) | **57.83** (`2.695`) | 53.15 (`2.583`) | 48.04 (`2.521`) |
| **64K Filled** (`65,536 tok`, `n=32`) | 37.10 | 31.10 (`2.083`) | 47.18 (`2.214`) | **50.73** (`2.385`) | 41.93 (`2.357`) | 43.77 (`2.538`) | — |
| **1M Allocated** (`ctx=1,048,576`, `n=64`) | — | — | 48.34 (`2.043`) | 49.94 (`2.286`) | **61.22** (`2.783`) | **60.65** (`2.783`) | 55.36 (`2.783`) |

- **1M VRAM Headroom (single 32GB V100)**: `DFly2` maintains **`5.72 GiB` VRAM free**; `FoRE` (with Phase 0 MTP KV) maintains **`3.23 GiB` VRAM free** (before Phase 1 `blk.64` Sink+Window Ring, which recovers an additional `+2.12 GiB` at `1M`).
- **64K Crossover Insight**: At `64K` filled without the Phase 1 `blk.64` ring, `DFly2 p5` (`50.73 tok/s`) outperforms `MTP Q8` (`31.10 tok/s`, where 5 dense 65K MTP scans cost `13.59 ms`) and `FoRE 2a-mtp` (`43.77 tok/s`), showing why bounded-window MTP + DFly2 dominates at long context.

### 3.4 256K Full-Fill Benchmark & VRAM Matrix (`ctx=262,144`, `prompt=256,000`)

Archived on `feat/262k-accuracy-speed` in `docs/bench-results/2026-12-02-v100-262k-accuracy-speed/`:

| Run / Config | Prefill (ms) | Decode (tok/s) | `mean_tau` | Post-DFly2 VRAM Free | `mtp1` / `sum` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `[P0-1]` Plain MLA (`n=16`) | 299,143.5 (`862.41 tok/s` GPU) | 31.60 (`32.77` GPU T1) | — | `12.46 GiB` (no DFly2) | — |
| `[P0-2]` DFly2 p5 Q8 (`n=64`) | 281,197.5 | 54.76 | 3.048 (`43/65`) | `10.66 GiB` | `— / 53.91` |
| `[P0-4]` FoRE `2a-mtp` (Phase 0 Baseline) | 282,885.7 | 47.02 | 3.100 (`42/60`) | `9.71 GiB` | `11.88 / 65.16` |
| `[P1]` FoRE `1b` (`blk.64` Ring + `48k_v2`) | 285,601.5 | 44.15 | 2.391 (`32/59`) | **`10.12 GiB`** | **`0.76`** / `51.49` |
| `[P1]` **FoRE `2a-mtp` (`blk.64` Ring + `48k_v2`)** | 285,282.9 | **48.69** | 2.520 (`38/62`) | **`10.12 GiB`** | **`0.77`** / `51.67` |
| `[P3]` `base_mla_2a_mtp` (`--draft-vocab 48128`) | 285,696.2 | 44.48 | 2.391 (`32/54`) | `10.12 GiB` | `0.72 / 50.99` |
| `[P3]` **`hybrid_top5_q8_2a_mtp`** (Recommended) | 326,661.2 | **50.20** | **2.739** (`40/63`) | **`8.05 GiB`** | **`0.72`** / `54.47` |
| `[P3]` `hybrid_top5_fp16_2a_mtp` | 321,719.5 | 50.65 | 2.739 (`40/62`) | `5.71 GiB` | `0.72 / 53.98` |
| `[P3]` **`hybrid_top8_q8_2a_mtp`** | 350,151.0 | **52.19** | **2.864** (`41/60`) | **`6.88 GiB`** | `0.76 / 54.76` |
| `[P3]` **`hybrid_top13_q8_2a_mtp`** (Peak Speed/Acc) | 391,489.7 | **53.18** | **3.000** (`42/60`) | **`4.77 GiB`** | **`0.72`** / `56.32` |
| `[P3]` `hybrid_top5_q8_dense_top5_2a_mtp` | 3,132,217.6 | 17.86 | 2.619 (`34/54`) | `8.05 GiB` | `0.77 / 141.78` |

- `hybrid_top5_q8_2a_mtp` produces **64/64 bit-identical tokens** to `hybrid_top5_fp16_2a_mtp` at 256K while saving **`2.34 GiB`** VRAM.
- Sparse `hybrid_top5_q8_2a_mtp` beats dense `top5` by **9.59× prefill** (`326.7s` vs `3,132.2s`) and **2.81× decode** (`50.20` vs `17.86 tok/s`).

### 3.5 `dev20` Teacher-Reference Accuracy Matrix (20 Prompts × 5 Domains, `--serve LOGITS`)

Reference baseline: `teacher_ref` (16-layer Teacher GQA FP16/FP16, `mean_nll = 0.89117`), archived in `docs/bench-results/2026-12-02-v100-262k-accuracy-speed/dev20_summaries.json` (`feat/262k-accuracy-speed`):

| Config | `mean_kl` | `median_kl` | `max_kl` | Top-1 Agree | `mean_nll` | `recall` KL | `en_web` KL | `ja_sft` KL | `thinking` KL | `code_agent` KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_all16_fp16` (sanity) | **0.00000** | **0.00000** | **0.00000** | **100.00%** | 0.89117 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `mla_q4_q8` (pure MLA default) | 0.03384 | 0.01034 | 0.38584 | 100.00% | 0.93514 | 0.10055 | 0.00787 | 0.01051 | 0.02953 | 0.02074 |
| `mla_q8_fp16` | 0.03904 | 0.00964 | 0.51572 | 100.00% | 0.91625 | 0.13393 | 0.00720 | 0.00947 | 0.02540 | 0.01918 |
| `hybrid_top3_q8` (`27,47,35`) | 0.02744 | 0.00591 | 0.39634 | 100.00% | 0.89459 | 0.10328 | 0.00633 | 0.00560 | 0.00882 | 0.01315 |
| **`hybrid_top5_q8`** (`+43,31`) | 0.03450 | **0.00269** | 0.57723 | **100.00%** | 0.88688 | 0.14700 | 0.00343 | 0.00250 | 0.00604 | 0.01351 |
| `hybrid_top5_fp16` | 0.03240 | 0.00277 | 0.54489 | 100.00% | 0.89102 | 0.13914 | 0.00331 | 0.00238 | 0.00589 | 0.01130 |
| `hybrid_top6_q8` (`+63`) | 0.03859 | 0.00209 | 0.63080 | 95.00% | 0.89249 | 0.15986 | 0.00848 | 0.00167 | 0.00832 | 0.01464 |
| **`hybrid_top8_q8`** (`+39,23`) | **0.02588** | **0.00245** | 0.41261 | **100.00%** | 0.85740 | 0.10533 | 0.00371 | 0.00151 | 0.00855 | 0.01028 |
| **`hybrid_top13_q8`** (non-DFly2) | **0.02076** | **0.00149** | **0.31265** | **100.00%** | 0.85693 | **0.07964** | 0.00627 | 0.00192 | 0.00697 | **0.00899** |
| `hybrid_top13_k8v4` | 0.02905 | 0.00126 | 0.43488 | 95.00% | 0.85638 | 0.11084 | 0.00656 | 0.00161 | 0.00730 | 0.01894 |

- `Q8_0/Q8_0` (`top5_q8`) matches `FP16/FP16` (`top5_fp16`) in `med_kl` (`0.00269` vs `0.00277`, Top-1 `100%`) at half the GQA KV memory; `K8V4` degrades `recall` Top-1 to `75%`, so `Q8_0/Q8_0` is the hybrid default.

### 3.6 128K NIAH Passkey Retrieval & 32K Sampled `RRSw2` Parity (`feat/262k-accuracy-speed`)

<details>
<summary>128K NIAH Passkey (prompt=130,087, ctx=140,000, n=32, secret="84927105")</summary>

| Phase / Config | Prefill (ms) | Decode (tok/s) | Passkey Hit | Output Quality & Sparse-vs-Dense Parity |
| --- | ---: | ---: | :---: | --- |
| Phase 0 Baseline (no pin, BF16 GDN) | 140,408.1 | 36.16 | `true` | Clean turn continuation after passkey |
| Phase 1 `--no-idx-pin` (FP32 GDN) | 141,145.3 | 36.09 | `true` | **`<|im_start|>` 8-repeat stutter** after passkey |
| Phase 1 `Pin548` (default pin, FP32 GDN) | 141,663.0 | 35.91 | `true` | Stutter eliminated; clean continuation |
| Phase 3 **`hybrid_top5_q8` (sparse)** | **162,342.5** | **34.83** | **`true`** | **32/32 exact token match** with `dense_top5` |
| Phase 3 `hybrid_top13_q8` (sparse) | 195,227.1 | 33.17 | `true` | Clean `<think>` + assistant response after passkey |
| Phase 3 `hybrid_top5_q8_dense_top5` (dense top5) | 875,875.6 | 21.25 | `true` | **5.4× slower prefill / 1.64× slower decode**, identical 32/32 tokens |

</details>

<details>
<summary>32K Sampled FoRE Comparison (T=1.0, top_k=20, top_p=0.95, seed=42, n=256)</summary>

| Phase | Mode | Speed (tok/s) | `mean_tau` (acc) | Forks / Hits / `b_bonus` | Round Sum (ms) | Notes |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Phase 0 | `1b` | 58.07 | 2.656 (`159/286`) | `0 / 0 / 0` | 45.65 | Linear baseline |
| Phase 0 | `2a-mtp` (before fix) | 53.23 | 2.546 (`150/309`) | `12 / 5+4 / 5` | 47.20 | `-8.3%` vs `1b` |
| Phase 2 | **`1b`** | **56.32** | 2.600 (`152/280`) | `0 / 0 / 0` | 45.40 | Linear path |
| Phase 2 | **`2a-mtp`** (`fork_p1=0.0` default) | **56.33** | 2.600 (`152/280`) | **`0 / 0 / 0`** | 45.40 | **256/256 bit-exact & parity speed with `1b`** |
| Phase 2 | `2a` (`RRSw2`) | 45.30 | 2.287 (`112/297`) | `13 / 3+4 / 5` | 48.34 | Unbiased `RRSw2` tree verify |
| Phase 2 | `2a-mtp --fore-sampled-fork-p1 0.65` | 52.87 | 2.600 (`152/315`) | `12 / 8+1 / 1` | 48.50 | Unbiased `RRSw2` opt-in branching |

</details>

<details>
<summary>Self-Tests & Bit-Exact Verification Summary</summary>

- **Compiler Register Spill Audit (`sm_70`)**: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across **162/162** compiled kernel items in Phase 3 (`153/153` in Phase 2).
- **`--rrsw-self-test`**: **5 / 5 regimes PASS** (`V=8192` & `248320`, analytical TV `<= 1.57e-08 < 1e-6`, empirical TV `<= 0.00317 < 0.005`, `oob=0`).
- **`--fore-self-test`**: **5 / 5 configurations × 16 phases PASS** (`pure_mla`, `hybrid_top5_q8`, `hybrid_top5_fp16`, `mla_dense_top5`, `hybrid_top5_q8_dense_top5` across `pos 64..67, 2046..2049, 2190..2195`).
- **`--serve RESUME` Parity**: Greedy ring-wrap resume (`2250 → 2300`): **32/32 exact match**; Sampled resume (`T=1.0, top_k=20, top_p=0.95, seed=42` with `--no-adaptive-spec`): **5/5 modes `16/16` exact match**.

</details>

---

## 4. Build, CLI Presets & Usage (`sm_70`)

### Build from Source

> **Volta note:** CUDA 13 dropped `sm_70` support. Compiling for Tesla V100 / PG500-216 requires **CUDA 12.x** (tested with CUDA 12.8 / 12.9; see [`docs/NVIDIA_V100.md`](docs/NVIDIA_V100.md)).

```bash
cmake -S engine -B engine/build-sm70 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build engine/build-sm70 --target strata-qsa27b -j$(nproc)
```

### Recommended CLI Presets

1. **Plain QSA v2 Benchmark (`main`)**
   ```bash
   ./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --ctx 32768 --bench-pp 2048 --bench-tg 64
   ```
2. **Built-in MTP Speculative Decoding (Zero Extra Files, `+330 MB` Weights)**
   ```bash
   ./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf --mtp-k 3 --ctx 32768 --tokens 9707 -n 128 --profile
   ```
3. **256K Balanced Hybrid (`top5` `Q8_0` + FoRE `2a-mtp` — `50.20 tok/s`, `8.05 GiB` Free, `feat/262k-accuracy-speed`)**
   ```bash
   CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
     -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf \
     --teacher-gguf Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf \
     --gqa-layers top5 --gqa-kv-q8 \
     --fore --fore-mode 2a-mtp \
     --dfly2 dfly2-p5/best.safetensors --dfly2-q8 \
     --draft-vocab-file draft_vocab_48k_v2.txt \
     --ctx 262144
   ```
4. **256K Peak Accuracy & Speed (`top13` `Q8_0` + FoRE `2a-mtp` — `53.18 tok/s`, `4.77 GiB` Free, `feat/262k-accuracy-speed`)**
   ```bash
   CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
     -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf \
     --teacher-gguf Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf \
     --gqa-layers top13 --gqa-kv-q8 \
     --fore --fore-mode 2a-mtp \
     --dfly2 dfly2-p5/best.safetensors --dfly2-q8 \
     --draft-vocab-file draft_vocab_48k_v2.txt \
     --ctx 262144
   ```
5. **Pure MLA Minimal VRAM / 1M Context (`10.12 GiB` Free @ `256K`, `1M` Resident)**
   ```bash
   CUDA_VISIBLE_DEVICES=0 ./engine/build-sm70/strata-qsa27b \
     -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf \
     --dfly2 dfly2-p5/best.safetensors --dfly2-q8 \
     --draft-vocab-file draft_vocab_48k_v2.txt \
     --ctx 1048576 --tokens 9707 -n 64 --profile
   ```
6. **Self-Tests (`feat/fore-mtp-dfly2` / `feat/262k-accuracy-speed`)**
   ```bash
   ./engine/build-sm70/strata-qsa27b --rrsw-self-test
   ./engine/build-sm70/strata-qsa27b -m Qwen3.8-27B-QSA-MLA-B4-UD-Q4_K_M-Q8W.gguf --ctx 8192 --fore-self-test
   ```

<details>
<summary>CLI Flags Reference (strata-qsa27b)</summary>

| Flag Group | Options |
| --- | --- |
| **Model & Context** | `-m / --model`, `--ctx / --max-context`, `--chunk`, `--tokens`, `--tokens-file`, `-n`, `--serve`, `--dump-logits` |
| **MLA & KV Precision** | `--mla-kv-q8` (`Q8_0` `c_kv`; default `Q4_0`), `--mla-krope-q8` (default), `--mla-krope-fp16` |
| **Hybrid Teacher-GQA (`feat/262k-accuracy-speed`)** | `--teacher-gguf`, `--gqa-layers top3\|top5\|top6\|top8\|top13\|all\|<csv>`, `--gqa-kv-fp16\|q8\|k8v4\|q4`, `--dense-layers` |
| **Indexer & Ring (`feat/262k-accuracy-speed`)** | `--idx-pin-sink 4`, `--idx-pin-recent 32`, `--no-idx-pin`, `--mtp-ring-sink 64`, `--mtp-ring-win 2048`, `--no-mtp-ring` |
| **Built-in MTP & DFly2** | `--mtp`, `--mtp-k 1..5`, `--mtp-kv-q8\|k8v4\|q4\|fp16`, `--dfly2`, `--dfly2-q8\|q4\|q4k`, `--draft-vocab`, `--draft-vocab-file`, `--draft-thresh`, `--no-adaptive-spec` |
| **FoRE Tree (`feat/fore-mtp-dfly2+`)** | `--fore`, `--fore-mode 1a\|1b\|2a\|2a-mtp`, `--fore-vis`, `--fore-mtp-shortlist`, `--fore-fork-p1`, `--fore-sampled-fork-p1`, `--fore-fork-p2`, `--fore-self-test`, `--rrsw-self-test` |
| **Sampling & Profiling** | `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--penalty-repeat`, `--penalty-freq`, `--penalty-present`, `--penalty-last-n`, `--seed`, `--hmma`, `--gemm-t`, `--profile`, `--profile-detail`, `--bench-pp`, `--bench-tg` |

</details>

---

## 5. Papers, Credits & Roadmap

- **Papers & Algorithms Reference**: [`docs/PAPERS.md`](docs/PAPERS.md) ([日本語](docs/PAPERS.ja.md)) — complete bibliography and component-to-paper mapping across GDN, StreamingLLM/NSA, MLA/MLAfication/QuantMLA, DFly2/RSD(`RRSw2`)/MagicDec/Graft, and active research candidates (`TALA`, `Looped-Qwen3.8-27B`, `LoopRes`, `U-MoLT`, `Floodgates`, `CDB`, `RoLaQ`, `Opal`).
- **Engine & Open-Source Attributions**: [`CREDITS.md`](CREDITS.md) — attributions for Strata, ninfer-volta, Basalt, Tencent DFly2 & AngelSpec, Hy4-Flash, vLLM, SGLang, llama.cpp, flash-linear-attention, DeepSeek-V2/V3, MLAfication, QuantMLA, X-EcoMLA, RSD, and DSpark.
- **Follow-up Engineering & Research Issues**: [kuraneko1/IKISUGI#1](https://github.com/kuraneko1/IKISUGI/issues/1) (V100 `sm_70` kernel optimizations, `k_rope Q4_0` + `inv_rms FP16`, YaRN `>256K` sync, and Looped × MLA evaluation gates).
