# MLA+QSA-Native Looped Adapter Design Review (`REVISE_PLAN`)

- **Date:** 2026-12-03
- **Reviewer:** Claude Opus 5.5 (`effort: "xhigh"`)
- **Review Thread:** `thread:delegated-task:command%3Amcp%3Ae7235b24-b11b-42dd-95ef-1b5e5527a118%3Adelegate-task%3A5bdd9adb-a4e5-4a2e-a19a-39b4b6e24011` (`Review MLA+QSA-native Looped Adapter design plan`)
- **Target Repo & Commit:** `z170-desktop1729:/home/ryu/projects/IKISUGI` (`feat/qsa27b-looped-v31`, `b3aa945`)
- **Related Benchmark Baseline:** [Qwen3.8-27B 2×3 Duel Matrix](bench-results/2026-12-03-qwen27b-4model-duel/README.md)
- **Architecture Rules:** [Model Addition Rules](MODEL_ADDITION_RULES.md)
- **Verdict:** **`REVISE_PLAN`**

> **Verification scope:** Read-only audit on `z170-desktop1729` (no files edited, no running servers stopped on `8080/8081/8082/8765`, no GPU kernels run, sealed `/mnt/data2/qsa27b/data/mla_v3/test.jsonl.gz` untouched). Includes one CPU-only weight-projection measurement on `ckpt_200.safetensors` vs Phase B4 decoders and inspection of public upstream `jasontitus/loopedqwen`.

---

## 1. Reviewed Initial Proposal Summary

The initial proposal aimed to achieve Dense-Looped accuracy (think-length reduction and quality gain) on frozen `Qwen3.8-27B-QSA-MLA-B4` while keeping **1M-context VRAM (~7.88 GiB)** and **LoopSkip prefill speed**:

1. **Frozen Base + LoRA Targets:** Freeze `QSA-MLA-B4` (48 GDN + 16 QSA-MLA). Keep `Core=[24,40)` (12 GDN + 4 QSA-MLA) and `Coda=[40,52)` (9 GDN + 3 QSA-MLA; note `L51` overlaps DFly2 paired layers `[L51, L55, L59]`). Keep GDN LoRAs / O(1) independent states (`72` slots). On QSA-MLA layers, freeze `w_uk`/`w_uv` to preserve Weight Absorption / Volta WMMA, and compare **Option A (`q_proj`/`o_proj`/`mlp` only; `w_dkv`/`w_kr` frozen)** vs **Option B (add pass-gated `r=16` LoRA on `w_dkv`/`w_kr`)**, with optional late `idx_q_proj` (`r=8`).
2. **KV Cache & Indexer:** Keep Pass-0 long-range latent KV and `idx_pooled` shared (`16` full slots = `7.88 GiB`), plus **Option 2 (2-Bank Sparse MLA)** giving Pass `1..T-1` a small local sliding window (`W = 128..256`) and re-scoring `idx_q` against Pass-0 `idx_pooled` ("Iterative Retrieval"). Compare vs Option 1 (full independent `24` slots, `~11.9 GiB` @ 1M) and Option 3 (full Pass-0 KV sharing).
3. **Training Pipeline:** Warm-Start (>90% of `62.85M` params) from Dense `Looped-Qwen3.8-27B v3.1` (`ckpt_200.safetensors`), GGML-exact STE `q4_0`/`q8_0` fake-quant + Exact 256-dim KNorm, Simulated Sparsity + 50% Prefix-Skip in Stage 1, 4K–16K real QSA sparsity in Stage 2, Deep Supervision (`T=2,3`) + Stop-Guard + 80/20 FKL/RKL distillation from Dense `Qwen3.8-27B` or Looped Dense `M3/M4`.
4. **Staged Execution:** Step 0 (zero-training diagnostic on `MLA-B4` + `Looped v3.1` across Option 1/2/3) → Step 1 (Warm-Start adaptation) → Step 2 (4K–16K fine-tune + engine changes + 1M / 12-task check).

---

## 2. Executive Verdict

Looping MLA+QSA is worth a bounded test, but **four foundational things must change before any code or training begins**:

1. **KV option:** Option 2 with `W=128–256` is the wrong primary → replace with **Option 2P (prompt-aliased, generation-owned)**.
2. **Teacher and loss:** As written, they train the loop toward a no-op, disable `Stop-Guard`, and double-extrapolate `LoopCD`.
3. **Sparse regime:** It has no training path and no numeric evaluation yet for the `MLA-B4` base (`B4` was validated only in dense `max_ctx=2048` SDPA).
4. **Evidence:** The 12-task matrix cannot support the accuracy premise on its own (`M1` vs `M3` / `M2` vs `M4` are within statistical noise) or serve as a sole gate.

---

## 3. P0: Blockers (Fix Before Starting)

### P0-1. The premise is within statistical noise and `MLA-B4` is unmeasured

- Exact-correct counts on the [12-task 2×3 matrix](bench-results/2026-12-03-qwen27b-4model-duel/README.md) are `M1_qsa_full` **10/12** vs `M3_dense_full` **9/12** (`M3`'s `10.94` comes from partial credit on `B1`/`B3`).
- Fisher exact tests: `M2` (`9/12`) vs `M4` (`11/12`) is **p = 0.59**; `M1` vs `M3` is **p = 1.00**.
- Only `A2`, `B3`, and `D2` hit the `5,120`-token cap. Excluding those three cap-sensitive tasks, the only miss at task level is `A3` (`M0_qsa_noloop`), plus a `B1` partial (`0.83`) in `M3_dense_full`.
- All six configs score **3/3** on `C_long` (10–16K), so that group is saturated.
- The one consistent signal across both bases is longer thinking under `--loop-skip-prefill`: median thinking rises **`745.5 → 1554.0`** on Dense and **`731.5 → 1205.0`** on QSA.
- **`MLA-B4` was never run on this suite (looped or unlooped)**, and **`T=2` was never run locally**.
- Looping loses wall time on QSA (`M1_qsa_full`: `556.0s` vs `M0_qsa_noloop`: `459.5s`, decode TG ratio `0.668`, token ratio `0.783`).

### P0-2. Option 2's `W=128–256` solves a memory problem that does not exist and breaks engine contracts

The four Core full-attention layers (`L27, L31, L35, L39`) cost **`2,088 B/token`** per extra pass (`MLA-B4` ranks `256+384+512+512`). Actual extra VRAM for `T=3` own banks:

| Own window `W` | Extra VRAM (KV, +pooled index) |
| ---: | --- |
| `256` | `1 MiB` |
| `65,536` | `261 MiB` (`+32 MiB`) |
| `131,072` | `522 MiB` (`+64 MiB`) |

- `<think>` spans are `1K–5K` tokens; `W=256` discards almost all looped reasoning state merely to save `~0.3 GiB`.
- Partitioning between Pass-0 `top_blocks` and local `W` was unspecified: if recent blocks also appear in `top_blocks`, each position enters softmax **twice** (once with Pass-0 key, once with Pass-p key).
- Existing sparse kernels in [`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh) (`:2319-2347`, `:2695-2712`) select `n_sel * 4` block tokens plus the incomplete tail with no forced local window, so forcing `W` alters the sparsity pattern the model was trained on.
- A `W=256` sliding ring breaks three core engine contracts:
  1. KV cache is append-only ([`qwen35_trunk.hpp`](../engine/src/qwen35_common/qwen35_trunk.hpp)`:203`), and prompt save/restore checkpoints only persist the incomplete indexer block tail ([`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu)`:704-715`); prefix resume would read overwritten ring rows.
  2. Rejected speculative verify drafts overwrite `p - W + 1..` unless buffered by `+ kMaxVerify`, and `kMaxVerify` is **`8`**, not `6` ([`qwen35_trunk.hpp`](../engine/src/qwen35_common/qwen35_trunk.hpp)`:98`).
  3. CUDA Graph keys use `kGraphKeys = 2` keyed on `512` completed blocks ([`qwen35_trunk.hpp`](../engine/src/qwen35_common/qwen35_trunk.hpp)`:99`, [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu)`:648`); excluding local blocks introduces a third regime that would replay the wrong captured graph.

### P0-3. Option 2 does not make prefill single-pass and Skip-Prefill confounds three variables

- Each pass owns independent GDN states, so sharing Core KV alone still leaves `12 × (T - 1)` GDN Core slots to compute during prefill.
- `--loop-skip-prefill` copies GDN state via `sync_prefill_state()` ([`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu)`:1226-1235`), AND runs the entire prompt stack with `plan = nullptr` ([`qwen35_trunk.cu`](../engine/src/qwen35_common/qwen35_trunk.cu)`:533`), meaning **all Coda layers also receive `T=1` hidden states with zero Coda LoRA and zero `LoopCD`** during prefill.
- Thus "Full vs Skip" confounds three separate effects: (1) Core KV, (2) Core GDN state, and (3) Coda prompt state/LoRA/`LoopCD`. Step 0 must isolate them factorially.

### P0-4. Teacher, Stop-Guard, and LoopCD formulation are self-defeating as proposed

- **KL to stock `T=1`:** As primary objective, its optimum is `T=3 == T=1` (training the loop into a no-op). Upstream `jasontitus/loopedqwen` uses `T=1` KL only as a weak anchor (`λ = 0.15–0.20`) alongside CE on verified traces.
- **`Stop-Guard` reference:** Upstream defines `Stop-Guard` as `max(0, log p_loop(</think>) − log p_T1(</think>))²` anchored to **`T=1`**. Using `M3/M4` as reference disables stop-guard protection.
- **`LoopCD` double-extrapolation:** `LoopCD` does not appear in upstream `train_loop.py` or `train_v3_rlvr.py`. Distilling logits generated with `ω=0.15` and then applying `ω=0.15` again at inference double-extrapolates.
- **Required Teacher:** Same `QSA-GQA` base (`/mnt/data2/qsa27b/models/Qwen3.8-27B-QSA`) + frozen `ckpt_200` (with **all** KV LoRAs active), same `T`, Full prefill, **`ω = 0`** (`MlaB4Wrapper` already toggles teacher/student cleanly in one model without a second 27B backbone).

### P0-5. QSA sparsity is unvalidated in `MLA-B4` and missing from training

- In `/home/ryu/projects/qsa-mla/scripts/train_phase2_b4.py` (`:199`), the Phase B4 student trains with dense `is_causal=True` SDPA (`max_ctx=2048`), with **no QSA indexer**.
- Therefore B4's `dev100` `Macro KL = 0.02407 / Top-1 = 93.20%` is strictly a **dense-regime** measurement. Only needle smoke tests exist at long context for earlier MLA checkpoints.
- `idx_q_proj` LoRA receives **zero gradient** because block selection is hard `topk` + `scatter` (`/home/ryu/projects/qsa-mla`: `modeling_qsa.py:134-135`); training it would require a differentiable surrogate loss.

### P0-6. Dataset limits & exhausted sealed test

- `/mnt/data2/qsa27b/data/mla_v3` caps at `8,192` tokens (`2,000` train docs, `400` per domain). Only `recall` averages `>4K` (`7,964.3` mean tokens); `thinking` averages `1,967.9` and `code_agent` `2,445.5`.
- A `4K–16K` stage built from `mla_v3` + `recall-train-*` would be almost purely synthetic recall, which `FINDINGS.md` F15 already showed to be ~12× optimistic compared to diverse real tasks.
- By comparison, upstream reports `9,040` SFT items (p90 `4,867` tokens) plus `2,273` unit-tested RLVR tasks.
- `mla_v3/test.jsonl.gz` was already evaluated/spent on Phase B4 (F16-7). A new held-out sealed test set is required.

### P0-7. Missing tooling prerequisites & live GPU occupancy

- No PyTorch Looped training implementation exists locally: upstream `jasontitus/loopedqwen` training is in **MLX** (only its vLLM inference plugin is PyTorch).
- Engine `--dump-logits` dumps only the final position ([`qwen35_driver.cu`](../engine/src/qwen35_common/qwen35_driver.cu)`:320-328`), so `strata-qsa27b` cannot directly emit per-token sequence KL without modification.
- Live servers on `z170-desktop1729` hold `~21.6 GiB` on **each** GPU (`8081` on GPU 1, `8082` on GPU 0). Even Step 0a requires freeing GPU 0 (`8082` pause/resume).

---

## 4. P1: Major Risks

### P1-1. Frozen `w_uk`/`w_uv` mathematically cap Option B (`w_dkv` LoRA), while `w_kr` transfers cleanly

Projecting `v3.1`'s dense `k_proj`/`v_proj` LoRA deltas onto each layer's frozen Phase B4 decoder (`w_uk` / `w_uv`) span (assuming identity input covariance; note deltas themselves are ~2% of base projection norm):

| Layer | `R` | Joint energy captured | Chance (`R / 1792`) |
| ---: | ---: | ---: | ---: |
| `L27` | 256 | 16.8% | 14.3% |
| `L31` | 384 | 20.8% | 21.4% |
| `L35` | 512 | 26.7% | 28.6% |
| `L39` | 512 | 28.7% | 28.6% |
| `L43` | 384 | 20.6% | 21.4% |
| `L47` | 384 | 21.5% | 21.4% |
| `L51` | 512 | 29.6% | 28.6% |

- Energy capture is at **random chance level** (`16.8–29.6%`): **70–83%** of the learned `K_nope`/`V` LoRA update lies orthogonal to frozen `w_uk`/`w_uv` and is unreachable by any `w_dkv` LoRA.
- Conversely, **`K_rope` (`dr=4`, 256-dim) transfers with zero loss**: `w_kr` LoRA = `A_k` + first 64 rows per KV head of `B_k`.
- Split Option B into **`B-kr`** (zero-training exact transfer, evaluate first) and **`B-dkv`** (trained, likely low ROI).
- Option A vs B depends directly on KV design: under Option 3 neither `B-kr` nor `B-dkv` has any effect; under `W=256` they reach only 256 tokens.

### P1-2. Mixed-bank key/value scaling & temperature skew

- Pass 0 never receives LoRA patches ([`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu)`:1187`), so Pass-0 long-range keys use base projections while Pass-p own-bank keys use LoRA-shifted projections.
- Exact 256-dim KNorm remains valid iff `(c_kv, k_rope, inv_rms)` are fetched from the **same bank** per position, but softmax still mixes two differently scaled key populations. Measure per-bank attention mass directly.

### P1-3. PyTorch–Engine Parity Traps

1. `/home/ryu/projects/qsa-mla/src/qsa_mla/mla_layer.py` (`:201-204`) fake-quantizes `c_kv` only (`k_pe` is left unquantized in `encode_latent_kv`).
2. `q8_0_fake_quant` is the **wrong** helper for `k_rope`; must use `fake_quant_krope_q8_cuda_parity` (`/home/ryu/projects/qsa-mla/scripts/train_phase2_b3_ablation.py:34`).
3. `_resolve_latent_kv` (`mla_layer.py:246-254`) **recomputes** `inv_rms` from quantized shared `c_kv`, whereas `strata-qsa27b` caches pre-quant `inv_rms`. For same-layer Pass-0 sharing, pass `inv_rms_src` directly.
4. QSA block validity differs slightly: HF uses `block_end <= pos` while [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) uses `pos / 4`, allowing 1 extra completed block every 4th token.

### P1-4. Frozen `idx_q` on shifted hidden states is unmeasured

- `M2_qsa_skip` already scores Pass-1/2 `idx_q` against copied Pass-0 `idx_pooled` and scores `3/3` on 10–16K, but that subset is saturated. Measure selected-block Jaccard and attention-mass recall directly, and benchmark reusing Pass-0 `top_blocks`.

### P1-5. `L51` DFly2 coupling & 1M MTP constraint

- No KV slot index collision exists (DFly2 paired snapshots are slots `12–14`; extra looped slots start at `16`).
- However, looping shifts `d_last_h` and `L51/55/59` inputs, and Option B on `L51` modifies the exact latent KV consumed by DFly2 `refine_slot_mla`. **Exclude `L51` from Option B**, and verify DFly2 acceptance (not just MTP, since built-in FP16-KV MTP does not fit at 1M due to `~4 GiB` extra FP16 KV).

### P1-6. V100×2 (64 GB Volta) Training Feasibility

Estimates scaled from Phase B4 (`160 min / 300 steps / 4 micro-batches` ≈ `8 s`/micro-batch including evals):

| Configuration on V100×2 (`sm_70`, 64 GB) | Feasible? | Notes |
| --- | :---: | --- |
| Naive end-to-end 4K+ FP16 full backbone | **No** | 64L FP16 weights = `55.8 GB` (upstream peaked at `62.73 GB` on H100 @ 2K) |
| **Cached `L24` anchor + Pass-0 state (`L24–63 + head` only)** | **Yes** | `~31 GB` weights (`~30 GB` free); cache `~20–25 KB/tok` (~160 GB for 6.3M tok, `715 GB` disk free) |
| **Skip-aligned: Prompt `no_grad`, grad on `1–2K` resp over `4–16K` prompt** | **Yes** | HF GDN already accepts `initial_state` (`modeling_qwen3_5.py:294,632`); ~15–40 s/micro-batch |
| Full `T=3` backprop through `8K` | Marginal | ~1–2 min/micro-batch |
| Full `T=3` backprop through `16K` | **No** | Requires external `80 GB+` GPU (H100/H200) |
| GSPO / RLVR on-policy loops | **No (locally)** | `420 tasks × 8 × 4K ≈ 13M tok` → `~35 h` rollouts/round on V100×2 |
| 4-bit/8-bit backbone training | Not advised | Unnecessary with `L24` caching; introduces quantization mismatch with `UD-Q4_K_M`; `bitsandbytes` absent from venv |

### P1-7. True 1M VRAM Budget

- Plain `MLA-B4` at 1M (`16` slots = `7.88 GiB` KV) leaves **`3.63 GiB` free** on V100-32GB.
- **Option 1 (`T=3`)**: adds **`+4.58 GiB`** (KV + pooled index) → overflows 1M (`~0.9M` max).
- **Option 1 (`T=2`)**: adds **`+2.29 GiB`** → **fits 1M cleanly** (and at `512K`, fits even with MTP: `5.95 GiB` free vs `2.29 GiB` needed).

### P1-8. Warm-Start compatibility

- KV LoRAs are only `2.19%` of parameters (`1,378,048 / 62,853,632`), confirming `>90%` parameter reuse. However, `q/o` LoRAs and mixers co-adapted with independent KV, making Warm-Start well-matched to **Option 1** or **Option 2P**, and poorest with **Option 3**.

---

## 5. P2: Refinements

- In [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu)`:1859-1861, missing KV LoRA warning is logged rather than silent — turn dropped KV LoRAs into a hard error unless an explicit flag opts in.
- [`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu)`:1209 applies `LoopCD-Hidden` unconditionally to every row; consider upstream's `<think>` mask.
- `rem_delta` embeddings depend on `T`; supervising Pass 1 inside a `T=3` forward does not replicate `T=2` weights, so sample `T ∈ {2, 3}` when training multi-depth compatibility.
- Keep `LoopPatch` interfaces family-neutral (per [MODEL_ADDITION_RULES.md](MODEL_ADDITION_RULES.md)) and let `qsa27b` declare target projection shapes rather than hardcoding GQA shapes inside `looped_adapter.cu:878-881`.
- `lora_z16` and `verify_cost_scale` need no change. Simulated sparsity is strictly a regularizer/augmentation (`50%` keep at `1K` ≠ `12.5%` sparse selection at `16K`).

---

## 6. Concrete Revised Plan & Go/No-Go Gates

### Revised KV Primary: **Option 2P (Prompt-Aliased, Generation-Owned)**

Under `--loop-skip-prefill`, Pass `≥1` prompt KV (`0 .. floor(P/4)*4`) is already a **bitwise copy** of Pass 0 ([`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu)`:670-702`).
- **Mechanism:** Alias prompt positions (`< floor(P/4)*4`) directly to Pass-0 buffers, allocate Pass `1..T-1` own KV buffers starting only from `floor(P/4)*4` (copying only `0–3` tail tokens), and store a lightweight block→own-row table (`~1 MiB`) for multi-turn resume. Resolve bank selection **after** tree-ancestor remap ([`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh)`:2707-2712`).
- **Benefits:** Semantically identical to copy-mode `M2` with **zero double counting**, **zero `W` heuristic**, **~0.3 GiB** for 64K generated tokens (1M VRAM intact), and **no changes to prefill WMMA kernels** (template flag keeps baseline bit-identical). Keep `W=256` and Option 3 strictly as ablations.

### Step 0a: Engine-Only Baseline & Isolation (Zero Code Changes)

Runs on GPU 0 (requires `8082` pause/resume):
1. Run `Qwen3.8-27B-QSA-MLA-B4` at `T = 1, 2, 3` × `{Full, Skip}`.
2. Run `MLA-B4` at `T=3` with `--mla-kv-q8` and/or `--mla-krope-fp16` to measure whether `Q4_0`/`Q8_0` quantization error compounds across loop passes.
3. Run `QSA-GQA` + `ckpt_200` with **`K/V lora_b` weights zeroed** (zeroing rather than deleting so the tensor loader stays satisfied) to isolate Gap 1 from MLA conversion error.
4. Sweep `LoopCD` `ω = 0` vs `ω = 0.15`.

### Step 0b: PyTorch Port & Teacher-Forced Harness

Evaluate across `<2K`, `2–8K`, and `8–16K` length buckets measuring **KL**, **Top-1**, and **`Δlog p(</think>)`**.
- **Factorial ablation:** `Core KV {own, 2P, W=256, shared}` × `Core GDN {own, copied}` × `Coda Prompt {T=3, T=1}` × `B-kr {off, exact-transfer}`.

### Go / No-Go Decision Gates

| Gate | Go Criteria | No-Go Action |
| --- | --- | --- |
| **G0 Parity** | PyTorch vs `strata-qsa27b` `KL ≤ 0.008` at `T=1` and `T=3`; `T=1` bit-identical | Fix PyTorch/engine parity before trusting any experiment |
| **G1 Sparse Base** | `MLA-B4` vs `QSA-GQA` @ `8K/16K`: `KL ≤ 2×` (`≤2K` value), `Top-1 ≥ 88%`, selected-block overlap `≥ 0.9` | **Stop Looped work; fix MLA base under sparse indexing first** |
| **G2 End-to-End Value** | `n ≥ 250` paired tasks (2+ seeds): `≥ +5 pp` over `MLA T=1` OR non-inferior (`≥ -2 pp`) with `≥ 10%` less wall time | Stop Looped work; ship `MLA T=1` |
| **G3 KV Choice** | Cheapest bank option with `ΔKL ≤ 0.005` vs Option 1 and mean `|Δlog p(</think>)| ≤ 0.1` | Fall back to `Option 2P`, else `Option 1 @ T=2` |
| **G4 Train Needed?** | Trigger Step 1 **only if** untrained `MLA+Loop (+B-kr)` vs `QSA-GQA+Loop` has `KL > 0.03` or thinking length `> +10%` | If satisfied untrained, **skip training completely** |

### Step 1: Conditional Adaptation Training (Only If G4 Triggers)

- **Model & Init:** Warm-Start from `ckpt_200` + **`B-kr` exact transfer** (excluding `L51`) + Option A (`q/o/mlp`) first; try `B-dkv` (excluding `L51`) only if Option A plateaus. Skip-aligned throughout.
- **Compute Strategy (V100×2):** Pre-cache `L24` anchor hidden states + Pass-0 states; load `L24–63 + head` (`~31 GB`) with prompt `no_grad` and gradients over `1–2K` response tokens.
- **Loss & Teacher:** `0.8 FKL + 0.2 RKL` to **same-`T` QSA-GQA Loop teacher (`ω=0`)**, weak `T=1` KL anchor (`λ = 0.1–0.2`) on retention/direct items, **`T=1`-referenced `Stop-Guard` (`λ = 0.5`)**, CE on verified traces (`</think>` CE masked on short xhigh traces).
- **Data Mix:** ~50% verified Dense `T=3` traces (`2,000 × 3K ≈ 15 h` across V100×2), 20% direct/code, 20% `mla_v3` chat, 10% `8K/16K` recall.
- **Early Abort:** Stop if `dev` KL drops `< 10%` in 100 steps or mean `|Δlog p(</think>)| > 0.1`.

### Step 2: Long-Context Finish, Engine 2P, and Ship Gates

- Finish with sparse `4–16K` prompts (short gradient windows), implement `Option 2P` in `qsa27b_engine.cu` / `qsa27b_kernels.cuh`, and verify:
  1. `Option 2P` is **token-identical** to the full copy path (`sync_prefill_state`).
  2. Baseline paths remain **bit-identical** with **0 B kernel register spills**.
  3. **≥ 1 GiB VRAM headroom** at `1M` context (without MTP).
  4. **DFly2 acceptance ≥ 90% of `T=1`** (otherwise recalibrate DFly2 drafter).
  5. Evaluate once against a **newly constructed sealed test set**.

### Reviewer Caveats (`Not verified`)

- Looped training VRAM peaks and micro-batch timings above are scaled estimates from Phase B4, not measured runs.
- Upstream `jasontitus/loopedqwen` benchmark and memory figures (`62.73 GB` H100 @ 2K, dataset counts) are author-reported.
- The LLA paper itself was not read directly during this review.

---

## 7. 実行ロードマップ概略（次やる流れ 4 ステップ）

コストゼロの実測から順にリスクを潰し、**「そもそも学習が要るか」「ベース MLA 最適化（Phase B5）が先に要るか」** をゲート判定しながら進める：

1. **Step 0a（コード変更ゼロ・既存エンジンだけで実測）**
   - まだ 1 度も本ベンチを走らせていない `Qwen3.8-27B-QSA-MLA-B4` に現行 `ckpt_200` を載せ、**`T=1 / 2 / 3 × {Full, Skip}`**、`ω=0 vs 0.15`、KV 量子化切替（`--mla-kv-q8` / `--mla-krope-fp16`）を実測する。
   - 同時に `QSA-GQA`＋`ckpt_200` の **`K/V lora_b` だけをゼロ化**して実行し、「KV LoRA 欠落分の影響」を MLA 誤差から切り分ける。
2. **Step 0b（PyTorch 検証ハーネス・`G0〜G4` ゲート判定）**
   - `<2K`（密領域）と `2–8K / 8–16K`（QSA 疎領域）で KL・Top-1・`Δlog p(</think>)` を計測する。
   - **G0**（PyTorch–エンジン間パリティ KL ≤ `0.008`）→ **G1**（MLA-B4 自体の疎領域健全性）→ **G3**（KV 共有方式：本命 **`Option 2P`** vs 次点 `Option 1 @ T=2`）＋ **`B-kr` ゼロ学習移植** → **G4**（未学習＋`B-kr` だけで十分なら Step 1 学習自体をスキップ）。
3. **Step 1（G4 未達時のみ・V100×2 対応の条件付き適合学習）**
   - 凍結区間 `L0〜L23` のアンカー活性と Pass-0 状態を事前キャッシュし、GPU には `L24〜L63 + Head`（`~31 GB`）だけを載せて V100×2（64 GB）で学習する。
   - **同一 `T`・`ω=0` の QSA-GQA+Loop** を教師、**`T=1` 基準の `Stop-Guard`** を制約にし、Warm-Start＋`B-kr`＋Option A（`q/o/mlp`）を Skip 整合（Prompt 勾配なし / Response `1–2K` のみ勾配＋検証済み Dense `T=3` 軌跡混合）で適合する。
4. **Step 2（長文仕上げ・エンジン `Option 2P` 実装・出荷判定）**
   - `4–16K` 実疎プロンプトで仕上げたのち、[`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) / [`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh) に **`Option 2P`（Prompt 共有・生成のみ独立 KV）** を実装し、1M 空き `≥ 1 GiB`・DFly2 受容率・新設封印テストで最終確認する。

---

## 8. 設計論点：通常最適 MLA (`T=1`) vs Looped 前提 MLA (`T=2/3`) の違いと Phase B5 分岐

Phase B4 は `max_ctx=2048` 密領域・`T=1` 単一パス前提で作られており、**「通常 `T=1` の最適 MLA」自体にも改善余地がある一方、「Looped 前提の最適 MLA」とは以下の 3 点で最適解がずれる**。

### 1. 層別ランク配分 (`alloc_5_6_5_keep59`) の違い

- Phase B4 の配分（`/home/ryu/projects/qsa-mla/configs/b4_rank_alloc.json`: Core 4 層は `L27=256, L31=384, L35=512, L39=512`, 計 `1,664` = 全 `6,144` の `27.1%`）は `T=1` の KL 最小化に基づく。
- **Looped 前提では重み付けが変わる：**
  - Core 4 層の潜在近似誤差と `Q4_0` 量子化誤差は `T` 周反復して増幅されるため、**特に `L27=256` がボトルネック**になりやすい。
  - Option 1（全 Pass 独立）を採る場合、Core 1 ランクあたりの 1M VRAM コストは Prelude/Coda 層の **`T` 倍**重くなるため Core を大きくしにくい。逆に **`Option 2P`（Prompt 共有）を採る場合、長文 Prompt VRAM は Core でも `1×` のまま**なので、`T=1` 最適よりも Core 側（`L27, L31, L35, L39`）へランク予算を厚く振りやすい。

### 2. 凍結 `w_uk` / `w_uv` 基底が張る共分散空間の違い（Opus P1-1 の核心）

- Weight Absorption と Volta WMMA のため推論時は `w_uk` / `w_uv`（`[HKV, R, 192]` / `[HKV, 256, R]`）を凍結する。
- Opus P1-1 で確認された通り、`T=1` の活性化共分散だけで SVD＋蒸留した B4 の凍結 `w_uk`/`w_uv` は、`Looped v3.1` が学習した K/V LoRA 差分の **`16.8〜29.6%`（ランダム偶然値 `R/1792` と同等）しか張れていない**。
- **Looped 前提の MLA（または Multi-Pass 共通 MLA）を作る場合：** 最初から **`Pass 0 + Pass 1..T-1` 両方の入力共分散／注意出力を含む混合分布** で SVD 初期化（Weighted Procrustes / データ共分散重み付き SVD）と QAT 蒸留を行うことで、`T=1` 性能をほぼ落とさずに `Looped` 側が求める `K_nope`/`V` 空間を凍結 `w_uk`/`w_uv` 自体へ織り込める。

### 3. QSA 疎アテンション（`> 2,048` トークン）未最適化の残課題

- Phase B4 は `/home/ryu/projects/qsa-mla/scripts/train_phase2_b4.py` (`:199`) の Dense `is_causal=True` SDPA（`max_ctx=2048`）のみで蒸留されており、**`>2,048` トークンの QSA Top-512 疎アテンション下では `T=1` でもまだ最適化されていない**。
- 疎選択時は Top-512 ブロックだけにソフトマックス重みが集中するため、全トークン平均 MSE とは誤差の効き方が変わる（G1 ゲートで直確認する対象）。

### 4. Phase B5 への 2 戦略とゲート連動の判断基準

| 戦略 | 設計方針 | メリット | デメリット / リスク |
| --- | --- | --- | --- |
| **戦略 X（本命・推奨）**<br>**共通ベース Phase B5（Sparse + Multi-Pass 共分散 MLA）** | `T=1` 単体でも B4 を上回り（`>2K` QSA 疎領域対応）、かつ Core `w_uk`/`w_uv` が Pass `0..T-1` 共分散も張る **1 本の MLA ベース** を構築 | モデル 1 本で **`T=1` 高速モード（~80 t/s）** と **`T=2/3` Looped** をフラグ切替可能 | 単体 `T=1` 特化より基底容量をわずかに Pass 1..2 へ割く分、極小幅のトレードオフ余地あり |
| **戦略 Y**<br>**Looped 専用 MLA + 同時最適化** | `T=1` 互換を割り切り、`T=3` 前提でランク配分・`w_uk`/`w_uv`（`o_proj` マージ含む）・Looped アダプタを端から同時最適化 | `T=3` 単体の理論上限精度が最も高い | GGUF モデルが **`T=1` 用と `T=3` 用の 2 本管理** になり `T=1` フォールバック不可 |

**判断ルール：** まず Step 0a と Step 0b（特に **G1：MLA-B4 疎領域健全性** と **G4：`B-kr` 移植後の QSA-GQA+Loop 対比劣化幅**）を測る。**G1 で MLA ベースの疎領域劣化が見つかった場合、または G4 で Core 凍結基底の表現力不足がボトルネックと確認された場合**に、Step 1（Looped 単独調整）へ進む前段階として **戦略 X（Phase B5：Sparse + Multi-Pass 共分散 MLA 化）** を実施する。

---

## 9. 方針確定：PyTorch 全面廃止（ネイティブ CUDA 一貫）＋ 誤差修正込みループ前提 MLA (`EC-MLA`) 設計 & Step 0a 実測反映

ユーザー方針および [Step 0a 実測結果（108 試技）](bench-results/2026-12-03-qwen27b-step0a-mla-loop/README.md) を受け、本プロジェクトの実装・評価・学習基盤を以下に確定する。

### 9.1 絶対原則：PyTorch 全面廃止（評価・学習とも `IKISUGI` ネイティブ CUDA 一貫）

- **PyTorch は今後一切使用しない**（低速・Volta V100 非最適・FP16 64 層 55.8 GB 分散ロードのオーバーヘッド・推論カーネルとのパリティ誤差源を根絶するため）。
- 評価（Step 0b）も適応学習（Step 1/2）もすべて `z170-desktop1729:/home/ryu/projects/IKISUGI` 内の **ネイティブ CUDA / cuBLAS / C++** で実装し、`Q4_K_M-Q8W` 凍結バックボーン上で直接動作させる：
  - **速度・メモリ**: V100 上で推論時そのままの **600〜940 tok/s**・16 GB 級（`L24..63` のみなら約 10 GB）に収まり、V100×2 で余裕を持って並列実行できる。
  - **パリティ保証**: 学習時 Forward と推論カーネルが同一 CUDA 実装（`Q4_0` / `Q8_0` / Exact 256-dim KNorm / QSA Top-512 疎ブロック / Weight Absorption）を共有するため、PyTorch–エンジン間ギャップ **G0 は原理的に 0**。

### 9.2 Step 0a 実測で確定した根拠

| モデル / 実験 | スコア (/12) | 完全正解 | `length`打切 | Decode / 10-16K PP | 確定した事実 |
| --- | ---: | ---: | ---: | --- | --- |
| `S0_mla_t1` (`MLA-B4 T=1`) | 7.17 (59.7%) | 7/12 | 4 | 78.38 / 940.8 t/s | 素の `MLA-B4` は `M0_qsa_noloop` (`9.00`) 比 `-1.83` 点 |
| `S2_mla_t2_skip` (`MLA-B4 T=2 Skip`) | **10.75 (89.6%)** | **10/12** | **1** | **62.54 / 938.2 t/s** | 未学習の `T=2 Skip` で急回復、かつ Option 1 独立 KV でも 1M 枠（+2.29 GiB）に収まる |
| `S3_mla_t3_full` (`Q4_0`/`Q8_0`) | 8.92 (74.3%) | 7/12 | 3 | 52.67 / 617.0 t/s | `T=3` では量子化誤差蓄積が効く |
| `S5_mla_t3_full_q8fp16` (GPU 1) | **10.33 (86.1%)** | **9/12** | **1** | 46.90 / 561.4 t/s *(GPU 1)* | **`Q8_0/FP16` 化だけで `+1.41` 点・打切 `3→1`**（量子化誤差のパス蓄積を実証） |
| `S6_mla_t3_full_w0` (GPU 1) | 8.40 (70.0%) | 7/12 | 1 | 47.96 / 555.3 t/s *(GPU 1)* | 未学習状態でも `LoopCD ω=0.15` (`8.92`) ＞ `ω=0.0` (`8.40`) |
| `S7/S8_qsa_t3_*_zerokv` (GPU 1) | **9.83 / 10.00** | 9/12, 10/12 | 1, 2 | 48.68 / 46.51 t/s *(GPU 1)* | `QSA-GQA` で K/V `lora_b=0` でも崩れず（対 `M1 10.00` / `M2 9.17`）**Gap 1 主因説を棄却** |

### 9.3 誤差修正込みループ前提 MLA（`EC-MLA`: Error-Correcting Looped MLA）の 4 本柱

通常 MLA（`T=1` 単発圧縮）と異なり、ループ前提 MLA は **「Pass 0（1M 用粗圧縮予測）→ Pass 1 / Pass 2（落ちた低ランク成分と量子化誤差を物理的に足し戻す反復補正器：Predictor–Corrector）」** として設計する。

1. **2 段階残差 MLA（`Option 2P-Mixed` ＋ 直交誤差基底 $U_{\text{err}}$）**
   - **Pass 0（1M 長文共有バンク）**: 現行 `Q4_0 c_kv + Q8_0 k_rope`（Prompt 共有 `7.88 GiB` 維持）。
   - **Pass 1/2 生成専用バンク（`Option 2P`）**: Prompt 区間は Pass 0 エイリアス、生成区間 `floor(P/4)*4` 以降だけ独立確保し、① **混合精度 `Q8_0 c_kv + FP16 k_rope`**（`3,880 B/tok/pass` → 64K 生成 × 2 パスでも **`+0.47 GiB`**）を採用し、さらに ② 必要に応じて **直交誤差基底 $U_{\text{err}}$**（残差ランク `+128〜256`）を追加して $K_{\text{nope}} \approx U_{k,0} c_0 + U_{k,\text{err}} c_{\text{err}}$ を復元する。1M Prompt VRAM は 1 バイトも増えない。
2. **`T=3` ネイティブ Core ランク配分＆マルチパス共分散 $U_0$**
   - `Option 2P` により Prompt の Core VRAM は `1×` のままにできるため、`L27=256` ボトルネックを解消する Core 厚め配分へ見直し、凍結 $U_0$（`w_uk`/`w_uv`）自体を **Pass 0 + Pass 1 + Pass 2 混合共分散 × 実 QSA 疎選択マスク** 下で最適化する。
3. **GDN 12 層 + MLP + `CrossPassMixer` のデノイザ化（誤差フィードバック収縮）**
   - Core 16 層中 12 層（GDN）と全 MLP は量子化 KV を持たない。非圧縮 `QSA-GQA T=3 (ω=0)` 教師に対し、**Core 出口 (`L39` Pass 1 / Pass 2) の中間隠れ状態 MSE** と収縮正則化を掛け、Pass を追うごとに MLA 誤差を増幅ではなく**打ち消す（収束させる）フィルタ**として学習する。
4. **`B-kr` 厳密移植（`L51` 除外）＋ `o_proj` 出力残差補償**
   - `K_rope`（`dr=4`, 256-dim）は Dense K-LoRA 先頭 64 行/head から `w_kr` へ厳密移植し、`o_proj` LoRA を $\text{Attn}_{\text{GQA}} - \text{Attn}_{\text{MLA}}$ の残差補償へ特化させる（DFly2 ペア層 `L51` は干渉回避のため対象外）。

### 9.4 ネイティブ CUDA 実行手順（改訂版 Step 0b / Step 1 / Step 2）

1. **Step 0b（ネイティブ CUDA 評価：`TEACH` / `SCORE`）**
   - [`qwen35_driver.cu`](../engine/src/qwen35_common/qwen35_driver.cu) `--serve` へ `TEACH` / `SCORE` コマンドを追加し、`mm_head` バッチ化＋GPU 上 `log_softmax`／`double` 精度厳密 FKL・RKL・Top-1・`</think>` 確率変化・`L39` Pass 0/1/2 隠れ状態ドリフト (`rel_l2`, `cos`) を `/dev/shm` FIFO 経由で 2-GPU 並列ストリーミング計測する。
   - `<2K / 2–8K / 8–16K` で **G1（疎領域 MLA-B4 健全性）**・**`T=2` vs `T=3`・`Q4` vs `Q8` の Pass 別誤差増幅率**・**G4（適応学習の要否）** を数分で確定する。
2. **構造改善の即時反映（推論先行）**
   - [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) / [`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh) へ **`Option 2P-Mixed`（Prompt 共有・生成のみ `Q8_0/FP16` 独立 KV）** ＋ **`B-kr` 移植フック** を実装し、`S3 → S5` の `+1.41` 点回復が 1M 枠内で再現することを確認。
3. **Step 1/2（ネイティブ CUDA 誤差修正学習 `strata-loop-train` → Phase B5 判断）**
   - `L0..L23` アンカー活性と Pass 0 状態をネイティブ CUDA で事前書き出し、`L24..L63 + Head`（`Q4_K_M-Q8W` 約 10 GB）だけを V100 上に載せて CUDA/cuBLAS で Looped / `EC-MLA` アダプタを更新し、4K–16K 実 QSA 疎条件仕上げ・1M VRAM（`≥ 1 GiB` 空き）・DFly2 受理率検証を経て出荷する。

---

## 10. Step 0b ネイティブ CUDA 本計測結果とゲート判定 (G1 / G3 / G4)

コミット `cd982cb`（[`qwen35_driver.cu`](../engine/src/qwen35_common/qwen35_driver.cu) `TEACH`/`SCORE`）を用い、PyTorch を一切使用せず 2-GPU（GPU 0 `V100-PCIE-32GB` = 教師 / GPU 1 `PG500-216` = 生徒、POSIX FIFO ストリーミング、`--max-context 16384 --chunk 1024`）で **24 本（計 28,379 評価トークン＋101,183 プリフィルトークン）× 10 構成 = 240 ペア**を全完走した（総計測時間 **`2,328.48 s`** / 38.8 分、`/mnt/data2/qsa27b/data/mla_v3/test.jsonl.gz` 未開封）。なお別スモーク試験で計測済みの GPU 0 vs GPU 1 同一モデル間 FP16 丸め順序差の下限は `FKL = 0.000443` である。

### 10.1 評価スイート内訳（24 件）

- **`<2K` バケット（9 件 / Prefill `555` tok / Scored `8,923` tok）**: `ja_sft` 3 件、`thinking_s` 4 件、`en_web` 2 件（`/mnt/data2/qsa27b/data/mla_v3/dev.jsonl.gz`）
- **`2–8K` バケット（11 件 / Prefill `40,147` tok / Scored `15,360` tok）**: `thinking_l` 4 件、`code_agent` 4 件、`recall_8k` 3 件（`/mnt/data2/qsa27b/data/mla_v3/dev.jsonl.gz`、`recall_8k` は `6.8K–8.0K` 疎領域の末尾 `1,024` tok を評価）
- **`8–16K` バケット（4 件 / Prefill `60,481` tok / Scored `4,096` tok）**: `recall_16k` 4 件（`/mnt/data2/qsa27b/data/recall-eval-16k.jsonl.gz`、`15.1K–16.2K` 深層疎領域の末尾 `1,024` tok を評価）
- **Reasoning 集計（12 件 / Scored `14,930` tok）**: `thinking_s` + `thinking_l` + `code_agent`（12 件すべて評価区間内に `</think>` ID=`248069` を含む）

### 10.2 全 10 構成 × 長文バケット計測結果

| 構成 ID | 内容 | `<2K` FKL / Top-1 | `2–8K` FKL / Top-1 | `8–16K` FKL / Top-1 | `ALL` FKL / RKL / Top-1 | Reasoning `Δlogp` / `abs Δ` (`</think>`) | `L39` `rel_l2` (`P0 / P1 / P2`, ALL) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C1_t1_q4` | `T=1` Q4 (G1 基準) | `0.0246` / `94.12%` | `0.0343` / `93.16%` | `0.0621` / `83.35%` | `0.0352` / `0.0388` / `92.04%` | `+0.6822` / `0.8795` | `—` |
| `C2_t1_q8` | `T=1` Q8/FP16 | `0.0232` / `94.22%` | `0.0312` / `93.83%` | `0.0535` / `87.33%` | `0.0319` / `0.0346` / `93.01%` | `+0.6700` / `0.8580` | `—` |
| `C3_t2_full_q4` | `T=2` Full ω=0 Q4 | `0.0273` / `94.32%` | `0.0328` / `93.29%` | `0.0568` / `86.30%` | `0.0345` / `0.0378` / `92.61%` | `+0.8933` / `1.0005` | `0.1596 / 0.1621` |
| `C4_t2_full_q8` | `T=2` Full ω=0 Q8/FP16 | `0.0256` / `94.50%` | `0.0299` / `93.74%` | `0.0502` / `88.35%` | `0.0315` / `0.0341` / `93.20%` | `+0.8640` / `0.9709` | `0.1541 / 0.1562` |
| `C5_t3_full_q4_w0` | `T=3` Full ω=0 Q4 (G4 基準) | `0.0271` / `94.26%` | `0.0328` / `93.44%` | `0.0566` / `86.28%` | `0.0345` / `0.0377` / `92.67%` | `+0.8850` / `0.9932` | `0.1596 / 0.1491 / 0.1593` |
| `C6_t3_full_q8_w0` | `T=3` Full ω=0 Q8/FP16 (`2P-Mixed` 上限) | `0.0253` / `94.34%` | `0.0296` / `93.88%` | `0.0508` / `88.89%` | `0.0313` / `0.0340` / `93.30%` | `+0.8790` / `0.9812` | `0.1541 / 0.1436 / 0.1538` |
| `C7_t3_full_q4_w015` | `T=3` Full ω=0.15 Q4 (`LoopCD`) | `0.0273` / `94.09%` | `0.0330` / `93.33%` | `0.0574` / `86.23%` | `0.0347` / `0.0381` / `92.54%` | `+0.8911` / `0.9984` | `0.1596 / 0.1491 / 0.1593` |
| `C8_qsa_full_vs_skip` | `QSA-GQA T=3` Full vs Skip | `0.0079` / `98.61%` | `0.0038` / `97.98%` | `0.0041` / `95.53%` | `0.0051` / `0.0042` / `97.82%` | `+0.0858` / `0.3442` | `0.0026 / 0.0272 / 0.0296` |
| `C9_t3_skip_q4_w0` | `T=3` Skip ω=0 Q4 | `0.0263` / `94.22%` | `0.0333` / `93.53%` | `0.0596` / `84.38%` | `0.0349` / `0.0383` / `92.42%` | `+0.8544` / `0.9802` | `0.1596 / 0.1497 / 0.1590` |
| `C10_t3_skip_q8_w0` | `T=3` Skip ω=0 Q8/FP16 | `0.0245` / `94.27%` | `0.0303` / `93.91%` | `0.0513` / `87.08%` | `0.0315` / `0.0343` / `93.04%` | `+0.8494` / `0.9657` | `0.1541 / 0.1443 / 0.1535` |

**疎選択・思考サブドメイン抜粋（FKL / Top-1）**:

- `C1_t1_q4`: `recall_8k` `0.0498` / `87.40%`, `recall_16k` `0.0621` / `83.35%`, `thinking_s` `0.0150` / `97.27%`, `thinking_l` `0.0263` / `94.82%`, `code_agent` `0.0380` / `94.18%`
- `C2_t1_q8`: `recall_8k` `0.0456` / `89.26%`, `recall_16k` `0.0535` / `87.33%`, `thinking_s` `0.0141` / `97.05%`, `thinking_l` `0.0234` / `95.22%`, `code_agent` `0.0353` / `94.51%`
- `C4_t2_full_q8`: `recall_8k` `0.0386` / `89.19%`, `recall_16k` `0.0502` / `88.35%`, `thinking_s` `0.0165` / `96.93%`, `thinking_l` `0.0247` / `95.10%`, `code_agent` `0.0336` / `94.44%`
- `C5_t3_full_q4_w0`: `recall_8k` `0.0426` / `88.41%`, `recall_16k` `0.0566` / `86.28%`, `thinking_s` `0.0173` / `96.71%`, `thinking_l` `0.0273` / `94.90%`, `code_agent` `0.0362` / `94.33%`
- `C6_t3_full_q8_w0`: `recall_8k` `0.0389` / `89.39%`, `recall_16k` `0.0508` / `88.89%`, `thinking_s` `0.0164` / `96.71%`, `thinking_l` `0.0244` / `95.15%`, `code_agent` `0.0326` / `94.72%`
- `C8_qsa_full_vs_skip`: `recall_8k` `0.0037` / `94.92%`, `recall_16k` `0.0041` / `95.53%`, `thinking_s` `0.0075` / `98.94%`, `thinking_l` `0.0027` / `99.00%`, `code_agent` `0.0059` / `98.25%`

### 10.3 ゲート判定（G1 / G3 / G4）と設計上の確定事実

1. **G1 ゲート（`MLA-B4` 単体 `T=1` の疎領域健全性：`KL ≤ 2× (<2K)` かつ `Top-1 ≥ 88%`）：既定 `Q4/Q8` では `FAIL`、ただし `Q8/FP16`＋ループで境界回復**
   - **既定 `C1_t1_q4`**: `<2K` `0.0246` に対し `8–16K` が **`FKL = 0.0621`（`2.53× > 2×`）**・**`Top-1 = 83.35%`（`< 88%`）** で **明確に `FAIL`**（`recall_8k` も `0.0498 / 87.40%`）。
   - **量子化 vs 低ランクの切り分け（`C2` vs `C1`）**: 同じ重みのまま `--mla-kv-q8 --mla-krope-fp16` に切り替えただけで `8–16K` は `FKL 0.0621 → 0.0535`（`-14.0%`）・`Top-1 83.35% → 87.33%`（**`+3.98 pp`**）まで回復し、さらに **`C4_t2_full_q8`（`T=2` `Q8/FP16`）は `FKL = 0.0502`（`1.96× ≤ 2×`）・`Top-1 = 88.35%`（`≥ 88%`）**、**`C6_t3_full_q8_w0` は `8–16K Top-1 = 88.89%`（`+5.54 pp`）** と G1 基準線を突破した（`recall_8k` も `0.0386 / 89.19%`〜`0.0389 / 89.39%`）。
   - つまり `MLA-B4` の 8K–16K 疎領域劣化は **① `Q4_0 c_kv + Q8_0 k_rope` 量子化誤差** と **② 未学習のままでもループ (`T=2/3`) で一部回復する表現誤差（`Q4` でも `8–16K Top-1` `83.35% → 86.30%`）**、および **③ `Q8/FP16` 下に残る `FKL ≈ 0.050` 分の「密領域 (`≤2K`) 共分散 `U_0` と疎選択ブロック不整合」** の 3 成分に分解できた。
2. **G4 ゲート（未学習 `MLA+Loop` vs `QSA-GQA+Loop` で `KL > 0.03` または思考終了確率ズレ過大なら適応学習を発動）：`TRIGGERED`（構造補正と適応学習の両方が必要）**
   - 主基準 `C5_t3_full_q4_w0` は **`ALL FKL = 0.0345 > 0.03`**（`2–8K = 0.0328`, `8–16K = 0.0566`）。最良の未学習 `C6_t3_full_q8_w0` でも **`ALL FKL = 0.0313 > 0.03`**（`8–16K = 0.0508`）で閾値を上回る。
   - **最重要発見 — `</think>` 確率の系統的正バイアス（早期思考打切りの直接原因）**: Reasoning 12 件（`14,930` tok）で `Δlog p(</think>) = log p_MLA(</think>) - log p_QSA(</think>)` を測ると、全構成で **`+0.68`（`T=1`）→ `+0.86〜+0.89`（`T=2/3`）**、絶対平均 **`|Δlog p(</think>)| = 0.97〜1.00`**（閾値 `≤ 0.1` の **約 10 倍**）となった。これは `MLA-B4` が教師より `</think>` 確率を平均 **`e^+0.88 ≈ 2.4×`** 高く見積もることを意味し、しかも **`Q8/FP16`（`C6` `|Δ|=0.9812`）ではほぼ動かない（`-0.012` のみ）**。よって **KL 改善には `Option 2P-Mixed`（`Q8/FP16`）が効くが、`</think>` 整合と `L39` 低ランク残差（`P0=0.154 → P1=0.144 → P2=0.154` で周回収束せず）を直すには `EC-MLA` 適応学習＋`Stop-Guard` が不可欠** である。
3. **Skip-Prefill 単体シフト（`C8`）および `T=2` vs `T=3` / `LoopCD ω` 比較**:
   - **Skip-Prefill 純粋シフト（`C8_qsa_full_vs_skip`）**: `ALL FKL = 0.0051`・`Top-1 = 97.82%`・`L39 rel_l2 = (0.0026 / 0.0272 / 0.0296)`。`eval_start=0` の `en_web` は `FKL = 0.0000`、`recall_8k/16k` も `0.0037 / 0.0041` と小さい一方、短い会話接頭辞をスキップする `ja_sft`（`FKL = 0.0154`）や `thinking_s`（`0.0075`）でシフトが出る。
   - **`T=2` vs `T=3`（`C4` vs `C6`）**: `Q8/FP16` 同士で `C4 (T=2)` は `ALL FKL = 0.0315` / `8–16K = 0.0502`、`C6 (T=3)` は `ALL FKL = 0.0313` / `8–16K = 0.0508` とほぼ同等であり、推論速度（`+18%`）と生成 KV 消費（半分）面で **`T=2` の費用対効果が非常に高い**。なお **G3 ゲート（`Option 2P` vs `Option 1` の生成トークン一致）** 自体は次回 `Option 2P-Mixed` 実装時に [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) 上で直接検証する。
   - **`LoopCD ω=0.15` vs `ω=0`（`C7` vs `C5`）**: `ALL FKL` は `0.0345 → 0.0347`、`8–16K` は `0.0566 → 0.0574` と外挿分が誤差を `+0.0003〜+0.0009` わずかに拡大するのみ。

### 10.4 確定した次アクション優先順位

1. **最優先（構造改善・推論先行）**: [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) / [`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh) へ **`Option 2P-Mixed`（Prompt は 1× 共有 `Q4/Q8`、生成 `floor(P/4)*4..` だけ Pass `1..T-1` 独立 `Q8_0/FP16`）** と **`B-kr` 移植（`L51` 除外）** を実装し、`G3`（`Option 2P` vs `Option 1` 一致）・`Step 0b` 上の `S3 → S5` 相当回復・`1M` VRAM 枠内収容を確認する。
2. **次段（ネイティブ CUDA 適応学習 `strata-loop-train` → 必要に応じ Phase B5 補強）**: `C6` でも残る `L39` ズレ（`12–22%`）と `</think>` 正バイアス（`+0.88` nats）を **`T=3` / `T=2` 非圧縮 `QSA-GQA (ω=0)` 教師への `L39` 収縮 MSE + `0.8 FKL + 0.2 RKL` + `T=1` 基準 `Stop-Guard`** で CUDA 上から直接学習し、`8–16K` 疎領域 FKL が `0.03` を切るかを見て（必要なら `8–16K` 疎共分散＋誤差基底 `U_err` を含む **戦略 X: Phase B5 ベース更新** へ進む）最終判定する。

---

## 11. Option 2P-Mixed + B-kr 実装および G3 / 1M VRAM / DFly2 / Step 0b (`C11–C14`) 検証結果

コミット `be0111c` にて、[`qwen35_trunk.hpp`](../engine/src/qwen35_common/qwen35_trunk.hpp) / [`qwen35_trunk.cu`](../engine/src/qwen35_common/qwen35_trunk.cu) / [`looped_adapter.cuh`](../engine/src/adapters/looped_adapter.cuh) / [`looped_adapter.cu`](../engine/src/adapters/looped_adapter.cu) / [`qsa27b_kernels.cuh`](../engine/src/qsa27b/qsa27b_kernels.cuh) / [`qsa27b_engine.cu`](../engine/src/qsa27b/qsa27b_engine.cu) へ **`Option 2P-Mixed`（`--mla-2p-gen N --mla-2p-mixed`）** および **`B-kr` 厳密 LoRA 移植（`--loop-b-kr`）** を実装し、`python3 tools/check_model_boundaries.py --no-allowlist`（`1194 __global__` カーネル / `ok`）、`python3 tools/check_links.py`、`git diff --check`、および `sm_70` CUDA スピル監査（[`k_qsa_mla_sparse_flash_wmma_2p`](../engine/src/qsa27b/qsa27b_kernels.cuh) / [`k_qsa_mla_decode_splitk_wmma_2p`](../engine/src/qsa27b/qsa27b_kernels.cuh) 計 27 種、2P インデクサ・TC 補助・[`k_mla_kv_convert_range`](../engine/src/qsa27b/qsa27b_kernels.cuh) すべて `STACK 0 / LOCAL 0`）をすべて通過した。なお `B-kr` は DFly2 安全性のため `L.attn_idx < kPairedSlot0` として `L51`（スロット 12 以降）を除外し、`--serve` マルチターン用に `two_phase_split`（4 バイト）を状態チェックポイントへ保存・復元する。

### 11.1 G3 パリティゲート（`Option 1` vs `--mla-2p-gen 4096`、`T=3 Skip ω=0`、GPU 0）

| サブテスト | 対象・条件 | 評価結果 | 判定 |
| --- | --- | --- | --- |
| `G3-A` (`Q4_0/Q8_0`) `TEACH`/`SCORE` | 4 文書（`01_<2K_ja_sft` `es%4=0`, `11_2-8K_thinking_l` `1`, `19_2-8K_recall_8k` `3`, `21_8-16K_recall_16k` `2`） | 全 4 文書 **`FKL = 0.000e+00`**, **`Top-1 = 100.00%`**, **`L39 max rel_l2 = 0.000e+00`** | PASS |
| `G3-A` Greedy Decode (CUDA Graph ON) | `<2K` (`256` tok) および `~8K` 疎 (`7,800` tok) 各 `GEN 64` | `<2K` **`64/64`**, `~8K` **`64/64`** 完全一致 | PASS |
| `G3-B` (`Q8_0/FP16`) `TEACH`/`SCORE` | `--mla-kv-q8 --mla-krope-fp16` で同 4 文書（全 `es%4`） | 全 4 文書 **`FKL = 0.000e+00`**, **`Top-1 = 100.00%`**, **`L39 max rel_l2 = 0.000e+00`** | PASS |
| `G3-B` Greedy Decode (CUDA Graph ON) | `<2K` および `~8K` 疎 各 `GEN 64` | `<2K` **`64/64`**, `~8K` **`64/64`** 完全一致 | PASS |
| `G3-C` `--serve` マルチターン checkpoint resume | Turn 1 (`GEN 32`) → Turn 2 継続 (`GEN 32`) → Turn 3 `split_pre` 巻戻し (`GEN 32`) | Turn 1 **`32/32`** (`resume=0`), Turn 2 **`32/32`** (`resume=234`), Turn 3 **`32/32`** (`resume=200`) 全一致 | PASS |

### 11.2 1M コンテキスト VRAM 余剰・DFly2 スモークテスト（GPU 0）

| 検証項目 | 条件（`--max-context` / `--chunk` / フラグ） | 実測値（`V100-32GB`, `32,768 MiB`） | 判定 |
| --- | --- | --- | --- |
| 1M VRAM (`T=3 Skip`) | `MLA-B4`, `--loop-passes 3 --loop-cd-omega 0.15 --loop-skip-prefill --loop-b-kr --mla-2p-gen 65536 --mla-2p-mixed --max-context 1048576 --chunk 512`, `GEN 4` | `slots=24`, KV **`8.35 GiB`**, Ready 使用 `27,072 MiB` / 空き `5,423 MiB`, `GEN 4` 後 使用 `27,090 MiB` / 空き **`5,405 MiB`（`5.28 GiB` 余剰）** | PASS (`≥ 1 GiB`) |
| 1M VRAM (`T=2 Skip`) | 同上（`--loop-passes 2`） | `slots=20`, KV **`8.11 GiB`**, Ready 使用 `26,748 MiB` / 空き `5,747 MiB`, `GEN 4` 後 使用 `26,762 MiB` / 空き **`5,733 MiB`（`5.60 GiB` 余剰）** | PASS (`≥ 1 GiB`) |
| DFly2 ベースライン (`1P Q4/Q8`) | `MLA-B4` + `T=3 Skip ω=0.15` + `dfly2-p5/best.safetensors`, `128` tok → `-n 32` | `28.02 tok/s`, `mean_tau=2.000` (`acc=13/22`), post-dfly2 空き `11.68 GiB` (`11,956.2 MiB`) | PASS |
| DFly2 (`2P-Mixed + B-kr`) | 同上 + `--mla-2p-gen 4096 --mla-2p-mixed --loop-b-kr` | **`28.30 tok/s`**, `mean_tau=2.000` (`acc=13/22`), post-dfly2 空き **`11.73 GiB` (`12,014.2 MiB`)**, 生成 `32` tok 完全一致・異常なし | PASS |

### 11.3 Step 0b 追加 A/B 結果（`C11–C14`, 24 文書 28,379 評価トークン, 2-GPU POSIX FIFO, PyTorch 不使用）

| 構成 ID | 構成（対 `QSA-GQA Skip ω=0` 教師） | `<2K` FKL / Top-1 | `2–8K` FKL / Top-1 | `8–16K` FKL / Top-1 | `ALL` FKL / RKL / Top-1 | Reasoning `Δlogp` / `abs Δ` | `L39` `rel_l2` (`P0 / P1 / P2`, ALL) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C9_t3_skip_q4_w0` (基準) | `T=3` Skip Q4/Q8 (`1P`) | `0.0263` / `94.22%` | `0.0333` / `93.53%` | `0.0596` / `84.38%` | `0.0349` / `0.0383` / `92.42%` | `+0.8544` / `0.9802` | `0.1596 / 0.1497 / 0.1590` |
| `C10_t3_skip_q8_w0` (上限) | `T=3` Skip Q8/FP16 (`1P`) | `0.0245` / `94.27%` | `0.0303` / `93.91%` | `0.0513` / `87.08%` | `0.0315` / `0.0343` / `93.04%` | `+0.8494` / `0.9657` | `0.1541 / 0.1443 / 0.1535` |
| **`C11_t3_skip_2pmix`** | `T=3` Skip `2P-Mixed` (`Q4/Q8` base + `Q8/FP16` gen) | `0.0260` / `94.26%` | `0.0326` / `93.63%` | `0.0576` / `84.42%` | `0.0341` / `0.0374` / `92.50%` | `+0.8521` / `0.9762` | `0.1596 / 0.1482 / 0.1574` |
| `C12_t3_skip_q4_bkr` | `T=3` Skip `Q4/Q8` + `B-kr` (`L51` 除外) | `0.0263` / `94.21%` | `0.0333` / `93.58%` | `0.0592` / `84.50%` | `0.0349` / `0.0383` / `92.47%` | `+0.8562` / `0.9818` | `0.1596 / 0.1496 / 0.1589` |
| **`C13_t3_skip_2pmix_bkr`** | `T=3` Skip `2P-Mixed + B-kr` (`L51` 除外) | `0.0260` / `94.26%` | `0.0325` / `93.59%` | `0.0573` / `84.67%` | **`0.0340`** / `0.0373` / **`92.52%`** | `+0.8523` / `0.9767` | `0.1596 / 0.1481 / 0.1574` |
| **`C14_t2_skip_2pmix_bkr`** | `T=2` Skip `2P-Mixed + B-kr` (`L51` 除外) | `0.0258` / `94.26%` | `0.0328` / `93.47%` | **`0.0570`** / **`84.79%`** | `0.0341` / `0.0374` / `92.47%` | **`+0.8384`** / **`0.9665`** | `0.1596 / 0.1597` |

**結論と次段アクション**:

1. **`Option 2P-Mixed` 単体（`C11` vs `C9`）**: Prompt 領域（`16K` 文書の約 94%）が共有 `Q4/Q8` バンクに残る条件でも、生成領域の `Q8/FP16` 化のみで `C9 → C10` ギャップの **`21.9%`（ALL FKL `0.0349 → 0.0341`）**・**`24.6%`（8–16K FKL `0.0596 → 0.0576`）** を回復し、`L39 P1/P2` 誤差も低減した（`1M` コンテキストで **`5.28 GiB` 余剰**）。
2. **`B-kr` 併用効果（`C12` vs `C9`, `C13` vs `C11`）**: 推論レイテンシ・DFly2（`mean_tau=2.000`, `28.30 tok/s`）を一切損なわず一貫して小幅改善し、`C13` で `C9 → C10` ギャップの **`24.5%`（ALL `0.0340`）**・**`27.7%`（8–16K `0.0573` / `84.67%`）** を回復した。
3. **`T=2` 運用優位性（`C14` vs `C13`）**: `C14`（`T=2`）は `C13`（`T=3`）と同等の `ALL FKL = 0.0341`・上回る `8–16K`（`0.0570` / `84.79%`）・小さい `</think>` バイアス（`+0.8384 / 0.9665`）を示しつつ、評価時間も短く（`203.4 s` vs `213.0 s`）1M 空き VRAM も最大（`5.60 GiB`）となる。
4. **次マイルストーン**: 残差の主因である共有プロンプト部の `Q4/Q8` 誤差・`L39` 低ランク残差（`0.148–0.160`）・`</think>` 正バイアス（`+0.84–0.85`）を解消するため、予定通りネイティブ CUDA 適応学習（`strata-loop-train` による `EC-MLA` + `Stop-Guard`、必要に応じ `≤512K` 用 `Q8/FP16` ベース選択）へ進む。

---

## 12. ネイティブ CUDA 適応学習（`strata-loop-train`）設計書

Stage 1 適応学習（`EC-MLA` + 確率加重非対称 `Stop-Guard` + `L39` パス収縮 MSE）の PyTorch 非使用ネイティブ CUDA 実装設計書を [STRATA_LOOP_TRAIN_DESIGN.md](STRATA_LOOP_TRAIN_DESIGN.md)（Rev 4）にまとめた。Step 0b / Section 11 の主指標と整合させるため **同一 `T` 非圧縮 `QSA-GQA (ω=0)` 教師** に統一し、`T=3`/`T=2` 切替は T ブロック方式（教師無改造）、FIFO は教師終端打ち切り＋パスごと prefix 読み捨てによるホスト pinned 一括受信（`logp` + `pass_h`）、GDN 逆伝播は実走 `k_gdn_wy_*` 随伴、Backward GEMM は `t` 残存経路（`gemm_wT`: 行スケール HMMA）と `t` 縮約経路（`gemm_tT`: FP32 `Sgemm`、`d_ir` の決定論的恒等式算出含む）に完全分離した。データセットは `collect_recall` プール復元＋禁止ハッシュ＋`DF > 5` 定型文除外トークン 12-gram＋Needle-ID `> 90%` 三重フィルタで **2,907 独立文書** に浄化し（`val_tune` `98` 件 / `val_final` `24` 件・Step 0b 固定 `eval_start`・封印 `test.jsonl.gz` 未開封）、実装時は純粋分離コミット 0（Rule 4 検証）＋ `T0-a..d` 検証およびメンテナンス窓初回 `T0-e`（教師・生徒 `--chunk 512` 基準および Stop-Guard `ℓ^T >= -12` / `</think> ±8` 基準計測）を経て本学習へ進む設計としている。
