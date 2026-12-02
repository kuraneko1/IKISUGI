#!/usr/bin/env bash
set -euo pipefail
BIN=/home/ryu/projects/IKISUGI-phase0/engine/build-sm70/strata-qsa27b
B4=/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf
GQA=/mnt/data2/qsa27b/gguf/unsloth-qsa-456bit-20261105/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf
DF=/mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors
DV=/mnt/data2/qsa27b/draft_vocab_48k_v2.txt
export CUDA_VISIBLE_DEVICES=0

{
  echo "=== [P0-1] 256K FILLED Plain (profile-detail, n=16) ==="
  $BIN -m "$B4" --ctx 262144 --tokens-file /tmp/phase0_256k.tok -n 16 --profile-detail

  echo "=== [P0-2] 256K FILLED DFly2 p5 Q8 (profile, n=64) ==="
  $BIN -m "$B4" --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 262144 --tokens-file /tmp/phase0_256k.tok -n 64 --profile

  echo "=== [P0-3] 256K FILLED FoRE 1b (profile, n=64) ==="
  $BIN -m "$B4" --fore --fore-mode 1b --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 262144 --tokens-file /tmp/phase0_256k.tok -n 64 --profile

  echo "=== [P0-4] 256K FILLED FoRE 2a-mtp (profile, n=64) ==="
  $BIN -m "$B4" --fore --fore-mode 2a-mtp --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 262144 --tokens-file /tmp/phase0_256k.tok -n 64 --profile

  echo "=== [P0-5] 256K FILLED FoRE 1b + --mla-kv-q8 --mla-krope-fp16 (profile, n=64) ==="
  $BIN -m "$B4" --mla-kv-q8 --mla-krope-fp16 --fore --fore-mode 1b --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 262144 --tokens-file /tmp/phase0_256k.tok -n 64 --profile

  echo "=== [P0-6] 32K SAMPLED (T=1.0, n=256): 1b vs 2a-mtp vs 2a ==="
  for m in 1b 2a-mtp 2a; do
    echo "--- 32K Sampled FoRE $m ---"
    $BIN -m "$B4" --fore --fore-mode "$m" --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 32768 --tokens-file /tmp/g0b_ja_prompt.tok -n 256 --temp 1.0 --top-k 20 --top-p 0.95 --seed 42 --profile
  done
} > /tmp/bench_262k_phase0_baseline.log 2>&1
echo "P0_BENCH_DONE"
