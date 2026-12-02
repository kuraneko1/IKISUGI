#!/usr/bin/env bash
set -euo pipefail
BIN=/home/ryu/projects/IKISUGI-phase0/engine/build-sm70/strata-qsa27b
B4=/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf
DF=/mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors
DV=/mnt/data2/qsa27b/draft_vocab_48k_v2.txt
export CUDA_VISIBLE_DEVICES=0

echo "=== [P1-NIAH-PIN548] ==="
$BIN -m "$B4" --ctx 140000 --tokens-file /tmp/niah_128k.tok -n 32 > /tmp/p1_niah_pin548.log 2>&1
/home/ryu/train/gemma4-v100/bin/python /tmp/decode_niah.py /tmp/p1_niah_pin548.log

echo "=== [P1-NIAH-NOPIN] ==="
$BIN -m "$B4" --no-idx-pin --ctx 140000 --tokens-file /tmp/niah_128k.tok -n 32 > /tmp/p1_niah_nopin.log 2>&1
/home/ryu/train/gemma4-v100/bin/python /tmp/decode_niah.py /tmp/p1_niah_nopin.log

{
  echo "=== [P1-256K-1B] ==="
  $BIN -m "$B4" --fore --fore-mode 1b --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 262144 --tokens-file /tmp/phase0_256k.tok -n 64 --profile

  echo "=== [P1-256K-2AMTP] ==="
  $BIN -m "$B4" --fore --fore-mode 2a-mtp --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 262144 --tokens-file /tmp/phase0_256k.tok -n 64 --profile
} > /tmp/p1_256k_fore.log 2>&1
echo "P1_LONG_DONE"
cat /tmp/p1_256k_fore.log
