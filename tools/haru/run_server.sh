#!/bin/bash
# Prevent duplicate concurrent launches from colliding on GPU VRAM
exec 9>/tmp/haru_server.lock
if ! flock -n 9; then
  echo "haru-llama-server is already running (lock held)" >&2
  exit 0
fi
export CUDA_VISIBLE_DEVICES=1,0
export STRATA_HARU_DEVICE=1
export STRATA_HARU_RESERVE_GIB="${STRATA_HARU_RESERVE_GIB:-0.5}"
export STRATA_HARU_TORCH_RESERVE_GIB="${STRATA_HARU_TORCH_RESERVE_GIB:-7.0}"
export STRATA_HARU_THREADS="${STRATA_HARU_THREADS:-3}"
export HARU_LLAMA_LIB=$HOME/Strata-haru/engine/build-haru/libstrata_haru.so
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec $HOME/haru-work/venv/bin/haru-llama-server --gguf /mnt/data1/models/Haru-122B-A10B-Preview-GGUF --quant NVFP4 --host 127.0.0.1 --port 8998 --context 8192 --language ja --network-profile local "$@"
