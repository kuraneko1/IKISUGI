#!/bin/bash
# Haru-122B-A10B web demo with the optimized IKISUGI/Strata q36 engine (SplitGraphs CUDA graphs, SM70 FP16 dense,
# P2P C ABI, Peer/Host 1/8 combine, KV FP16, GPU streaming prefill, prompt snapshot cache, async parallel expert load)
# and tuned Tailscale-safe playout defaults.
#
# Needs the Haru runtime (haru and haru_llama packages) in a venv, and libstrata_haru.so built from this repository:
#   cmake --build engine/build-haru --target strata_haru -j4
#
# Default layout on two 32 GiB V100s with KV FP16 + 65536 context (~2.4 h):
#   GPU0 (device 1): 14 expert layers + dense + KV FP16 (1536 MiB)
#   GPU1 (device 0): 19 expert layers + PyTorch FP16 (codec, MeanFlow head, lm_head; 7.0 GiB reserve) + stream prefill staging
#   Host RAM (3 CPU threads): 15 expert layers + lm.embed_tokens
exec 9>/tmp/haru_server.lock
if ! flock -n 9; then
  echo "haru-llama-server is already running (lock held)" >&2
  exit 0
fi
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
: "${HARU_VENV:=$HOME/haru-work/venv}"
: "${HARU_GGUF:=/mnt/data1/models/Haru-122B-A10B-Preview-GGUF}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,0}"
export STRATA_HARU_DEVICE="${STRATA_HARU_DEVICE:-1}"
export STRATA_HARU_RESERVE_GIB="${STRATA_HARU_RESERVE_GIB:-0.5}"
export STRATA_HARU_TORCH_RESERVE_GIB="${STRATA_HARU_TORCH_RESERVE_GIB:-7.0}"
export STRATA_HARU_THREADS="${STRATA_HARU_THREADS:-3}"
export STRATA_Q36_KV_F16="${STRATA_Q36_KV_F16:-1}"
export STRATA_HARU_STREAM_PF="${STRATA_HARU_STREAM_PF:-1}"
export HARU_LM_HEAD_INT8="${HARU_LM_HEAD_INT8:-0}"
export HARU_PARALLEL_POST_LM="${HARU_PARALLEL_POST_LM:-1}"
export HARU_CODEC_BACKEND="${HARU_CODEC_BACKEND:-torch}"
export HARU_PLAYOUT_START_MS="${HARU_PLAYOUT_START_MS:-200}"
export HARU_CATCHUP_TARGET_MS="${HARU_CATCHUP_TARGET_MS:-140}"
export HARU_LLAMA_LIB="${HARU_LLAMA_LIB:-$ROOT/engine/build-haru/libstrata_haru.so}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ARGS=(
  --gguf "$HARU_GGUF"
  --quant NVFP4
  --host 127.0.0.1 --port 8998
  --context "${HARU_CONTEXT:-65536}"
  --time-limit "${HARU_TIME_LIMIT:-7200}"
  --language ja
  --network-profile local
  --webrtc "${HARU_WEBRTC:-off}"
  "$@"
)

{
  echo "=== haru-llama-server launch $(date -Is) ==="
  env | grep -E '^(HARU_|STRATA_|CUDA_|PYTORCH_)' | sort
  echo "CMD: $HARU_VENV/bin/haru-llama-server ${ARGS[*]}"
  echo "=========================================="
}

exec "$HARU_VENV/bin/haru-llama-server" "${ARGS[@]}"
