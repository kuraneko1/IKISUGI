#!/bin/bash
# Haru-122B-A10B web demo with the IKISUGI/Strata q36 engine in place of llama.cpp (HARU_LLAMA_LIB).
#
# Needs the official Haru runtime (the haru and haru_llama packages) in a venv, and libstrata_haru.so built from this
# repository: ninja -C engine/build-haru strata_haru (see README.md next to this script).
#
# Layout on two V100s: PyTorch (codec, MeanFlow head, embeddings, LM head) on physical GPU1 = cuda:0 here; the engine on
# physical GPU0 (= device 1 here), whole layers of experts also on GPU1 (their expert kernels run there; 14.5 GiB stay
# free there for PyTorch, see haru_session_open), the rest in host memory on the CPU pool.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
: "${HARU_VENV:=$HOME/haru-work/venv}"
: "${HARU_GGUF:=/mnt/data1/models/Haru-122B-A10B-Preview-GGUF}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1,0}
export STRATA_HARU_DEVICE=${STRATA_HARU_DEVICE:-1}
export HARU_LLAMA_LIB=${HARU_LLAMA_LIB:-$ROOT/engine/build-haru/libstrata_haru.so}
# PyTorch's allocator grows its segments instead of leaving fragments: the reference encode at the start of a
# conversation takes several GiB for a moment
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$HARU_VENV/bin/haru-llama-server" --gguf "$HARU_GGUF" --quant NVFP4 \
  --host 127.0.0.1 --port 8998 --context 8192 --language ja --network-profile local "$@"
