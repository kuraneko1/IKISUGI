# Haru-122B-A10B on the Strata engine

Haru is a full-duplex speech model: you talk, it listens and talks back at the same time. Its official runtime runs
the language model in llama.cpp. These scripts run it with this repository's engine instead
(`libstrata_haru.so`, loaded through `HARU_LLAMA_LIB`). The audio parts (codec, MeanFlow head, embeddings, LM head)
stay in the official runtime's PyTorch code.

## What it needs

- The official Haru runtime (the `haru` and `haru_llama` packages) installed in a venv.
- The NVFP4 GGUF of Haru-122B-A10B-Preview (about 72 GiB) with its `codec.safetensors`, `config.json` and
  `tokenizer.json`.
- The engine library, built from this repository:

  ```
  cmake -S engine -B engine/build-haru -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON \
    -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_GEOMETRY=qwen4_35b_a3b -DSTRATA_BUILD_TESTS=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  ninja -C engine/build-haru strata_haru
  ```

  (`-DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_EXPERIMENTAL_SM60=ON` is for V100; use your card's architecture.)

## Start the web demo

```
HARU_VENV=/path/to/venv HARU_GGUF=/path/to/Haru-122B-A10B-Preview-GGUF tools/haru/run_server.sh
```

It serves `http://127.0.0.1:8998`. Loading takes about 4.5 minutes. The browser needs HTTPS (or localhost) for the
microphone, for example through `tailscale serve`.

The engine places the routed experts by itself (environment variables in `haru_session_open`,
`engine/src/qwen35/q36_engine.cu`). Measured on two V100 32 GB cards and 64 GB of host memory:

| | |
|---|---|
| expert layers | 15 on GPU0, 13 on GPU1, 20 in host memory (CPU) |
| one frame (133 ms of audio) | 76 ms |
| prompt at the start of a conversation | 16 s with an 80 s voice clip, 30 s with 180 s |

PyTorch shares GPU1 and needs 14.5 GiB free there: 7.2 GiB of weights and up to 5.7 GiB while it encodes a 180 s
voice clip. The model sometimes stays silent when nobody talks to it. That is how it samples (silence or speech each
frame), not a fault: talk to it and it answers.

## Checks

| script | what it checks |
|---|---|
| `lm_smoke.py` | the engine alone: greedy text from a few prompts must be coherent |
| `lm_prefill_check.py` | a long prompt read in chunks gives the same hidden states as one position at a time |
| `haru_offline.py` | a whole conversation without the server, with the silence / speech decision of every frame |
| `haru_e2e.py` | a running server over its WebSocket API, like the browser: uploads a voice, talks, records the answer |
| `codec_peak.py` | GPU memory of the voice-clip encode for clip lengths up to 180 s |

Each script prints its usage at the top of the file. Last results (two V100s): `lm_prefill_check.py` over 1100
positions, mean cosine 0.999 and 99.5 % of next tokens the same; `haru_e2e.py` three conversations, two answered with
a self-introduction that follows the character card, one stayed silent.
