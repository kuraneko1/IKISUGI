#!/usr/bin/env python3
"""Text smoke test of a haru_llama-ABI library (embeddings in, hidden states out) on the Haru-122B GGUF.

Feeds token embeddings of a prompt, takes the hidden state of the last position through the GGUF's output layer
(on the CPU, float32) and continues greedily.  Coherent text means the engine's layers are right.

usage: lm_smoke.py <lib.so> <model-00001-of-0000N.gguf> <tokenizer.json> [prompt ...]
"""
import ctypes
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from haru_llama.gguf_tensors import read_tensors


def main():
    lib_path, gguf, tok_path = sys.argv[1:4]
    prompts = sys.argv[4:] or ["The capital of France is", "日本の首都は"]
    lib = ctypes.CDLL(lib_path)
    lib.haru_llama_error.restype = ctypes.c_char_p
    lib.haru_llama_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.haru_llama_open.restype = ctypes.c_void_p
    lib.haru_llama_close.argtypes = [ctypes.c_void_p]
    lib.haru_llama_n_embd.argtypes = [ctypes.c_void_p]
    lib.haru_llama_reset.argtypes = [ctypes.c_void_p]
    lib.haru_llama_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    t0 = time.perf_counter()
    w = read_tensors(gguf, ["token_embd.weight", "output.weight"])
    emb = w["token_embd.weight"].float()      # [vocab, H]
    head = w["output.weight"].float()         # [vocab, H]
    print(f"embeddings / head read in {time.perf_counter() - t0:.1f} s: {tuple(emb.shape)} {tuple(head.shape)}", flush=True)
    tok = Tokenizer.from_file(tok_path)

    t0 = time.perf_counter()
    h = lib.haru_llama_open(gguf.encode(), 8, 4096, 512, 0)
    if not h:
        raise SystemExit("open failed: " + lib.haru_llama_error().decode())
    n_embd = lib.haru_llama_n_embd(h)
    print(f"opened in {time.perf_counter() - t0:.1f} s, n_embd={n_embd}", flush=True)

    def forward(x, start):
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty_like(x)
        if lib.haru_llama_forward(h, x.ctypes.data, len(x), start, out.ctypes.data):
            raise RuntimeError(lib.haru_llama_error().decode())
        return out

    for prompt in prompts:
        lib.haru_llama_reset(h)
        ids = tok.encode(prompt, add_special_tokens=False).ids
        t0 = time.perf_counter()
        hid = forward(emb[ids].numpy(), 0)
        t_prompt = time.perf_counter() - t0
        pos = len(ids)
        gen = []
        t_eng = []
        t0 = time.perf_counter()
        for _ in range(16):
            logits = head @ torch.from_numpy(hid[-1])
            nxt = int(torch.argmax(logits))
            gen.append(nxt)
            t1 = time.perf_counter()
            hid = forward(emb[[nxt]].numpy(), pos)
            t_eng.append(time.perf_counter() - t1)
            pos += 1
        t_gen = time.perf_counter() - t0
        eng = sorted(t_eng)
        print(f"--- {prompt!r} ({len(ids)} tokens, {t_prompt * 1000:.0f} ms)")
        print(f"    -> {tok.decode(gen)!r}  ({len(gen)} steps, {t_gen / len(gen) * 1000:.1f} ms/step incl. CPU head; "
              f"engine step median {eng[len(eng) // 2] * 1000:.1f} ms, min {eng[0] * 1000:.1f} ms)", flush=True)
    # a Haru-like prompt chunk: 256 positions at once
    lib.haru_llama_reset(h)
    x = emb[torch.randint(0, 20000, (256,))].numpy()
    t0 = time.perf_counter()
    forward(x, 0)
    print(f"--- 256-position prompt chunk: {(time.perf_counter() - t0) * 1000:.0f} ms", flush=True)
    lib.haru_llama_close(h)


if __name__ == "__main__":
    main()
