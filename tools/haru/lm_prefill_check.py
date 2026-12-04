#!/usr/bin/env python3
"""Long-prompt check of a haru_llama-ABI library: chunked prefill (as haru_llama feeds a prompt) vs one position at a time.

Both runs must give the same hidden states at every position; then a greedy continuation after the long prompt.

usage: lm_prefill_check.py <lib.so> <model-00001-of-0000N.gguf> <tokenizer.json> <n-positions> [chunk]
"""
import ctypes
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from haru_llama.gguf_tensors import read_tensors

TEXT = (
    "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは"
    "記憶している。吾輩はここで始めて人間というものを見た。しかもあとで聞くとそれは書生という人間中で一番獰悪な種族であったそうだ。"
    "この書生というのは時々我々を捕えて煮て食うという話である。しかしその当時は何という考もなかったから別段恐しいとも思わなかった。"
    "ただ彼の掌に載せられてスーと持ち上げられた時何だかフワフワした感じがあったばかりである。掌の上で少し落ちついて書生の顔を見たのが"
    "いわゆる人間というものの見始であろう。この時妙なものだと思った感じが今でも残っている。第一毛をもって装飾されべきはずの顔が"
    "つるつるしてまるで薬缶だ。その後猫にもだいぶ逢ったがこんな片輪には一度も出会わした事がない。"
)


def main():
    lib_path, gguf, tok_path, n_pos = sys.argv[1:5]
    n_pos = int(n_pos)
    chunk = int(sys.argv[5]) if len(sys.argv) > 5 else 512
    lib = ctypes.CDLL(lib_path)
    lib.haru_llama_error.restype = ctypes.c_char_p
    lib.haru_llama_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.haru_llama_open.restype = ctypes.c_void_p
    lib.haru_llama_reset.argtypes = [ctypes.c_void_p]
    lib.haru_llama_close.argtypes = [ctypes.c_void_p]
    lib.haru_llama_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    w = read_tensors(gguf, ["token_embd.weight", "output.weight"])
    emb, head = w["token_embd.weight"].float(), w["output.weight"].float()
    tok = Tokenizer.from_file(tok_path)
    ids = []
    while len(ids) < n_pos:
        ids += tok.encode(TEXT, add_special_tokens=False).ids
    ids = ids[:n_pos]
    x = emb[ids].numpy()

    h = lib.haru_llama_open(gguf.encode(), 8, 4096, chunk, 0)
    if not h:
        raise SystemExit("open failed: " + lib.haru_llama_error().decode())

    def forward(xs, start):
        xs = np.ascontiguousarray(xs, dtype=np.float32)
        out = np.empty_like(xs)
        if lib.haru_llama_forward(h, xs.ctypes.data, len(xs), start, out.ctypes.data):
            raise RuntimeError(lib.haru_llama_error().decode())
        return out

    lib.haru_llama_reset(h)
    t0 = time.perf_counter()
    a = np.concatenate([forward(x[s : s + chunk], s) for s in range(0, n_pos, chunk)])
    print(f"chunked prefill of {n_pos} positions (chunk {chunk}): {time.perf_counter() - t0:.2f} s", flush=True)
    lib.haru_llama_reset(h)
    t0 = time.perf_counter()
    b = np.concatenate([forward(x[i : i + 1], i) for i in range(n_pos)])
    print(f"one position at a time: {time.perf_counter() - t0:.2f} s", flush=True)

    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    bad = np.nonzero(cos < 0.99)[0]
    for lo in range(0, n_pos, chunk):
        c = cos[lo : lo + chunk]
        print(f"  positions {lo}-{lo + len(c) - 1}: cos min {c.min():.4f} mean {c.mean():.4f}", flush=True)
    print(f"positions with cos < 0.99: {len(bad)}" + (f" (first {bad[:10].tolist()})" if len(bad) else ""), flush=True)
    agree = (torch.from_numpy(a) @ head.T).argmax(1) == (torch.from_numpy(b) @ head.T).argmax(1)
    print(f"top-1 next-token agreement: {agree.float().mean().item() * 100:.1f} %", flush=True)

    # greedy continuation after the chunked prompt (state of run b is the same prompt; continue from it)
    gen, hid, pos = [], b[-1], n_pos
    for _ in range(24):
        nxt = int(torch.argmax(head @ torch.from_numpy(hid)))
        gen.append(nxt)
        hid = forward(emb[[nxt]].numpy(), pos)[0]
        pos += 1
    print("continuation:", repr(tok.decode(gen)), flush=True)
    lib.haru_llama_close(h)


if __name__ == "__main__":
    main()
