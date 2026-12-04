#!/usr/bin/env python3
"""Offline Haru conversation on haru_llama (no server, no real-time clock), logging the PAD / EOP decision per frame.

Runs DuplexSession as the server does (same card, reference, sampling), feeding user audio from a file, and prints
per frame: P(PAD), P(EOP) and the most likely speaking token, both at the sampling temperature over the full vocabulary.
Writes <out>/<tag>.wav (stereo: user left, model right) and <out>/<tag>.txt.

usage: haru_offline.py <gguf-dir> <reference.wav> <user-speech.wav> <out-dir> [speech-start-s speech-len-s]
"""
import json
import sys
import time
from importlib import resources
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from haru.audio import decode_audio, prepare_reference
from haru.prompt import card_templates, render_card
from haru.session import DuplexConfig, DuplexSession
from haru_llama.model import load_model

SR, FRAME = 24000, 3200


class LoggedSession(DuplexSession):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log = []

    def _emit(self, hidden, started):
        model = self.model
        logits = model.logits(hidden)
        logits[:, self._stream_ids] = model.logits_fp32(hidden, self._stream_ids)
        p = torch.softmax(logits[0] / self.config.temperature, -1)
        speak = p.clone()
        speak[self._banned] = 0
        best = int(speak.argmax())
        self.log.append((float(p[self.pad_id]), float(p[self.eop_id]), best, float(p[best])))
        return super()._emit(hidden, started)


def run(model, prompt, reference, user, speak_first, seed, tag, out):
    cfg = DuplexConfig(speak_first=speak_first, seed=seed)
    s = LoggedSession(model, prompt, reference, cfg)
    t0 = time.perf_counter()
    frames = [s.start()]
    t_prompt = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(0, len(user) - FRAME + 1, FRAME):
        frames.append(s.step(user[i : i + FRAME]))
    t_steps = (time.perf_counter() - t0) / (len(frames) - 1)
    tok = model.tokenizer
    print(f"=== {tag}: speak_first={speak_first} seed={seed}; prompt {s.prompt_length} positions in {t_prompt:.1f} s, "
          f"{t_steps * 1000:.1f} ms per frame", flush=True)
    for f, (pp, pe, best, pb) in zip(frames, s.log):
        if f.index % 3 == 0 or f.text or pe > 0.02:
            print(f"  frame {f.index:3d} t={f.index * FRAME / SR:5.2f}s  P(pad) {pp:.3f}  P(eop) {pe:.3f}  "
                  f"best word {tok.decode([best])!r} {pb:.3f}  -> token {f.token} {f.text!r}", flush=True)
    text = "".join(f.text for f in frames)
    audio = np.concatenate([f.audio for f in frames])
    st = np.zeros((len(audio), 2), np.float32)
    st[FRAME : FRAME + len(user), 0] = user[: len(audio) - FRAME]
    st[:, 1] = audio
    sf.write(out / f"{tag}.wav", st, SR)
    (out / f"{tag}.txt").write_text(text, encoding="utf-8")
    print(f"  TEXT: {text!r}\n  model audio rms {float(np.sqrt(np.mean(audio ** 2))):.4f}", flush=True)


def main():
    gguf_dir, ref_path, user_path, out = sys.argv[1:5]
    s_start = float(sys.argv[5]) if len(sys.argv) > 5 else 5.0
    s_len = float(sys.argv[6]) if len(sys.argv) > 6 else 7.0
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(None, gguf_dir, "NVFP4", context=8192)
    templates = card_templates()["templates"]
    cards = json.loads((resources.files("haru") / "assets" / "cards" / "ja.json").read_text(encoding="utf-8"))
    card = dict(next(iter(cards.values())))
    card["gender"] = "male"
    prompt = render_card(card, templates["ja"])
    print(prompt, flush=True)
    reference = prepare_reference(decode_audio(Path(ref_path).read_bytes()), 180.0)
    speech = decode_audio(Path(user_path).read_bytes())[int(s_start * SR) : int((s_start + s_len) * SR)]
    speech = 0.8 * speech / max(1e-6, float(np.abs(speech).max()))
    user = np.concatenate([np.zeros(2 * SR, np.float32), speech, np.zeros(16 * SR, np.float32)]).astype(np.float32)
    user = user[: len(user) // FRAME * FRAME]
    silence = np.zeros(112 * FRAME, np.float32)  # ~15 s, whole frames
    for args in ((silence, True, 1, "speak_first"), (user, False, 1, "listen_seed1"), (user, False, 2, "listen_seed2")):
        try:
            run(model, prompt, reference, *args, out)
        except Exception:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
