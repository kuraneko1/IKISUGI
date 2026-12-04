#!/usr/bin/env python3
"""End-to-end check of a running Haru web server over its WebSocket API (what the browser client does).

Uploads a reference voice, registers a conversation with the Japanese "chat" card preset, then streams user audio
(silence, a stretch of speech, silence) in real time as Ogg/Opus, 133 ms frames, and records the model's audio and
text.  Writes <out>/model.wav (24 kHz), <out>/dialogue.wav (stereo: user left, model right) and <out>/text.txt.

usage: haru_e2e.py <server-url> <reference.wav> <user-speech.wav> <out-dir> [speech-start-s speech-len-s]
"""
import asyncio
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np
import soundfile as sf
import sphn
from scipy.signal import resample_poly

SR = 24000
FRAME = 3200  # 133 ms at 24 kHz
K_HANDSHAKE, K_AUDIO, K_TEXT, K_PING = 0, 1, 2, 6


def load_24k(path, start=0.0, length=None):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    a = int(start * sr)
    b = len(audio) if length is None else min(len(audio), a + int(length * sr))
    audio = audio[a:b]
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


def render_card(card, template):
    lines = [template["lead"]]
    for key in ["persona", "name", "gender", "backchannel", "other_name", "relationship", "situation"]:
        text = (card.get(key) or "").strip()
        if key in ("gender", "backchannel"):
            text = template[key].get(text, "")
        if text:
            lines += [template["headers"][key], text]
    return "\n".join(lines)


async def main():
    url, ref_path, user_path, out = sys.argv[1:5]
    s_start = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
    s_len = float(sys.argv[6]) if len(sys.argv) > 6 else 6.0
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    speech = load_24k(user_path, s_start, s_len)
    user = np.concatenate([np.zeros(2 * SR, np.float32), 0.8 * speech / max(1e-6, np.abs(speech).max()),
                           np.zeros(16 * SR, np.float32)])
    user = user[: len(user) // FRAME * FRAME]

    async with aiohttp.ClientSession() as http:
        cfg = await (await http.get(f"{url}/api/config")).json()
        card = dict(cfg["card_presets"]["ja"][0]["card"])
        card["gender"] = "male"
        prompt = render_card(card, cfg["card_templates"]["ja"])
        r = await http.post(f"{url}/api/reference_audio", data=Path(ref_path).read_bytes())
        ref = await r.json()
        print("reference:", ref, flush=True)
        t0 = time.perf_counter()
        r = await http.post(f"{url}/api/session", json={"system_prompt": prompt, "reference_audio_id": ref["id"]})
        sid = (await r.json())["id"]
        print(f"session {sid[:8]} created (prompt prepared) in {time.perf_counter() - t0:.1f} s", flush=True)

        reader, writer = sphn.OpusStreamReader(SR), sphn.OpusStreamWriter(SR)
        model, texts, arrivals = [], [], []
        async with http.ws_connect(f"{url.replace('http', 'ws', 1)}/api/chat?session_id={sid}", max_msg_size=0) as ws:
            msg = await ws.receive()
            assert msg.type == aiohttp.WSMsgType.BINARY and msg.data[0] == K_HANDSHAKE, msg
            print("handshake", flush=True)
            done = asyncio.Event()

            async def recv():
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.BINARY:
                        continue
                    kind, payload = m.data[0], m.data[1:]
                    if kind == K_AUDIO:
                        pcm = reader.append_bytes(payload)
                        if pcm is not None and pcm.size:
                            model.append(pcm.reshape(-1))
                            arrivals.append(time.perf_counter())
                    elif kind == K_TEXT:
                        texts.append(payload.decode("utf-8", "replace"))
                        print("text:", texts[-1], flush=True)
                done.set()

            rt = asyncio.create_task(recv())
            start = time.perf_counter()
            for i in range(0, len(user), FRAME):
                pages = writer.append_pcm(user[i : i + FRAME])
                if pages:
                    await ws.send_bytes(bytes([K_AUDIO]) + pages)
                await asyncio.sleep(max(0.0, start + (i // FRAME + 1) * FRAME / SR - time.perf_counter()))
            await asyncio.sleep(2.0)
            await ws.close()
            await asyncio.wait_for(done.wait(), 10)
            rt.cancel()

    m = np.concatenate(model) if model else np.zeros(0, np.float32)
    sf.write(out / "model.wav", m, SR)
    n = max(len(m), len(user))
    st = np.zeros((n, 2), np.float32)
    st[: len(user), 0] = user
    st[: len(m), 1] = m
    sf.write(out / "dialogue.wav", st, SR)
    (out / "text.txt").write_text("".join(texts), encoding="utf-8")
    sent_s = len(user) / SR
    print(f"user audio {sent_s:.1f} s sent in real time; model audio {len(m) / SR:.1f} s received; "
          f"model rms {float(np.sqrt(np.mean(m ** 2))) if m.size else 0:.4f}", flush=True)
    print("TEXT:", "".join(texts), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
