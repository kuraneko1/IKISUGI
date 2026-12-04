#!/usr/bin/env python3
"""Peak CUDA memory of Haru's whole-clip reference encode (VibeVoiceCodec.encode) for a few clip lengths."""
import sys
import torch
from safetensors import safe_open
from haru.config import HaruConfig
from haru.models.vibevoice_codec import VibeVoiceCodec

d = sys.argv[1]
cfg = HaruConfig.from_file(f"{d}/config.json")
codec = VibeVoiceCodec(cfg.codec)
with safe_open(f"{d}/codec.safetensors", "pt") as f:
    sd = {k[len("codec."):]: f.get_tensor(k) for k in f.keys() if k.startswith("codec.")}
codec.load_state_dict(sd, strict=True)
codec = codec.to("cuda", torch.bfloat16).eval()
base = torch.cuda.memory_allocated()
print(f"codec weights {base / 2**30:.2f} GiB", flush=True)
for sec in (10, 30, 80, 180):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    a = torch.randn(int(sec * 24000)) * 0.1
    m = codec.encode(a)
    torch.cuda.synchronize()
    print(f"{sec:4d} s clip: peak {(torch.cuda.max_memory_allocated() - base) / 2**30:.2f} GiB above weights, "
          f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB, latents {tuple(m.shape)}", flush=True)
    del m
