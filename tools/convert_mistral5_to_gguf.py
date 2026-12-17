#!/usr/bin/env python3
"""
Issue #16: Convert Mistral 5 (NemoChonk Nano/Flash) safetensors checkpoint -> single GGUF v3 file:
  - Dense 2D matrices (attention / FFN / shared_experts / router / lm_head / mtp / vision): FP16 (GGML_TYPE_F16 = 1)
  - 1D vectors (norms, biases, wide-residual logits, conv1d, A_log, dt_bias): FP32 (GGML_TYPE_F32 = 0)
  - Token embeddings (tok_embeddings.weight): BF16/FP16 (stored as FP16 for fast host/GPU lookup)
  - Routed MXFP4 experts: pre-packed 17B/32-elem blobs [w1 | w2] stored as raw U8 (GGML_TYPE_I8/U8=24)
    so strata-mistral5 loads with ZERO BF16->FP16 conversion and ZERO MXFP4 packing at startup!

Usage:
  python3 tools/convert_mistral5_to_gguf.py \
      --model-dir /mnt/data1/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
      --out /mnt/data1/models/NemoChonk.Nano.95BA7B.FP16-MXFP4.gguf \
      --threads 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import mmap
import os
import struct
import time
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# Standard GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

# Standard GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_MXFP4_PACKED = 39  # Pre-packed 17B/32-elem [1B UE8M0 | 16B E2M1] blob


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def bf16_bytes_to_f16_bytes(raw: bytes) -> bytes:
    return bf16_bytes_to_f32(raw).astype(np.float16).tobytes()


def pack_mxfp4_matrix_bytes(w_raw: bytes, s_raw: bytes, rows: int, cols: int) -> bytes:
    nb = cols // 32
    w = np.frombuffer(w_raw, dtype=np.uint8).reshape(rows, nb, 16)
    s = np.frombuffer(s_raw, dtype=np.uint8).reshape(rows, nb, 1)
    out = np.concatenate([s, w], axis=2)  # [rows, nb, 17]
    return np.ascontiguousarray(out).tobytes()


def write_gguf_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def align_up(n: int, a: int = GGUF_ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


class SafetensorsIndex:
    def __init__(self, model_dir: Path):
        self.files = []
        self.mmaps = []
        self.tensors: dict[str, tuple[int, int, int, str, list[int]]] = {}
        shards = sorted(glob.glob(str(model_dir / "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files in {model_dir}")
        for idx, p in enumerate(shards):
            f = open(p, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len])
            base = 8 + hdr_len
            self.files.append(f)
            self.mmaps.append(mm)
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                s0, s1 = info["data_offsets"]
                self.tensors[name] = (idx, base + s0, s1 - s0, info["dtype"], info["shape"])

    def read_bytes(self, name: str) -> bytes:
        idx, off, nbytes, _, _ = self.tensors[name]
        return self.mmaps[idx][off : off + nbytes]

    def close(self):
        for mm in self.mmaps:
            mm.close()
        for f in self.files:
            f.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    params_text = (model_dir / "params.json").read_text(encoding="utf-8")
    tekken_text = (model_dir / "tekken.json").read_text(encoding="utf-8")
    params = json.loads(params_text)
    st = SafetensorsIndex(model_dir)

    # Build ordered tensor plan:
    # - Skip qscale_weight / qscale_act (unused in FP16/BF16 inference)
    # - Merge each expert's (w1.weight, w1.weight_scale, w2.weight, w2.weight_scale) -> "<prefix>.packed"
    # - Convert 1D/vector tensors -> F32, 2D+ dense matrices -> F16
    plan: list[tuple[str, int, list[int], int, tuple]] = []
    seen_experts: set[str] = set()

    for name in sorted(st.tensors.keys()):
        if name.endswith(".qscale_weight") or name.endswith(".qscale_act") or "fake_quantizer" in name:
            continue
        if ".experts." in name and (name.endswith(".w1.weight") or name.endswith(".w1.weight_scale")
                                    or name.endswith(".w2.weight") or name.endswith(".w2.weight_scale")):
            prefix = name.rsplit(".", 2)[0]
            if prefix in seen_experts:
                continue
            seen_experts.add(prefix)
            _, _, _, _, sh1 = st.tensors[prefix + ".w1.weight"]
            _, _, _, _, sh2 = st.tensors[prefix + ".w2.weight"]
            fe, ld_half = sh1[0], sh1[1]
            ld = ld_half * 2
            nbytes = fe * (ld // 32) * 17 + ld * (fe // 32) * 17
            plan.append((prefix + ".packed", GGML_TYPE_MXFP4_PACKED, [nbytes], nbytes, ("mxfp4", prefix, fe, ld)))
            continue

        _, _, _, dtype, shape = st.tensors[name]
        ne = 1
        for d in shape:
            ne *= d
        is_vec = (len(shape) == 1) or name.endswith("_logit") or "conv1d" in name or name.endswith("A_log") or name.endswith("dt_bias")
        if is_vec:
            plan.append((name, GGML_TYPE_F32, list(reversed(shape)), ne * 4, ("f32", name, dtype)))
        else:
            plan.append((name, GGML_TYPE_F16, list(reversed(shape)), ne * 2, ("f16", name, dtype)))

    # Build GGUF v3 header
    kvs = [
        ("general.architecture", "mistral5"),
        ("general.name", model_dir.name),
        ("mistral5.params_json", params_text),
        ("mistral5.tekken_json", tekken_text),
    ]
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", GGUF_VERSION, len(plan), len(kvs))
    for k, v in kvs:
        write_gguf_str(hdr, k)
        hdr += struct.pack("<I", GGUF_TYPE_STRING)
        write_gguf_str(hdr, v)

    cur_off = 0
    offsets: list[int] = []
    for tname, gtype, dims, nbytes, _ in plan:
        cur_off = align_up(cur_off, GGUF_ALIGN)
        offsets.append(cur_off)
        write_gguf_str(hdr, tname)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", gtype, cur_off)
        cur_off += nbytes

    data_start = align_up(len(hdr), GGUF_ALIGN)
    hdr += b"\x00" * (data_start - len(hdr))
    total_size = data_start + align_up(cur_off, GGUF_ALIGN)

    print(f"[gguf] Writing {len(plan)} tensors -> {args.out} ({total_size / (1024**3):.2f} GiB) with {args.threads} threads...", flush=True)

    def convert_item(item):
        _, _, _, _, spec = item
        kind = spec[0]
        if kind == "mxfp4":
            _, prefix, fe, ld = spec
            b1 = pack_mxfp4_matrix_bytes(st.read_bytes(prefix + ".w1.weight"),
                                         st.read_bytes(prefix + ".w1.weight_scale"), fe, ld)
            b2 = pack_mxfp4_matrix_bytes(st.read_bytes(prefix + ".w2.weight"),
                                         st.read_bytes(prefix + ".w2.weight_scale"), ld, fe)
            return b1 + b2
        _, name, dtype = spec
        raw = st.read_bytes(name)
        if kind == "f32":
            if dtype == "F32":
                return raw
            if dtype == "BF16":
                return bf16_bytes_to_f32(raw).tobytes()
            if dtype == "F16":
                return np.frombuffer(raw, dtype=np.float16).astype(np.float32).tobytes()
            raise ValueError(f"unsupported dtype {dtype} for {name}")
        else:
            if dtype == "F16":
                return raw
            if dtype == "BF16":
                return bf16_bytes_to_f16_bytes(raw)
            if dtype == "F32":
                return np.frombuffer(raw, dtype=np.float32).astype(np.float16).tobytes()
            raise ValueError(f"unsupported dtype {dtype} for {name}")

    with open(args.out, "wb") as out_f:
        out_f.write(hdr)
        written_rel = 0
        batch = 64
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as ex:
            for i0 in range(0, len(plan), batch):
                chunk = plan[i0 : i0 + batch]
                results = list(ex.map(convert_item, chunk))
                for j, blob in enumerate(results):
                    target_off = offsets[i0 + j]
                    if target_off > written_rel:
                        out_f.write(b"\x00" * (target_off - written_rel))
                        written_rel = target_off
                    out_f.write(blob)
                    written_rel += len(blob)
                if (i0 // batch) % 25 == 0:
                    pct = 100.0 * (i0 + len(chunk)) / len(plan)
                    dt = time.perf_counter() - t0
                    print(f"[gguf] {pct:5.1f}% ({i0+len(chunk)}/{len(plan)}) in {dt:.1f}s ({written_rel/(1024**2)/max(dt,0.1):.1f} MiB/s)", flush=True)

    st.close()
    dt = time.perf_counter() - t0
    print(f"[gguf] Done in {dt:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
