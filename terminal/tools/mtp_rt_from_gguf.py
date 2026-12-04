"""tools/mtp_rt_from_gguf.py - pack a llama.cpp Qwen4Exp MTP GGUF (blk.<L>.*) into Strata's --mtp runtime dir.

    python3 terminal/tools/mtp_rt_from_gguf.py \
        --gguf /mnt/data1/models/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
        --out  /mnt/data1/models/Qwen4-35B-A3B-GGUF/mtp-rt
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_reader import GGUFFile  # noqa: E402


def dequant_q8_0(raw: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """raw: uint8 bytes of Q8_0 blocks (2-byte fp16 scale + 32 int8) -> float32 array of `shape`."""
    n = int(np.prod(shape))
    nb = n // 32
    b = raw.reshape(nb, 34)
    d = np.frombuffer(b[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    qs = b[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d[:, None]).reshape(shape)


def to_f32(raw: np.ndarray, t) -> np.ndarray:
    shape = tuple(int(x) for x in reversed(t.shape))  # numpy (rows, cols) from ggml [ne0, ne1, ...]
    if t.type_name == "F32":
        return np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(shape)
    if t.type_name == "BF16":
        u16 = np.frombuffer(raw.tobytes(), dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if t.type_name == "F16":
        return np.frombuffer(raw.tobytes(), dtype=np.float16).astype(np.float32).reshape(shape)
    if t.type_name == "Q8_0":
        return dequant_q8_0(raw, shape)
    raise ValueError(f"unsupported tensor type {t.type_name} for {t.name}")


def f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even
    rounding = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    return ((u32 + rounding) >> 16).astype(np.uint16).tobytes()


def quant_q2_0_blocks(x: np.ndarray) -> np.ndarray:
    """[..., n] float32 -> (..., n//64, 18) uint8 Q2_0 blocks (fp16 d + 16B codes, grid {-1,0,1,2}*d)."""
    orig = x.shape[:-1]
    n = x.shape[-1]
    b = x.reshape(-1, 64).astype(np.float32)
    amax = np.abs(b).max(axis=1, keepdims=True)
    # Signed grid search (±d across [0.3, 1.0], 15 steps each): asymmetric {-1,0,1,2}*d benefits from signed d
    best_err = np.full((b.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    grid = np.concatenate([np.linspace(0.3, 1.0, 15, dtype=np.float32), -np.linspace(0.3, 1.0, 15, dtype=np.float32)])
    for f in grid:
        d = (amax * f).astype(np.float16).astype(np.float32)
        nz = d != 0
        inv = np.where(nz, 1.0 / np.where(nz, d, 1.0), 0.0)
        q = np.clip(np.rint(b * inv), -1.0, 2.0)
        err = np.sum((b - q * d) ** 2, axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d = best_d
    nz = d != 0
    inv = np.where(nz, 1.0 / np.where(nz, d, 1.0), 0.0)
    codes = (np.clip(np.rint(b * inv), -1.0, 2.0).astype(np.int32) + 1).astype(np.uint8)  # 0..3
    c4 = codes.reshape(-1, 16, 4)
    packed = c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(*orig, n // 64, 18)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src = Path(a.gguf)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = GGUFFile(src)
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    arch = g.metadata["general.architecture"]
    H = int(g.metadata[f"{arch}.embedding_length"])
    FF = int(g.metadata[f"{arch}.expert_feed_forward_length"])
    NE = int(g.metadata[f"{arch}.expert_count"])
    HC = int(g.metadata[f"{arch}.hyper_connection.count"])
    LR = int(g.metadata[f"{arch}.hyper_connection.low_rank"])
    bc = int(g.metadata[f"{arch}.block_count"])
    n_mtp = int(g.metadata.get(f"{arch}.nextn_predict_layers", 1))
    L = bc - n_mtp
    pfx = f"blk.{L}."
    print(f"Packing MTP layer {L} (H={H}, FF={FF}, NE={NE}, HC={HC}, LR={LR}) -> {out}")

    tens = {t.name: t for t in g.tensors}

    def raw_of(name: str):
        t = tens[name]
        return mm[g.data_start + t.offset : g.data_start + t.offset + t.expected_bytes()], t

    # 1. Pack experts.bin (NE experts, Q2_0 blob layout matching mtp_rt.py)
    blob_bytes = 3 * (H * FF * 18 // 64)
    rg, tg = raw_of(pfx + "ffn_gate_exps.weight")
    ru, tu = raw_of(pfx + "ffn_up_exps.weight")
    rd, td = raw_of(pfx + "ffn_down_exps.weight")
    eg = to_f32(rg, tg)  # (NE, FF, H)
    eu = to_f32(ru, tu)  # (NE, FF, H)
    ed = to_f32(rd, td)  # (NE, H, FF)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            gb = quant_q2_0_blocks(eg[e])  # (FF, H//64, 18)
            ub = quant_q2_0_blocks(eu[e])  # (FF, H//64, 18)
            db = quant_q2_0_blocks(ed[e])  # (H, FF//64, 18)
            inter = np.empty((2 * FF, H // 64, 18), dtype=np.uint8)
            inter[0::2] = gb
            inter[1::2] = ub
            blob = b"".join([
                inter[:, :, 2:].tobytes(),
                db[:, :, 2:].tobytes(),
                inter[:, :, :2].tobytes(),
                db[:, :, :2].tobytes(),
            ])
            assert len(blob) == blob_bytes, (len(blob), blob_bytes)
            f.write(blob)
    print(f"Wrote experts.bin ({NE * blob_bytes / 1048576:.1f} MiB)")

    # 2. Pack dense.bin + dense.txt
    entries: list[tuple[str, str, int, int, bytes]] = []

    # eh_proj: [2*H, H] (Q8_0) -> split along ne0 (cols) into fc_embedding [H, H] and fc_hidden [H, H] (Q8_0)
    reh, teh = raw_of(pfx + "nextn.eh_proj.weight")
    assert teh.type_name == "Q8_0" and list(teh.shape) == [2 * H, H]
    eh_b = reh.reshape(H, (2 * H) // 32, 34)
    half_b = H // 32
    entries.append(("fc_embedding.weight", "q8_0", H, H, np.ascontiguousarray(eh_b[:, :half_b, :]).tobytes()))
    entries.append(("fc_hidden.weight", "q8_0", H, H, np.ascontiguousarray(eh_b[:, half_b:, :]).tobytes()))

    # Direct Q8_0 projections
    direct_q8 = [
        ("attn_q.weight", "self_attn.q_proj.weight"),
        ("attn_k.weight", "self_attn.k_proj.weight"),
        ("attn_v.weight", "self_attn.v_proj.weight"),
        ("attn_output.weight", "self_attn.o_proj.weight"),
        ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
        ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
        ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
    ]
    for src_s, dst_s in direct_q8:
        r, t = raw_of(pfx + src_s)
        assert t.type_name == "Q8_0", (src_s, t.type_name)
        entries.append((dst_s, "q8_0", int(t.shape[1]), int(t.shape[0]), r.tobytes()))

    # F32 norms (GGUF already has +1.0 applied by llama.cpp)
    direct_f32 = [
        ("nextn.enorm.weight", "pre_fc_norm_embedding.weight"),
        ("nextn.hnorm.weight", "pre_fc_norm_hidden.weight"),
        ("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight"),
        ("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight"),
        ("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight"),
        ("attn_q_norm.weight", "self_attn.q_norm.weight"),
        ("attn_k_norm.weight", "self_attn.k_norm.weight"),
    ]
    for src_s, dst_s in direct_f32:
        r, t = raw_of(pfx + src_s)
        arr = to_f32(r, t).reshape(-1)
        entries.append((dst_s, "f32", 1, arr.size, arr.tobytes()))

    # BF16 HC + router weights (dequant Q8_0/F32 -> BF16)
    bf16_map = [
        ("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight"),
        ("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight"),
        ("hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight"),
        ("hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight"),
        ("ffn_gate_inp.weight", "mlp.gate.weight"),
        ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
    ]
    for src_s, dst_s in bf16_map:
        r, t = raw_of(pfx + src_s)
        arr = to_f32(r, t)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        entries.append((dst_s, "bf16", arr.shape[0], arr.shape[1], f32_to_bf16_bytes(arr)))

    # Merged hc_{attn,ffn}_down_inject.weight -> down (LR rows) + inject (HC rows) as BF16
    for src_s, dst_down, dst_inj in [
        ("hc_attn_down_inject.weight", "attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.block_inject_weight.weight"),
        ("hc_ffn_down_inject.weight", "mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.block_inject_weight.weight"),
    ]:
        r, t = raw_of(pfx + src_s)
        arr = to_f32(r, t)  # (LR + HC, HC * H)
        assert arr.shape == (LR + HC, HC * H), arr.shape
        entries.append((dst_down, "bf16", LR, HC * H, f32_to_bf16_bytes(arr[:LR])))
        entries.append((dst_inj, "bf16", HC, HC * H, f32_to_bf16_bytes(arr[LR:])))

    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, rows, cols, raw in entries:
            pad = (-off) % 256
            if pad:
                f.write(b"\0" * pad)
                off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote dense.bin ({off / 1048576:.1f} MiB), {len(lines)} tensors -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
