#!/usr/bin/env bash
# Reproducible full-kernel telemetry for strata-gigachat4 (MTP=OFF, temp=0 greedy).
# Measures exact launch counts & GPU time separately for Prefill and Decode via nvprof CSV diff.
# Usage: ./scripts/gigachat4_kernel_telemetry.sh [CTX=10240] [N_DEC=64] [OUT_MD=/tmp/telemetry_latest.md]
set -euo pipefail

CTX="${1:-10240}"
N_DEC="${2:-64}"
OUT_MD="${3:-/tmp/telemetry_latest.md}"
MAX_CTX=$(( CTX + N_DEC + 2048 ))
MAX_NEW_DEC=$(( N_DEC + 1 ))

BIN="${BIN:-/home/ryu/Strata/engine/build-sm70/strata-gigachat4}"
MDL="${MDL:-/home/ryu/llama-models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf}"
NVPROF="${NVPROF:-/usr/local/cuda/bin/nvprof}"
EXTRA_ARGS="${EXTRA_ARGS:---kv-q8}"

echo "[1/3] nvprof Prefill ONLY (ctx=${CTX}, max-new=1, MTP=OFF, temp=0)..."
CUDA_VISIBLE_DEVICES=0 "$NVPROF" --csv --normalized-time-unit ms --log-file /tmp/tel_pf.csv \
  "$BIN" --model "$MDL" --bench-ctx "$CTX" --max-context "$MAX_CTX" --max-new 1 $EXTRA_ARGS --no-mtp \
  > /tmp/tel_pf.out 2> /tmp/tel_pf.err

echo "[2/3] nvprof Prefill + Decode ${N_DEC} tok (no-graph --profile for exact per-kernel calls)..."
CUDA_VISIBLE_DEVICES=0 "$NVPROF" --csv --normalized-time-unit ms --log-file /tmp/tel_dec.csv \
  "$BIN" --model "$MDL" --bench-ctx "$CTX" --max-context "$MAX_CTX" --max-new "$MAX_NEW_DEC" $EXTRA_ARGS --no-mtp --profile \
  > /tmp/tel_dec.out 2> /tmp/tel_dec.err

echo "[3/3] Production CUDA-Graph wall-time check..."
CUDA_VISIBLE_DEVICES=0 "$BIN" --model "$MDL" --bench-ctx "$CTX" --max-context "$MAX_CTX" --max-new "$MAX_NEW_DEC" $EXTRA_ARGS --no-mtp \
  > /tmp/tel_graph.out 2> /tmp/tel_graph.err

python3 - "$CTX" "$N_DEC" "$OUT_MD" << 'PYEOF'
import csv, re, sys, subprocess

ctx, n_dec, out_md = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]

def parse_nvprof_csv(path):
    rows = {}
    with open(path) as f:
        lines = [l for l in f if not l.startswith("==")]
    hdr_idx = next(i for i, l in enumerate(lines) if l.startswith('"Type"') or l.startswith('Type,'))
    reader = csv.reader(lines[hdr_idx:])
    next(reader); next(reader)
    for r in reader:
        if len(r) < 8 or r[0] != "GPU activities": continue
        name = r[7]
        if name == "[CUDA memcpy HtoD]": continue
        rows[name] = (int(r[3]), float(r[2]), float(r[4]))
    return rows

def short_name(n):
    n = re.sub(r'^void\s+', '', n)
    n = re.sub(r'strata::gigachat4::', '', n)
    n = re.sub(r'strata::kernels::_GLOBAL__N__[0-9a-f_]+::', 'strata::', n)
    n = re.sub(r'strata::kernels::_GLOBAL__N__[0-9a-f_]+::H16', 'H16', n)
    m = re.match(r'^([^(]+)', n)
    return m.group(1) if m else n

pf = parse_nvprof_csv("/tmp/tel_pf.csv")
dec_tot = parse_nvprof_csv("/tmp/tel_dec.csv")
dec = {}
for k, (c2, t2, _) in dec_tot.items():
    c1, t1, _ = pf.get(k, (0, 0.0, 0.0))
    dc = c2 - c1
    if dc > 0:
        dt = max(0.0, t2 - t1)
        dec[k] = (dc, dt, dt / dc)

pf_calls = sum(v[0] for v in pf.values())
pf_ms    = sum(v[1] for v in pf.values())
dec_calls = sum(v[0] for v in dec.values())
dec_ms    = sum(v[1] for v in dec.values())

wall = [l.strip() for l in open("/tmp/tel_graph.err") if "prefill:" in l]
wall_line = wall[-1] if wall else "N/A"
rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()

with open(out_md, "w") as out:
    out.write(f"# GigaChat4 Kernel Telemetry ({rev})\n\n")
    out.write(f"- **Query**: `--bench-ctx {ctx} --max-new {n_dec+1} --kv-q8 --no-mtp` (MTP=OFF, temp=0)\n")
    out.write(f"- **Production CUDA-Graph**: `{wall_line}`\n\n")
    out.write(f"## Prefill ({ctx:,} tok) — {len(pf)} unique kernels, {pf_calls:,} launches, {pf_ms:.2f} ms GPU\n\n")
    out.write("| # | Calls | Total (ms) | Avg (us) | Share | Kernel |\n|---:|---:|---:|---:|---:|:---|\n")
    for i, (k, (c, t, a)) in enumerate(sorted(pf.items(), key=lambda x: -x[1][1]), 1):
        out.write(f"| {i} | {c:,} | {t:.3f} | {a*1000:.1f} | {100*t/pf_ms:.2f}% | `{short_name(k)}` |\n")
    out.write(f"\n## Decode ({n_dec} tok, B=1) — {len(dec)} unique kernels, {dec_calls:,} launches ({dec_calls/n_dec:.1f}/tok), {dec_ms:.2f} ms ({dec_ms/n_dec:.3f} ms/tok)\n\n")
    out.write("| # | Calls | Calls/tok | Total (ms) | ms/tok | Avg (us) | Share | Kernel |\n|---:|---:|---:|---:|---:|---:|---:|:---|\n")
    for i, (k, (c, t, a)) in enumerate(sorted(dec.items(), key=lambda x: -x[1][1]), 1):
        out.write(f"| {i} | {c:,} | {c/n_dec:.1f} | {t:.3f} | {t/n_dec:.4f} | {a*1000:.1f} | {100*t/dec_ms:.2f}% | `{short_name(k)}` |\n")

print(f"Saved: {out_md}")
print(f"Wall:  {wall_line}")
print(f"Prefill: {pf_calls:,} launches, {pf_ms:.2f} ms | Decode: {dec_calls/n_dec:.1f} launches/tok, {dec_ms/n_dec:.3f} ms/tok")
PYEOF
