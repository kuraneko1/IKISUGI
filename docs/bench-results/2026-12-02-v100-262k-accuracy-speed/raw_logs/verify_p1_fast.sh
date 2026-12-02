#!/usr/bin/env bash
set -euo pipefail
BIN=/home/ryu/projects/IKISUGI-phase0/engine/build-sm70/strata-qsa27b
B4=/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf
DF=/mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors
DV=/mnt/data2/qsa27b/draft_vocab_48k_v2.txt
export CUDA_VISIBLE_DEVICES=0

echo "=== 1. FORE_SELF_TEST (16 phases) ==="
$BIN -m "$B4" --fore --fore-mode 2a-mtp --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 8192 --fore-self-test

echo "=== 2. 32K GREEDY PARITY (n=128) ==="
$BIN -m "$B4" --ctx 32768 --tokens-file /tmp/g0b_ja_prompt.tok -n 128 > /tmp/p1_g_plain.log 2>&1
$BIN -m "$B4" --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 32768 --tokens-file /tmp/g0b_ja_prompt.tok -n 128 > /tmp/p1_g_dfly2.log 2>&1
$BIN -m "$B4" --fore --fore-mode 1b --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 32768 --tokens-file /tmp/g0b_ja_prompt.tok -n 128 > /tmp/p1_g_1b.log 2>&1
$BIN -m "$B4" --fore --fore-mode 2a-mtp --dfly2 "$DF" --dfly2-q8 --draft-vocab-file "$DV" --ctx 32768 --tokens-file /tmp/g0b_ja_prompt.tok -n 128 > /tmp/p1_g_2amtp.log 2>&1

python3 - << "PY"
import re
def get_toks(p):
    s = open(p).read()
    m = re.findall(r"tokens:\s*(.*)", s)
    assert m, f"no tokens in {p}"
    return [int(x) for x in m[-1].split()]
t_plain = get_toks("/tmp/p1_g_plain.log")
for name, p in [("dfly2", "/tmp/p1_g_dfly2.log"), ("fore_1b", "/tmp/p1_g_1b.log"), ("fore_2amtp", "/tmp/p1_g_2amtp.log")]:
    t = get_toks(p)
    assert len(t) == 128 and t == t_plain, f"PARITY MISMATCH {name}: len={len(t)}"
    print(f"GREEDY_PARITY PASS {name}: 128/128 exact match")
for p in ["/tmp/p1_g_plain.log", "/tmp/p1_g_dfly2.log", "/tmp/p1_g_1b.log", "/tmp/p1_g_2amtp.log"]:
    print(p, [l for l in open(p) if "gen=" in l][-1].strip())
PY

echo "=== 3. SERVE RESUME PARITY PAST MTP RING WRAP (2300 -> 2250+50) ==="
python3 - << "PY"
import subprocess, os
BIN = "/home/ryu/projects/IKISUGI-phase0/engine/build-sm70/strata-qsa27b"
B4 = "/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf"
DF = "/mnt/data2/qsa27b/dfly2-runs/dfly2-p5/best.safetensors"
DV = "/mnt/data2/qsa27b/draft_vocab_48k_v2.txt"
ids_a = [1000 + (i % 199) for i in range(2300)]
ids_b = ids_a[:2250] + [2000 + (i % 97) for i in range(50)]
csv_a = ",".join(map(str, ids_a))
csv_b = ",".join(map(str, ids_b))

def run_serve(cmds):
    p = subprocess.Popen([BIN, "-m", B4, "--fore", "--fore-mode", "2a-mtp", "--dfly2", DF, "--dfly2-q8", "--draft-vocab-file", DV, "--ctx", "8192", "--serve"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    while True:
        l = p.stdout.readline()
        if not l: raise RuntimeError("EOF before READY")
        if l.startswith("READY"): break
    outs = []
    for c in cmds:
        p.stdin.write(c + "\n")
        p.stdin.flush()
        toks = []
        while True:
            l = p.stdout.readline()
            if not l: raise RuntimeError("EOF")
            l = l.strip()
            if l.startswith("TOK "): toks.append(int(l.split()[1]))
            elif l.startswith("DONE "):
                outs.append((toks, l))
                break
            elif l.startswith("ERR"):
                raise RuntimeError(l)
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait()
    return outs

res_resume = run_serve([f"GEN 32 {csv_a}", f"GEN 32 {csv_b}"])
res_fresh = run_serve([f"GEN 32 {csv_b}"])
print("RESUME turn1:", res_resume[0][1])
print("RESUME turn2:", res_resume[1][1])
print("FRESH  turn1:", res_fresh[0][1])
assert res_resume[1][0] == res_fresh[0][0], f"RESUME MISMATCH!\n{res_resume[1][0]}\nvs\n{res_fresh[0][0]}"
print("SERVE_RESUME_WRAP_PARITY PASS: 32/32 exact match (reuse verified across pos 2250 > 2112)")
PY
