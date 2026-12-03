#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ryu/projects/IKISUGI/docs/bench-results/2026-12-03-qwen27b-4model-duel")
import run_full as RF

MLA_GGUF = "/mnt/data2/qsa27b/gguf/mla/Qwen3.8-27B-QSA-MLA-B4-merged-UD-Q4_K_M-Q8W.gguf"
ZERO_KV_ADAPTER = "/tmp/ikisugi-step0a/ckpt_200_zero_kv.safetensors"
ZERO_KV_CFG = "/tmp/ikisugi-step0a/ckpt_200_zero_kv.json"

BASE_ARGS = [
    "--serve",
    "--mtp-k", "3",
    "--draft-vocab-file", RF.DRAFT_VOCAB,
    "--max-context", "24576",
    "--chunk", "1024",
]

GPU0_CONFIGS = [
    ("S0_mla_t1", MLA_GGUF, BASE_ARGS),
    ("S1_mla_t2_full", MLA_GGUF, BASE_ARGS + ["--loop-adapter", RF.LOOP_ADAPTER, "--loop-passes", "2", "--loop-cd-omega", "0.15"]),
    ("S2_mla_t2_skip", MLA_GGUF, BASE_ARGS + ["--loop-adapter", RF.LOOP_ADAPTER, "--loop-passes", "2", "--loop-cd-omega", "0.15", "--loop-skip-prefill"]),
    ("S3_mla_t3_full", MLA_GGUF, BASE_ARGS + ["--loop-adapter", RF.LOOP_ADAPTER, "--loop-passes", "3", "--loop-cd-omega", "0.15"]),
    ("S4_mla_t3_skip", MLA_GGUF, BASE_ARGS + ["--loop-adapter", RF.LOOP_ADAPTER, "--loop-passes", "3", "--loop-cd-omega", "0.15", "--loop-skip-prefill"]),
]

GPU1_CONFIGS = [
    ("S5_mla_t3_full_q8fp16", MLA_GGUF, BASE_ARGS + ["--loop-adapter", RF.LOOP_ADAPTER, "--loop-passes", "3", "--loop-cd-omega", "0.15", "--mla-kv-q8", "--mla-krope-fp16"]),
    ("S6_mla_t3_full_w0", MLA_GGUF, BASE_ARGS + ["--loop-adapter", RF.LOOP_ADAPTER, "--loop-passes", "3", "--loop-cd-omega", "0.0"]),
    ("S7_qsa_t3_full_zerokv", RF.QSA_GGUF, BASE_ARGS + ["--loop-adapter", ZERO_KV_ADAPTER, "--loop-config", ZERO_KV_CFG, "--loop-passes", "3", "--loop-cd-omega", "0.15"]),
    ("S8_qsa_t3_skip_zerokv", RF.QSA_GGUF, BASE_ARGS + ["--loop-adapter", ZERO_KV_ADAPTER, "--loop-config", ZERO_KV_CFG, "--loop-passes", "3", "--loop-cd-omega", "0.15", "--loop-skip-prefill"]),
]

GPU_NAMES = {
    0: "Tesla V100-PCIE-32GB",
    1: "Tesla PG500-216",
}


def run_config(tok, encoded_tasks, gpu_id, model_name, exe, margs, all_results, out_path):
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    gpu_name = GPU_NAMES[gpu_id]
    print(f"\n=== Launching {model_name} on GPU {gpu_id} ({gpu_name}) ===", flush=True)
    proc = subprocess.Popen(
        [exe] + margs,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    ready_ctx = None
    info_line = ""
    while True:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read()
            raise RuntimeError(f"{model_name} exited before READY: {err}")
        s = line.strip()
        if s.startswith("INFO "):
            info_line = s
        elif s.startswith("READY "):
            ready_ctx = int(s.split()[1])
            break
    print(f"  READY ctx={ready_ctx} | {info_line}", flush=True)

    for t in RF.TASKS:
        tid = t["id"]
        pids = encoded_tasks[tid]
        cmd = f"GEN {RF.MAX_NEW} " + " ".join(str(x) for x in pids) + "\n"
        t0 = time.monotonic()
        proc.stdin.write(cmd)
        proc.stdin.flush()

        gen_ids = []
        done_fields = None
        resume_pos = 0
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read()
                raise RuntimeError(f"{model_name} died during {tid}: {err}")
            s = line.strip()
            if s.startswith("T "):
                gen_ids.append(int(s[2:]))
            elif s.startswith("RESUME "):
                resume_pos = int(s.split()[1])
            elif s.startswith("DONE "):
                done_fields = s.split()
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"{model_name} returned {s} on {tid}")
        wall_s = time.monotonic() - t0

        emitted = int(done_fields[1])
        n_p = int(done_fields[2])
        pp_ms = float(done_fields[3])
        tg_ms = float(done_fields[4])
        finish = done_fields[5]
        acc = int(done_fields[6])
        off = int(done_fields[7])
        reuse = int(done_fields[8])
        fresh = int(done_fields[14])

        assert reuse == 0 and resume_pos == 0, f"unexpected cache reuse={reuse} resume={resume_pos} on {model_name}/{tid}"
        assert emitted == len(gen_ids), f"emitted={emitted} vs len(gen_ids)={len(gen_ids)}"

        think_ids, out_ids, closed, think_text, out_text = RF.split_think_output(tok, gen_ids)
        score, detail = t["grader"](out_text)
        pp_tok_s = fresh / max(1e-6, pp_ms * 1e-3)
        tg_tok_s = max(0, emitted - 1) / max(1e-6, tg_ms * 1e-3)
        acc_pct = (100.0 * acc / off) if off > 0 else 0.0

        rec = {
            "model": model_name,
            "gpu": gpu_id,
            "gpu_name": gpu_name,
            "info": info_line,
            "task": tid,
            "cat": t["cat"],
            "prompt_toks": n_p,
            "fresh": fresh,
            "reuse": reuse,
            "pp_ms": pp_ms,
            "pp_tok_s": pp_tok_s,
            "tg_ms": tg_ms,
            "tg_tok_s": tg_tok_s,
            "wall_s": wall_s,
            "total_gen": emitted,
            "think_toks": len(think_ids),
            "out_toks": len(out_ids),
            "closed_think": closed,
            "finish": finish,
            "mtp_accepted": acc,
            "mtp_offered": off,
            "mtp_accept_pct": acc_pct,
            "score": score,
            "detail": detail,
            "thinking": think_text,
            "output": out_text,
        }
        all_results.append(rec)
        print(
            f"  [{tid:24s}] score={score:.2f} pp={pp_tok_s:6.1f}t/s ({pp_ms:5.0f}ms) "
            f"tg={tg_tok_s:5.2f}t/s think={len(think_ids):4d} out={len(out_ids):4d} "
            f"mtp={acc:4d}/{off:4d} ({acc_pct:5.1f}%) fin={finish} | {detail}",
            flush=True,
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    except Exception:
        pass
    rc = proc.wait(timeout=30)
    stderr_out = proc.stderr.read()
    print(f"  {model_name} exited rc={rc} (checkpoint saved -> {out_path})", flush=True)
    if rc != 0:
        raise RuntimeError(f"{model_name} exited rc={rc}: {stderr_out[-400:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", choices=["gpu0", "gpu1"], required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    gpu_id = 0 if args.lane == "gpu0" else 1
    cfgs = GPU0_CONFIGS if args.lane == "gpu0" else GPU1_CONFIGS
    out_path = args.out or f"/tmp/ikisugi-step0a/{args.lane}_results.json"

    tok = RF.load_tokenizer()
    encoded = {}
    for t in RF.TASKS:
        tid = t["id"]
        ids = RF.encode_prompt(tok, t["prompt"])
        assert len(ids) + RF.MAX_NEW < 24576, f"{tid} too long: {len(ids)} + {RF.MAX_NEW} >= 24576"
        encoded[tid] = ids

    if args.dry_run:
        print(f"DRY RUN OK lane={args.lane} gpu={gpu_id} ({GPU_NAMES[gpu_id]}) out={out_path}")
        for name, gguf, extra in cfgs:
            print(f"  {name}: {RF.QSA_BIN} -m {gguf} {' '.join(extra)}")
        return

    all_results = []
    for name, gguf, extra in cfgs:
        run_config(tok, encoded, gpu_id, name, RF.QSA_BIN, ["-m", gguf] + extra, all_results, out_path)
    print(f"\nCompleted lane={args.lane}: {len(cfgs)} configs x {len(RF.TASKS)} tasks -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
