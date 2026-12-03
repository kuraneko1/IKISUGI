#!/usr/bin/env python3
import argparse
import hashlib
import heapq
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time

sys.path.insert(0, "/home/ryu/projects/IKISUGI/terminal/tools")
import strata_tokenizer as ST

TOKENIZER_DIR = "/mnt/data2/qsa27b/gguf/mla/strata-tokenizer"
LOOP_ADAPTER = "/home/ryu/.cache/huggingface/hub/models--sliderforthewin--Looped-Qwen3.8-27B/snapshots/121768407da1c98dc883dc5b2390cfaa06d234a3/v3.1/ckpt_200.safetensors"
DRAFT_VOCAB = "/mnt/data2/qsa27b/draft_vocab_48k_v2.txt"
QSA_GGUF = "/mnt/data2/qsa27b/experiments/unsloth-ud-q4km-v100-20261105/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf"
DENSE_GGUF = "/mnt/data1/models/Qwen3.8-27B-UD-Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf"

QSA_BIN = "/home/ryu/projects/IKISUGI/engine/build-sm70/strata-qsa27b"
DENSE_BIN = "/home/ryu/projects/IKISUGI/engine/build-sm70/strata-qwen27b"

SHARED_ARGS = [
    "--serve",
    "--loop-adapter", LOOP_ADAPTER,
    "--loop-passes", "3",
    "--loop-cd-omega", "0.15",
    "--mtp-k", "3",
    "--draft-vocab-file", DRAFT_VOCAB,
    "--max-context", "24576",
    "--chunk", "1024",
]

MODELS = [
    ("M1_qsa_full",   QSA_BIN,   ["-m", QSA_GGUF] + SHARED_ARGS),
    ("M2_qsa_skip",   QSA_BIN,   ["-m", QSA_GGUF] + SHARED_ARGS + ["--loop-skip-prefill"]),
    ("M3_dense_full", DENSE_BIN, ["-m", DENSE_GGUF] + SHARED_ARGS),
    ("M4_dense_skip", DENSE_BIN, ["-m", DENSE_GGUF] + SHARED_ARGS + ["--loop-skip-prefill"]),
]

THINK_END = 248069
EOS_SET = {248046, 248044, 151645, 151643}
MAX_NEW = 2560


def load_tokenizer():
    tpath = pathlib.Path(TOKENIZER_DIR)
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tpath / "token_type.json").read_text(encoding="utf-8"))
    tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


def build_longctx_prompt():
    rng = random.Random(20261203)
    distractor_services = [
        "aurora-analytics", "aurora-billing-legacy", "aurora-ingest", "aurora-gateway",
        "payments-audit", "ledger-compact", "metrics-rollup", "session-vault"
    ]
    distractor_shards = ["SHARD-07", "SHARD-18", "SHARD-19-staging", "SHARD-21", "SHARD-04"]
    lines = []
    total_entries = 128
    idx_f1 = int(total_entries * 0.18)
    idx_f2 = int(total_entries * 0.52)
    idx_f3 = int(total_entries * 0.84)

    for i in range(total_entries):
        ts = f"2026-11-{1 + (i // 24):02d}T{i % 24:02d}:{(i * 7) % 60:02d}:00Z"
        if i == idx_f1:
            lines.append(
                f"[{ts}] MIGRATION-COMMIT op=SVC-{i:04d} service=aurora-billing "
                f"from_shard=SHARD-07 to_active_shard=SHARD-19 status=ACTIVE "
                f"fallback_multiplier=3 owner=platform-core note=\"aurora-billing active shard pinned to SHARD-19\""
            )
            continue
        if i == idx_f2:
            lines.append(
                f"[{ts}] QUOTA-LEDGER op=QUO-{i:04d} target_shard=SHARD-19 "
                f"base_quota_units=417 supersedes_shard=SHARD-07 old_base_quota_units=290 "
                f"validation=CHECKSUM_OK"
            )
            continue
        if i == idx_f3:
            lines.append(
                f"[{ts}] PATCH-882 op=PAT-{i:04d} scope=active_shard(aurora-billing) "
                f"formula=\"final_adjusted_quota = base_quota_units * fallback_multiplier + 28\" "
                f"delta=+28 apply_after_multiplier=true status=APPLIED"
            )
            continue

        svc = distractor_services[i % len(distractor_services)]
        sh = distractor_shards[(i * 3) % len(distractor_shards)]
        if i % 5 == 0:
            base_q = 180 + (i * 19) % 300
            mult = 2 + (i % 4)
            lines.append(
                f"[{ts}] QUOTA-LEDGER op=QUO-{i:04d} target_shard={sh} service={svc} "
                f"base_quota_units={base_q} fallback_multiplier={mult} "
                f"pending_patch=+{(i % 9) * 5} status=SHADOW_DRYRUN"
            )
        elif i % 5 == 1:
            lines.append(
                f"[{ts}] ROUTING-AUDIT op=AUD-{i:04d} service={svc} shard={sh} "
                f"latency_p99={12 + (i % 45)}ms queue_depth={i % 17} retries=0 health=GREEN"
            )
        elif i % 5 == 2:
            lines.append(
                f"[{ts}] MIGRATION-CANDIDATE op=MIG-{i:04d} service={svc} "
                f"proposed_shard={sh} staging_alias=SHARD-19-staging canary_pct=15 state=ROLLED_BACK"
            )
        elif i % 5 == 3:
            h = hashlib.sha1(f"{i}-{svc}".encode()).hexdigest()[:12]
            lines.append(
                f"[{ts}] SNAPSHOT-META op=SNP-{i:04d} shard={sh} digest={h} "
                f"regions=tyo-1,osa-1 replicas=3 billing_legacy_ref=SHARD-07"
            )
        else:
            val = rng.randint(100, 950)
            lines.append(
                f"[{ts}] METRIC-FLUSH op=MTR-{i:04d} cluster=prod-apac shard={sh} "
                f"service={svc} iops={val} throttle_events=0 note=\"no quota mutation\""
            )

    body = "\n".join(lines)
    return (
        "Read the following chronological cluster operations ledger carefully. "
        "Note that only ACTIVE / APPLIED entries for service `aurora-billing` apply "
        "(ignore SHADOW_DRYRUN, ROLLED_BACK, staging aliases like SHARD-19-staging, and `aurora-billing-legacy`).\n\n"
        "=== BEGIN OPS LEDGER ===\n"
        f"{body}\n"
        "=== END OPS LEDGER ===\n\n"
        "Question: What is the final adjusted quota for the active shard currently hosting `aurora-billing`? "
        "Show a brief calculation referencing the exact active shard, base quota, fallback multiplier, and patch delta, "
        "and end with a final line in the exact format `FINAL: <SHARD-ID> / <INTEGER>`."
    )


def grade_s1(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^ANSWER:\s*(\d+)\s*時間後\s*/\s*(\d{1,2}:\d{2})$", last)
    if not m:
        m2 = re.search(r"ANSWER:\s*(\d+)\s*時間後\s*/\s*(\d{1,2}:\d{2})", out_text)
        if m2 and m2.group(1) == "1440" and m2.group(2) in ("07:00", "7:00"):
            return 0.5, f"matched_non_final: {m2.group(0)}"
        return 0.0, f"mismatch last={last!r}"
    hrs, hhmm = m.group(1), m.group(2)
    ok = (hrs == "1440") and (hhmm in ("07:00", "7:00"))
    return (1.0 if ok else 0.0), f"final={last!r}"


def ref_min_machines(intervals, cooldown):
    jobs = sorted((s, e) for s, e in intervals)
    heap = []
    for s, e in jobs:
        if heap and heap[0] <= s:
            heapq.heappop(heap)
        heapq.heappush(heap, e + cooldown)
    return len(heap)


def check_assignment(intervals, cooldown, res):
    if not isinstance(res, tuple) or len(res) != 2:
        return False, "not a 2-tuple"
    k, assign = res
    if not isinstance(k, int) or isinstance(k, bool) or k < 0:
        return False, f"invalid k={k!r}"
    if not isinstance(assign, (list, tuple)) or len(assign) != len(intervals):
        return False, "bad assign len"
    if len(intervals) == 0:
        return (k == 0 and len(assign) == 0), f"empty k={k}"
    exp_k = ref_min_machines(intervals, cooldown)
    if k != exp_k:
        return False, f"k={k} != opt={exp_k}"
    per_machine = [[] for _ in range(k)]
    for (s, e), m in zip(intervals, assign):
        if not isinstance(m, int) or isinstance(m, bool) or not (0 <= m < k):
            return False, f"machine idx {m!r} out of range({k})"
        per_machine[m].append((s, e))
    for m_id, lst in enumerate(per_machine):
        lst.sort()
        for a, b in zip(lst, lst[1:]):
            if a[0] >= a[1] or b[0] >= b[1]:
                return False, "bad interval"
            if a[1] + cooldown > b[0]:
                return False, f"overlap/cooldown on m={m_id}: {a} -> {b} cd={cooldown}"
    return True, "ok"


def grade_s2(out_text: str):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", out_text, flags=re.DOTALL)
    if not m:
        return 0.0, "no python code block"
    code = m[0]
    ns = {}
    try:
        exec(compile(code, "<s2_candidate>", "exec"), ns)
    except Exception as exc:
        return 0.0, f"compile/exec error: {exc}"
    fn = ns.get("schedule_min_machines")
    if not callable(fn):
        return 0.0, "schedule_min_machines not defined"

    rng = random.Random(99)
    large_intervals = []
    for _ in range(1000):
        s = rng.randint(-500, 1000)
        d = rng.randint(1, 80)
        large_intervals.append((s, s + d))

    tests = [
        ([], 5),
        ([(1, 4)], 0),
        ([(1, 4), (4, 8)], 0),
        ([(1, 4), (4, 8)], 1),
        ([(1, 4), (6, 9)], 2),
        ([(1, 4), (5, 9)], 2),
        ([(10, 15), (0, 3), (4, 9), (3, 4)], 0),
        ([(5, 10), (5, 8), (5, 12), (8, 11), (10, 13)], 0),
        ([(-10, -5), (-3, 0), (-5, -2), (1, 4)], 2),
        ([(0, 100), (10, 20), (15, 25), (19, 30)], 5),
        ([(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)], 10),
        (large_intervals, 15),
    ]
    passed = 0
    fails = []
    for idx, (ivs, cd) in enumerate(tests):
        try:
            inp = list(ivs)
            res = fn(inp, cd)
            ok, msg = check_assignment(ivs, cd, res)
            if ok:
                passed += 1
            else:
                fails.append(f"t{idx}:{msg}")
        except Exception as exc:
            fails.append(f"t{idx}:exc={exc}")
    score = passed / len(tests)
    suffix = " (" + "; ".join(fails[:3]) + ")" if fails else ""
    return score, f"{passed}/{len(tests)}{suffix}"


def grade_s3(out_text: str):
    trimmed = out_text.strip()
    lines = [ln.strip() for ln in trimmed.splitlines()] if trimmed else []
    non_empty = [ln for ln in lines if ln]
    l1 = non_empty[0] if len(non_empty) >= 1 else ""
    l2 = non_empty[1] if len(non_empty) >= 2 else ""
    l3 = non_empty[2] if len(non_empty) >= 3 else ""

    norm_l1 = re.sub(r"\s+", " ", l1.replace("、", ",").replace("，", ","))
    expected = "SEATS: 1=ソラ, 2=カエデ, 3=ミオ, 4=アオイ, 5=ハルト"
    logic_ok = (norm_l1 == expected)

    exact_3_lines = (len(lines) == 3 and len(non_empty) == 3)
    l2_len = len(l2)
    l2_ok = (40 <= l2_len <= 80) and ("。" not in l2[:-1])
    l3_ok = (l3 == "CHECK: 6/6")
    format_ok = exact_3_lines and l2_ok and l3_ok

    score = (0.5 if logic_ok else 0.0) + (0.5 if format_ok else 0.0)
    return score, f"logic={logic_ok} fmt={format_ok} (lines={len(non_empty)} l2_len={l2_len} l3={l3!r})"


def grade_s4(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^FINAL:\s*(SHARD-\d+)\s*/\s*(\d+)$", last)
    if not m:
        shard_ok = ("SHARD-19" in out_text)
        return 0.0, f"bad_final last={last!r} has_shard19={shard_ok}"
    shard, val = m.group(1), m.group(2)
    if shard == "SHARD-19" and val == "1279":
        return 1.0, f"exact {last}"
    return (0.25 if shard == "SHARD-19" else 0.0), f"got shard={shard} val={val}"


TASKS = [
    {
        "id": "S1_math_logic",
        "prompt": (
            "ある時計Aは毎日正確に7分進み、別の時計Bは毎日正確に5分遅れる。"
            "2026年1月1日 正午 12:00 に両方を正しい時刻に合わせた。"
            "次に2つの時計が同じ時刻（12時間表示、午前/午後は区別しない）を指すのは何時間後か？"
            "またそのとき両方の時計が指している時刻は何か？"
            "途中の計算を簡潔に示し、最終行に必ず `ANSWER: <整数>時間後 / <HH:MM>` の形式で答えよ。"
        ),
        "grader": grade_s1,
    },
    {
        "id": "S2_code_exec",
        "prompt": (
            "Write a single Python function `def schedule_min_machines(intervals: list[tuple[int, int]], cooldown: int) -> tuple[int, list[int]]:` "
            "taking half-open jobs `[start, end)` (`start < end`) and a non-negative integer `cooldown`, and returning `(k, assignment)` where `k` is the "
            "minimum number of machines needed so that if one machine executes `[s1, e1)` then `[s2, e2)`, it satisfies `e1 + cooldown <= s2`, "
            "and `assignment[i] in range(k)` assigns the i-th input job (preserving input order) to a valid machine. "
            "Return ONLY a single ```python code block with no extra prose."
        ),
        "grader": grade_s2,
    },
    {
        "id": "S3_ja_constraints",
        "prompt": (
            "左から1番〜5番の5つの座席に、アオイ・カエデ・ソラ・ハルト・ミオの5人が1人ずつ座る。次の6つの条件がすべて成り立つ：\n"
            "1. アオイは端（1番・5番）ではない。\n"
            "2. ハルトはミオのちょうど2つ右（pos(ハルト) = pos(ミオ) + 2）にいる。\n"
            "3. カエデはソラのすぐ隣（|pos(カエデ) - pos(ソラ)| = 1）にいる。\n"
            "4. ソラはアオイより左（pos(ソラ) < pos(アオイ)）にいる。\n"
            "5. ミオは1番ではない。\n"
            "6. カエデは1番ではない。\n\n"
            "解答本文（思考の外側）はちょうど3行で出力せよ。\n"
            "1行目は `SEATS: 1=<名前>, 2=<名前>, 3=<名前>, 4=<名前>, 5=<名前>`、\n"
            "2行目は一意に定まる理由を40文字以上80文字以下の日本語1文、\n"
            "3行目は `CHECK: 6/6` とせよ。"
        ),
        "grader": grade_s3,
    },
    {
        "id": "S4_longctx_multihop",
        "prompt": build_longctx_prompt(),
        "grader": grade_s4,
    },
]


def encode_prompt(tok, user_text: str):
    s = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    ids = tok.encode(s, parse_special=True)
    assert ids[0] == 248045, f"expected <|im_start|> (248045), got {ids[0]}"
    assert 248046 in ids, "missing <|im_end|> (248046)"
    assert ids[-2] == 248068 and ids[-1] == 198, f"expected ending [<think>, lf], got {ids[-3:]}"
    return ids


def split_think_output(tok, gen_ids):
    if THINK_END in gen_ids:
        pos = gen_ids.index(THINK_END)
        think_ids = gen_ids[:pos]
        rest = gen_ids[pos + 1:]
        closed = True
    else:
        think_ids = gen_ids
        rest = []
        closed = False
    out_ids = [t for t in rest if t not in EOS_SET]
    think_text = tok.decode(think_ids, errors="replace")
    out_text = tok.decode(out_ids, errors="replace")
    return think_ids, out_ids, closed, think_text, out_text


def run_model(tok, encoded_tasks, model_name, exe, args):
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    print(f"\n=== Launching {model_name} ({os.path.basename(exe)}) ===", flush=True)
    proc = subprocess.Popen(
        [exe] + args,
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

    task_results = []
    for t in TASKS:
        tid = t["id"]
        pids = encoded_tasks[tid]
        cmd = f"GEN {MAX_NEW} " + " ".join(str(x) for x in pids) + "\n"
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

        think_ids, out_ids, closed, think_text, out_text = split_think_output(tok, gen_ids)
        score, detail = t["grader"](out_text)
        pp_tok_s = fresh / max(1e-6, pp_ms * 1e-3)
        tg_tok_s = max(0, emitted - 1) / max(1e-6, tg_ms * 1e-3)
        acc_pct = (100.0 * acc / off) if off > 0 else 0.0

        rec = {
            "model": model_name,
            "task": tid,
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
        task_results.append(rec)
        print(
            f"  [{tid}] score={score:.2f} pp={pp_tok_s:.1f}t/s ({pp_ms:.0f}ms) "
            f"tg={tg_tok_s:.2f}t/s think={len(think_ids)} out={len(out_ids)} "
            f"mtp={acc}/{off} ({acc_pct:.1f}%) fin={finish} | {detail}",
            flush=True,
        )

    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    except Exception:
        pass
    rc = proc.wait(timeout=30)
    stderr_out = proc.stderr.read()
    print(f"  {model_name} exited rc={rc}", flush=True)
    if rc != 0:
        print(f"  stderr tail: {stderr_out[-400:]}", flush=True)
    return task_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="/tmp/ikisugi-duel-smoke/results.json")
    args = ap.parse_args()

    tok = load_tokenizer()
    encoded = {}
    for t in TASKS:
        tid = t["id"]
        ids = encode_prompt(tok, t["prompt"])
        encoded[tid] = ids
        print(f"Prompt {tid}: {len(ids)} tokens (head={ids[:4]}, tail={ids[-4:]})")

    if args.dry_run:
        assert grade_s1("ANSWER: 1440時間後 / 07:00")[0] == 1.0
        assert grade_s2("```python\nimport heapq\ndef schedule_min_machines(intervals, cooldown):\n jobs=sorted((s,e,i) for i,(s,e) in enumerate(intervals))\n h=[]; assign=[0]*len(intervals); nxt=0\n for s,e,i in jobs:\n  if h and h[0][0]<=s:\n   _,m=heapq.heappop(h)\n  else:\n   m=nxt; nxt+=1\n  assign[i]=m; heapq.heappush(h,(e+cooldown,m))\n return nxt,assign\n```")[0] == 1.0
        assert grade_s3("SEATS: 1=ソラ, 2=カエデ, 3=ミオ, 4=アオイ, 5=ハルト\n条件2と5からミオは2か3に絞られ、条件1・3・4・6よりアオイ4・ソラ1・カエデ2が唯一残るため一意に決まる。\nCHECK: 6/6")[0] == 1.0
        assert grade_s4("417 * 3 + 28 = 1279\nFINAL: SHARD-19 / 1279")[0] == 1.0
        print("Dry-run & grader self-checks passed!")
        return

    all_results = []
    for name, exe, margs in MODELS:
        all_results.extend(run_model(tok, encoded, name, exe, margs))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full results to {args.out}")


if __name__ == "__main__":
    main()
