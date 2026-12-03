#!/usr/bin/env python3
import argparse
import ast
import fractions
import hashlib
import heapq
import itertools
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
MAX_NEW = 5120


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


# ---- Category A mathematical verification helpers

def verify_a1_answer():
    n = 2026
    while True:
        if n % 7 == 5 and n % 11 == 3 and n % 13 == 10:
            if sum(int(d) for d in str(n)) % 9 == 0:
                return n
        n += 1


def verify_a2_answer():
    cnt = 0
    for tup in itertools.product("ABC", repeat=8):
        s = "".join(tup)
        if any(s[i] == s[i + 1] for i in range(7)):
            continue
        if "ABC" in s:
            continue
        cnt += 1
    return cnt


def verify_a3_answer():
    # Solve exact linear equations using Gaussian elimination in Fraction:
    # E0 - E1 = 6  =>  1*E0 - 1*E1 + 0*E2 = 6
    # -2/3*E0 + 1*E1 - 1/6*E2 = 1
    # -2/3*E0 + 0*E1 + 1*E2 = 1
    F = fractions.Fraction
    # Substitute E1 = E0 - 6 and E2 = (2/3)*E0 + 1 into Eq 2:
    # (1 - 2/3) E0 - 6 - 1/6 * (2/3 E0 + 1) = 1
    # E0 * (1/3 - 1/9) = 1 + 6 + 1/6 = 43/6 => E0 * (2/9) = 43/6 => E0 = 43/6 * 9/2 = 129/4
    e0 = F(129, 4)
    e1 = e0 - 6
    e2 = F(2, 3) * e0 + 1
    assert e0 == 1 + F(5, 6) * e0 + F(1, 6) * e1
    assert e1 == 1 + F(4, 6) * e0 + F(1, 6) * e2
    assert e2 == 1 + F(4, 6) * e0
    return f"{e0.numerator}/{e0.denominator}"


# ---- Category A graders

def grade_a1(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^ANSWER:\s*(\d+)$", last)
    if m:
        return (1.0 if m.group(1) == "3897" else 0.0), f"final={last!r}"
    m2 = re.search(r"ANSWER:\s*(\d+)", out_text)
    if m2 and m2.group(1) == "3897":
        return 0.5, f"non_final={m2.group(0)!r}"
    return 0.0, f"mismatch last={last!r}"


def grade_a2(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^ANSWER:\s*(\d+)$", last)
    if m:
        return (1.0 if m.group(1) == "211" else 0.0), f"final={last!r}"
    m2 = re.search(r"ANSWER:\s*(\d+)", out_text)
    if m2 and m2.group(1) == "211":
        return 0.5, f"non_final={m2.group(0)!r}"
    return 0.0, f"mismatch last={last!r}"


def grade_a3(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^ANSWER:\s*(\d+)\s*/\s*(\d+)$", last)
    if m:
        ok = (m.group(1) == "129" and m.group(2) == "4")
        return (1.0 if ok else 0.0), f"final={last!r}"
    m2 = re.search(r"ANSWER:\s*(\d+)\s*/\s*(\d+)", out_text)
    if m2 and m2.group(1) == "129" and m2.group(2) == "4":
        return 0.5, f"non_final={m2.group(0)!r}"
    return 0.0, f"mismatch last={last!r}"


# ---- Category B tasks & graders

def extract_code_block(out_text: str):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", out_text, flags=re.DOTALL)
    return blocks[0] if blocks else None


def ref_weighted_interval(jobs):
    import bisect
    if not jobs:
        return 0
    arr = sorted((e, s, w, i) for i, (s, e, w) in enumerate(jobs))
    ends = [x[0] for x in arr]
    dp = [0] * (len(arr) + 1)
    for k, (e, s, w, _) in enumerate(arr, 1):
        p = bisect.bisect_right(ends, s, 0, k - 1)
        cand = dp[p] + w
        dp[k] = cand if cand >= dp[k - 1] else dp[k - 1]
    return dp[-1]


def check_b1(jobs, res):
    if not isinstance(res, tuple) or len(res) != 2:
        return False, "not a 2-tuple"
    tot, idxs = res
    if not isinstance(tot, int) or isinstance(tot, bool):
        return False, f"bad total {tot!r}"
    if not isinstance(idxs, list):
        return False, "indices not list"
    prev_idx = -1
    chosen = []
    wsum = 0
    for idx in idxs:
        if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < len(jobs)):
            return False, f"idx {idx!r} out of bounds"
        if idx <= prev_idx:
            return False, "indices not strictly increasing"
        prev_idx = idx
        s, e, w = jobs[idx]
        chosen.append((s, e, idx))
        wsum += w
    chosen.sort()
    for (s1, e1, i1), (s2, e2, i2) in zip(chosen, chosen[1:]):
        if s2 < e1:
            return False, f"overlap idx {i1}({s1},{e1}) vs {i2}({s2},{e2})"
    if wsum != tot:
        return False, f"sum {wsum} != total {tot}"
    opt = ref_weighted_interval(jobs)
    if tot != opt:
        return False, f"suboptimal {tot} != {opt}"
    return True, "ok"


def grade_b1(out_text: str):
    code = extract_code_block(out_text)
    if code is None:
        return 0.0, "no python block"
    ns = {}
    try:
        exec(compile(code, "<b1>", "exec"), ns)
    except Exception as exc:
        return 0.0, f"exec error: {exc}"
    fn = ns.get("max_weight_schedule")
    if not callable(fn):
        return 0.0, "missing max_weight_schedule"

    rng = random.Random(202612)
    tests = [
        [],
        [(0, 5, 10)],
        [(0, 5, 10), (5, 10, 7)],
        [(0, 5, 10), (4, 10, 12)],
        [(1, 3, 5), (2, 5, 6), (4, 6, 5), (6, 7, 4), (5, 8, 11), (7, 9, 2)],
        [(0, 2, 0), (2, 4, 0), (1, 3, 5)],
        [(-10, -5, 4), (-5, 0, 6), (-8, -1, 9), (0, 3, 2)],
        [(0, 10, 100), (0, 2, 30), (2, 4, 30), (4, 6, 30), (6, 10, 15)],
        [(5, 10, 3), (0, 5, 3), (0, 10, 6)],
        [(i, i + 2, 1) for i in range(0, 100)],
        [(rng.randint(-1000, 1000), 0, rng.randint(1, 50)) for _ in range(80)],
        [(rng.randint(0, 20000), 0, rng.randint(1, 100)) for _ in range(5000)],
    ]
    # Fix end > start for random cases
    for t_idx in (10, 11):
        fixed = []
        for s, _, w in tests[t_idx]:
            d = rng.randint(1, 200)
            fixed.append((s, s + d, w))
        tests[t_idx] = fixed

    passed = 0
    fails = []
    for idx, jobs in enumerate(tests):
        try:
            res = fn(list(jobs))
            ok, msg = check_b1(jobs, res)
            if ok:
                passed += 1
            else:
                fails.append(f"t{idx}:{msg}")
        except Exception as exc:
            fails.append(f"t{idx}:exc={exc}")
    suffix = " (" + "; ".join(fails[:3]) + ")" if fails else ""
    return passed / len(tests), f"{passed}/{len(tests)}{suffix}"


B2_BUGGY_CODE = """from collections import OrderedDict

class TTLLRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key: str, now: int):
        item = self.data.get(key)
        if item is None:
            return None
        val, exp = item
        if now > exp:  # BUG: should expire at now >= exp
            return None  # BUG: forgot to delete expired entry
        self.data.move_to_end(key)
        return val

    def put(self, key: str, value, ttl: int, now: int) -> None:
        exp = now + ttl
        self.data[key] = (value, exp)
        # BUG: forgot move_to_end on update, forgot ttl <= 0 / capacity <= 0
        # BUG: forgot to purge expired entries before evicting oldest
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)

    def __len__(self) -> int:
        return len(self.data)
"""


def grade_b2(out_text: str):
    code = extract_code_block(out_text)
    if code is None:
        return 0.0, "no python block"
    ns = {}
    try:
        exec(compile(code, "<b2>", "exec"), ns)
    except Exception as exc:
        return 0.0, f"exec error: {exc}"
    Cls = ns.get("TTLLRUCache")
    if not isinstance(Cls, type):
        return 0.0, "missing TTLLRUCache"

    checks = []
    # t0: basic get/put and LRU order
    def t0():
        c = Cls(2)
        c.put("a", 1, 100, 0)
        c.put("b", 2, 100, 1)
        assert c.get("a", 2) == 1
        c.put("c", 3, 100, 3)
        assert c.get("b", 4) is None and c.get("a", 4) == 1 and c.get("c", 4) == 3

    # t1: exact boundary now == exp expires
    def t1():
        c = Cls(2)
        c.put("a", 1, 10, 5)
        assert c.get("a", 14) == 1
        assert c.get("a", 15) is None
        assert len(c) == 0

    # t2: expired entry removed lazily on get
    def t2():
        c = Cls(2)
        c.put("a", 1, 5, 0)
        c.put("b", 2, 50, 0)
        assert c.get("a", 5) is None
        assert len(c) == 1

    # t3: put updates recency on existing key
    def t3():
        c = Cls(2)
        c.put("a", 1, 100, 0)
        c.put("b", 2, 100, 1)
        c.put("a", 10, 100, 2)
        c.put("c", 3, 100, 3)
        assert c.get("b", 4) is None
        assert c.get("a", 4) == 10 and c.get("c", 4) == 3

    # t4: purge expired before evicting live LRU on full cache put
    def t4():
        c = Cls(2)
        c.put("a", 1, 10, 0)   # exp=10
        c.put("b", 2, 100, 1)  # exp=101
        c.get("a", 2)          # a is now MRU, b is LRU, but at t=10 a expires!
        c.put("c", 3, 100, 10) # must purge expired a, keep live b!
        assert c.get("b", 11) == 2
        assert c.get("a", 11) is None
        assert c.get("c", 11) == 3
        assert len(c) == 2

    # t5: capacity == 0 always empty no-op
    def t5():
        c = Cls(0)
        c.put("a", 1, 100, 0)
        assert c.get("a", 0) is None
        assert len(c) == 0

    # t6: ttl <= 0 immediately expired & deletes existing key
    def t6():
        c = Cls(2)
        c.put("a", 1, 100, 0)
        c.put("a", 2, 0, 5)
        assert c.get("a", 5) is None
        assert len(c) == 0
        c.put("b", 3, -5, 5)
        assert c.get("b", 5) is None and len(c) == 0

    # t7: update with ttl > 0 refreshes expiration
    def t7():
        c = Cls(2)
        c.put("a", 1, 10, 0)
        c.put("a", 2, 20, 8)  # new exp=28
        assert c.get("a", 15) == 2
        assert c.get("a", 27) == 2
        assert c.get("a", 28) is None

    # t8: expired eviction does not happen twice
    def t8():
        c = Cls(3)
        c.put("a", 1, 5, 0)
        c.put("b", 2, 5, 0)
        c.put("c", 3, 50, 0)
        c.put("d", 4, 50, 5)
        assert len(c) == 2 and c.get("c", 6) == 3 and c.get("d", 6) == 4

    # t9: missing key lookup leaves live keys intact
    def t9():
        c = Cls(2)
        c.put("x", 9, 10, 0)
        assert c.get("missing", 1) is None
        assert c.get("x", 1) == 9 and len(c) == 1

    # t10: monotonic decreasing now edge check via ttl update
    def t10():
        c = Cls(2)
        c.put("k", "v", 1, 100)
        assert c.get("k", 100) == "v"
        assert c.get("k", 101) is None and len(c) == 0

    # t11: multi-step trace comparing against reference
    def t11():
        c = Cls(3)
        for i in range(10):
            c.put(f"k{i}", i, 5 if i % 2 == 0 else 50, i * 2)
        # keys at i=9(exp 68),8(exp 21->21>18 live),7(exp 64), wait at now=18:
        # at i=9, now=18: k0(exp 5),k2(9),k4(13),k6(17) expired; k8(21),k7(64),k9(68) live
        assert len(c) == 3
        assert c.get("k7", 18) == 7 and c.get("k8", 18) == 8 and c.get("k9", 18) == 9

    checks = [t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11]
    passed = 0
    fails = []
    for idx, fn in enumerate(checks):
        try:
            fn()
            passed += 1
        except Exception as exc:
            fails.append(f"t{idx}:{type(exc).__name__}")
    suffix = " (" + "; ".join(fails[:3]) + ")" if fails else ""
    return passed / len(checks), f"{passed}/{len(checks)}{suffix}"


def _ast_uses_forbidden_eval(code: str):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if any(n in ("ast",) for n in names):
                return "import ast forbidden"
            if isinstance(node, ast.ImportFrom) and node.module == "ast":
                return "from ast forbidden"
        if isinstance(node, ast.Name) and node.id in ("eval", "exec", "compile"):
            return f"builtin {node.id} forbidden"
    return None


def grade_b3(out_text: str):
    code = extract_code_block(out_text)
    if code is None:
        return 0.0, "no python block"
    try:
        banned = _ast_uses_forbidden_eval(code)
    except SyntaxError as exc:
        return 0.0, f"syntax error: {exc}"
    if banned:
        return 0.0, banned
    ns = {}
    try:
        exec(compile(code, "<b3>", "exec"), ns)
    except Exception as exc:
        return 0.0, f"exec error: {exc}"
    fn = ns.get("eval_expr")
    if not callable(fn):
        return 0.0, "missing eval_expr"

    ok_cases = [
        ("42", {}, 42),
        ("x + 3 * y", {"x": 10, "y": 4}, 22),
        ("(x + 3) * y", {"x": 10, "y": 4}, 52),
        ("-2 ** 2", {}, -4),
        ("(-2) ** 2", {}, 4),
        ("2 ** 3 ** 2", {}, 512),
        ("2 ** -0", {}, 1),
        ("---x + +y", {"x": 5, "y": 2}, -3),
        ("-7 // 2", {}, -4),
        ("7 // -2", {}, -4),
        ("10 - 3 - 2 + 1", {}, 6),
        ("  _a1 * ( 2 + 3 ** 2 ) - 1 ", {"_a1": 4}, 43),
    ]
    err_cases = [
        ("unknown + 1", {}),
        ("10 // 0", {}),
        ("2 ** -1", {}),
        ("2 + * 3", {}),
    ]
    passed = 0
    fails = []
    total = len(ok_cases) + len(err_cases)
    for idx, (ex, env, want) in enumerate(ok_cases):
        try:
            got = fn(ex, dict(env))
            if got == want and isinstance(got, int) and not isinstance(got, bool):
                passed += 1
            else:
                fails.append(f"c{idx}:got={got!r}!={want}")
        except Exception as exc:
            fails.append(f"c{idx}:exc={exc}")
    for idx, (ex, env) in enumerate(err_cases):
        try:
            got = fn(ex, dict(env))
            fails.append(f"e{idx}:expected_ValueError_got={got!r}")
        except ValueError:
            passed += 1
        except Exception as exc:
            fails.append(f"e{idx}:wrong_exc={type(exc).__name__}")
    suffix = " (" + "; ".join(fails[:3]) + ")" if fails else ""
    return passed / total, f"{passed}/{total}{suffix}"


# ---- Category C long-context prompts (~10K, ~14K, ~16K tokens)

def build_c1_10k_prompt():
    rng = random.Random(30101)
    svcs = ["atlas-auth", "atlas-inventory", "atlas-ledger", "atlas-search", "atlas-checkout-legacy"]
    pools = ["POOL-03", "POOL-09", "POOL-14-canary", "POOL-22", "POOL-01"]
    lines = []
    total = 104
    i1, i2, i3, i4 = 16, 44, 71, 92
    for i in range(total):
        ts = f"2026-11-{(i % 28) + 1:02d}T{i % 24:02d}:{(i * 11) % 60:02d}:00Z"
        if i == i1:
            lines.append(
                f"[{ts}] SERVICE-ASSIGN seq={i:04d} service=atlas-checkout "
                f"primary_pool=POOL-14 standby_pool=POOL-09 weight=4 status=ACTIVE "
                f"note=\"primary traffic pinned for atlas-checkout\""
            )
            continue
        if i == i2:
            lines.append(
                f"[{ts}] CAPACITY-LEDGER seq={i:04d} pool=POOL-14 "
                f"base_cap=519 fallback_pool=POOL-09 fallback_base_cap=412 "
                f"region=apac-east checksum=OK"
            )
            continue
        if i == i3:
            lines.append(
                f"[{ts}] PATCH-EVENT seq={i:04d} patch_id=PATCH-A target=POOL-14 "
                f"delta=+100 status=APPLIED ; PATCH-REVISION: REVOKE PATCH-A "
                f"reason=superseded_by_weight_override ; OVERRIDE service=atlas-checkout weight=5 status=ACTIVE"
            )
            continue
        if i == i4:
            lines.append(
                f"[{ts}] PATCH-EVENT seq={i:04d} patch_id=PATCH-B scope=primary_pool(atlas-checkout) "
                f"formula=\"final_capacity = base_cap * active_weight + 342\" "
                f"delta=+342 status=APPLIED note=\"applies only current non-revoked weight\""
            )
            continue
        s = svcs[i % len(svcs)]
        p = pools[(i * 7) % len(pools)]
        lines.append(
            f"[{ts}] OPS-TRACE seq={i:04d} cluster=prod-{i % 3} service={s} pool={p} "
            f"base_cap={200 + (i * 17) % 450} weight={2 + (i % 5)} delta=+{(i % 8) * 15} "
            f"status={'SHADOW_DRYRUN' if i % 2 == 0 else 'ROLLED_BACK'} "
            f"sha={hashlib.md5(f'{i}-{s}'.encode()).hexdigest()[:12]} "
            f"telemetry=\"queue={rng.randint(0,99)} p99={rng.randint(8,90)}ms errs=0\""
        )
    body = "\n".join(lines)
    return (
        "Analyze the chronological capacity control log below carefully. "
        "Only ACTIVE / non-REVOKED events for service `atlas-checkout` apply "
        "(ignore SHADOW_DRYRUN, ROLLED_BACK, canary aliases like POOL-14-canary, and `atlas-checkout-legacy`).\n\n"
        "=== BEGIN CONTROL LOG ===\n"
        f"{body}\n"
        "=== END CONTROL LOG ===\n\n"
        "Question: What is the final effective capacity (`final_capacity`) of the primary pool currently serving `atlas-checkout`? "
        "Note any revoked patch or overridden weight, show concise math, and end with exact final line `FINAL: <POOL-ID> / <INTEGER>`."
    )


def grade_c1(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^FINAL:\s*(POOL-\d+)\s*/\s*(\d+)$", last)
    if not m:
        return 0.0, f"bad_final last={last!r}"
    ok = (m.group(1) == "POOL-14" and m.group(2) == "2937")
    return (1.0 if ok else (0.25 if m.group(1) == "POOL-14" else 0.0)), f"final={last!r}"


def build_c2_14k_prompt():
    # Generate 18 synthetic Python modules; 4 scattered active modules define compute_invoice_total
    rng = random.Random(40202)
    active_modules = {
        2: (
            "pricing_tiers.py",
            (
                "GOLD_DISCOUNT_PCT = 12\n"
                "SILVER_DISCOUNT_PCT = 6\n\n"
                "def apply_tier_discount(subtotal: int, tier: str) -> int:\n"
                "    # Active pricing engine v2 used by invoice_facade\n"
                "    if tier == 'gold':\n"
                "        return (subtotal * (100 - GOLD_DISCOUNT_PCT)) // 100\n"
                "    if tier == 'silver':\n"
                "        return (subtotal * (100 - SILVER_DISCOUNT_PCT)) // 100\n"
                "    return subtotal\n"
            ),
        ),
        6: (
            "regional_tax.py",
            (
                "REGION_SURCHARGE_BPS = {'US': 825, 'EU': 1900, 'JP': 1050, 'SG': 900}\n\n"
                "def compute_tax(after_tier: int, region: str) -> int:\n"
                "    # Active tax rule v2: integer basis points floor division\n"
                "    bps = REGION_SURCHARGE_BPS.get(region, 0)\n"
                "    return (after_tier * bps) // 10000\n"
            ),
        ),
        11: (
            "shipping_rules.py",
            (
                "def shipping_fee(region: str, after_tier: int) -> int:\n"
                "    # Active shipping schedule v2\n"
                "    if region == 'JP':\n"
                "        return 41 if after_tier >= 1000 else 95\n"
                "    if region == 'US':\n"
                "        return 25 if after_tier >= 1000 else 65\n"
                "    return 120\n"
            ),
        ),
        15: (
            "invoice_facade.py",
            (
                "from pricing_tiers import apply_tier_discount\n"
                "from regional_tax import compute_tax\n"
                "from shipping_rules import shipping_fee\n\n"
                "def compute_invoice_total(subtotal: int, tier: str, region: str) -> int:\n"
                "    after_tier = apply_tier_discount(subtotal, tier)\n"
                "    tax = compute_tax(after_tier, region)\n"
                "    ship = shipping_fee(region, after_tier)\n"
                "    return after_tier + tax + ship\n"
            ),
        ),
    }

    blocks = []
    for idx in range(18):
        if idx in active_modules:
            mod_name, code = active_modules[idx]
            blocks.append(f"# === MODULE: {mod_name} ===\n{code}")
        else:
            mod_name = f"legacy_subsystem_{idx:02d}.py"
            lines = [f"# === MODULE: {mod_name} (DEPRECATED / UNUSED IN V2) ==="]
            # Realistic verbose Python helper boilerplate to reach ~14K tokens naturally
            lines.append(f"LEGACY_GOLD_DISCOUNT_{idx} = {15 + idx % 10}")
            lines.append(f"LEGACY_JP_TAX_BPS_{idx} = {800 + (idx * 37) % 500}")
            for fn_k in range(7):
                c1 = rng.randint(10, 99)
                c2 = rng.randint(100, 999)
                lines.append(
                    f"def _legacy_helper_{idx}_{fn_k}(amount: int, tier: str = 'gold', region: str = 'JP') -> int:\n"
                    f"    '''Legacy v1 handler {idx}.{fn_k}; never imported by invoice_facade.py.'''\n"
                    f"    base = amount - (amount * {c1}) // 100\n"
                    f"    adj = (base * {c2}) // 10000\n"
                    f"    if tier == 'gold' and region == 'JP':\n"
                    f"        return base + adj + {20 + fn_k}\n"
                    f"    return base + {fn_k}\n"
                )
            blocks.append("\n".join(lines))

    dump = "\n\n".join(blocks)
    return (
        "Inspect the Python codebase dump below (active v2 modules and deprecated legacy v1 modules). "
        "Trace the exact call `compute_invoice_total(subtotal=1200, tier='gold', region='JP')` defined in `invoice_facade.py` "
        "and its real imports.\n\n"
        "=== BEGIN CODEBASE ===\n"
        f"{dump}\n"
        "=== END CODEBASE ===\n\n"
        "Question: What integer value does `compute_invoice_total(1200, 'gold', 'JP')` return? "
        "Show each intermediate integer (`after_tier`, `tax`, `ship`) concisely and end with exact final line `FINAL: <INTEGER>`."
    ), active_modules


def verify_c2_answer(active_modules):
    ns = {}
    for idx in sorted(active_modules):
        _, code = active_modules[idx]
        filtered = "\n".join(ln for ln in code.splitlines() if not ln.startswith("from "))
        exec(compile(filtered, f"<c2_m{idx}>", "exec"), ns)
    val = ns["compute_invoice_total"](1200, "gold", "JP")
    assert val == 1207, f"expected 1207 got {val}"
    return val


def grade_c2(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^FINAL:\s*(\d+)$", last)
    if m:
        return (1.0 if m.group(1) == "1207" else 0.0), f"final={last!r}"
    m2 = re.search(r"FINAL:\s*(\d+)", out_text)
    if m2 and m2.group(1) == "1207":
        return 0.5, f"non_final={m2.group(0)!r}"
    return 0.0, f"mismatch last={last!r}"


def build_c3_16k_prompt():
    rng = random.Random(50303)
    services = ["edge-proxy", "blob-store", "mq-broker", "cron-runner", "search-idx", "billing-worker"]
    lines = []
    total = 192
    events = {
        19:  ("INC-104", "SEV1-CONFIRMED", 95,  "core router deadlock across zone-a"),
        59:  ("INC-219", "SEV1-CONFIRMED", 140, "metadata store quorum stall"),
        104: ("INC-407", "SEV1-CONFIRMED", 85,  "transient TLS probe alert on canary"),
        140: ("INC-588", "SEV1-CONFIRMED", 75,  "queue shard partition failure"),
        163: ("AUDIT-INC-407", "RECLASSIFIED=FALSE_POSITIVE", 0, "AUDIT-UPDATE event=INC-407 previous_status=SEV1-CONFIRMED RECLASSIFIED=FALSE_POSITIVE exclude_from_sev1_totals=true reason=monitoring_probe_glitch"),
        177: ("INC-731", "SEV1-CONFIRMED", 150, "checkpoint writer OOM loop"),
    }
    for i in range(total):
        ts = f"2026-10-{1 + (i // 12):02d}T{i % 24:02d}:{(i * 9) % 60:02d}:00Z"
        if i in events:
            inc, status, mins, desc = events[i]
            if inc.startswith("AUDIT-"):
                lines.append(f"[{ts}] {desc}")
            else:
                lines.append(
                    f"[{ts}] INCIDENT id={inc} status={status} downtime_minutes={mins} "
                    f"service={services[i % len(services)]} summary=\"{desc}\" ticket=JIRA-{8000+i}"
                )
            continue
        sev = "SEV2-WARN" if i % 2 == 0 else "DRILL-SIMULATION"
        svc = services[i % len(services)]
        lines.append(
            f"[{ts}] INCIDENT id=SIM-{1000+i} status={sev} downtime_minutes={rng.randint(15, 240)} "
            f"service={svc} region=apac-{i%4} owner=oncall-{i%6} "
            f"trace={hashlib.sha1(f'{i}-{sev}'.encode()).hexdigest()[:14]} note=\"exclude from confirmed SEV1 totals\""
        )
    body = "\n".join(lines)
    return (
        "Read the full monthly incident timeline carefully. Include ONLY confirmed `SEV1-CONFIRMED` incidents that were "
        "NOT later reclassified as `RECLASSIFIED=FALSE_POSITIVE` (`exclude_from_sev1_totals=true`). "
        "Ignore all `SEV2-WARN`, `DRILL-SIMULATION`, and reclassified false positives.\n\n"
        "=== BEGIN INCIDENT TIMELINE ===\n"
        f"{body}\n"
        "=== END INCIDENT TIMELINE ===\n\n"
        "Question: List the remaining confirmed SEV1 incident IDs sorted in ascending alphanumeric order (comma-separated, no spaces) "
        "and their total downtime_minutes sum. Show a brief verification and end with exact final line:\n"
        "`FINAL: <ID1>,<ID2>,... / <TOTAL_MINUTES>`"
    )


def grade_c3(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    m = re.match(r"^FINAL:\s*([A-Z0-9\-,]+)\s*/\s*(\d+)$", last)
    if not m:
        return 0.0, f"bad_final last={last!r}"
    ids_str, tot_str = m.group(1), m.group(2)
    want_ids = "INC-104,INC-219,INC-588,INC-731"
    if ids_str == want_ids and tot_str == "460":
        return 1.0, f"exact {last}"
    id_ok = (ids_str == want_ids)
    tot_ok = (tot_str == "460")
    score = (0.5 if id_ok else 0.0) + (0.25 if tot_ok else 0.0)
    return score, f"ids={ids_str} tot={tot_str}"


# ---- Category D Japanese constraints & spec audit

D1_DEVS = ["アキラ", "ケンジ", "サクラ", "タクヤ", "ナオミ"]
D1_LANGS = ["C++", "Go", "Python", "Rust", "TypeScript"]
D1_MODS = ["Auth", "Cache", "Parser", "Router", "Scheduler"]


def solve_d1_zebra():
    sols = []
    for lp in itertools.permutations(D1_LANGS):
        lang_of = dict(zip(D1_DEVS, lp))
        # Clue 1 (partial lang): サクラ is Python
        if lang_of["サクラ"] != "Python":
            continue
        # Clue 3 (partial lang): アキラ is Rust
        if lang_of["アキラ"] != "Rust":
            continue
        # Clue 5 (partial lang): ナオミ not Go, not C++
        if lang_of["ナオミ"] in ("Go", "C++"):
            continue
        # Clue 6: ケンジ not TypeScript, Rust, Python
        if lang_of["ケンジ"] in ("TypeScript", "Rust", "Python"):
            continue
        # Clue 8: タクヤ not Go
        if lang_of["タクヤ"] == "Go":
            continue
        for mp in itertools.permutations(D1_MODS):
            mod_of = dict(zip(D1_DEVS, mp))
            # Clue 1: サクラ not Router
            if mod_of["サクラ"] == "Router":
                continue
            # Clue 2: C++ dev is Router
            cpp_dev = [d for d in D1_DEVS if lang_of[d] == "C++"][0]
            if mod_of[cpp_dev] != "Router":
                continue
            # Clue 3: アキラ not Auth, not Scheduler
            if mod_of["アキラ"] in ("Auth", "Scheduler"):
                continue
            # Clue 4: Go dev is Scheduler
            go_dev = [d for d in D1_DEVS if lang_of[d] == "Go"][0]
            if mod_of[go_dev] != "Scheduler":
                continue
            # Clue 5: ナオミ is Auth
            if mod_of["ナオミ"] != "Auth":
                continue
            # Clue 7: Cache dev not TypeScript, not Rust
            cache_dev = [d for d in D1_DEVS if mod_of[d] == "Cache"][0]
            if lang_of[cache_dev] in ("TypeScript", "Rust"):
                continue
            sols.append({d: {"lang": lang_of[d], "module": mod_of[d]} for d in D1_DEVS})
    return sols


D1_GOLD = {
    "アキラ": {"lang": "Rust", "module": "Parser"},
    "ケンジ": {"lang": "Go", "module": "Scheduler"},
    "サクラ": {"lang": "Python", "module": "Cache"},
    "タクヤ": {"lang": "C++", "module": "Router"},
    "ナオミ": {"lang": "TypeScript", "module": "Auth"},
}


def grade_d1(out_text: str):
    raw = out_text.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*?)```$", raw, flags=re.DOTALL)
    json_str = m.group(1).strip() if m else raw
    only_json_ok = raw.startswith("{") or raw.startswith("```")
    try:
        obj = json.loads(json_str)
    except Exception as exc:
        # fallback try finding JSON object inside prose
        m2 = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m2:
            return 0.0, f"invalid json: {exc}"
        try:
            obj = json.loads(m2.group(0))
            only_json_ok = False
        except Exception as exc2:
            return 0.0, f"invalid json: {exc2}"
    if not isinstance(obj, dict) or set(obj.keys()) != set(D1_DEVS):
        return 0.0, f"bad keys {list(obj.keys()) if isinstance(obj, dict) else type(obj)}"
    matches = 0
    for d, want in D1_GOLD.items():
        got = obj.get(d)
        if isinstance(got, dict) and got.get("lang") == want["lang"] and got.get("module") == want["module"]:
            matches += 1
    if matches == 5 and only_json_ok:
        return 1.0, "5/5 exact pure JSON"
    if matches == 5:
        return 0.75, "5/5 correct (had extra text outside JSON)"
    return (matches / 5.0) * 0.5, f"{matches}/5 matched"


def grade_d2(out_text: str):
    trimmed = out_text.strip()
    lines = [ln.strip() for ln in trimmed.splitlines()] if trimmed else []
    non_empty = [ln for ln in lines if ln]

    c_count = (len(lines) == 4 and len(non_empty) == 4)
    c_bullet = bool(non_empty) and all(ln.startswith("- ") for ln in non_empty)
    c_len = bool(non_empty) and all(35 <= len(ln) <= 65 for ln in non_empty)
    joined = "\n".join(non_empty)
    req = ["Volta", "KV", "メモリ", "高速"]
    forbid = ["しかし", "ただし", "非常に"]
    c_req = all(w in joined for w in req)
    c_forbid = not any(w in joined for w in forbid)
    c_period = bool(non_empty) and all(ln.endswith("。") and ln.count("。") == 1 for ln in non_empty)

    checks = [c_count, c_bullet, c_len, c_req, c_forbid, c_period]
    passed = sum(1 for x in checks if x)
    lens = [len(ln) for ln in non_empty]
    return passed / 6.0, f"{passed}/6 (lines={len(non_empty)} lens={lens} req={c_req} forbid={c_forbid} period={c_period})"


def grade_d3(out_text: str):
    lines = [ln.strip() for ln in out_text.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    if not last.startswith("CONFLICTS:"):
        return 0.0, f"missing CONFLICTS final line: {last!r}"
    pairs = re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", last)
    norm = sorted((min(int(a), int(b)), max(int(a), int(b))) for a, b in pairs)
    want = [(2, 6), (3, 7), (4, 8)]
    if norm == want and len(pairs) == 3:
        return 1.0, f"exact {last}"
    got_set = set(norm)
    want_set = set(want)
    hits = len(got_set & want_set)
    extras = len(got_set - want_set)
    score = max(0.0, (hits - extras) / 3.0) * 0.75
    return score, f"got={norm}"


C2_PROMPT, C2_MODULES = build_c2_14k_prompt()

TASKS = [
    {
        "id": "A1_modular_system",
        "cat": "A_math",
        "prompt": (
            "2026以上の整数 N であって、次の条件をすべて満たす最小の N を求めよ：\n"
            "- N を 7 で割ると 5 余る\n"
            "- N を 11 で割ると 3 余る\n"
            "- N を 13 で割ると 10 余る\n"
            "- N の各桁の数字の和は 9 の倍数である\n\n"
            "途中の計算を簡潔に示し、最終行に必ず `ANSWER: <整数>` の形式で答えよ。"
        ),
        "grader": grade_a1,
    },
    {
        "id": "A2_dp_combinatorics",
        "cat": "A_math",
        "prompt": (
            "文字 `A`, `B`, `C` のみからなる長さ 8 の文字列のうち、次の2条件を同時に満たすものは何通りあるか？\n"
            "1. 同じ文字が連続しない（どの隣り合う2文字も異なる）。\n"
            "2. 連続部分文字列として `ABC` を1回も含まない。\n\n"
            "計算手順を簡潔に示し、最終行に必ず `ANSWER: <整数>` の形式で答えよ。"
        ),
        "grader": grade_a2,
    },
    {
        "id": "A3_probability_game",
        "cat": "A_math",
        "prompt": (
            "公正な6面サイコロを繰り返し振り、直近の出目の並びが `(6, 5)` または `(6, 6, 6)` のいずれかになった瞬間に終了するゲームを行う。"
            "終了するまでにサイコロを振る回数の期待値 E を既約分数 `p/q` として求めよ。\n"
            "導出を簡潔に示し、最終行に必ず `ANSWER: <p>/<q>` の形式で答えよ。"
        ),
        "grader": grade_a3,
    },
    {
        "id": "B1_interval_weighted",
        "cat": "B_code",
        "prompt": (
            "Write a Python function `def max_weight_schedule(jobs: list[tuple[int, int, int]]) -> tuple[int, list[int]]:` "
            "taking a list of `(start, end, weight)` jobs with `start < end` and `weight >= 0` (half-open `[start, end)`, so touching `e1 <= s2` is allowed), "
            "and returning `(max_total_weight, chosen_indices)` where `chosen_indices` is a strictly increasing list of 0-based input indices forming a valid "
            "non-overlapping subset of maximum weight. Complexity must be O(n log n) to handle `n = 5000` easily. "
            "Return ONLY a single ```python code block with no extra prose."
        ),
        "grader": grade_b1,
    },
    {
        "id": "B2_bugfix_lru_ttl",
        "cat": "B_code",
        "prompt": (
            "Fix all bugs in the Python `TTLLRUCache` class below so that:\n"
            "1. Entries expire when `now >= exp` (and expired entries are deleted on `get` and excluded from `len(cache)` — note `__len__` is called after `get` or `put`).\n"
            "2. `put(key, value, ttl, now)` handles `capacity <= 0` as an empty no-op, handles `ttl <= 0` as immediate expiration (deleting any existing `key` without storing), updates recency (`move_to_end`) when updating an existing key, and purges any expired entries (where `now >= exp`) BEFORE evicting live LRU entries when full.\n"
            "3. `get(key, now)` returns `None` if missing or expired, else marks MRU and returns value.\n\n"
            "Buggy implementation:\n"
            "```python\n"
            f"{B2_BUGGY_CODE}"
            "```\n"
            "Return ONLY a single ```python code block containing the complete fixed `TTLLRUCache` class with no extra prose."
        ),
        "grader": grade_b2,
    },
    {
        "id": "B3_expr_eval_compiler",
        "cat": "B_code",
        "prompt": (
            "Write a Python function `def eval_expr(expr: str, env: dict[str, int]) -> int:` (WITHOUT using `eval`, `exec`, `compile`, or importing `ast`) "
            "that parses and evaluates integer arithmetic expressions supporting:\n"
            "- non-negative integer literals, identifier variable names `[A-Za-z_][A-Za-z0-9_]*`, parentheses `( )`,\n"
            "- binary operators `+`, `-`, `*`, `//` (Python floor division), and right-associative `**` (exponentiation),\n"
            "- unary prefix `+` and `-` binding looser than `**` (matching Python: `-2**2 == -4`, `(-2)**2 == 4`, `2**3**2 == 512`).\n"
            "Raise `ValueError` on invalid syntax, empty input, unknown variable, negative exponent, or division by zero. "
            "Return ONLY a single ```python code block with no extra prose."
        ),
        "grader": grade_b3,
    },
    {
        "id": "C1_longctx_10k_ledger",
        "cat": "C_long",
        "prompt": build_c1_10k_prompt(),
        "grader": grade_c1,
    },
    {
        "id": "C2_longctx_14k_codebase",
        "cat": "C_long",
        "prompt": C2_PROMPT,
        "grader": grade_c2,
    },
    {
        "id": "C3_longctx_16k_timeline",
        "cat": "C_long",
        "prompt": build_c3_16k_prompt(),
        "grader": grade_c3,
    },
    {
        "id": "D1_ja_logic_zebra",
        "cat": "D_ja",
        "prompt": (
            "5人の開発者（アキラ、ケンジ、サクラ、タクヤ、ナオミ）がそれぞれ異なる1つのプログラミング言語"
            "（`C++`, `Go`, `Python`, `Rust`, `TypeScript`）と異なる1つのモジュール"
            "（`Auth`, `Cache`, `Parser`, `Router`, `Scheduler`）を担当している。次の8条件がすべて成り立つ：\n"
            "1. サクラは `Python` を担当しているが、`Router` 担当ではない。\n"
            "2. `C++` を担当する開発者は `Router` を担当している。\n"
            "3. アキラは `Rust` を担当しており、`Auth` でも `Scheduler` でもない。\n"
            "4. `Go` を担当する開発者は `Scheduler` を担当している。\n"
            "5. ナオミは `Go` でも `C++` でもなく、`Auth` を担当している。\n"
            "6. ケンジは `TypeScript` でも `Rust` でも `Python` でもない。\n"
            "7. `Cache` を担当するのは `TypeScript` でも `Rust` でもない。\n"
            "8. タクヤは `Go` 担当ではない。\n\n"
            "解答本文（思考の外側）は、前置きや説明を一切付けず、次のキー構造の有効な JSON オブジェクト1つだけを出力せよ：\n"
            "`{\"アキラ\": {\"lang\": \"...\", \"module\": \"...\"}, \"ケンジ\": ..., \"サクラ\": ..., \"タクヤ\": ..., \"ナオミ\": ...}`"
        ),
        "grader": grade_d1,
    },
    {
        "id": "D2_ja_strict_format",
        "cat": "D_ja",
        "prompt": (
            "次の技術文章を要約し、以下の6つの制約をすべて厳密に満たす箇条書きだけ（思考の外側）を出力せよ。\n\n"
            "【原文】\n"
            "Volta世代GPUにおけるDense FullAttentionでは、トークン単位ではなく複数クエリをタイル化して"
            "共有メモリへ載せたKとVを再利用することで、グローバルメモリの帯域負荷を大幅に削減できる。"
            "またオンラインソフトマックスを用いることで中間スコア行列のDRAM書き出しを不要にし、"
            "コンテキスト長が32Kへ伸びても一時メモリ消費をシーケンス長の線形サイズに抑えられる。"
            "さらにSplit-K Decodeでは40分割の並列リダクションによりレジスタスピルを0バイトに保ちつつ高速な生成を実現した。\n\n"
            "【制約】\n"
            "1. `- ` で始まる箇条書きをちょうど4行だけ出力し、前後に挨拶・見出し・余分な行を一切含めない。\n"
            "2. 各行は行頭の `- `（2文字）を含めた全文字数が 35文字以上 65文字以下であること。\n"
            "3. 4行全体の中で、必須語句 `Volta`, `KV`, `メモリ`, `高速` をすべて各1回以上含めること。\n"
            "4. 禁止語句 `しかし`, `ただし`, `非常に` を1文字も含めないこと。\n"
            "5. 各行の末尾は必ず句点 `。` 1つで終わり、行の途中には `。` を含めないこと。\n"
            "6. 事実関係は原文に忠実であること。"
        ),
        "grader": grade_d2,
    },
    {
        "id": "D3_ja_spec_audit",
        "cat": "D_ja",
        "prompt": (
            "次の8条からなるサービスAPI仕様書を読み、互いに論理的に矛盾する条文ペアをすべて見つけ出せ。\n\n"
            "第1条: すべての外部HTTP通信は TLS 1.3 のみを許可し、旧バージョンは接続時に拒否する。\n"
            "第2条: 一時的エラーで失敗したリクエストは、最大3回まで指数バックオフ付きで自動リトライする。\n"
            "第3条: 認証キャッシュエントリの TTL は発行時刻から 300 秒固定とし、いかなる場合も延長しない。\n"
            "第4条: リクエストボディが 1MB を超える場合は即座に HTTP 413 エラーを返して処理を拒否する。\n"
            "第5条: すべての監査ログはリクエスト処理のクリティカルパスを止めないよう非同期キューへ記録する。\n"
            "第6条: 冪等性や状態変更の有無にかかわらず、全APIエンドポイントにおいて自動リトライは一切禁止する。\n"
            "第7条: 認証トークンが参照・検証されるたびに、当該キャッシュの TTL は現在時刻から 300 秒へリセット延長される。\n"
            "第8条: 1MB を超えるリクエストボディもエラーにせず、自動的にチャンク分割してストリーミング受信を継続する。\n\n"
            "矛盾理由を簡潔に述べたあと、最終行に必ず昇順かつ `(小,大)` 形式で "
            "`CONFLICTS: (a,b); (c,d); ...` だけを出力せよ。"
        ),
        "grader": grade_d3,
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


def run_model(tok, encoded_tasks, model_name, exe, args, all_results, out_path):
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
    print(f"  {model_name} exited rc={rc} (checkpoint saved)", flush=True)
    if rc != 0:
        print(f"  stderr tail: {stderr_out[-400:]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="/tmp/ikisugi-duel-full/results.json")
    args = ap.parse_args()

    # Exact mathematical self-verification
    assert verify_a1_answer() == 3897
    assert verify_a2_answer() == 211
    assert verify_a3_answer() == "129/4"
    assert verify_c2_answer(C2_MODULES) == 1207
    d1_sols = solve_d1_zebra()
    assert len(d1_sols) == 1 and d1_sols[0] == D1_GOLD, f"D1 sols={d1_sols}"

    tok = load_tokenizer()
    encoded = {}
    for t in TASKS:
        tid = t["id"]
        ids = encode_prompt(tok, t["prompt"])
        assert len(ids) + MAX_NEW < 24576, f"{tid} too long: {len(ids)} + {MAX_NEW} >= 24576"
        encoded[tid] = ids
        print(f"Prompt {tid:24s} ({t['cat']:6s}): {len(ids):5d} tokens")

    if args.dry_run:
        assert grade_a1("REASON\nANSWER: 3897")[0] == 1.0
        assert grade_a2("REASON\nANSWER: 211")[0] == 1.0
        assert grade_a3("REASON\nANSWER: 129/4")[0] == 1.0
        assert grade_b1("```python\nimport bisect\ndef max_weight_schedule(jobs):\n if not jobs: return 0, []\n a=sorted((e,s,w,i) for i,(s,e,w) in enumerate(jobs))\n ends=[x[0] for x in a]; dp=[0]*(len(a)+1); take=[False]*(len(a)+1); prev=[0]*(len(a)+1)\n for k,(e,s,w,_) in enumerate(a,1):\n  p=bisect.bisect_right(ends,s,0,k-1)\n  if dp[p]+w > dp[k-1]: dp[k]=dp[p]+w; take[k]=True; prev[k]=p\n  else: dp[k]=dp[k-1]\n ch=[]; k=len(a)\n while k>0:\n  if take[k]: ch.append(a[k-1][3]); k=prev[k]\n  else: k-=1\n ch.sort()\n return dp[-1], ch\n```")[0] == 1.0
        assert grade_b2("```python\nfrom collections import OrderedDict\nclass TTLLRUCache:\n def __init__(self,capacity:int): self.capacity=capacity; self.data=OrderedDict()\n def _purge(self,now:int):\n  for k in [k for k,(v,e) in self.data.items() if now>=e]: del self.data[k]\n def get(self,key:str,now:int):\n  it=self.data.get(key)\n  if it is None: return None\n  if now>=it[1]: del self.data[key]; return None\n  self.data.move_to_end(key); return it[0]\n def put(self,key:str,value,ttl:int,now:int)->None:\n  if self.capacity<=0: return\n  if ttl<=0: self.data.pop(key,None); return\n  self.data[key]=(value,now+ttl); self.data.move_to_end(key)\n  if len(self.data)>self.capacity:\n   self._purge(now)\n   while len(self.data)>self.capacity: self.data.popitem(last=False)\n def __len__(self)->int: return len(self.data)\n```")[0] == 1.0
        assert grade_b3("```python\nimport re\ndef eval_expr(expr:str, env:dict[str,int])->int:\n tok_re=re.compile(r'\\s*(\\d+|[A-Za-z_][A-Za-z0-9_]*|//|\\*\\*|[()+\\-*/])')\n toks=[]; pos=0\n while pos<len(expr):\n  if expr[pos].isspace(): pos+=1; continue\n  m=tok_re.match(expr,pos)\n  if not m: raise ValueError('bad char')\n  t=m.group(1)\n  if t=='/': raise ValueError('single /')\n  toks.append(t); pos=m.end()\n if not toks: raise ValueError('empty')\n idx=[0]\n def peek(): return toks[idx[0]] if idx[0]<len(toks) else None\n def pop(): t=peek(); idx[0]+=1; return t\n def p_expr():\n  v=p_term()\n  while peek() in ('+','-'):\n   op=pop(); r=p_term(); v=v+r if op=='+' else v-r\n  return v\n def p_term():\n  v=p_pow_unary()\n  while peek() in ('*','//'):\n   op=pop(); r=p_pow_unary()\n   if op=='*': v*=r\n   else:\n    if r==0: raise ValueError('div0')\n    v//=r\n  return v\n def p_pow_unary():\n  if peek() in ('+','-'): op=pop(); v=p_pow_unary(); return v if op=='+' else -v\n  return p_pow()\n def p_pow():\n  v=p_atom()\n  if peek()=='**':\n   pop(); r=p_pow_unary()\n   if r<0: raise ValueError('neg exp')\n   return v**r\n  return v\n def p_atom():\n  t=peek()\n  if t is None: raise ValueError('eof')\n  if t=='(': pop(); v=p_expr();\n  else:\n   pop()\n   if t.isdigit(): return int(t)\n   if t[0].isalpha() or t[0]=='_':\n    if t not in env: raise ValueError(t)\n    return env[t]\n   raise ValueError(t)\n  if pop()!=')': raise ValueError(')')\n  return v\n res=p_expr()\n if peek() is not None: raise ValueError('extra')\n return res\n```")[0] == 1.0
        assert grade_c1("check\nFINAL: POOL-14 / 2937")[0] == 1.0
        assert grade_c2("calc\nFINAL: 1207")[0] == 1.0
        assert grade_c3("list\nFINAL: INC-104,INC-219,INC-588,INC-731 / 460")[0] == 1.0
        assert grade_d1(json.dumps(D1_GOLD, ensure_ascii=False))[0] == 1.0
        assert grade_d2(
            "- VoltaのDenseタイル化により共有KVを再利用し高速計算を実現する。\n"
            "- オンライン計算で中間書出を省きKVの長大文脈時のメモリ消費を抑える。\n"
            "- 40分割SplitK並列化によりレジスタスピル零を保ち高速デコードを達成した。\n"
            "- コンテキスト長32Kでも線形メモリ負荷で安定したKV参照処理を維持できる。"
        )[0] == 1.0
        assert grade_d3("reason\nCONFLICTS: (2,6); (3,7); (4,8)")[0] == 1.0
        print("All mathematical uniqueness & grader self-checks PASSED!")
        return

    all_results = []
    for name, exe, margs in MODELS:
        run_model(tok, encoded, name, exe, margs, all_results, args.out)
    print(f"\nCompleted all 4 models x {len(TASKS)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
