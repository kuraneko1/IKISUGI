#!/usr/bin/env python3
import argparse, json, os, subprocess, sys, time
import numpy as np

def log_softmax_np(x):
    m = np.max(x)
    e = np.exp(x - m)
    return (x - m) - np.log(np.sum(e))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--prompts", default="/tmp/dev20_prompts.json")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-dir", default="")
    ap.add_argument("extra_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    extra = args.extra_args[1:] if (args.extra_args and args.extra_args[0] == "--") else args.extra_args

    os.makedirs(args.out_dir, exist_ok=True)
    prompts = json.load(open(args.prompts))
    cmd = [args.bin, "--serve", "--ctx", "4096"] + extra
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, env=env, bufsize=1)
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine exited before READY")
        if line.startswith("READY"):
            break

    results = []
    for p in prompts:
        pid = p["id"]
        out_bin = os.path.join(args.out_dir, f"p{pid:02d}.f32")
        csv = ",".join(str(x) for x in p["ids"])
        proc.stdin.write(f"LOGITS {out_bin} {csv}\n")
        proc.stdin.flush()
        while True:
            resp = proc.stdout.readline()
            if not resp:
                raise RuntimeError(f"Engine EOF at prompt {pid}")
            resp = resp.strip()
            if resp.startswith("LOGITS_OK"):
                break
            if resp.startswith("ERR"):
                raise RuntimeError(f"LOGITS failed for {pid}: {resp}")
        top1 = int(resp.split()[-1])
        logits = np.fromfile(out_bin, dtype=np.float32)
        lsm = log_softmax_np(logits.astype(np.float64))
        nt = p["next_token"]
        nll = float(-lsm[nt]) if 0 <= nt < len(lsm) else float("nan")
        rec = {"id": pid, "domain": p["domain"], "len": p["len"], "next_token": nt, "top1": top1, "nll": nll}
        if args.ref_dir:
            ref_bin = os.path.join(args.ref_dir, f"p{pid:02d}.f32")
            ref_logits = np.fromfile(ref_bin, dtype=np.float32)
            ref_lsm = log_softmax_np(ref_logits.astype(np.float64))
            ref_p = np.exp(ref_lsm)
            kl = float(np.sum(ref_p * (ref_lsm - lsm)))
            ref_top1 = int(np.argmax(ref_logits))
            rec["kl"] = kl
            rec["top1_agree"] = int(top1 == ref_top1)
            rec["ref_top1"] = ref_top1
            os.remove(out_bin)
        results.append(rec)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait()
    elapsed = time.time() - t0
    summary = {
        "name": args.name,
        "elapsed_s": round(elapsed, 2),
        "n": len(results),
        "mean_nll": float(np.mean([r["nll"] for r in results])),
        "items": results,
    }
    if args.ref_dir:
        kls = [r["kl"] for r in results]
        summary["mean_kl"] = float(np.mean(kls))
        summary["median_kl"] = float(np.median(kls))
        summary["max_kl"] = float(np.max(kls))
        summary["top1_agree_pct"] = float(100.0 * np.mean([r["top1_agree"] for r in results]))
        by_dom = {}
        for d in sorted(set(r["domain"] for r in results)):
            sub = [r for r in results if r["domain"] == d]
            by_dom[d] = {
                "mean_kl": float(np.mean([r["kl"] for r in sub])),
                "top1_agree_pct": float(100.0 * np.mean([r["top1_agree"] for r in sub])),
                "mean_nll": float(np.mean([r["nll"] for r in sub])),
            }
        summary["by_domain"] = by_dom
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2))

if __name__ == "__main__":
    main()
