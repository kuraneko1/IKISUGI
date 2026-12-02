#!/usr/bin/env python3
import json, re, sys

def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(cs, bs))

u2b = bytes_to_unicode()
tok_data = json.load(open("/mnt/data2/qsa27b/models/Qwen3.8-27B-QSA/tokenizer.json"))
id_to_piece = {}
special_ids = set()
for piece, tid in tok_data["model"]["vocab"].items():
    id_to_piece[tid] = piece
for item in tok_data.get("added_tokens", []):
    id_to_piece[item["id"]] = item["content"]
    special_ids.add(item["id"])

def decode_ids(ids):
    out_bytes = bytearray()
    parts = []
    for tid in ids:
        piece = id_to_piece.get(tid, f"<unk:{tid}>")
        if tid in special_ids:
            if out_bytes:
                parts.append(out_bytes.decode("utf-8", errors="replace"))
                out_bytes.clear()
            parts.append(piece)
        else:
            for ch in piece:
                o = ord(ch)
                if o in u2b:
                    out_bytes.append(u2b[o])
                else:
                    if out_bytes:
                        parts.append(out_bytes.decode("utf-8", errors="replace"))
                        out_bytes.clear()
                    parts.append(ch)
    if out_bytes:
        parts.append(out_bytes.decode("utf-8", errors="replace"))
    return "".join(parts)

meta = json.load(open("/tmp/niah_128k_meta.json"))
secret = meta["ans_str"]
text = open(sys.argv[1]).read()
m = re.findall(r"tokens:\s*(.*)", text)
if not m:
    print("NO_TOKENS_FOUND")
    sys.exit(1)
ids = [int(x) for x in m[-1].strip().split()]
dec = decode_ids(ids)
hit = secret in dec
print(json.dumps({"secret": secret, "hit": hit, "n_toks": len(ids), "ids": ids, "decoded": dec}, ensure_ascii=False))
