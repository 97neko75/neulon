"""Convert OpenAssistant ready trees into source-disjoint language075 JSONL.

Input is 2023-04-12_oasst_ready.trees.jsonl.gz from OpenAssistant/oasst1.
Select one ranked, alternating path per tree. No external model is used.
"""
import argparse
import gzip
import hashlib
import heapq
import json
from pathlib import Path


def priority(s):
    return int.from_bytes(hashlib.sha256(("neulon075\0" + s).encode()).digest()[:8], "big")


def path_from(root, lang):
    node = root
    messages = []
    total = 0
    role = "prompter"
    while isinstance(node, dict) and len(messages) < 6:
        text = node.get("text")
        if (node.get("role") != role or node.get("lang") != lang or node.get("deleted") or
            node.get("review_result") is False or node.get("synthetic") or not isinstance(text, str) or
            not text.strip() or "\0" in text or len(text.encode("utf-8")) > 8192):
            break
        n = len(text.encode("utf-8"))
        if n > 1024 or total + n > 2400:
            break
        total += n
        messages.append({"role": "user" if role == "prompter" else "assistant", "content": text})
        role = "assistant" if role == "prompter" else "prompter"
        children = node.get("replies") or []
        children = [c for c in children if isinstance(c, dict) and c.get("role") == role and
                    c.get("lang") == lang and not c.get("deleted") and not c.get("synthetic") and
                    c.get("review_result") is not False]
        if not children:
            break
        node = min(children, key=lambda c: (c.get("rank") if isinstance(c.get("rank"), int) else 10**9,
                                             str(c.get("message_id", ""))))
    if len(messages) % 2:
        messages.pop()
    return messages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--zh", type=int, default=200)
    p.add_argument("--en", type=int, default=300)
    a = p.parse_args()
    if a.output.exists() or a.zh < 0 or a.en < 0 or not a.zh + a.en:
        p.error("Use a new output directory and positive sample limits")
    limits = {"zh": a.zh, "en": a.en}
    heaps = {k: [] for k in limits}
    with gzip.open(a.input, "rt", encoding="utf-8") as f:
        for line in f:
            tree = json.loads(line)
            root = tree.get("prompt") or {}
            lang = root.get("lang")
            ident = tree.get("message_tree_id")
            if lang not in limits or not limits[lang] or not isinstance(ident, str):
                continue
            msgs = path_from(root, lang)
            if len(msgs) < 2:
                continue
            key = priority(ident)
            entry = (-key, ident, msgs)
            if len(heaps[lang]) < limits[lang]:
                heapq.heappush(heaps[lang], entry)
            elif key < -heaps[lang][0][0]:
                heapq.heapreplace(heaps[lang], entry)
    a.output.mkdir(parents=True)
    counts = {k: 0 for k in ("train", "valid", "test")}
    handles = {(split, kind): (a.output / f"{split}-{kind}.jsonl").open("w", encoding="utf-8", newline="\n")
               for split in counts for kind in ("sft", "text")}
    try:
        for lang in sorted(heaps):
            for _, ident, msgs in sorted(heaps[lang], key=lambda x: x[1]):
                bucket = priority("split:" + ident) % 100
                split = "test" if bucket < 5 else "valid" if bucket < 10 else "train"
                common = {"source": "oasst1:" + ident, "license": "Apache-2.0"}
                sft = {**common, "messages": msgs}
                text = {**common, "text": "\n".join(m["content"] for m in msgs)}
                for kind, row in (("sft", sft), ("text", text)):
                    handles[split, kind].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts[split] += 1
    finally:
        for f in handles.values():
            f.close()
    print(json.dumps({"trees": counts, "selected": {k: len(v) for k, v in heaps.items()}}))


if __name__ == "__main__":
    main()
