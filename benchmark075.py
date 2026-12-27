"""Measure generated answers on a held-out JSONL set using a single model load."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import time
import unicodedata


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split()).strip(" \t\r\n。.!！?？")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--sft", action="store_true", help="Use the last assistant turn of an SFT row as the reference")
    p.add_argument("--details", type=Path)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=int, default=600)
    a = p.parse_args()
    rows = []
    for line in a.cases.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if a.sft:
                messages = row.get("messages")
                if not isinstance(messages, list) or len(messages) < 2 or messages[-1].get("role") != "assistant":
                    p.error("SFT cases must end with an assistant message")
                row = {"source": row.get("source"), "category": "sft",
                       "messages": messages[:-1], "expected": [messages[-1]["content"]]}
            if not isinstance(row.get("messages"), list) or not isinstance(row.get("expected"), list) or not row["expected"]:
                p.error("Each case needs messages and a nonempty expected array")
            if not all(isinstance(x, str) and norm(x) for x in row["expected"]):
                p.error("Expected answers must be nonempty strings")
            rows.append(row)
    if not rows:
        p.error("No cases")
    inp = "".join(json.dumps(r["messages"], ensure_ascii=False) + "\n" for r in rows)
    start = time.perf_counter()
    proc = subprocess.run([str(a.cli.resolve()), "chat075", str(a.model.resolve()), "-", "--temp", "0",
                           "--penalty", "1", "--max-tokens", str(a.max_tokens)],
                          input=inp, capture_output=True, text=True, encoding="utf-8", timeout=a.timeout)
    elapsed = time.perf_counter() - start
    if proc.returncode:
        raise SystemExit(proc.stderr or f"CLI exited {proc.returncode}")
    answers = [json.loads(line)["text"] for line in proc.stdout.splitlines() if line.strip()]
    if len(answers) != len(rows):
        raise SystemExit("Unexpected number of answers")
    counts = defaultdict(Counter)
    unique = Counter()
    details = []
    for row, answer in zip(rows, answers):
        key = row.get("category", "uncategorized")
        correct = norm(answer) in {norm(x) for x in row["expected"]}
        counts[key]["total"] += 1
        counts[key]["exact"] += int(correct)
        counts[key]["empty"] += int(not answer.strip())
        unique[norm(answer)] += 1
        details.append({"source": row.get("source"), "category": key, "answer": answer,
                        "expected": row["expected"], "exact": correct})
    report = {"samples": len(rows), "exact": sum(x["exact"] for x in details),
              "empty": sum(not x.strip() for x in answers), "distinct": len(unique),
              "most_frequent_answer_count": max(unique.values()),
              "seconds_including_load": round(elapsed, 3), "categories": dict(counts)}
    if a.details:
        with a.details.open("w", encoding="utf-8") as f:
            for row in details:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
