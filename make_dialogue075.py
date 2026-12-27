"""Build multi-turn topic changes from the focused training conversations."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(line) for line in a.input.read_text(encoding="utf8").splitlines() if line.strip()]
    topics = {}
    for row in rows:
        source = row["source"]
        if source.startswith("core-topic-"):
            i = int(source.rsplit("-", 1)[1])
            topics.setdefault(i, []).append(row["messages"])
    if len(topics) != 39:
        p.error("Expected all 39 focused topics")
    rng = random.Random(97)
    combined = list(rows)
    for i in range(240):
        language = list(range(24)) if i % 3 else list(range(24, 39))
        selected = rng.sample(language, 3 if i % 5 == 0 else 2)
        messages = []
        for topic in selected:
            messages.extend(rng.choice(topics[topic]))
        combined.append({"source": f"core-dialogue-{i}", "license": "Apache-2.0",
                         "messages": messages})
    combined.sort(key=lambda r: hashlib.sha256(json.dumps(r, ensure_ascii=False, sort_keys=True).encode()).digest())
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output / "dialogue-mix.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"records": len(combined), "new_dialogues": 240}))


if __name__ == "__main__":
    main()
