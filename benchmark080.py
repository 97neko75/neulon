"""Evaluate generated chat responses, with optional training-source leakage checks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
import unicodedata

from prepare080 import canonical, rows


def norm(s):
    return canonical(s).strip(" 。.!！?？")


def key(v):
    return hashlib.sha256(json.dumps(canonical(v), ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def char_f1(a, b):
    a, b = Counter(norm(a)), Counter(norm(b))
    if not a or not b:
        return float(not a and not b)
    overlap = sum((a & b).values())
    return 2 * overlap / (sum(a.values()) + sum(b.values()))


def repeat_fraction(s):
    s = norm(s)
    grams = [s[i:i+3] for i in range(max(0, len(s)-2))]
    return (len(grams) - len(set(grams))) / len(grams) if grams else 0.0


def messages_ok(ms):
    if not isinstance(ms, list) or not ms or len(ms) > 128:
        return False
    start = int(isinstance(ms[0], dict) and ms[0].get("role") == "system")
    if len(ms) <= start or (len(ms)-start) % 2 != 1:
        return False
    return all(isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"]
               and m.get("role") == ("system" if i < start else "user" if (i-start) % 2 == 0 else "assistant")
               for i, m in enumerate(ms))


def case(row, sft):
    if not isinstance(row, dict) or not isinstance(row.get("source"), str) or not row["source"]:
        raise ValueError("case requires a source")
    if sft:
        ms = row.get("messages")
        if not isinstance(ms, list) or not ms or ms[-1].get("role") != "assistant":
            raise ValueError("SFT case must end in assistant")
        ms, refs = ms[:-1], [ms[-1]["content"]]
    else:
        ms, refs = row.get("messages"), row.get("expected")
    if not messages_ok(ms) or not isinstance(refs, list) or not refs or not all(
        isinstance(r, str) and norm(r) for r in refs
    ):
        raise ValueError("invalid messages or expected answers")
    return ms, refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--sft", action="store_true")
    p.add_argument("--train-index", type=Path, help="Check source and prompt overlap with an SFT shard index")
    p.add_argument("--details", type=Path)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=int, default=600)
    a = p.parse_args()
    if not 1 <= a.max_tokens <= 512 or a.timeout < 1:
        p.error("invalid token limit or timeout")
    with tempfile.TemporaryDirectory(prefix="neulon-eval080-") as tmp:
        root = Path(tmp)
        db = sqlite3.connect(root / "cases.sqlite")
        db.execute("CREATE TABLE train_sources (id TEXT PRIMARY KEY) WITHOUT ROWID")
        db.execute("CREATE TABLE train_prompts (id TEXT PRIMARY KEY) WITHOUT ROWID")
        db.execute("CREATE TABLE answers (id TEXT PRIMARY KEY, n INTEGER NOT NULL) WITHOUT ROWID")
        db.execute("CREATE TABLE cases (n INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        try:
            if a.train_index:
                index = json.loads(a.train_index.read_text(encoding="utf-8"))
                if index.get("format") != "neulon-shards-080" or index.get("stage") != "sft":
                    raise ValueError("train-index must be an SFT shard index")
                for shard in index["shards"]:
                    name = shard["path"]
                    if Path(name).name != name or "/" in name or "\\" in name:
                        raise ValueError("invalid shard name")
                    for _, row in rows(a.train_index.parent / name):
                        ms = row.get("messages")
                        if ms is None:
                            ms = [{"role": "user", "content": row["question"]},
                                  {"role": "assistant", "content": row["text"]}]
                        db.execute("INSERT OR IGNORE INTO train_sources VALUES (?)", (row["source"],))
                        for i, m in enumerate(ms):
                            if m["role"] == "assistant":
                                db.execute("INSERT OR IGNORE INTO train_prompts VALUES (?)", (key(ms[:i]),))
            count = 0
            with (root / "input.jsonl").open("w", encoding="utf-8", newline="\n") as inp:
                for line, row in rows(a.cases):
                    ms, refs = case(row, a.sft)
                    if a.train_index and (db.execute("SELECT 1 FROM train_sources WHERE id=?", (row["source"],)).fetchone()
                                          or db.execute("SELECT 1 FROM train_prompts WHERE id=?", (key(ms),)).fetchone()):
                        raise ValueError(f"training overlap at case {line}")
                    entry = {"source": row["source"], "category": row.get("category", "sft" if a.sft else "other"),
                             "expected": refs}
                    if not isinstance(entry["category"], str):
                        raise ValueError("category must be a string")
                    db.execute("INSERT INTO cases VALUES (?,?)", (count, json.dumps(entry, ensure_ascii=False)))
                    inp.write(json.dumps(ms, ensure_ascii=False) + "\n")
                    count += 1
            if not count:
                raise ValueError("no cases")
            db.commit()
            start = time.perf_counter()
            with (root / "input.jsonl").open("rb") as inp, (root / "output.jsonl").open("wb") as out, \
                    (root / "stderr").open("wb") as err:
                proc = subprocess.run([str(a.cli.resolve()), "chat075", str(a.model.resolve()), "-",
                                       "--temp", "0", "--penalty", "1", "--max-tokens", str(a.max_tokens)],
                                      stdin=inp, stdout=out, stderr=err, timeout=a.timeout)
            elapsed = time.perf_counter() - start
            if proc.returncode:
                raise ValueError((root / "stderr").read_text(encoding="utf-8", errors="replace")[:4000])
            stats = defaultdict(lambda: {"total": 0, "exact": 0, "empty": 0, "char_f1_sum": 0., "repeat_sum": 0.})
            detail = a.details.open("w", encoding="utf-8") if a.details else None
            try:
                with (root / "output.jsonl").open(encoding="utf-8") as out:
                    i = 0
                    for line in out:
                        if not line.strip():
                            continue
                        record = db.execute("SELECT data FROM cases WHERE n=?", (i,)).fetchone()
                        if not record:
                            raise ValueError("too many model responses")
                        ref, answer = json.loads(record[0]), json.loads(line)["text"]
                        exact = norm(answer) in {norm(r) for r in ref["expected"]}
                        f1 = max(char_f1(answer, r) for r in ref["expected"])
                        repetition = repeat_fraction(answer)
                        s = stats[ref["category"]]
                        s["total"] += 1
                        s["exact"] += int(exact)
                        s["empty"] += int(not answer.strip())
                        s["char_f1_sum"] += f1
                        s["repeat_sum"] += repetition
                        h = key(norm(answer))
                        db.execute("INSERT INTO answers VALUES (?,1) ON CONFLICT(id) DO UPDATE SET n=n+1", (h,))
                        if detail:
                            detail.write(json.dumps({**ref, "answer": answer, "exact": exact,
                                                     "char_f1": f1, "repeat_fraction": repetition},
                                                    ensure_ascii=False) + "\n")
                        i += 1
                if i != count:
                    raise ValueError("missing model responses")
            finally:
                if detail:
                    detail.close()
            for s in stats.values():
                s["mean_char_f1"] = round(s.pop("char_f1_sum") / s["total"], 4)
                s["mean_repeat_fraction"] = round(s.pop("repeat_sum") / s["total"], 4)
            distinct, common = db.execute("SELECT count(*), max(n) FROM answers").fetchone()
            print(json.dumps({"samples": count, "exact": sum(s["exact"] for s in stats.values()),
                              "distinct": distinct, "most_frequent_count": common,
                              "seconds_including_load": round(elapsed, 3), "categories": dict(stats),
                              "note": "Character overlap and exact match do not measure semantic correctness."},
                             ensure_ascii=False, indent=2))
        finally:
            db.close()


if __name__ == "__main__":
    main()
