"""Validate JSONL, remove exact content duplicates, and split by source on disk."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unicodedata


def object_no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def valid_string(x, name, limit=None):
    if not isinstance(x, str) or not x or "\x00" in x:
        raise ValueError(f"{name} must be a nonempty string without NUL")
    size = len(x.encode("utf-8"))
    if limit and size > limit:
        raise ValueError(f"{name} exceeds {limit} UTF-8 bytes")
    return x


def content(record, stage):
    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    valid_string(record.get("source"), "source")
    valid_string(record.get("license"), "license")
    if stage == "pretrain":
        if set(record) - {"source", "license", "text", "task"}:
            raise ValueError("unexpected pretrain field")
        if record.get("task", "text") != "text":
            raise ValueError("expected task text")
        return valid_string(record.get("text"), "text")
    if set(record) - {"source", "license", "messages", "task", "question", "text"}:
        raise ValueError("unexpected sft field")
    if "messages" in record:
        if "question" in record or "text" in record or record.get("task", "dialogue") != "dialogue":
            raise ValueError("invalid dialogue fields")
        messages = record["messages"]
    else:
        if record.get("task", "chat") != "chat":
            raise ValueError("expected task chat")
        messages = [{"role": "user", "content": record.get("question")},
                    {"role": "assistant", "content": record.get("text")}]
    if not isinstance(messages, list) or not 2 <= len(messages) <= 128:
        raise ValueError("messages must have 2..128 entries")
    start = 1 if messages[0].get("role") == "system" else 0
    if len(messages) - start < 2 or (len(messages) - start) % 2:
        raise ValueError("dialogue must end in an assistant response")
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("expected role and content")
        expected = "system" if start and i == 0 else ("user" if (i - start) % 2 == 0 else "assistant")
        if message["role"] != expected:
            raise ValueError("invalid role order")
        valid_string(message["content"], "content", 8192)
    return messages


def normalized(value):
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFC", value).split())
    if isinstance(value, list):
        return [normalized(v) for v in value]
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    return value


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).digest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--stage", required=True, choices=["pretrain", "sft"])
    p.add_argument("--seed", default="97")
    p.add_argument("--valid", type=float, default=.05)
    p.add_argument("--test", type=float, default=.05)
    args = p.parse_args()
    if not (0 <= args.valid < 1 and 0 <= args.test < 1 and args.valid + args.test < 1):
        p.error("split fractions must be nonnegative and sum to less than 1")
    if args.output.exists():
        p.error("output directory must not exist")
    args.output.mkdir(parents=True)
    counts = dict(train=0, valid=0, test=0, duplicates=0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            db = sqlite3.connect(os.path.join(tmp, "seen.sqlite"))
            db.execute("CREATE TABLE seen (hash BLOB PRIMARY KEY) WITHOUT ROWID")
            files = {name: (args.output / (name + ".jsonl")).open("w", encoding="utf-8", newline="\n")
                     for name in ("train", "valid", "test")}
            try:
                for path in args.inputs:
                    with path.open(encoding="utf-8-sig") as src:
                        for line_no, line in enumerate(src, 1):
                            if not line.strip():
                                continue
                            try:
                                if len(line.encode("utf-8")) > 4 * 1024 * 1024:
                                    raise ValueError("line exceeds 4 MiB")
                                row = json.loads(line, object_pairs_hook=object_no_duplicates)
                                value = content(row, args.stage)
                                key = digest(json.dumps(normalized(value), ensure_ascii=False, sort_keys=True))
                                try:
                                    db.execute("INSERT INTO seen VALUES (?)", (key,))
                                except sqlite3.IntegrityError:
                                    counts["duplicates"] += 1
                                    continue
                                group = digest(args.seed + "\0" + row["source"])
                                bucket = int.from_bytes(group[:8], "big") / 2**64
                                split = "test" if bucket < args.test else (
                                    "valid" if bucket < args.test + args.valid else "train")
                                files[split].write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                                counts[split] += 1
                            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                                raise ValueError(f"{path}:{line_no}: {exc}") from exc
                db.commit()
            finally:
                for f in files.values():
                    f.close()
                db.close()
        report = {"stage": args.stage, "seed": args.seed, "counts": counts,
                  "split_by": "source", "valid_fraction": args.valid, "test_fraction": args.test}
        (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
    except BaseException:
        shutil.rmtree(args.output)
        raise


if __name__ == "__main__":
    main()
