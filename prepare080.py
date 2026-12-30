"""Prepare and verify deterministic, bounded JSONL training shards."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unicodedata

from prepare075 import content, object_no_duplicates

MAX_LINE = 4 * 1024 * 1024
FORMAT = "neulon-shards-080"


def canonical(value):
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    return value


def digest(value):
    return hashlib.sha256(value).hexdigest()


def signature(text):
    # Bound the cost on long documents. Short texts use exact matching only.
    if len(text) < 32:
        return None
    text = text[:4096] + text[-4096:] if len(text) > 8192 else text
    grams = Counter(text[i:i+3] for i in range(len(text)-2))
    votes = [0] * 64
    for gram, count in grams.items():
        bits = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
        for i in range(64):
            votes[i] += count if bits >> i & 1 else -count
    return sum((1 << i) for i, n in enumerate(votes) if n >= 0)


def connect(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("CREATE TABLE seen (hash TEXT PRIMARY KEY, sig BLOB, b0 INTEGER, b1 INTEGER, b2 INTEGER, b3 INTEGER) WITHOUT ROWID")
    for i in range(4):
        db.execute(f"CREATE INDEX band{i} ON seen(b{i})")
    return db


def duplicate(db, value, distance):
    key = digest(json.dumps(canonical(value), ensure_ascii=False, sort_keys=True,
                            separators=(",", ":")).encode())
    if db.execute("SELECT 1 FROM seen WHERE hash=?", (key,)).fetchone():
        return True
    text = value if isinstance(value, str) else "\n".join(m["role"] + ": " + m["content"] for m in value)
    sig = signature(canonical(text)) if distance is not None else None
    bands = [(sig >> (16*i)) & 65535 for i in range(4)] if sig is not None else [None]*4
    if sig is not None:
        # A distance <= 3 must share at least one of the four 16-bit bands.
        for (raw,) in db.execute("SELECT sig FROM seen WHERE b0=? OR b1=? OR b2=? OR b3=?", bands):
            if (sig ^ int.from_bytes(raw, "big")).bit_count() <= distance:
                return True
    db.execute("INSERT INTO seen VALUES (?,?,?,?,?,?)",
               (key, sig.to_bytes(8, "big") if sig is not None else None, *bands))
    return False


def rows(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as f:
        line_no = 0
        while True:
            raw = f.readline(MAX_LINE + 1)
            if not raw:
                break
            line_no += 1
            if len(raw) > MAX_LINE:
                raise ValueError(f"{path}:{line_no}: line exceeds 4 MiB")
            if line_no == 1:
                raw = raw.removeprefix(b"\xef\xbb\xbf")
            if not raw.strip():
                continue
            try:
                yield line_no, json.loads(raw.decode("utf-8"), object_pairs_hook=object_no_duplicates)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc


class ShardWriter:
    def __init__(self, root, split, stage, max_records, max_bytes):
        self.root, self.split, self.stage = root, split, stage
        self.max_records, self.max_bytes = max_records, max_bytes
        self.shards = []
        self.file = None
        self.count = self.size = 0

    def close_shard(self):
        if self.file is None:
            return
        self.file.close()
        self.shards.append({"path": self.name, "records": self.count, "bytes": self.size,
                            "sha256": self.hash.hexdigest()})
        self.file = None

    def add(self, row):
        data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        if self.file and (self.count >= self.max_records or self.size + len(data) > self.max_bytes):
            self.close_shard()
        if self.file is None:
            self.name = f"{self.split}-{len(self.shards):06d}.jsonl"
            self.file = (self.root / self.name).open("xb")
            self.hash = hashlib.sha256()
            self.count = self.size = 0
        self.file.write(data)
        self.hash.update(data)
        self.count += 1
        self.size += len(data)

    def finish(self):
        self.close_shard()
        result = {"format": FORMAT, "stage": self.stage, "shards": self.shards,
                  "records": sum(s["records"] for s in self.shards)}
        (self.root / f"{self.split}.index.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result["records"]


def prepare(args):
    out = args.output.resolve()
    if out.exists():
        raise ValueError("output directory must not exist")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".neulon080-", dir=out.parent))
    counts = {"train": 0, "valid": 0, "test": 0, "duplicates": 0}
    writers = {s: ShardWriter(tmp, s, args.stage, args.shard_records, args.shard_bytes)
               for s in ("train", "valid", "test")}
    try:
        with tempfile.TemporaryDirectory() as scratch:
            db = connect(Path(scratch) / "seen.sqlite")
            try:
                for path in args.inputs:
                    for line_no, row in rows(path):
                        try:
                            value = content(row, args.stage)
                            if duplicate(db, value, args.near_distance):
                                counts["duplicates"] += 1
                                continue
                            key = hashlib.sha256((args.seed + "\0" + row["source"]).encode()).digest()
                            u = int.from_bytes(key[:8], "big") / 2**64
                            split = "test" if u < args.test else "valid" if u < args.test + args.valid else "train"
                            writers[split].add(row)
                            counts[split] += 1
                        except (ValueError, TypeError, AttributeError, KeyError) as exc:
                            raise ValueError(f"{path}:{line_no}: {exc}") from exc
                db.commit()
            finally:
                db.close()
        for split, writer in writers.items():
            assert writer.finish() == counts[split]
        if not counts["train"]:
            raise ValueError("training split is empty")
        report = {"format": FORMAT, "stage": args.stage, "seed": args.seed, "counts": counts,
                  "valid_fraction": args.valid, "test_fraction": args.test,
                  "near_distance": args.near_distance, "split_by": "source"}
        (tmp / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
        os.rename(tmp, out)
        print(json.dumps(report, ensure_ascii=False))
    except BaseException:
        for writer in writers.values():
            if writer.file:
                writer.file.close()
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def verify(args):
    root = args.directory
    report = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if report["format"] != FORMAT or report["stage"] not in ("pretrain", "sft"):
        raise ValueError("invalid manifest")
    counts = {}
    with tempfile.TemporaryDirectory() as scratch:
        db = sqlite3.connect(Path(scratch) / "verify.sqlite")
        db.execute("CREATE TABLE sources (source TEXT PRIMARY KEY, split TEXT NOT NULL) WITHOUT ROWID")
        db.execute("CREATE TABLE content (hash TEXT PRIMARY KEY) WITHOUT ROWID")
        try:
            for split in ("train", "valid", "test"):
                index = json.loads((root / f"{split}.index.json").read_text(encoding="utf-8"))
                if index["format"] != FORMAT or index["stage"] != report["stage"]:
                    raise ValueError("index format or stage mismatch")
                count = 0
                names = set()
                for shard in index["shards"]:
                    name = shard["path"]
                    if Path(name).name != name or "/" in name or "\\" in name or not name.endswith(".jsonl") or name in names:
                        raise ValueError("invalid shard name")
                    names.add(name)
                    path = root / name
                    h = hashlib.sha256()
                    with path.open("rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            h.update(chunk)
                    if path.stat().st_size != shard["bytes"] or h.hexdigest() != shard["sha256"]:
                        raise ValueError(f"shard integrity failure: {name}")
                    n = 0
                    for _, row in rows(path):
                        value = content(row, report["stage"])
                        key = digest(json.dumps(canonical(value), ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode())
                        if db.execute("SELECT 1 FROM content WHERE hash=?", (key,)).fetchone():
                            raise ValueError("duplicate content in shards")
                        db.execute("INSERT INTO content VALUES (?)", (key,))
                        previous = db.execute("SELECT split FROM sources WHERE source=?", (row["source"],)).fetchone()
                        if previous and previous[0] != split:
                            raise ValueError("source overlaps splits")
                        db.execute("INSERT OR IGNORE INTO sources VALUES (?,?)", (row["source"], split))
                        n += 1
                    if n != shard["records"]:
                        raise ValueError("shard record count mismatch")
                    count += n
                if count != index["records"] or count != report["counts"][split]:
                    raise ValueError("split record count mismatch")
                counts[split] = count
            db.commit()
        finally:
            db.close()
    print(json.dumps({"passed": True, "counts": counts}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("inputs", nargs="+", type=Path)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    a.add_argument("--seed", default="97")
    a.add_argument("--valid", type=float, default=.05)
    a.add_argument("--test", type=float, default=.05)
    a.add_argument("--shard-records", type=int, default=10000)
    a.add_argument("--shard-bytes", type=int, default=64 << 20)
    a.add_argument("--near-distance", type=int, choices=range(4), default=None)
    b = sub.add_parser("verify")
    b.add_argument("directory", type=Path)
    args = p.parse_args()
    if args.command == "prepare" and not (
        0 <= args.valid < 1 and 0 <= args.test < 1 and args.valid + args.test < 1
        and args.shard_records >= 1 and args.shard_bytes >= 1):
        p.error("invalid split fractions or shard limits")
    try:
        (prepare if args.command == "prepare" else verify)(args)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        p.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
