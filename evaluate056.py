"""Evaluate deterministic chat answers using the neulon C ABI.

The dataset is UTF-8 JSONL. Each row has source, category, messages, expected.
Messages end with a user message. Outputs exact normalized match and latency.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import time
import unicodedata

class Message(C.Structure):
    _fields_ = [("role", C.c_char_p), ("content", C.c_char_p)]

def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", required=True, help="Path to neulon.dll or libneulon.so")
    p.add_argument("--model", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--train-manifest")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--output", required=True)
    p.add_argument("--details", action="store_true")
    a = p.parse_args()
    if not 1 <= a.max_tokens <= 512:
        p.error("--max-tokens must be 1..512")
    tests = rows(a.test)
    if not tests:
        p.error("test set is empty")
    if a.train_manifest:
        train_sources = {x["source"] for x in rows(a.train_manifest)}
        overlap = train_sources & {x["source"] for x in tests}
        if overlap:
            p.error("test and training source IDs overlap: " + ", ".join(sorted(overlap)[:10]))
    libpath = Path(a.library).resolve()
    dll_dir = os.add_dll_directory(str(libpath.parent)) if os.name == "nt" else None
    lib = C.CDLL(str(libpath))
    lib.nl50_open.argtypes = [C.c_char_p]
    lib.nl50_open.restype = C.c_void_p
    lib.nl50_close.argtypes = [C.c_void_p]
    lib.nl50_complete.argtypes = [C.c_void_p, C.POINTER(Message), C.c_int, C.c_int]
    lib.nl50_complete.restype = C.c_char_p
    lib.nl_error.restype = C.c_char_p
    handle = lib.nl50_open(str(Path(a.model).resolve()).encode("utf-8"))
    if not handle:
        raise RuntimeError(lib.nl_error().decode("utf-8", "replace"))
    categories, details = {}, []
    start = time.perf_counter()
    try:
        for row in tests:
            if not row.get("source") or not row.get("category") or not isinstance(row.get("expected"), str):
                raise ValueError("Each row needs source, category and expected")
            msgs = row["messages"]
            if not 1 <= len(msgs) <= 128:
                raise ValueError("Invalid message count")
            array = (Message * len(msgs))(*(Message(x["role"].encode(), x["content"].encode()) for x in msgs))
            t = time.perf_counter()
            raw = lib.nl50_complete(handle, array, len(msgs), a.max_tokens)
            elapsed = time.perf_counter() - t
            error = None if raw else lib.nl_error().decode("utf-8", "replace")
            answer = json.loads(raw)["text"] if raw else ""
            correct = not error and normalize(answer) == normalize(row["expected"])
            c = categories.setdefault(row["category"], {"samples": 0, "correct": 0, "errors": 0, "seconds": 0.0})
            c["samples"] += 1
            c["correct"] += int(correct)
            c["errors"] += int(bool(error))
            c["seconds"] += elapsed
            if a.details:
                details.append({"source": row["source"], "category": row["category"], "answer": answer,
                                "expected": row["expected"], "correct": bool(correct), "error": error})
    finally:
        lib.nl50_close(handle)
        if dll_dir:
            dll_dir.close()
    for c in categories.values():
        c["accuracy"] = c["correct"] / c["samples"]
        c["mean_seconds"] = c.pop("seconds") / c["samples"]
    result = {"protocol": "NFKC + casefold + whitespace exact match", "samples": len(tests),
              "seconds": time.perf_counter() - start, "categories": categories}
    if a.details:
        result["details"] = details
    Path(a.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result if not a.details else {"categories": categories}, ensure_ascii=False))

if __name__ == "__main__":
    main()
