"""Optional large-model checks. Each mode creates and removes temporary checkpoints.

train needs approximately 2.5 GB of free disk. vocab needs approximately 1.3 GB.
Use --tmp-dir to select a disk with enough space. GPU runs may be much slower.
"""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

p = argparse.ArgumentParser()
p.add_argument("cli")
p.add_argument("train")
p.add_argument("--mode", choices=["train", "vocab", "batch"], default="train")
p.add_argument("--backend", choices=["cpu", "vulkan"], default="cpu")
p.add_argument("--tmp-dir")
a = p.parse_args()
env = dict(os.environ, NEULON_BACKEND=a.backend)
env.setdefault("NEULON_THREADS", "2")

def run(*args):
    return subprocess.check_output([str(x) for x in args], env=env, text=True, encoding="utf-8")

def row(source, question, answer):
    return {"task":"chat", "source":source, "license":"synthetic",
            "question":question, "text":answer}

with tempfile.TemporaryDirectory(prefix="neulon-059-", dir=a.tmp_dir) as tmp:
    root = Path(tmp)
    data, model = root/"train.jsonl", root/"model"
    profile = "s42m" if a.mode == "batch" else "s100m"
    if a.mode == "vocab":
        rng = random.Random(56)
        alphabet = [chr(0x4e00 + i) for i in range(1536)]
        blocks = ["".join(alphabet[i:i+32]) for i in range(0, len(alphabet), 32)]
        blocks += ["".join(rng.choices(alphabet, k=32)) for _ in range(102)]
        rows = [row(str(i), block, block) for i, block in enumerate(blocks) for _ in range(3)]
    elif a.mode == "batch":
        rows = [row("a", "你好", "早上好"), row("b", "您好", "下午好")]
    else:
        rows = [row("smoke", "你好", "你好！")]
    data.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    start = time.monotonic()
    mode = "init50" if a.mode == "vocab" else "train50"
    options = ["--profile", profile, "--epochs", "1"]
    if a.mode == "batch":
        options += ["--accum", "2"]
    log = run(a.train, mode, data, model, *options)
    print(log, end="", flush=True)
    if a.mode == "batch":
        assert "batches=1 " in log, log
    info = json.loads(run(a.cli, "info50", model))
    ref = json.loads(run(a.cli, "scale-info", profile, "--vocab", info["vocab"],
        "--image-classes", info["image_classes"], "--audio-classes", info["audio_classes"],
        "--ctc-chars", info["ctc_characters"]))[0]
    assert info["params"] == ref["params"], (info, ref)
    assert info["epochs"] == (0 if a.mode == "vocab" else 1), info
    if a.mode == "vocab":
        assert info["vocab"] == 4096, info
    else:
        assert "text" in json.loads(run(a.cli, "predict50", model, "chat", "你好", "--max-tokens", 1))
    print(json.dumps({"mode":a.mode, "backend":a.backend, "info":info,
                      "elapsed_seconds":round(time.monotonic()-start, 3)}, ensure_ascii=False))
