"""Optional full vocabulary initialization test. Uses about 350 MB of temporary disk."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

cli, train = map(os.path.abspath, sys.argv[1:3])
env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_THREADS="2")
def run(*args):
    return subprocess.check_output([str(x) for x in args], env=env, text=True, encoding="utf-8")

rng = random.Random(55)
alphabet = [chr(0x4e00 + i) for i in range(1536)]
blocks = ["".join(alphabet[i:i+32]) for i in range(0, len(alphabet), 32)]
blocks += ["".join(rng.choices(alphabet, k=32)) for _ in range(102)]
with tempfile.TemporaryDirectory(prefix="neulon-vocab-") as tmp:
    root = Path(tmp)
    data = root / "train.jsonl"
    with data.open("w", encoding="utf-8") as f:
        for i, block in enumerate(blocks):
            for repeat in range(3):
                f.write(json.dumps({"task":"chat", "source":str(i), "license":"synthetic",
                    "question":block, "text":block}, ensure_ascii=False) + "\n")
    model = root / "model"
    print(run(train, "init50", data, model, "--profile", "s27m", "--epochs", 1), end="", flush=True)
    info = json.loads(run(cli, "info50", model))
    reference = json.loads(run(cli, "scale-info", "s27m", "--vocab", info["vocab"],
        "--image-classes", 0, "--audio-classes", 0, "--ctc-chars", 0))[0]
    assert info["vocab"] == 4096, info
    assert info["params"] == reference["params"] and info["epochs"] == 0, info
    print(json.dumps(info, ensure_ascii=False))
