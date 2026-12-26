"""Optional CPU smoke test. Creates and removes a large temporary checkpoint."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

cli, train = map(os.path.abspath, sys.argv[1:3])
env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_THREADS="2")
def run(*args):
    return subprocess.check_output([str(x) for x in args], env=env, text=True, encoding="utf-8")

with tempfile.TemporaryDirectory(prefix="neulon-large-") as tmp:
    root = Path(tmp)
    data = root / "train.jsonl"
    data.write_text(json.dumps({"task":"chat", "source":"smoke", "license":"CC0-1.0",
                    "question":"你好", "text":"你好！"}, ensure_ascii=False) + "\n", encoding="utf-8")
    model = root / "model"
    start = time.monotonic()
    print(run(train, "train50", data, model, "--profile", "s27m", "--epochs", 1), end="", flush=True)
    info = json.loads(run(cli, "info50", model))
    ref = json.loads(run(cli, "scale-info", "s27m", "--vocab", info["vocab"],
        "--image-classes", info["image_classes"], "--audio-classes", info["audio_classes"],
        "--ctc-chars", info["ctc_characters"]))[0]
    assert info["params"] == ref["params"] and info["epochs"] == 1
    assert "text" in json.loads(run(cli, "predict50", model, "chat", "你好", "--max-tokens", 2))
    print(json.dumps(info, ensure_ascii=False))
    print("elapsed_seconds=%.2f" % (time.monotonic() - start))
