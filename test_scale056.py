import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

cli, train, library = map(os.path.abspath, sys.argv[1:4])
env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_THREADS="2")

def run(*args, extra=None, ok=True):
    p = subprocess.run([str(x) for x in args], capture_output=True, text=True,
                       encoding="utf-8", env=dict(env, **(extra or {})), timeout=300)
    if (p.returncode == 0) != ok:
        raise AssertionError(f"{args}: {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p.stdout

for name, expected in [("s42m", 41865863), ("s62m", 61525703), ("s100m", 100167175)]:
    row = json.loads(run(cli, "scale-info", name))[0]
    assert row["params"] == expected
    assert sum(row[x] for x in ("decoder_params", "image_encoder_params", "audio_encoder_params",
        "shared_projection_params", "head_params")) == expected
    assert row["training_resident_bytes"] == 16 * expected
    assert row["checkpoint_bytes_per_slot"] == 12 * expected

with tempfile.TemporaryDirectory(prefix="neulon-056-") as tmp:
    root = Path(tmp)
    data = root / "train.jsonl"
    dialogue = {"task":"dialogue", "source":"train-dialogue", "license":"synthetic",
        "messages":[{"role":"user","content":"我喜欢蓝色。"},
                    {"role":"assistant","content":"记住了。"},
                    {"role":"user","content":"我喜欢什么颜色？"},
                    {"role":"assistant","content":"蓝色"}]}
    data.write_text(json.dumps(dialogue, ensure_ascii=False) + "\n" +
        json.dumps({"task":"chat","source":"train-chat","license":"synthetic",
                    "question":"你好","text":"你好！"}, ensure_ascii=False) + "\n", encoding="utf-8")
    run(train, "init50", data, root/"denied", "--profile", "s100m", extra={"NEULON_RAM_MB":"16"}, ok=False)
    assert not (root/"denied").exists()
    run(train, "train50", data, root/"model", "--profile", "micro", "--epochs", 2,
        "--accum", 2, "--limit-epochs", 1)
    run(train, "resume50", data, root/"model")
    info = json.loads(run(cli, "info50", root/"model"))
    assert info["epochs"] == 2 and info["steps"] == 2
    assert sum(info[x] for x in ("decoder_params", "image_encoder_params", "audio_encoder_params",
        "shared_projection_params", "head_params")) == info["params"]
    messages = root / "messages.json"
    messages.write_text(json.dumps(dialogue["messages"][:-1], ensure_ascii=False), encoding="utf-8")
    assert "text" in json.loads(run(cli, "chat50", root/"model", messages, "--max-tokens", 2))
    bench = json.loads(run(cli, "bench50", root/"model", "你好", "--max-tokens", 2,
                           "--warmup", 0, "--iterations", 2))
    assert bench["mean_seconds"] > 0 and bench["iterations"] == 2
    test = root/"test.jsonl"
    test.write_text(json.dumps({"source":"held-out","category":"multi_turn",
        "messages":dialogue["messages"][:-1],"expected":"蓝色"}, ensure_ascii=False)+"\n", encoding="utf-8")
    script = Path(__file__).with_name("evaluate056.py")
    run(sys.executable, script, "--library", library, "--model", root/"model", "--test", test,
        "--train-manifest", data, "--max-tokens", 2, "--output", root/"score.json")
    assert json.loads((root/"score.json").read_text())["samples"] == 1
    run(sys.executable, script, "--library", library, "--model", root/"model", "--test", test,
        "--train-manifest", test, "--output", root/"bad.json", ok=False)
print("scale, budget, dialogue, benchmark and evaluation checks passed")
