"""Check reported parameter counts, scaled training and checkpoint recovery."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

cli, train = map(os.path.abspath, sys.argv[1:3])
env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_THREADS="2")

def run(*args, ok=True):
    p = subprocess.run([str(x) for x in args], env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=300)
    if (p.returncode == 0) != ok:
        raise AssertionError(f"{args}: {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p.stdout

profiles = json.loads(run(cli, "scale-info"))
expected = {"s1m": 1116743, "s3m": 3294343, "s8m": 7499591,
            "s13m": 12553991, "s27m": 26894663}
assert {p["profile"]: p["params"] for p in profiles if p["profile"] in expected} == expected
run(cli, "scale-info", "s27m", "--vocab", "4097", ok=False)

with tempfile.TemporaryDirectory(prefix="neulon-055-") as tmp:
    root = Path(tmp) / "中文路径"
    root.mkdir()
    data = root / "对话.jsonl"
    data.write_text("".join(json.dumps({"task": "chat", "source": f"s{i}",
        "license": "CC0-1.0", "question": q, "text": a}, ensure_ascii=False) + "\n"
        for i, (q, a) in enumerate([("你好", "你好！"), ("Hello", "Hello!")])) , encoding="utf-8")
    for profile in ("s1m", "s8m"):
        model = root / profile
        out = run(train, "train50", data, model, "--profile", profile,
                  "--epochs", "2", "--limit-epochs", "1")
        assert "profile=" + profile in out and "training_status=paused" in out
        info = json.loads(run(cli, "info50", model))
        ref = json.loads(run(cli, "scale-info", profile, "--vocab", info["vocab"],
            "--image-classes", info["image_classes"], "--audio-classes", info["audio_classes"],
            "--ctc-chars", info["ctc_characters"]))[0]
        assert info["params"] == ref["params"], (info, ref)
        assert info["base_params"] == ref["base_params"]
        assert info["head_params"] == ref["head_params"]
        assert "training_status=complete" in run(train, "resume50", data, model)
        assert json.loads(run(cli, "info50", model))["epochs"] == 2
        assert "text" in json.loads(run(cli, "predict50", model, "chat", "你好", "--max-tokens", 2))
        # Recovery selects the previous valid slot after damage to CURRENT's head.
        slot = (model / "CURRENT").read_text()
        (model / ("slot" + slot) / "heads.bin").write_bytes(b"broken")
        assert json.loads(run(cli, "info50", model))["epochs"] == 1
    initialized = root / "initialized"
    assert "training_status=initialized" in run(train, "init50", data, initialized,
        "--profile", "s1m", "--epochs", 1)
    assert json.loads(run(cli, "info50", initialized))["epochs"] == 0
    assert "training_status=complete" in run(train, "resume50", data, initialized)
    run(train, "train50", data, root / "invalid", "--profile", "s999m", ok=False)
print("scale profiles, actual counts, resume and recovery passed")
