"""Optional Vulkan 050 training, checkpoint and CPU inference parity smoke test."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

root = Path(__file__).parent
sys.path.insert(0, str(root / "demo50"))
from make_demo import make

cli = Path(sys.argv[1]).resolve()
train = cli.with_name("neulon-train" + cli.suffix)


def run(*args, backend="cpu"):
    env = dict(os.environ, NEULON_BACKEND=backend, NEULON_GPU_STATS="1")
    p = subprocess.run(list(map(str, args)), env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=240)
    if p.returncode:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p


info = json.loads(run(cli, "vk-info", backend="auto").stdout)
if not info.get("available"):
    print("Vulkan device unavailable:", info)
    sys.exit(77)

with tempfile.TemporaryDirectory(prefix="neulon-vk050-") as temp:
    d = Path(temp)
    media = d / "media"
    make(media)
    with wave.open(str(media / "train-0.wav"), "rb") as src:
        params = src.getparams()
        data = src.readframes(1600)
    with wave.open(str(media / "short.wav"), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(data)
    rows = [
        {"task": "transcribe", "source": "speech", "license": "synthetic", "audio": "media/short.wav", "text": "一"},
        {"task": "image_class", "source": "red", "license": "synthetic", "image": "media/train-0.png", "label": "红"},
        {"task": "image_class", "source": "blue", "license": "synthetic", "image": "media/train-1.png", "label": "蓝"},
        {"task": "chat", "source": "chat", "license": "synthetic", "question": "你好", "text": "你好"},
    ]
    manifest = d / "train.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    cpu, vk = d / "cpu", d / "vk"
    args = ["train50", manifest, vk, "--epochs", "2", "--tiles", "1", "--limit-epochs", "1"]
    p = run(train, *args, backend="vulkan")
    stats = json.loads(p.stderr.split("backend_stats=")[-1].strip())
    assert stats["dispatches"] > 0 and stats["fallbacks"] == 0, stats
    run(train, "resume50", manifest, vk, backend="vulkan")
    run(train, "train50", manifest, cpu, "--epochs", "2", "--tiles", "1")
    a = json.loads(run(cli, "info50", vk).stdout)
    assert a["epochs"] == 2 and a["steps"] == 8
    for model in (cpu, vk):
        c = json.loads(run(cli, "predict50", model, "image_class", media / "train-0.png").stdout)
        g = json.loads(run(cli, "predict50", model, "image_class", media / "train-0.png", backend="vulkan").stdout)
        assert c["label"] == g["label"] and abs(c["confidence"] - g["confidence"]) < .015, (c, g)
        c = run(train, "eval50", manifest, model).stdout
        g = run(train, "eval50", manifest, model, backend="vulkan").stdout
        import re
        lc = list(map(float, re.findall(r"loss=([0-9.]+)", c)))
        lg = list(map(float, re.findall(r"loss=([0-9.]+)", g)))
        assert len(lc) == len(lg) and max(abs(x-y) for x, y in zip(lc, lg)) < .02, (c, g)
print("050 Vulkan training, resume and CPU/GPU inference parity passed")
