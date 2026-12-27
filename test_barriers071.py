"""Compare grouped and per-dispatch Vulkan barriers on the same model."""
import json
import os
from pathlib import Path
import subprocess
import sys

cli = str(Path(sys.argv[1]).resolve())
model = str(Path(__file__).resolve().parent / "demo50/model-example")
env = os.environ.copy()
env.update(NEULON_BACKEND="vulkan", NEULON_KV_REUSE="1", NEULON_VK_RESIDENT="1")

def run(args, settings):
    p = subprocess.run([cli, *args], env=env | settings, capture_output=True,
                       text=True, encoding="utf-8", timeout=300, check=True)
    return json.loads(p.stdout)

if not run(["vk-info"], {"NEULON_BACKEND": "auto"}).get("available"):
    print("Vulkan unavailable")
    sys.exit(77)
for matvec in ("fused", "legacy"):
    for prompt in ("你好", "Hello world", "请介绍图像和音频。"):
        args = ["infer-stats50", model, prompt, "--max-tokens", "5"]
        base = {"NEULON_VK_MATVEC": matvec}
        a = run(args, base | {"NEULON_VK_BARRIERS": "legacy"})
        b = run(args, base | {"NEULON_VK_BARRIERS": "grouped"})
        x, y = a["cache"]["gpu"], b["cache"]["gpu"]
        assert a["text"] == b["text"], (prompt, matvec, a["text"], b["text"])
        assert x["deferred_barriers"] == 0 and y["deferred_barriers"] > 0, (x, y)
        assert y["resident_barriers"] < x["resident_barriers"], (x, y)
        assert y["dispatches"] == x["dispatches"], (x, y)
print("Vulkan grouped barrier parity and reduction passed")
