"""Compare deterministic decoding and resident Vulkan batching (optional)."""
import json
import os
from pathlib import Path
import subprocess
import sys

cli = str(Path(sys.argv[1]).resolve())
model = str(Path(__file__).resolve().parent / "demo50" / "model-example")
base = os.environ.copy()
# Isolate optimization settings while retaining explicit Vulkan device selection.
for key in list(base):
    if key.startswith("NEULON_") and key != "NEULON_VK_DEVICE":
        base.pop(key)


def run(args, settings=None, expect_ok=True):
    env = base | (settings or {})
    p = subprocess.run([cli, *map(str, args)], env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=300)
    if not expect_ok:
        assert p.returncode != 0, (args, p.stdout)
        return None
    if p.returncode:
        raise AssertionError(f"{args}: {p.stderr}")
    return json.loads(p.stdout)


def infer(prompt, settings):
    return run(["infer-stats50", model, prompt, "--max-tokens", 8], settings)


cpu = {"NEULON_BACKEND": "cpu"}
prompts = ["你好", "你喜欢谁？", "几分之一等于什么", "hello world",
           "What is neulon?", "图像和音频", "猫🐈与狗", "é café", "a\nb\tc"]
for prompt in prompts:
    fast = infer(prompt, cpu | {"NEULON_SAMPLER": "fast"})
    ref = infer(prompt, cpu | {"NEULON_SAMPLER": "reference"})
    assert fast["text"] == ref["text"], (prompt, fast["text"], ref["text"])
    assert fast["cache"]["last_backend"] == "cpu", fast
run(["infer-stats50", model, "你好", "--max-tokens", 2],
    cpu | {"NEULON_SAMPLER": "invalid"}, expect_ok=False)
print(f"CPU sampler parity: {len(prompts)} prompts")

if "--vulkan" in sys.argv:
    info = run(["vk-info"], {"NEULON_BACKEND": "auto"})
    if not info.get("available"):
        print("Vulkan unavailable; resident tests skipped")
        sys.exit(77)
    gpu = {"NEULON_BACKEND": "vulkan", "NEULON_KV_REUSE": "1"}
    prompt = "请介绍 neulon 的文字和图像功能。 " * 4
    results = []
    for chunk, sync, sampler in [(1, "range", "reference"), (8, "whole", "fast"),
                                 (32, "range", "fast")]:
        result = infer(prompt, gpu | {"NEULON_VK_PREFILL_CHUNK": str(chunk),
                                     "NEULON_VK_SYNC": sync,
                                     "NEULON_SAMPLER": sampler})
        stats = result["cache"]["gpu"]
        assert result["cache"]["last_backend"] == "vulkan" and stats, result
        assert stats["prefill_chunk"] == chunk, stats
        assert stats["submissions"] > 0 and stats["descriptor_binds"] <= stats["submissions"], stats
        results.append((result["text"], stats))
    assert results[0][0] == results[1][0] == results[2][0], results
    assert results[2][1]["submissions"] < results[0][1]["submissions"], results
    for key, value in [("NEULON_VK_SYNC", "invalid"), ("NEULON_VK_PREFILL_CHUNK", "65")]:
        run(["infer-stats50", model, "你好", "--max-tokens", 2],
            gpu | {key: value}, expect_ok=False)
    print("Vulkan chunk, sync and sampler parity passed")
