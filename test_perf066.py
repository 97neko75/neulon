"""Integration checks for the text profiler and opt-in backend policy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

cli = str(Path(sys.argv[1]).resolve())
model = str(Path(__file__).resolve().parent / "demo50" / "model-example")
env = os.environ.copy()
for key in ("NEULON_PERF_POLICY", "NEULON_INFER", "NEULON_CONTEXT",
            "NEULON_KV_REUSE", "NEULON_VK_RESIDENT", "NEULON_PREFILL_CHUNK"):
    env.pop(key, None)
env["NEULON_BACKEND"] = "auto"


def run(args, changes=None, ok=True):
    e = env.copy()
    e.update(changes or {})
    p = subprocess.run([cli, *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", env=e, timeout=180)
    if ok and p.returncode:
        raise AssertionError(f"{args}: {p.stderr}")
    if not ok:
        assert p.returncode != 0, args
        return None
    return json.loads(p.stdout)


def profile(prompt, limit, policy=None):
    args = ["perf50", model, prompt, "--max-tokens", limit,
            "--warmup", 0, "--iterations", 3]
    if policy:
        args += ["--policy", policy]
    result = run(args)
    assert result["model_load_ms"] > 0
    p = result["profile"]
    assert p["scope"] == "NEULM050-text" and p["cpu"]["runs"] == 3, p
    for key in ("median_total_ms", "p95_total_ms", "median_prefill_ms",
                "median_first_token_ms", "median_decode_ms"):
        assert p["cpu"][key] >= 0, (key, p)
    assert p["recommendation"] in ("cpu", "vulkan", "unavailable")
    return p


with tempfile.TemporaryDirectory(prefix="neulon-perf-") as tmp:
    path = Path(tmp) / "policy.txt"
    bad = Path(tmp) / "broken.txt"
    bad.write_text("invalid policy", encoding="utf-8")
    run(["perf50", model, "hello", "--iterations", 1, "--policy", path], ok=False)
    assert not path.exists()
    result = profile("what is neulon", 8, path)
    if result["recommendation"] == "unavailable":
        assert not result["policy_written"] and not path.exists()
    else:
        assert result["policy_written"] and path.exists()
    stats = run(["infer-stats50", model, "what is neulon", "--max-tokens", 8],
                {"NEULON_PERF_POLICY": str(bad)})["cache"]
    assert stats["policy_status"] == "invalid_policy" and stats["last_backend"] == "cpu", stats
    if path.exists():
        stats = run(["infer-stats50", model, "what is neulon", "--max-tokens", 8],
                    {"NEULON_PERF_POLICY": str(path)})["cache"]
        assert stats["policy_status"].startswith("matched_"), stats
        stats = run(["infer-stats50", model, "what is neulon", "--max-tokens", 1],
                    {"NEULON_PERF_POLICY": str(path)})["cache"]
        assert stats["policy_status"] == "shape_mismatch" and stats["last_backend"] == "cpu", stats
        explicit = run(["infer-stats50", model, "what is neulon", "--max-tokens", 8],
                       {"NEULON_PERF_POLICY": str(path), "NEULON_BACKEND": "cpu"})["cache"]
        assert explicit["last_backend"] == "cpu" and explicit["policy_status"] == "unconfigured", explicit
        parts = path.read_text(encoding="utf-8").split()
        parts[1] = str(int(parts[1]) ^ 1)
        bad.write_text(parts[0] + "\n" + " ".join(parts[1:]) + "\n", encoding="utf-8")
        stats = run(["infer-stats50", model, "what is neulon", "--max-tokens", 8],
                    {"NEULON_PERF_POLICY": str(bad)})["cache"]
        assert stats["policy_status"] == "model_mismatch" and stats["last_backend"] == "cpu", stats
    if "--vulkan" in sys.argv:
        info = run(["vk-info"])
        if info.get("available"):
            assert result["vulkan"] is not None, result
        else:
            print("Vulkan device unavailable; comparison skipped")
print("Performance profile and policy checks passed")
