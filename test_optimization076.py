"""End-to-end checks for packed inference, depth growth and memory profiles."""
import json
import os
from pathlib import Path
import subprocess
import socket
import time
import urllib.request
import sys
import tempfile

cli, train, server, src = sys.argv[1:5]
src = Path(src)
reference = src / "demo075" / "chat"
base_env = dict(os.environ, NEULON_BACKEND="cpu")
for key in ("NEULON_MEMORY_PROFILE", "NEULON_KV_FORMAT", "NEULON_INFER", "NEULON_SCALAR",
            "NEULON_RAM_MB", "NEULON_KV_MB", "NEULON_PREFILL_CHUNK"):
    base_env.pop(key, None)

def run(exe, *args, env=None, ok=True):
    p = subprocess.run([exe, *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", env={**base_env, **(env or {})}, timeout=180)
    if (p.returncode == 0) != ok:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p.stdout

def obj(exe, *args, **kw):
    return json.loads(run(exe, *args, **kw))

with tempfile.TemporaryDirectory(prefix="neulon076-") as tmp:
    root = Path(tmp)
    info = obj(cli, "info50", reference)
    assert info["params"] > 0
    for bits in (4, 8):
        packed = root / f"压缩-q{bits}.nlq"
        run(cli, "pack076", reference, packed, f"q{bits}")
        meta = obj(cli, "info50", packed)
        assert meta["params"] == info["params"] and meta["inference_mode"] == f"q{bits}"
        result = obj(cli, "compare076", reference, packed, "你好", "8")
        scalar = obj(cli, "compare076", reference, packed, "你好", "8", env={"NEULON_SCALAR": "1"})
        assert result["bits"] == bits and result["mean_cosine"] > (0.85 if bits == 4 else 0.99), result
        assert abs(result["rms"] - scalar["rms"]) < .0003, (result, scalar)
        assert result["top1_agree"] >= 1, result
        half = obj(cli, "compare076", reference, packed, "你好", "8",
                   env={"NEULON_MEMORY_PROFILE": "low"})
        assert half["kv_format"] == "f16" and result["kv_format"] == "f32"
        message = root / "messages.json"
        message.write_text(json.dumps([{"role": "user", "content": "你好"}], ensure_ascii=False), encoding="utf-8")
        response = obj(cli, "chat075", packed, message, "--temp", "0", "--max-tokens", "8")
        low = obj(cli, "chat075", packed, message, "--temp", "0", "--max-tokens", "8",
                  env={"NEULON_MEMORY_PROFILE": "low"})
        assert isinstance(response["text"], str) and isinstance(low["text"], str)
        run(cli, "pack076", reference, packed, f"q{bits}", ok=False)
        run(cli, "info50", packed, env={"NEULON_BACKEND": "vulkan"}, ok=False)
        broken = root / f"broken{bits}.nlq"
        data = bytearray(packed.read_bytes());data[60] ^= 0x40;broken.write_bytes(data)
        run(cli, "info50", broken, ok=False)
        broken.write_bytes(data[:40]);run(cli, "info50", broken, ok=False)
    grown = root / "扩层"
    run(train, "grow076", reference, grown, "--layers", info["layers"] + 1)
    gi = obj(cli, "info50", grown)
    assert gi["layers"] == info["layers"] + 1 and gi["params"] > info["params"]
    baseline = obj(cli, "chat075", reference, message, "--temp", "0", "--penalty", "1", "--max-tokens", "16")
    expanded = obj(cli, "chat075", grown, message, "--temp", "0", "--penalty", "1", "--max-tokens", "16")
    assert baseline["text"] == expanded["text"], (baseline, expanded)
    run(train, "grow076", reference, grown, "--layers", info["layers"] + 1, ok=False)
    packed8 = root / "压缩-q8.nlq"
    run(cli, "compare076", grown, packed8, "你好", "2", ok=False)
    assert "params" in obj(cli, "model-info", "--model", packed8)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([server, "--model50", str(packed8), "--port", str(port)],
                            env=base_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(150):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=.2):
                    break
            except OSError:
                if proc.poll() is not None:
                    raise AssertionError("packed server exited")
                time.sleep(.05)
        else:
            raise AssertionError("packed server did not start")
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v7/chat",
            data=json.dumps({"messages": [{"role": "user", "content": "你好"}],
                             "max_tokens": 4, "temperature": 0}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            assert isinstance(json.load(response)["text"], str)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    data = root / "sft.jsonl"
    data.write_text(json.dumps({"source": "test", "license": "test",
        "question": "你好", "text": "你好！"}, ensure_ascii=False) + "\n", encoding="utf-8")
    run(train, "sft075", data, root / "tuned", "--init", grown, "--epochs", "1", "--context", "64")
    assert obj(cli, "info50", root / "tuned")["layers"] == gi["layers"]
    # A vocabulary with an odd number of outputs exercises the last Q4 nibble.
    raw = root / "odd.jsonl"
    raw.write_text("".join(json.dumps({"source": c, "license": "test", "text": c},
                   ensure_ascii=False) + "\n" for c in ("甲", "乙")), encoding="utf-8")
    odd = root / "odd-model"
    run(train, "pretrain075", raw, odd, "--profile", "micro", "--epochs", "1", "--context", "32")
    assert obj(cli, "info50", odd)["vocab"] % 2 == 1
    oddq = root / "odd.nlq"
    run(cli, "pack076", odd, oddq, "q4")
    result = obj(cli, "compare076", odd, oddq, "甲", "4")
    scalar = obj(cli, "compare076", odd, oddq, "甲", "4", env={"NEULON_SCALAR": "1"})
    assert abs(result["rms"] - scalar["rms"]) < .0003, (result, scalar)
    override = obj(cli, "compare076", odd, oddq, "甲", "4",
                   env={"NEULON_MEMORY_PROFILE": "low", "NEULON_KV_FORMAT": "f32"})
    assert override["kv_format"] == "f32"
    plan8 = obj(cli, "plan076", "s100m", "1197", "512", "q8", "f16")
    plan4 = obj(cli, "plan076", "s100m", "1197", "512", "q4", "f16")
    assert plan4["weight_bytes"] < plan8["weight_bytes"]
print("Optimization 076 integration checks passed")
