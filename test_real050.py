"""End-to-end 050 test using only locally generated synthetic media."""
import ctypes
import json
import http.client
import socket
import time
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parent / "demo50"))
from make_demo import make

cli, train, library, server, c_example = map(os.path.abspath, sys.argv[1:6])
env = dict(os.environ, NEULON_BACKEND="cpu")


def run(*args, ok=True):
    p = subprocess.run([str(a) for a in args], env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=500)
    if (p.returncode == 0) != ok:
        raise AssertionError(f"{args}: {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


with tempfile.TemporaryDirectory(prefix="neulon-050-") as temp:
    root = Path(temp) / "中文媒体"
    make(root)
    model = Path(temp) / "中文模型"
    data, valid = root / "train.jsonl", root / "valid.jsonl"
    common = ["--validation", valid]
    p = run(train, "train50", data, model, "--profile", "micro", "--epochs", 2,
            "--accum", 4, "--tiles", 2, "--lr", ".002", "--limit-epochs", 1, *common)
    assert "training_status=paused" in p.stdout
    assert "task=transcribe" in p.stdout and "cer=" in p.stdout
    assert "task=image_class" in p.stdout and "task=generate_audio" in p.stdout
    assert json.loads(run(cli, "info50", model).stdout)["epochs"] == 1
    p = run(train, "resume50", data, model, *common)
    assert "training_status=complete" in p.stdout
    assert json.loads(run(cli, "info50", model).stdout)["epochs"] == 2
    p = run(train, "eval50", valid, model)
    assert all("task=" + task in p.stdout for task in
               ("image_class", "audio_class", "transcribe", "caption", "vqa", "chat",
                "generate_image", "generate_audio"))
    for task, args in [
        ("image_class", [root / "valid-0.png"]),
        ("audio_class", [root / "valid-0.wav"]),
        ("transcribe", [root / "long.wav"]),
        ("caption", [root / "valid-0.png"]),
        ("vqa", [root / "valid-1.png", "什么颜色？"]),
        ("chat", ["你好"]),
    ]:
        result = json.loads(run(cli, "predict50", model, task, *args, "--max-tokens", 4).stdout)
        assert ("label" if task.endswith("class") else "text") in result
    for kind, suffix, magic in [("image", ".png", b"\x89PNG"), ("audio", ".wav", b"RIFF")]:
        out = Path(temp) / ("render" + suffix)
        run(cli, "render50", model, kind, "生成红色", out, "--max-tokens", 8)
        assert out.read_bytes().startswith(magic)
    # INT8 keeps the same projection math in both memory modes, including
    # media generation. Compare actual outputs on this trained fixture.
    def run_mode(mode, *args):
        p = subprocess.run([str(a) for a in args], env=dict(env, NEULON_INFER=mode),
                           capture_output=True, text=True, encoding="utf-8", timeout=500)
        if p.returncode:
            raise AssertionError(f"{mode}: {args}: {p.stderr}")
        return p.stdout
    compact_info = json.loads(run_mode("int8-compact", cli, "info50", model))
    assert compact_info["inference_mode"] == "int8-compact"
    assert compact_info["released_fp32_bytes"] > compact_info["quant_cache_bytes"] > 0
    for task, inputs in [("chat", ["你好"]), ("caption", [root / "valid-0.png"]),
                         ("audio_class", [root / "valid-0.wav"])]:
        args = [cli, "predict50", model, task, *inputs, "--max-tokens", 4]
        assert json.loads(run_mode("int8", *args)) == json.loads(run_mode("int8-compact", *args))
    for kind, suffix in [("image", ".png"), ("audio", ".wav")]:
        files = []
        for mode in ["int8", "int8-compact"]:
            out = Path(temp) / (mode + suffix)
            run_mode(mode, cli, "render50", model, kind, "生成红色", out, "--max-tokens", 8)
            files.append(out.read_bytes())
        assert files[0] == files[1], f"{kind} INT8 modes differ"
    # C ABI uses UTF-8 paths and returns a handle-owned JSON string.
    lib = ctypes.CDLL(library)
    lib.nl50_open.argtypes = [ctypes.c_char_p]
    lib.nl50_open.restype = ctypes.c_void_p
    lib.nl50_info.argtypes = [ctypes.c_void_p]
    lib.nl50_info.restype = ctypes.c_char_p
    lib.nl50_close.argtypes = [ctypes.c_void_p]
    handle = lib.nl50_open(str(model).encode("utf-8"))
    assert handle
    assert json.loads(lib.nl50_info(handle))["format"] == "NEULM050"
    lib.nl50_close(handle)
    assert "label" in json.loads(run(c_example, model, "image_class", root / "valid-0.png", "").stdout)
    # The local HTTP server exposes the same model and predictions.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    legacy = str(Path(__file__).parent / "demo16/model")
    proc = subprocess.Popen([server, "--port", str(port), "--model", legacy, "--model50", str(model)],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def request(method, route, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            headers = {"Content-Type": "application/json"} if payload is not None else {}
            conn.request(method, route, payload, headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()
    try:
        for _ in range(100):
            try:
                status, info = request("GET", "/v5/model")
                break
            except OSError:
                if proc.poll() is not None:
                    raise AssertionError("Server exited")
                time.sleep(.05)
        else:
            raise AssertionError("Server did not start")
        assert status == 200 and info["format"] == "NEULM050"
        status, result = request("POST", "/v5/predict", {"task": "image_class", "input": str(root / "valid-0.png")})
        assert status == 200 and "label" in result
        status, result = request("POST", "/v5/render", {"kind": "audio", "prompt": "低音", "max_tokens": 8})
        assert status == 200 and result["mime"] == "audio/wav" and result["data_base64"].startswith("UklG")
        status, result = request("POST", "/v5/predict", {"task": "unknown"})
        assert status == 400
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    # Prevent source leakage and detect changes on resume.
    run(train, "train50", data, Path(temp) / "leak", "--epochs", 1,
        "--validation", data, ok=False)
    leaked = root / "leaked.jsonl"
    rows = [json.loads(line) for line in data.read_text(encoding="utf8").splitlines()]
    for row in rows:
        row["source"] = "different-" + row["source"]
    leaked.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
    assert "media contents overlap" in run(train, "train50", data, Path(temp) / "leak2",
        "--epochs", 1, "--validation", leaked, ok=False).stderr
    original = data.read_bytes()
    data.write_bytes(original + b"\n")
    assert "Dataset changed" in run(train, "resume50", data, model, *common, ok=False).stderr
    data.write_bytes(original)
    # A corrupt current slot must fall back to the preceding valid slot.
    slot = int((model / "CURRENT").read_text())
    head = model / f"slot{slot}" / "heads.bin"
    saved = head.read_bytes()
    head.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
    p = run(cli, "info50", model)
    assert "recovered previous" in p.stderr
    assert json.loads(p.stdout)["epochs"] == 1
    head.write_bytes(saved)
    assert json.loads(run(cli, "info50", model).stdout)["epochs"] == 2
print("050 pipeline, C ABI, source isolation and checkpoint recovery passed")
