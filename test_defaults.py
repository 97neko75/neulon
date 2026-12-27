"""Check the bundled model and server defaults without legacy fixtures."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
cli, server = (str(Path(p).resolve()) for p in sys.argv[1:3])
env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_THREADS="2")


def run(*args, ok=True):
    p = subprocess.run([cli, *args], cwd=root, env=env, capture_output=True,
                       text=True, encoding="utf8", timeout=60)
    if (p.returncode == 0) != ok:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p.stdout


default = root / "demo075/chat"
if not (default / "CURRENT").exists():
    default = root / "demo50/model-example"
default_info = json.loads(run("model-info"))
assert default_info["format"] == "NEULM050"
assert default_info["params"] == json.loads(run("info50", str(default)))["params"]
assert json.loads(run("model-info", "--model", str(root / "demo50/model-example")))["format"] == "NEULM050"
run("ask", "你好", "--limit", "2")
run("ask", "你好", "--temp", "0.5", "--limit", "2")
run("ask", "你好", "--temp", "-1", "--limit", "2", ok=False)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def get(route):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("GET", route)
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


p = subprocess.Popen([server, "--port", str(port), "--workers", "1"], cwd=root, env=env,
                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
try:
    for _ in range(200):
        try:
            status, result = get("/v5/model")
            break
        except OSError:
            if p.poll() is not None:
                raise RuntimeError(p.stderr.read().decode(errors="replace"))
            time.sleep(.05)
    else:
        raise RuntimeError("Server startup timed out")
    assert status == 200 and result["format"] == "NEULM050"
    assert result["params"] == default_info["params"]
    assert get("/v1/model")[0] == 400
    assert get("/v2/model")[0] == 400
finally:
    p.terminate()
    p.wait(timeout=10)
    p.stderr.close()
print("Default model and optional legacy routes passed")
