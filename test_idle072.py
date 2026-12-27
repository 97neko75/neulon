"""Exercise worker-local KV eviction and disabled eviction on loopback."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

server = str(Path(sys.argv[1]).resolve())
root = Path(__file__).resolve().parent
for idle in (100, 0):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    def request(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        try:
            data = None if body is None else json.dumps(body).encode()
            c.request(method, path, data, {} if data is None else {"Content-Type": "application/json"})
            r = c.getresponse()
            obj = json.loads(r.read())
            assert r.status == 200, (r.status, obj)
            return obj
        finally:
            c.close()
    env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_KV_REUSE="1")
    p = subprocess.Popen([server, "--port", str(port), "--workers", "1", "--kv-idle-ms", str(idle),
                          "--model50", str(root/"demo50/model-example")],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            try:
                request("GET", "/health")
                break
            except OSError:
                if p.poll() is not None:
                    raise RuntimeError("Server exited")
                time.sleep(.05)
        else:
            raise RuntimeError("Server startup timed out")
        body = {"messages": [{"role": "user", "content": "你好"}], "max_tokens": 3}
        first = request("POST", "/v5/chat", body)
        # Monitoring must not keep a worker's KV alive.
        for _ in range(8):
            time.sleep(.05)
            request("GET", "/stats")
        stats = request("GET", "/stats")
        assert stats["kv_idle_ms"] == idle
        if idle:
            assert stats["kv_evictions"] >= 1 and stats["kv_released_bytes"] > 0, stats
        else:
            assert stats["kv_evictions"] == 0, stats
        second = request("POST", "/v5/chat", body)
        assert first["text"] == second["text"], (first, second)
    finally:
        p.terminate()
        p.wait(timeout=10)
print("Idle KV eviction and disabled mode passed")
