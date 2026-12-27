"""Loopback integration tests for the bounded local service."""
import concurrent.futures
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
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]

def request(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        headers = {} if payload is None else {"Content-Type": "application/json"}
        c.request(method, path, body=payload, headers=headers)
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()

env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_INFER="fast")
p = subprocess.Popen([server, "--port", str(port), "--workers", "2", "--queue", "2",
                      "--timeout-ms", "30000", "--kv-budget-mb", "16",
                      "--model50", str(root/"demo50/model-example")],
                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
try:
    for _ in range(200):
        if p.poll() is not None:
            raise RuntimeError(p.stderr.read().decode(errors="replace"))
        try:
            code, obj = request("GET", "/health")
            if code == 200:
                break
        except OSError:
            pass
        time.sleep(.05)
    else:
        raise RuntimeError("Server startup timed out")
    assert obj["version"] == "0.7.12-alpha", obj
    code, obj = request("GET", "/v5/model")
    assert code == 200 and obj["format"] == "NEULM050", obj
    body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2}
    # Two workers and a bounded queue may reject a burst. Retry rejected requests.
    def chat(_):
        for _ in range(30):
            status, data = request("POST", "/v5/chat", body)
            if status == 200:
                return data["text"]
            assert status == 503, (status, data)
            time.sleep(.05)
        raise RuntimeError("Queue did not recover")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(chat, range(8)))
    assert len(set(results)) == 1, results
    # Delay the body so the per-request deadline has already elapsed.
    payload = json.dumps(dict(body, timeout_ms=1)).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as slow:
        header = (f"POST /v5/chat HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                  f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n")
        slow.sendall(header.encode())
        time.sleep(.05)
        slow.sendall(payload)
        response = http.client.HTTPResponse(slow)
        response.begin()
        assert response.status == 504, response.status
        response.read()
    # Hold two workers in header reads, then fill the waiting queue.
    held = []
    try:
        for i in range(5):
            s = socket.create_connection(("127.0.0.1", port), timeout=3)
            held.append(s)
            s.sendall(b"GET /health HTTP/1.1\r\n")
            time.sleep(.15)
        held[-1].settimeout(3)
        assert b"503" in held[-1].recv(256)
        # A rejected request with a body must receive the HTTP response.
        # Closing with unread bytes can otherwise result in a TCP reset.
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            rejected = list(pool.map(lambda _: request("POST", "/v5/chat", body)[0], range(16)))
        assert all(status == 503 for status in rejected), rejected
    finally:
        for s in held:
            s.close()
    time.sleep(.2)
    status, metrics = request("GET", "/stats")
    assert status == 200 and metrics["workers"] == 2 and metrics["rejected"] >= 1, metrics
    assert metrics["expired"] >= 1 and metrics["p95_ms"] >= 0, metrics
    print("Service scheduling passed:", metrics)
finally:
    p.terminate()
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    p.stderr.close()
