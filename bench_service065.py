"""Measure local /v5/chat end-to-end latency and throughput."""
import argparse
import concurrent.futures
import http.client
import json
import math
import statistics
import time

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8713)
parser.add_argument("--requests", type=int, default=32)
parser.add_argument("--concurrency", type=int, default=2)
parser.add_argument("--warmup", type=int, default=2)
parser.add_argument("--max-tokens", type=int, default=32)
parser.add_argument("--timeout-ms", type=int, default=30000)
parser.add_argument("--prompt", default="你好")
a = parser.parse_args()
if not (1024 <= a.port <= 65535 and 1 <= a.requests <= 10000 and
        1 <= a.concurrency <= 64 and 0 <= a.warmup <= 100 and
        1 <= a.max_tokens <= 512 and 1 <= a.timeout_ms <= 600000):
    parser.error("invalid port, request count, concurrency, warmup, token limit or timeout")
body = json.dumps({"messages": [{"role": "user", "content": a.prompt}],
                   "max_tokens": a.max_tokens, "timeout_ms": a.timeout_ms},
                  ensure_ascii=False).encode()

def run(_):
    start = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=a.timeout_ms / 1000 + 5)
    try:
        conn.request("POST", "/v5/chat", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        status = response.status
    except (OSError, http.client.HTTPException):
        status = 0
    finally:
        conn.close()
    return status, (time.perf_counter() - start) * 1000

for _ in range(a.warmup):
    run(None)
start = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
    results = list(pool.map(run, range(a.requests)))
elapsed = time.perf_counter() - start
latencies = sorted(ms for _, ms in results)
def percentile(p):
    return latencies[max(0, math.ceil(p * len(latencies)) - 1)]
statuses = {}
for status, _ in results:
    statuses[str(status)] = statuses.get(str(status), 0) + 1
print(json.dumps({"requests": a.requests, "concurrency": a.concurrency,
                  "max_tokens": a.max_tokens, "elapsed_seconds": elapsed,
                  "successful_requests_per_second": statuses.get("200", 0) / elapsed,
                  "mean_ms": statistics.mean(latencies), "p50_ms": percentile(.5),
                  "p95_ms": percentile(.95), "p99_ms": percentile(.99),
                  "status_counts": statuses}, ensure_ascii=False, indent=2))
raise SystemExit(0 if statuses.get("200") == a.requests else 1)
