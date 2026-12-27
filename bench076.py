"""Compare CPU generation on local full and packed models."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="Original model directory")
    p.add_argument("--packed", type=Path, action="append", default=[])
    p.add_argument("--prompt", default="Hello, what is neulon?")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--iterations", type=int, default=3)
    a = p.parse_args()
    if not (1 <= a.tokens <= 512 and 1 <= a.threads <= 32 and 1 <= a.iterations <= 30):
        p.error("Invalid tokens, threads or iterations")
    results = []
    for model in [a.model, *a.packed]:
        for profile in ("balanced", "low"):
            env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_THREADS=str(a.threads),
                       NEULON_MEMORY_PROFILE=profile, NEULON_KV_FORMAT="auto")
            command = [str(a.cli.resolve()), "bench50", str(model.resolve()), a.prompt,
                       "--max-tokens", str(a.tokens), "--warmup", "1", "--iterations", str(a.iterations)]
            r = subprocess.run(command, env=env, text=True, encoding="utf-8", capture_output=True, check=True)
            stats = json.loads(r.stdout)
            results.append({"model": str(model), "profile": profile, "stats": stats})
    print(json.dumps({"platform": platform.platform(), "threads": a.threads,
                      "prompt": a.prompt, "max_tokens": a.tokens, "results": results},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
