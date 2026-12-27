"""Compare a 0.6.9–0.6.12 optimization with its reference path."""
import argparse
import json
import os
import statistics
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--cli", default="neulon-cli.exe")
p.add_argument("--model", required=True)
p.add_argument("--feature", choices=("prefill", "sampler", "barriers"), default="prefill")
p.add_argument("--prompt", default="请介绍语言、图像和音频模型的基本工作原理。")
p.add_argument("--tokens", type=int, default=16)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--iterations", type=int, default=3)
a = p.parse_args()
if not (1 <= a.tokens <= 512 and 1 <= a.rounds <= 20 and 1 <= a.iterations <= 30):
    p.error("tokens 1..512, rounds 1..20 and iterations 1..30 are required")
backend = "vulkan" if a.feature == "barriers" else "cpu"
key, values = {"prefill": ("NEULON_PREFILL_ATTN", ("serial", "parallel")),
               "sampler": ("NEULON_SAMPLER_CACHE", ("0", "1")),
               "barriers": ("NEULON_VK_BARRIERS", ("legacy", "grouped"))}[a.feature]
base = {k: v for k, v in os.environ.items() if not k.startswith("NEULON_")}
base.update(NEULON_BACKEND=backend, NEULON_KV_REUSE="0")

def run(args, value):
    proc = subprocess.run([a.cli, *map(str, args)], env=base | {key: value},
                          capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(proc.stdout)

out = [run(["infer-stats50", a.model, a.prompt, "--max-tokens", a.tokens], v) for v in values]
if out[0]["text"] != out[1]["text"] or any(x["cache"]["last_backend"] != backend for x in out):
    raise SystemExit("Outputs or backends differ. No comparable timing reported.")
samples = {v: [] for v in values}
counts = {v: [] for v in values}
for i in range(a.rounds):
    for v in values if i % 2 == 0 else reversed(values):
        r = run(["bench50", a.model, a.prompt, "--max-tokens", a.tokens,
                 "--warmup", 1, "--iterations", a.iterations], v)
        samples[v].append(r["mean_seconds"])
        counts[v].append(r["generated_tokens"])
if counts[values[0]] != counts[values[1]]:
    raise SystemExit("Generated token counts differ.")
medians = {v: statistics.median(s) for v, s in samples.items()}
print(json.dumps({"feature": a.feature, "backend": backend, "output_parity": True,
                  "median_seconds": medians, "round_seconds": samples,
                  "speedup": medians[values[0]] / medians[values[1]] if medians[values[1]] else None,
                  "generated_tokens": counts}, ensure_ascii=False, indent=2))
