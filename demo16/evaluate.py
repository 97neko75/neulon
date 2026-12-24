"""Exact-match evaluation of held-out synthetic image/audio fixtures."""
from pathlib import Path
import json, subprocess, sys
root = Path(__file__).resolve().parent
cli = Path(sys.argv[1]).resolve()
def normalized(s):
    return "".join(chr(ord(c)-0xfee0) if 0xff01 <= ord(c) <= 0xff5e else c for c in s)
scores = {}
for line in (root/"valid.jsonl").read_text(encoding="utf8").splitlines():
    r = json.loads(line)
    args = [str(cli), "ask", r["prompt"], "--model", str(root/"model"), "--penalty", "1"]
    for key in ("image", "audio"):
        if key in r:
            args += ["--"+key, str(root/r[key])]
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf8", check=True)
    good = normalized(p.stdout.strip()) == normalized(r["answer"])
    hit, count = scores.get(r["task"], (0, 0))
    scores[r["task"]] = (hit + int(good), count + 1)
    if not good:
        print("mismatch", r["task"], repr(p.stdout.strip()), repr(r["answer"]))
for task, (hit, count) in scores.items():
    print(f"{task}: {hit}/{count}")
if any(hit != count for hit, count in scores.values()):
    sys.exit(1)

# Exchange audio across independently selected image examples.
joint = [json.loads(line) for line in (root/"valid.jsonl").read_text(encoding="utf8").splitlines()
         if json.loads(line)["task"] == "joint"]
for i, row in enumerate(joint):
    other = joint[(i + 5) % len(joint)]
    expected = row["answer"].split("，")[0] + "," + other["answer"].split("，")[1]
    p = subprocess.run([str(cli), "ask", row["prompt"], "--model", str(root/"model"),
                        "--image", str(root/row["image"]), "--audio", str(root/other["audio"]),
                        "--penalty", "1"], capture_output=True, text=True, encoding="utf8", check=True)
    if normalized(p.stdout.strip()) != normalized(expected):
        raise AssertionError(f"crossed media mismatch: {p.stdout!r} {expected!r}")
print(f"crossed media: {len(joint)}/{len(joint)}")

# Multi-turn smoke test. These are training-domain examples.
questions = ["你好", "几点了？", "你是谁？", "我喜欢猫", "我喜欢什么？"]
expected = ["你好，我是 neulon。", "我无法读取系统时间，请查看电脑时钟。", "我是 neulon。",
            "我记住了。", "你喜欢猫。"]
p = subprocess.run([str(cli), "chat", "--model", str(root/"model")],
                   input="\n".join(questions + ["/exit", ""]),
                   capture_output=True, text=True, encoding="utf8", check=True)
answers = [line.split("neulon > ", 1)[1] for line in p.stdout.splitlines() if "neulon > " in line]
if list(map(normalized, answers)) != list(map(normalized, expected)):
    raise AssertionError(f"multi-turn smoke mismatch: {answers}")
print("multi-turn smoke: 5/5")
