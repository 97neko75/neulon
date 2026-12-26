"""Create reproducible, synthetic alignment splits from the bundled AV16 fixtures."""
from pathlib import Path
import json, math, struct, wave
root = Path(__file__).resolve().parent
assets = root / "assets"
assets.mkdir(exist_ok=True)
colors = ["红", "绿", "蓝", "黄"]
def tone(path, rising, seed):
    rate, samples, phase = 16000, 1280, 0.
    low, high = 220 + seed * 7, 850 + seed * 11
    raw = bytearray()
    for hz in ((low, high) if rising else (high, low)):
        for i in range(samples):
            envelope = min(1., i / 80, (samples - 1 - i) / 80)
            raw.extend(struct.pack("<h", int(17000 * envelope * math.sin(phase))))
            phase = (phase + 2 * math.pi * hz / rate) % (2 * math.pi)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(raw)
def write(name, rows):
    (root / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
for name, variants in [("train", range(3)), ("valid", [3]), ("test", [4])]:
    rows = []
    for c, color in enumerate(colors):
        for direction, shape in enumerate(["横条", "竖条"]):
            for v in variants:
                rows.append({"text": f"{color}色{shape}", "image": f"../demo16/assets/{c}-{direction}-0-{v}.png"})
        for pitch, phrase in enumerate(["先低后高的声音", "先高后低的声音"]):
            for v in variants:
                filename = f"tone-{c}-{pitch}-{v}.wav"
                tone(assets / filename, pitch == 0, c * 5 + v)
                rows.append({"text": phrase, "audio": "assets/" + filename})
    write(name + ".jsonl", rows)
for src, dst, limit in [("../demo20/final-train.jsonl", "replay.jsonl", 32),
                        ("../demo20/valid.jsonl", "replay-valid.jsonl", 16)]:
    rows, seen = [], set()
    for line in (root / src).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if set(r) != {"messages"}: continue
        key = json.dumps(r, ensure_ascii=False, sort_keys=True)
        if key in seen: continue
        seen.add(key); rows.append(r)
        if len(rows) == limit: break
    write(dst, rows)
