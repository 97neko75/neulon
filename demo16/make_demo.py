"""Build deterministic RGB and PCM signal fixtures for the AV16 smoke dataset."""
from pathlib import Path
import json, math, random, struct, wave, zlib

root = Path(__file__).resolve().parent
assets = root / "assets"
assets.mkdir(exist_ok=True)
colors = {"红": (225, 38, 42), "绿": (38, 210, 65),
          "蓝": (40, 68, 229), "黄": (225, 205, 35)}

def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)

def png(path, rgb, horizontal, variation):
    rng = random.Random(variation)
    color = tuple(max(0, min(255, c + rng.randrange(-10, 11))) for c in rgb)
    center = 6 + variation % 4
    rows = bytearray()
    for y in range(16):
        rows.append(0)
        for x in range(16):
            coord = y if horizontal else x
            rows.extend(color if center <= coord < center + 3 else (20, 23, 26))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" +
                     chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))

def signal(path, rising, variation):
    # Two stationary frequency intervals are DSP test vectors.
    rate, n = 16000, 1280
    low, high = 280 + variation * 9, 950 + variation * 13
    frequencies = (low, high) if rising else (high, low)
    data = bytearray()
    phase = 0.
    for f in frequencies:
        for i in range(n):
            envelope = min(1., i / 80, (n - 1 - i) / 80)
            value = int(18000 * envelope * math.sin(phase))
            phase = (phase + 2 * math.pi * f / rate) % (2 * math.pi)
            data.extend(struct.pack("<h", value))
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(data)

train, valid = [], []
for ci, (name, rgb) in enumerate(colors.items()):
    for direction in range(2):
        for pitch in range(2):
            for variant in range(5):
                tag = f"{ci}-{direction}-{pitch}-{variant}"
                image, audio = assets / (tag + ".png"), assets / (tag + ".wav")
                png(image, rgb, direction == 0, 100 + ci * 20 + variant)
                signal(audio, pitch == 0, variant + ci)
                prompt = ["描述图像和声音", "请描述图像和声音。", "图像和声音是什么样的？",
                          "描述图像和声音", "描述图像和声音"][variant]
                answer = f"{name}色{'横条' if direction == 0 else '竖条'}，声音先{'低后高' if pitch == 0 else '高后低'}。"
                row = dict(prompt=prompt, answer=answer, image="assets/" + image.name,
                           audio="assets/" + audio.name)
                target = train if variant < 4 else valid
                row["task"] = "joint"
                target.append(row)
                target.append(dict(task="image", prompt="图里是什么？",
                                   answer=f"{name}色{'横条' if direction == 0 else '竖条'}。",
                                   image="assets/" + image.name))
                target.append(dict(task="audio", prompt="声音怎么变？",
                                   answer=f"先{'低后高' if pitch == 0 else '高后低'}。",
                                   audio="assets/" + audio.name))
text_pairs = [
    ("你好", "你好，我是 neulon。"), ("您好", "你好，我是 neulon。"),
    ("早上好", "早上好！"), ("晚安", "晚安！"),
    ("你是谁？", "我是 neulon。"), ("你叫什么？", "我叫 neulon。"),
    ("谢谢", "不客气。"), ("再见", "再见！"),
    ("一加一等于几？", "一加一等于二。"), ("二加二等于几？", "二加二等于四。"),
    ("几点了？", "我无法读取系统时间，请查看电脑时钟。"),
    ("什么是张量？", "张量是多维数组。"),
    ("什么是训练？", "训练通过数据调整模型参数。"),
    ("你能看图吗？", "载入图像后，我可以尝试描述它。"),
    ("你能听声音吗？", "载入音频后，我可以尝试分析它。"),
]
for _ in range(3):
    train.extend(dict(task="text", prompt=q, answer=a) for q, a in text_pairs)
for animal in ("猫", "狗", "兔子"):
    for _ in range(3):
        train.append(dict(task="dialogue", turns=[f"我喜欢{animal}", "我记住了。",
                                                 "我喜欢什么？", f"你喜欢{animal}。"]))
    for question, answer in text_pairs:
        train.append(dict(task="dialogue", turns=[question, answer, f"我喜欢{animal}",
                                                  "我记住了。", "我喜欢什么？", f"你喜欢{animal}。"]))
        train.append(dict(task="dialogue", turns=[f"我喜欢{animal}", "我记住了。",
                                                  question, answer, "我喜欢什么？", f"你喜欢{animal}。"]))
# Independent questions in a conversation retain their own answers.
for first_q, first_a in text_pairs:
    for second_q, second_a in text_pairs:
        train.append(dict(task="dialogue", turns=[first_q, first_a, second_q, second_a]))
for name, rows in [("train.jsonl", train), ("valid.jsonl", valid)]:
    (root / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
(assets / "example.png").write_bytes((root / valid[0]["image"]).read_bytes())
(assets / "example.wav").write_bytes((root / valid[0]["audio"]).read_bytes())

# Longer conversations for the optional second training phase.
rng = random.Random(9701)
long_rows = list(train)
for i in range(320):
    pairs = rng.sample(text_pairs, rng.randrange(3, 6))
    turns = []
    for q, a in pairs:
        turns.extend((q, a))
    if i % 2 == 0:
        animal = rng.choice(("猫", "狗", "兔子"))
        turns[0:0] = [f"我喜欢{animal}", "我记住了。"]
        turns.extend(("我喜欢什么？", f"你喜欢{animal}。"))
    long_rows.append(dict(task="dialogue", turns=turns))
(root/"train-long.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in long_rows), encoding="utf-8")
