"""Generate small, deterministic synthetic files for testing the 050 pipeline."""
import argparse
import json
import math
import struct
import wave
import zlib
from pathlib import Path


def png(path, width, height, variant):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    pixels = bytearray()
    for y in range(height):
        pixels.append(0)
        for x in range(width):
            color = (220, 40 + y % 20, 35) if variant == 0 else (35, 60 + x % 30, 220)
            pixels.extend(color)
    data = b"\x89PNG\r\n\x1a\n"
    data += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    data += chunk(b"IDAT", zlib.compress(bytes(pixels))) + chunk(b"IEND", b"")
    path.write_bytes(data)


def wav(path, frequency, seconds):
    rate = 16000
    frames = bytearray()
    for i in range(round(rate * seconds)):
        value = round(10000 * math.sin(2 * math.pi * frequency * i / rate))
        frames.extend(struct.pack("<h", value))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(frames)


def make(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for split, shift in (("train", 0), ("valid", 1)):
        rows = []
        for i in range(2):
            image = f"{split}-{i}.png"
            audio = f"{split}-{i}.wav"
            png(root / image, 72 + shift, 16, i)
            wav(root / audio, (330 if i == 0 else 660) + shift * 5, .72)
            base = {"source": f"{split}-recording-{i}", "license": "synthetic-generated"}
            color, tone = ("红色", "低音") if i == 0 else ("蓝色", "高音")
            rows.extend([
                dict(base, task="image_class", image=image, label=color),
                dict(base, task="audio_class", audio=audio, label=tone),
                dict(base, task="transcribe", audio=audio, text="一" if i == 0 else "二"),
                dict(base, task="caption", image=image, text=f"一张{color}图片。"),
                dict(base, task="vqa", image=image, question="这是什么颜色？", text=color),
                dict(base, task="chat", question=f"说出第{i + 1}个颜色", text=color),
                dict(base, task="generate_image", image=image, prompt=f"生成{color}图片"),
                dict(base, task="generate_audio", audio=audio, prompt=f"生成{tone}"),
            ])
        (root / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    wav(root / "long.wav", 440, 5.4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    make(parser.parse_args().directory)
