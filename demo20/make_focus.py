"""Generate additional original synthetic image/audio examples for fine-tuning."""
from pathlib import Path
import json, math, random, struct, wave, zlib
root=Path(__file__).resolve().parent
assets=root/"focus-assets"
assets.mkdir(exist_ok=True)
palette=[(225,38,42),(38,210,65),(40,68,229),(225,205,35)]
colors=["红","绿","蓝","黄"]
def chunk(tag,data):
    return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
def image(path,rgb,vertical,seed):
    rng=random.Random(seed)
    width=rng.randrange(2,8)
    start=rng.randrange(17-width)
    shade=tuple(max(0,min(255,c+rng.randrange(-20,21))) for c in rgb)
    bg=tuple(rng.randrange(8,44) for _ in range(3))
    raw=bytearray()
    for y in range(16):
        raw.append(0)
        for x in range(16):
            p=x if vertical else y
            raw.extend(shade if start<=p<start+width else bg)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",16,16,8,2,0,0,0))+
                     chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))
def audio(path,rising,seed):
    rng=random.Random(seed)
    low,high=rng.randrange(200,450),rng.randrange(800,1450)
    phase=rng.random()*2*math.pi
    raw=bytearray()
    for hz in ((low,high) if rising else (high,low)):
        for i in range(1280):
            amp=min(1.,i/80,(1279-i)/80)
            raw.extend(struct.pack("<h",int(17000*amp*math.sin(phase))))
            phase=(phase+2*math.pi*hz/16000)%(2*math.pi)
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"))
        f.writeframes(raw)
rows=[json.loads(s) for s in (root/"final-train.jsonl").read_text(encoding="utf8").splitlines()]
def qa(question,answer,**media):
    rows.append({"messages":[{"role":"user","content":question},
                              {"role":"assistant","content":answer}],**media})
for color,rgb in enumerate(palette):
    for direction in range(2):
        for pitch in range(2):
            for variant in range(24):
                seed=130000+color*10000+direction*1000+pitch*100+variant
                png=f"{color}-{direction}-{pitch}-{variant}.png"
                wav=f"{color}-{direction}-{pitch}-{variant}.wav"
                image(assets/png,rgb,bool(direction),seed)
                audio(assets/wav,not pitch,seed+111)
                ip="focus-assets/"+png
                ap="focus-assets/"+wav
                shape="竖条" if direction else "横条"
                sound="先高后低" if pitch else "先低后高"
                qa("图里是什么？",f"{colors[color]}色{shape}。",image=ip)
                qa("声音怎么变？",sound+"。",audio=ap)
                qa("描述图像和声音",f"{colors[color]}色{shape}，声音{sound}。",image=ip,audio=ap)
                if (color,direction,pitch) in [(0,0,0),(2,1,1)]:
                    rows.append({"prompt":"根据图像生成声音","image":ip,"output_audio":ap})
                    rows.append({"prompt":"根据声音生成图像","audio":ap,"output_image":ip})
random.Random(2025).shuffle(rows)
(root/"focus-train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
print(len(rows),"fine-tuning records")
