"""Generate varied synthetic media for robust NEULM020 training and validation."""
from pathlib import Path
import json, math, random, struct, wave, zlib
root=Path(__file__).resolve().parent
assets=root/"aug-assets";assets.mkdir(exist_ok=True)
colors=[(225,38,42),(38,210,65),(40,68,229),(225,205,35)]
names=["红","绿","蓝","黄"]
def chunk(tag,data):
    return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
def image(path,rgb,vertical,seed):
    rng=random.Random(seed)
    width=rng.randrange(2,6);start=rng.randrange(1,16-width)
    shade=[max(0,min(255,c+rng.randrange(-15,16))) for c in rgb]
    bg=[rng.randrange(12,35) for _ in range(3)]
    raw=bytearray()
    for y in range(16):
        raw.append(0)
        for x in range(16):
            coord=x if vertical else y
            raw.extend(shade if start<=coord<start+width else bg)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",16,16,8,2,0,0,0))+
                     chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))
def audio(path,rising,seed):
    rng=random.Random(seed);low=rng.randrange(210,421);high=rng.randrange(820,1350)
    phase=rng.random()*2*math.pi;raw=bytearray()
    for hz in ((low,high) if rising else (high,low)):
        for i in range(1280):
            amp=min(1.,i/80,(1279-i)/80)
            raw.extend(struct.pack("<h",int(17500*amp*math.sin(phase))))
            phase=(phase+2*math.pi*hz/16000)%(2*math.pi)
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(raw)
train=[json.loads(s) for s in (root/"train.jsonl").read_text(encoding="utf8").splitlines()]
valid=[json.loads(s) for s in (root/"valid.jsonl").read_text(encoding="utf8").splitlines()]
for ci,rgb in enumerate(colors):
    for direction in range(2):
        for pitch in range(2):
            for variant in range(8):
                seed=42000+ci*1000+direction*100+pitch*10+variant
                tag=f"{ci}-{direction}-{pitch}-{variant}"
                ip=assets/(tag+".png");ap=assets/(tag+".wav")
                image(ip,rgb,direction==1,seed);audio(ap,pitch==0,seed+99)
                dst=train if variant<6 else valid
                imagepath="aug-assets/"+ip.name;audiopath="aug-assets/"+ap.name
                shape="竖条" if direction else "横条";word="先高后低" if pitch else "先低后高"
                def qa(q,a,**media):
                    dst.append({"messages":[{"role":"user","content":q},
                                            {"role":"assistant","content":a}],**media})
                qa("图里是什么？",f"{names[ci]}色{shape}。",image=imagepath)
                qa("声音怎么变？",word+"。",audio=audiopath)
                qa("描述图像和声音",f"{names[ci]}色{shape}，声音{word}。",image=imagepath,audio=audiopath)
                # Preserve the unambiguous red/rising and blue/falling pairing.
                if (ci,direction,pitch) in [(0,0,0),(2,1,1)]:
                    dst.append({"prompt":"根据图像生成声音","image":imagepath,"output_audio":audiopath})
                    dst.append({"prompt":"根据声音生成图像","audio":audiopath,"output_image":imagepath})
random.Random(2022).shuffle(train);random.Random(2023).shuffle(valid)
for name,rows in [("augmented-train.jsonl",train),("augmented-valid.jsonl",valid)]:
    (root/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
print(len(train),"train",len(valid),"validation")
