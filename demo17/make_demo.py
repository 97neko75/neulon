"""Create deterministic synthesis manifests using the existing AV16 fixtures."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
train,valid=[],[]
colors=["红","绿","蓝","黄"]
for ci,color in enumerate(colors):
    for direction,shape in enumerate(["横条","竖条"]):
        for v in range(5):
            dest=train if v<4 else valid
            # Pitch is independent of image orientation and color.
            image=f"../demo16/assets/{ci}-{direction}-0-{v}.png"
            dest.append(dict(prompt=f"生成{color}色{shape}",image=image))
for pitch,word in enumerate(["先低后高","先高后低"]):
    for ci in range(4):
        for v in range(5):
            dest=train if v<4 else valid
            audio=f"../demo16/assets/{ci}-0-{pitch}-{v}.wav"
            dest.append(dict(prompt=f"生成{word}的声音",audio=audio))
# Paired cross-modal tasks use two deliberately distinct synthetic classes.
for pitch in range(2):
    ci=[0,2][pitch]
    for v in range(5):
        dest=train if v<4 else valid
        image=f"../demo16/assets/{ci}-{pitch}-{pitch}-{v}.png"
        audio=f"../demo16/assets/{ci}-0-{pitch}-{v}.wav"
        dest.append(dict(prompt="根据图像生成声音",input_image=image,audio=audio))
        dest.append(dict(prompt="根据声音生成图像",input_audio=audio,image=image))
for name,rows in [("train.jsonl",train),("valid.jsonl",valid)]:
    (root/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
