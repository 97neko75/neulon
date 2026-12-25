"""Build a separate synthetic test set and new media fixtures."""
from pathlib import Path
import json, math, random, struct, wave, zlib, sys
root=Path(__file__).resolve().parent
final="--final" in sys.argv
asset_name="final-test-assets" if final else "test-assets"
assets=root/asset_name;assets.mkdir(exist_ok=True)
colors=[(225,38,42),(38,210,65),(40,68,229),(225,205,35)]
names=["红","绿","蓝","黄"]
def chunk(tag,data):
    return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
def image(path,color,vertical,seed):
    rng=random.Random(seed);raw=bytearray()
    shade=tuple(max(0,min(255,c+rng.randrange(-8,9))) for c in color)
    center=4+seed%5
    for y in range(16):
        raw.append(0)
        for x in range(16):
            p=x if vertical else y
            raw.extend(shade if center<=p<center+4 else (21,24,27))
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",16,16,8,2,0,0,0))+
                     chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))
def audio(path,rising,seed):
    rate=16000;n=1280;phase=0.;raw=bytearray()
    low=245+seed%5*7;high=1040+seed%5*11
    for hz in ((low,high) if rising else (high,low)):
        for i in range(n):
            amp=min(1.,i/80,(n-1-i)/80)
            raw.extend(struct.pack("<h",int(17500*amp*math.sin(phase))))
            phase=(phase+2*math.pi*hz/rate)%(2*math.pi)
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,rate,0,"NONE","not compressed"));f.writeframes(raw)
rows=[]
def chat(q,a,**media):
    rows.append({"messages":[{"role":"user","content":q},{"role":"assistant","content":a}],**media})
def memory(opening,answer,q,final):
    rows.append({"messages":[{"role":"user","content":opening},{"role":"assistant","content":answer},
                             {"role":"user","content":q},{"role":"assistant","content":final}]})
questions=[
 ("请问你叫什么名字？","我是 neulon。"),("请介绍一下你的能力。","我可以处理文字、图像和音频。"),
 ("张量究竟是什么？","张量是多维数组。"),("图像由什么组成？","图像由像素组成。"),
 ("音频指的是什么？","音频记录声音的变化。"),("训练模型会改变什么？","训练会根据数据调整模型参数。"),
 ("梯度有什么含义？","梯度表示变化的方向和大小。"),("一周总共有多少天？","一周有七天。"),
 ("一年的月份数是多少？","一年有十二个月。"),("水冻结以后会怎样？","水结冰后变成冰。"),
 ("请说说像素是什么。","像素是图像中的小点。"),("猫属于哪一类动物？","猫是哺乳动物。"),
 ("你好，见到你很高兴。","你好！我是 neulon。"),("非常感谢你。","不客气。"),
 ("你有自己的喜好吗？","我没有个人喜好。")]
if final:
    questions=[
      ("请告诉我你的名称。","我是 neulon。"),("请说说你能处理什么。","我可以处理文字、图像和音频。"),
      ("张量的定义是什么？","张量是多维数组。"),("什么构成了图像？","图像由像素组成。"),
      ("声音数据是什么？","音频记录声音的变化。"),("梯度是用来表示什么的？","梯度表示变化的方向和大小。"),
      ("每周有多少天？","一周有七天。"),("一年包含多少个月？","一年有十二个月。"),
      ("水变成固体后叫什么？","水结冰后变成冰。"),("猫属于哺乳动物吗？","猫是哺乳动物。"),
      ("很高兴认识你。","你好！我是 neulon。"),("非常感谢。","不客气。")]
for q,a in questions: chat(q,a)
for a,b in [(2,4),(6,3),(9,2),(4,7),(8,1),(0,5),(7,8),(3,6),(5,5),(9,9)]:
    q=f"请给出{a}加{b}的结果。" if final else f"请计算{a}+{b}的结果。"
    chat(q,f"{a+b}。")
for a,b in [(9,4),(7,2),(6,1),(8,6),(5,3)]:
    q=f"请给出{a}减{b}的结果。" if final else f"请计算{a}-{b}的结果。"
    chat(q,f"{a-b}。")
for name in (["云舟","青禾","星雨","清河","白露","林间"] if final else ["林舟","小雨","明月","阿青","青禾","远山"]):
    opening=f"我的名字叫{name}。" if final else f"我叫{name}。"
    question="还记得我叫什么吗？" if final else "你记得我的名字吗？"
    memory(opening,"你好。",question,f"你叫{name}。")
for color in names:
    memory(f"我最喜欢{color}色。","记住了。","我喜欢哪种颜色？",f"你喜欢{color}色。")
for ci,color in enumerate(colors):
    for direction in range(2):
        for pitch in range(2):
            tag=f"{ci}-{direction}-{pitch}-7"
            png=assets/(tag+".png");wav=assets/(f"{ci}-0-{pitch}-7.wav")
            image(png,color,direction==1,730+ci*31+direction*7+pitch+(401 if final else 0))
            audio(wav,pitch==0,910+ci*7+pitch+(501 if final else 0))
            ip=asset_name+"/"+png.name;ap=asset_name+"/"+wav.name
            shape="竖条" if direction else "横条";word="先高后低" if pitch else "先低后高"
            chat("图里是什么？",f"{names[ci]}色{shape}。",image=ip)
            chat("声音怎么变？",word+"。",audio=ap)
            chat("描述图像和声音",f"{names[ci]}色{shape}，声音{word}。",image=ip,audio=ap)
            rows.append({"prompt":"根据图像生成声音","image":ip,"output_audio":ap})
            rows.append({"prompt":"根据声音生成图像","audio":ap,"output_image":ip})
if final:
    for ci,color in enumerate(names):
        for direction,shape in enumerate(["横条","竖条"]):
            rows.append({"prompt":f"生成{color}色{shape}",
                         "output_image":f"{asset_name}/{ci}-{direction}-0-7.png"})
    for pitch,word in enumerate(["先低后高","先高后低"]):
        rows.append({"prompt":f"生成{word}的声音",
                     "output_audio":f"{asset_name}/0-0-{pitch}-7.wav"})
(root/("final-test.jsonl" if final else "test.jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
print(len(rows),"test records")
