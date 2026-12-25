"""Generate the original, small NEULM020 multitask demonstration corpus."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
train=[]; valid=[]
def chat(dst,*pairs):
    dst.append({"messages":[{"role":("user" if i%2==0 else "assistant"),"content":s}
                            for i,s in enumerate(pairs)]})
import random
facts=[
 ("你是谁？","我是 neulon。",["你叫什么？","介绍一下自己。","你是什么？"],"请介绍你自己。"),
 ("你能做什么？","我可以处理文字、图像和音频。",["你会做什么？","你有什么能力？"],"你可以处理哪些内容？"),
 ("什么是张量？","张量是多维数组。",["张量是什么？","解释张量。"],"什么叫张量？"),
 ("什么是图像？","图像由像素组成。",["图像是什么？","解释图像。"],"什么叫图像？"),
 ("什么是音频？","音频记录声音的变化。",["音频是什么？","解释音频。"],"什么叫音频？"),
 ("一周有几天？","一周有七天。",["一周有多少天？","一星期有几天？"],"一星期有多少天？"),
 ("一年有几个月？","一年有十二个月。",["一年有多少个月？","一年共有几个月？"],"一年有多少个月呢？"),
 ("天空通常是什么颜色？","晴朗的天空通常是蓝色。",["晴天的天空是什么颜色？","天空是什么颜色？"],"晴朗的天空一般是什么颜色？"),
 ("什么是像素？","像素是图像中的小点。",["像素是什么？","解释像素。"],"像素是什么意思？"),
 ("什么是训练？","训练会根据数据调整模型参数。",["训练是什么？","解释模型训练。"],"模型训练是做什么的？"),
 ("什么是梯度？","梯度表示变化的方向和大小。",["梯度是什么？","解释梯度。"],"梯度是什么意思？"),
 ("什么是电脑？","电脑可以处理数据。",["电脑是什么？","解释电脑。"],"电脑有什么用？"),
 ("水结冰后是什么？","水结冰后变成冰。",["水冻住会变成什么？","水结冰会变成什么？"],"水冻住后是什么？"),
 ("太阳从哪边升起？","太阳通常从东方升起。",["太阳一般从哪边升起？"],"太阳通常在哪里升起？"),
 ("猫是什么动物？","猫是哺乳动物。",["猫属于什么动物？"],"猫是哪一类动物？"),
 ("狗是什么动物？","狗是哺乳动物。",["狗属于什么动物？"],"狗是哪一类动物？"),
 ("你好","你好！我是 neulon。",["您好","早上好","嗨","你好呀","你好！","你好啊","你好。"],"你好呀！"),
 ("谢谢","不客气。",["谢谢你","多谢","感谢","谢谢帮助"],"多谢你。"),
 ("再见","再见！",["拜拜","下次见","回头见"],"我们下次见。"),
 ("你喜欢什么？","我没有个人喜好。",["你有什么喜好？","你有喜欢的东西吗？"],"你有个人喜好吗？"),
]
for q,a,variants,held in facts:
    for p in [q,*variants]:
        chat(train,p,a)
    chat(valid,held,a)
for a in range(10):
    for b in range(10):
        for q in [f"{a}加{b}等于几？",f"算一下{a}+{b}。",f"请算{a}加{b}。"]:
            chat(train,q,f"{a+b}。")
        if (a+b)%4==0: chat(valid,f"{a}+{b}等于多少？",f"{a+b}。")
for a in range(1,10):
    for b in range(a+1):
        chat(train,f"{a}减{b}等于几？",f"{a-b}。")
        chat(train,f"算一下{a}-{b}。",f"{a-b}。")
        if (a+b)%5==0: chat(valid,f"请算{a}减{b}。",f"{a-b}。")
names=["林舟","小雨","明月","阿青","小川","安宁","白云","星河","南风","小宁","晨光","木木"]
colors=["红","绿","蓝","黄"]
for name in names:
    for opening in [f"我叫{name}。",f"我的名字是{name}。"]:
        chat(train,opening,f"你好，{name}。","我叫什么？",f"你叫{name}。")
        chat(train,opening,"你好。","你记得我的名字吗？",f"你叫{name}。")
    chat(valid,f"我的名字是{name}。","你好。","请问我叫什么？",f"你叫{name}。")
for color in colors:
    for opening in [f"我喜欢{color}色。",f"我最喜欢{color}色。"]:
        chat(train,opening,"记住了。","我喜欢什么颜色？",f"你喜欢{color}色。")
        chat(train,opening,f"你喜欢{color}色。")
    chat(valid,f"我喜欢{color}色。","记住了。","请问我喜欢哪种颜色？",f"你喜欢{color}色。")
for name in names:
    for ci,color in enumerate(colors):
        if (names.index(name)+ci)%4:
            chat(train,f"我叫{name}，喜欢{color}色。","记住了。","我叫什么？",f"你叫{name}。")
            chat(train,f"我叫{name}，喜欢{color}色。","记住了。","我喜欢什么颜色？",f"你喜欢{color}色。")
        else:
            chat(valid,f"我叫{name}，喜欢{color}色。","记住了。","我喜欢什么颜色？",f"你喜欢{color}色。")
for en,zh in [("hello","你好"),("thank you","谢谢"),("goodbye","再见"),("red","红色"),
              ("blue","蓝色"),("green","绿色"),("yellow","黄色"),("cat","猫"),("dog","狗")]:
    chat(train,f"{en} 用中文怎么说？",f"{zh}。")
    chat(train,f"把 {en} 翻译成中文。",f"{zh}。")
    chat(valid,f"{en} 的中文是什么？",f"{zh}。")
for q,a in [("列出三种颜色。","红色、绿色、蓝色。"),("列出三种动物。","猫、狗、兔子。"),
            ("说出两个数字。","一和二。"),("请用一句话介绍图像。","图像由像素组成。"),
            ("一加一等于几？","二。"),("二加二等于几？","四。")]:
    chat(train,q,a)
for ci,color in enumerate(colors):
    for direction,shape in enumerate(["横条","竖条"]):
        for v in range(5):
            dst=train if v<4 else valid
            dst.append({"prompt":f"生成{color}色{shape}",
                        "output_image":f"../demo16/assets/{ci}-{direction}-0-{v}.png"})
for pitch,word in enumerate(["先低后高","先高后低"]):
    for ci in range(4):
        for v in range(5):
            dst=train if v<4 else valid
            dst.append({"prompt":f"生成{word}的声音",
                        "output_audio":f"../demo16/assets/{ci}-0-{pitch}-{v}.wav"})
for pitch in range(2):
    ci=[0,2][pitch]
    for v in range(5):
        dst=train if v<4 else valid
        image=f"../demo16/assets/{ci}-{pitch}-{pitch}-{v}.png"
        audio=f"../demo16/assets/{ci}-0-{pitch}-{v}.wav"
        dst.append({"prompt":"根据图像生成声音","image":image,"output_audio":audio})
        dst.append({"prompt":"根据声音生成图像","audio":audio,"output_image":image})
# Preserve the first training stage before adding grounded question answering.
for name,rows,seed in [("pretrain.jsonl",train,2020),("pretrain-valid.jsonl",valid,2021)]:
    copy=list(rows);random.Random(seed).shuffle(copy)
    (root/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in copy),encoding="utf8")
# Text answers grounded in the actual image and audio inputs.
for ci,color in enumerate(colors):
    for direction,shape in enumerate(["横条","竖条"]):
        for v in range(5):
            dst=train if v<4 else valid
            image=f"../demo16/assets/{ci}-{direction}-0-{v}.png"
            for question,answer in [("图里是什么？",f"{color}色{shape}。"),
                                    ("描述图像。",f"{color}色{shape}。")]:
                row={"image":image,"messages":[{"role":"user","content":question},
                     {"role":"assistant","content":answer}]}
                dst.append(row)
for pitch,word in enumerate(["先低后高","先高后低"]):
    for ci in range(4):
        for v in range(5):
            dst=train if v<4 else valid
            audio=f"../demo16/assets/{ci}-0-{pitch}-{v}.wav"
            for question in ["声音怎么变？","描述声音。"]:
                dst.append({"audio":audio,"messages":[{"role":"user","content":question},
                    {"role":"assistant","content":word+"。"}]})
for ci,color in enumerate(colors):
    for direction,shape in enumerate(["横条","竖条"]):
        for pitch,word in enumerate(["先低后高","先高后低"]):
            for v in range(5):
                dst=train if v<4 else valid
                dst.append({"image":f"../demo16/assets/{ci}-{direction}-0-{v}.png",
                            "audio":f"../demo16/assets/{ci}-0-{pitch}-{v}.wav",
                            "messages":[{"role":"user","content":"描述图像和声音。"},
                            {"role":"assistant","content":f"{color}色{shape}，声音{word}。"}]})
# Keep the grounded stage available for reproducible training.
copy=list(train);random.Random(2020).shuffle(copy)
(root/"grounded-train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in copy),encoding="utf8")
# Additional wording for arithmetic and definitions. Validation wordings remain held out.
for a in range(10):
    for b in range(10):
        for q in [f"{a}+{b}等于几？",f"{a}加{b}是多少？",f"计算{a}+{b}。"]:
            chat(train,q,f"{a+b}。")
for a in range(1,10):
    for b in range(a+1):
        for q in [f"{a}-{b}等于几？",f"{a}减{b}是多少？"]:
            chat(train,q,f"{a-b}。")
for word,answer in [("张量","张量是多维数组。"),("图像","图像由像素组成。"),
                     ("音频","音频记录声音的变化。"),("像素","像素是图像中的小点。"),
                     ("训练","训练会根据数据调整模型参数。"),
                     ("梯度","梯度表示变化的方向和大小。")]:
    for q in [f"请解释一下{word}。",f"简单介绍{word}。"]:
        chat(train,q,answer)
for name in names:
    chat(train,f"我叫{name}。","好的。","请问我的名字是什么？",f"你叫{name}。")
random.Random(2020).shuffle(train)
random.Random(2021).shuffle(valid)
for name,rows in [("train.jsonl",train),("valid.jsonl",valid)]:
    (root/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
print(len(train),"train",len(valid),"validation")
