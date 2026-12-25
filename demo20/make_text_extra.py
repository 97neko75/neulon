"""Add original Chinese QA, arithmetic and compositional dialogue examples."""
from pathlib import Path
import json, random
root=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (root/"augmented-train.jsonl").read_text(encoding="utf8").splitlines()]
def chat(*turns):
    rows.append({"messages":[{"role":"user" if i%2==0 else "assistant","content":t}
                             for i,t in enumerate(turns)]})
facts=[
 ("张量","张量是多维数组。"),("图像","图像由像素组成。"),("音频","音频记录声音的变化。"),
 ("像素","像素是图像中的小点。"),("梯度","梯度表示变化的方向和大小。"),
 ("训练","训练会根据数据调整模型参数。"),("模型","模型是对数据规律的表示。"),
 ("参数","参数是模型训练时调整的数值。"),("函数","函数把输入映射到输出。"),
 ("向量","向量是一组有顺序的数。"),("矩阵","矩阵是按行和列排列的数表。"),
 ("概率","概率描述事件发生的可能性。"),("平均值","平均值等于总和除以数量。"),
 ("平方","一个数的平方是它乘以自身。"),("分数","分数可以表示整体的一部分。"),
 ("整数","整数包括负数、零和正数。"),("计算机","计算机可以处理和存储数据。"),
 ("内存","内存保存程序运行时使用的数据。"),("文件","文件是存储在设备上的数据集合。"),
 ("文件夹","文件夹可以组织文件和子文件夹。"),("程序","程序是计算机执行的一组指令。"),
 ("编译","编译把源代码转换成另一种可执行形式或中间形式。"),
 ("线程","线程是程序中可被调度执行的序列。"),("网络","网络连接设备以交换数据。"),
 ("像素点","像素点是数字图像中的基本组成点。"),("声音","声音由振动产生并传播。"),
 ("频率","频率表示每秒重复的次数。"),("采样率","采样率表示每秒采集的样本数。"),
 ("颜色","颜色可以用红绿蓝等分量表示。"),("时间","时间可以用秒、分和小时度量。"),
 ("太阳","太阳是太阳系的恒星。"),("地球","地球是太阳系的一颗行星。"),
 ("月亮","月亮是地球的天然卫星。"),("水","水可以呈液态、固态和气态。"),
 ("冰","冰是固态的水。"),("蒸汽","水蒸气是气态的水。"),
 ("猫","猫是哺乳动物。"),("狗","狗是哺乳动物。"),
 ("鸟","鸟是有羽毛的脊椎动物。"),("植物","许多植物利用光合作用制造有机物。"),
 ("一年","一年通常有十二个月。"),("一周","一周有七天。"),
 ("一天","一天有二十四小时。"),("一小时","一小时有六十分钟。"),
 ("红色","红色是可见光的一种颜色。"),("蓝色","蓝色是可见光的一种颜色。"),
]
for word,answer in facts:
    for q in [f"{word}是什么？",f"什么是{word}？",f"解释一下{word}。",f"请介绍{word}。",
              f"能讲讲{word}吗？",f"简单说说{word}。"]:
        chat(q,answer)
for a in range(10):
    for b in range(10):
        chat(f"请计算{a}加{b}。",f"{a+b}。")
        chat(f"{a}加上{b}等于几？",f"{a+b}。")
        if a>=b:
            chat(f"{a}减去{b}等于几？",f"{a-b}。")
# Copy names across turns with many combinations and held-out name combinations.
syllables=["林","白","小","明","青","安","星","雨","川","月","云","风"]
given=["舟","宁","河","雨","光","云","川","月","木","山","青","风"]
for i,family in enumerate(syllables):
    for j,name in enumerate(given):
        if (i*7+j*3)%5==0: continue
        full=family+name
        chat(f"我叫{full}。","你好。","我叫什么？",f"你叫{full}。")
        chat(f"我的名字是{full}。",f"你好，{full}。","请说出我的名字。",f"你叫{full}。")
for q,a in [("你好啊","你好！我是 neulon。"),("请问你是谁","我是 neulon。"),
            ("你能做哪些事情？","我可以处理文字、图像和音频。"),
            ("你喜欢什么","我没有个人喜好。"),("非常感谢","不客气。"),
            ("再见啦","再见！"),("晚安","晚安！")]:
    chat(q,a)
random.Random(2024).shuffle(rows)
(root/"final-train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
print(len(rows),"training records")
