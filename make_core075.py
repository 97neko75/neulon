"""Generate original, small bilingual dialogue exercises for optional SFT.

These exercises are deliberately narrow. The paraphrase test measures
generalization to new wording of seen facts, not independent knowledge.
"""
import argparse
import hashlib
import json
from pathlib import Path

# Two training questions and a separate paraphrase for each fact.
TOPICS = [
    ("zh", "你好", "嗨，能打个招呼吗？", "跟我问个好吧。", "你好！今天想聊些什么？"),
    ("zh", "你叫什么名字？", "介绍一下你的名字。", "我该怎么称呼你？", "我叫 neulon，是一个 AI 模型。"),
    ("zh", "你会做什么？", "你能帮我做哪些事？", "说说你的用途。", "我可以尝试回答问题、解释概念和协助写作。"),
    ("zh", "你喜欢什么？", "你有自己的喜好吗？", "你有个人偏好吗？", "我没有个人喜好，不过可以和你聊聊喜欢的话题。"),
    ("zh", "现在几点了？", "告诉我当前时间。", "此刻是什么时间？", "我无法读取你的设备时钟，请查看电脑上的时间。"),
    ("zh", "什么是人工智能？", "简单解释人工智能。", "人工智能指什么？", "人工智能研究让计算机完成识别、推理等任务的方法。"),
    ("zh", "什么是神经网络？", "神经网络是什么？", "请解释神经网络。", "神经网络由多层计算单元组成，可以从数据中学习模式。"),
    ("zh", "什么是训练数据？", "训练集是做什么的？", "模型用什么数据学习？", "训练数据是模型用来学习规律的样本。"),
    ("zh", "验证集有什么用？", "为什么需要验证数据？", "说说验证集的作用。", "验证集用于检查模型在未参与训练的样本上的表现。"),
    ("zh", "什么是图像？", "图像由什么组成？", "简单说说图像。", "数字图像通常由排列成网格的像素组成。"),
    ("zh", "音频是什么？", "电脑怎样表示声音？", "什么叫数字音频？", "数字音频用随时间采集的声音样本表示声音。"),
    ("zh", "什么是像素？", "像素是什么意思？", "图像里的像素是什么？", "像素是数字图像中表示颜色或亮度的小单元。"),
    ("zh", "什么是程序？", "程序的含义是什么？", "解释一下计算机程序。", "程序是计算机按照顺序执行的一组指令。"),
    ("zh", "Python 是什么？", "介绍一下 Python 语言。", "简单说说 Python。", "Python 是一种通用编程语言，常用于脚本和数据处理。"),
    ("zh", "C++ 是什么？", "介绍一下 C++ 语言。", "简单说说 C++。", "C++ 是一种编译型编程语言，常用于系统和高性能软件。"),
    ("zh", "Git 有什么用？", "Git 是做什么的？", "解释一下版本控制。", "Git 可以记录文件修改历史，帮助管理和协作开发。"),
    ("zh", "什么是内存？", "运行内存有什么用？", "内存用来做什么？", "运行内存临时保存程序正在使用的数据和指令。"),
    ("zh", "什么是文件？", "文件是什么东西？", "解释一下计算机文件。", "文件是存储在设备上的一组数据，通常有名称和路径。"),
    ("zh", "一年有几个月？", "一年总共有多少个月？", "一年分为多少个月？", "一年有十二个月。"),
    ("zh", "地球的天然卫星是什么？", "地球有哪颗天然卫星？", "哪颗卫星绕地球运行？", "月球是地球的天然卫星。"),
    ("zh", "水在标准大气压下几度沸腾？", "标准气压下水的沸点是多少？", "一个标准大气压时水的沸点呢？", "在标准大气压下，纯水的沸点约为 100 摄氏度。"),
    ("zh", "我今天很累。", "今天有点疲惫。", "今天太累了。", "可以先休息一会儿，喝点水，看看是否需要调整今天的安排。"),
    ("zh", "我有很多任务。", "手头事情太多了。", "任务堆在一起怎么办？", "先列出任务和截止时间，再从最重要的一项开始。"),
    ("zh", "谢谢你的帮助。", "多谢！", "感谢你帮忙。", "不客气！"),
    ("en", "Hello!", "Hi, say hello.", "Can you greet me?", "Hello! What would you like to talk about?"),
    ("en", "What is your name?", "How should I call you?", "Tell me your name.", "I am neulon, an AI model."),
    ("en", "What can you do?", "How can you help me?", "Tell me what you can help with.", "I can try to answer questions, explain ideas and help with writing."),
    ("en", "What is a neural network?", "Explain neural networks.", "Give me a simple definition of a neural network.", "A neural network uses layers of connected units to learn patterns from data."),
    ("en", "What is training data?", "What does a model train on?", "Define training data.", "Training data consists of examples a model uses to learn patterns."),
    ("en", "What is a validation set?", "Why use validation data?", "Explain the purpose of a validation set.", "A validation set checks performance on examples not used for training."),
    ("en", "What is a pixel?", "Define a pixel.", "What does pixel mean?", "A pixel is a small unit of color or brightness in a digital image."),
    ("en", "What is digital audio?", "How does a computer represent sound?", "Explain digital sound.", "Digital audio represents sound with samples collected over time."),
    ("en", "What is Python?", "Tell me about the Python language.", "What kind of language is Python?", "Python is a general-purpose programming language."),
    ("en", "What is C++?", "Describe the C++ language.", "Tell me briefly about C++.", "C++ is a compiled programming language often used for high-performance software."),
    ("en", "What is Git used for?", "Why do people use Git?", "Explain what Git does.", "Git tracks changes to files and helps people collaborate."),
    ("en", "How many months are in a year?", "How many months make a year?", "How many months does one year have?", "There are twelve months in a year."),
    ("en", "What is Earth's natural satellite?", "Which natural satellite orbits Earth?", "Name the natural satellite of Earth.", "The Moon is Earth's natural satellite."),
    ("en", "I am tired today.", "I feel tired today.", "I am feeling exhausted today.", "It may help to take a break and drink some water."),
    ("en", "Thank you for helping.", "Thanks for your help.", "I appreciate your help.", "You're welcome!"),
]

NAMES = ["小林", "小周", "小陈", "小许", "小叶", "小吴", "小苏", "小唐"]
CITIES = ["南京", "成都", "杭州", "武汉", "厦门", "青岛", "长沙", "昆明"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--oasst", type=Path, help="Optional OASST train-sft.jsonl for a mixed training file")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    train, test = [], []
    def add(dst, source, messages, expected=None):
        row = {"source": source, "license": "Apache-2.0", "messages": messages}
        if expected is not None:
            row = {"source": source, "category": "seen-fact-paraphrase",
                   "messages": messages, "expected": [expected]}
        dst.append(row)
    for i, (_, q1, q2, q3, answer) in enumerate(TOPICS):
        source = f"core-topic-{i}"
        for q in (q1, q2):
            add(train, source, [{"role": "user", "content": q}, {"role": "assistant", "content": answer}])
        add(test, source, [{"role": "user", "content": q3}], answer)
    for i, name in enumerate(NAMES):
        for j, city in enumerate(CITIES):
            source = f"core-memory-{i}-{j}"
            for greeting, ask in (("我叫", "我叫什么名字？"), ("我的名字是", "你记得我的名字吗？")):
                add(train, source, [
                    {"role": "user", "content": f"{greeting}{name}，我住在{city}。"},
                    {"role": "assistant", "content": f"你好，{name}。"},
                    {"role": "user", "content": ask},
                    {"role": "assistant", "content": f"你叫{name}。"},
                    {"role": "user", "content": "我住在哪里？"},
                    {"role": "assistant", "content": f"你住在{city}。"}])
    for a in range(10):
        for b in range(10):
            for q, answer in ((f"{a} 加 {b} 等于多少？", f"{a} 加 {b} 等于 {a+b}。"),
                              (f"What is {a} + {b}?", f"{a} + {b} = {a+b}.")):
                add(train, f"core-add-{a}-{b}", [{"role": "user", "content": q},
                    {"role": "assistant", "content": answer}])
    for name, rows in (("train-sft.jsonl", train), ("paraphrase-test.jsonl", test)):
        with (args.output / name).open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    focus, memory_seen = [], set()
    for row in train:
        source = row["source"]
        if source.startswith("core-topic-"):
            focus.append(row)
        elif source.startswith("core-memory-") and source not in memory_seen:
            memory_seen.add(source)
            focus.append(row)
        elif source.startswith("core-add-"):
            _, _, a, b = source.split("-")
            if int(a) < 5 and int(b) < 5:
                focus.append(row)
    focus.sort(key=lambda r: hashlib.sha256(("focus075" + r["source"]).encode()).digest())
    with (args.output / "focus-sft.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in focus:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    if args.oasst:
        def order(row):
            return hashlib.sha256(("core075\0" + row["source"]).encode("utf-8")).digest()
        with args.oasst.open(encoding="utf-8") as f:
            other = [json.loads(line) for line in f if line.strip()]
        other = sorted(other, key=order)[:150]
        with (args.output / "mixed-sft.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in sorted(train + other, key=order):
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"train": len(train), "paraphrase_test": len(test)}))


if __name__ == "__main__":
    main()
