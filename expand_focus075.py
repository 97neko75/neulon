"""Add original alternative questions to the small focused dialogue exercises."""
import argparse
import hashlib
import json
from pathlib import Path

# Each group corresponds to a core-topic ID. The answers come from the
# corresponding training record. The paraphrase test is never copied.
QUESTIONS = [
    ["嗨！", "哈喽", "早上好，打个招呼"],
    ["你是谁？", "报一下你的名字。", "请问你的名字是什么？"],
    ["你有哪些本领？", "你能提供什么帮助？", "你能帮我吗？"],
    ["你有爱好吗？", "你最喜欢做什么？", "你有偏好吗？"],
    ["现在的时间是多少？", "报一下当前时间。", "能看到现在的时间吗？"],
    ["解释一下人工智能是什么。", "人工智能是做什么的？", "请介绍人工智能。"],
    ["神经网络是怎么回事？", "解释一下神经网络。", "请介绍神经网络。"],
    ["训练模型用的样本是什么？", "训练集是什么？", "解释一下训练数据。"],
    ["验证数据用来干什么？", "为什么要留出验证集？", "解释验证集的用途。"],
    ["数字图像如何表示？", "电脑中的图像由什么构成？", "解释一下数字图像。"],
    ["数字音频怎样记录声音？", "什么叫音频？", "电脑如何保存声音？"],
    ["像素代表什么？", "解释像素。", "数字图片里的像素指什么？"],
    ["计算机程序是什么？", "程序由什么组成？", "解释程序的意思。"],
    ["介绍 Python。", "Python 属于什么语言？", "说说编程语言 Python。"],
    ["C++ 属于什么语言？", "介绍编程语言 C++。", "说说 C++ 的用途。"],
    ["为什么使用 Git？", "Git 可以做什么？", "介绍 Git 的用途。"],
    ["电脑的运行内存有什么作用？", "运行内存存放什么？", "解释运行内存。"],
    ["电脑里的文件是什么？", "解释文件的含义。", "文件一般有什么特点？"],
    ["一年的月份有多少？", "一整年分几个月？", "请问一年有多少个月？"],
    ["月球与地球是什么关系？", "地球有哪个天然卫星？", "请说出地球的天然卫星。"],
    ["纯水在标准气压下的沸点是多少？", "标准气压下水到几度会沸腾？", "正常大气压下水的沸点是多少？"],
    ["我感觉很疲劳。", "今天我有点累。", "我现在觉得疲惫。"],
    ["事情太多怎么安排？", "我有很多事要做。", "待办事项堆积了。"],
    ["谢谢帮忙！", "谢谢你！", "很感谢你的帮助。"],
    ["Hi there!", "Good morning, hello!", "Hey, how are you?"],
    ["Who are you?", "May I know your name?", "What should I call you?"],
    ["What are you able to help with?", "What sort of help can you offer?", "What do you do?"],
    ["Explain what a neural network is.", "Define neural networks.", "How would you describe a neural network?"],
    ["What counts as training data?", "What are training examples?", "What is a training set?"],
    ["What is the purpose of validation data?", "Why do models need a validation set?", "Define a validation set."],
    ["Describe the unit called a pixel.", "Describe a pixel.", "What is a pixel in an image?"],
    ["Define digital audio.", "What is a sound sample?", "How is sound stored digitally?"],
    ["Tell me about Python.", "Describe Python briefly.", "Define the Python language."],
    ["Tell me about C++.", "What kind of language is C++?", "Define the C++ language."],
    ["Explain the use of Git.", "What does Git track?", "Tell me about Git version control."],
    ["How many months make up a year?", "How many calendar months are in one year?", "Count the months in a year."],
    ["Which moon orbits Earth?", "Name the Moon of Earth.", "What natural satellite does Earth have?"],
    ["I feel tired.", "I'm feeling tired today.", "I'm a little tired."],
    ["Thank you for the help.", "Thanks for assisting me.", "Many thanks!"],
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(line) for line in a.input.read_text(encoding="utf8").splitlines() if line.strip()]
    topics = {}
    for row in rows:
        if row["source"].startswith("core-topic-"):
            topics[int(row["source"].rsplit("-", 1)[1])] = row
    if len(topics) != len(QUESTIONS):
        p.error("Unexpected topic count")
    extra = []
    for i, questions in enumerate(QUESTIONS):
        answer = topics[i]["messages"][-1]["content"]
        for q in questions:
            extra.append({"source": f"core-topic-{i}", "license": "Apache-2.0",
                          "messages": [{"role": "user", "content": q},
                                       {"role": "assistant", "content": answer}]})
    rows.extend(extra)
    rows.sort(key=lambda r: hashlib.sha256(json.dumps(r, ensure_ascii=False, sort_keys=True).encode()).digest())
    with a.output.open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"records": len(rows), "added": len(extra)}))


if __name__ == "__main__":
    main()
