import json
from pathlib import Path
import subprocess
import sys
import tempfile

cli = sys.argv[1]


def row(source, question, answer):
    return {"source": source, "license": "Apache-2.0", "messages": [
        {"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "index.jsonl"

    def write(rows):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")

    def search(q):
        out = subprocess.check_output([cli, "search075", str(path), q], encoding="utf8")
        return json.loads(out)

    write([row("a", "什么是神经网络？", "一种学习模型。"),
           row("b", "1 加 2 等于多少？", "3"),
           row("c", "Git 有什么用？", "跟踪文件版本。")])
    assert search("什么是神经网络")["answer"] == "一种学习模型。"
    assert search("1加2等于多少")["answer"] == "3"
    assert not search("1加3等于多少")["found"]
    assert not search("完全无关的问题")["found"]
    write([row("a", "你好", "你好！"), row("b", "你好", "早上好！")])
    assert not search("你好")["found"]
print("Local retrieval tests passed")
