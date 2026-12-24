# neulon 0.1.2-alpha fix1

完整解压到新目录，双击 console.cmd 或 chat.cmd。原版语言模型可用 python lm.py chat --model tiny-original --no-clock 对照。C++ 引擎未改，更新的是 Python 会话和示例权重。

默认 tiny 使用 100,748 个参数，训练集 mixed.tsv 含 427 行，包含用户反馈中的短句。生成训练数据用 python augment.py，再用 python lm.py train mixed.tsv new-tiny --epochs 20 --batch 16 --vocab 620，最后复制 tiny/one-turn 到 new-tiny。训练覆盖内容不代表开放域准确率。

one-turn 标志启用前一完整轮及当前问题（不超过 64 token），单轮输入上限 61 token。某个生成 token 的原始 softmax 概率低于 0.45，或未正常结束时，会提示并丢弃历史。这个启发式阈值不能保证回答正确。/reset 可手动清空。/time 或常见报时问法由 Python 读取本机时钟，标注来源，可用 --no-clock 关闭。python replay.py 重放问题和补充测试。

# neulon 0.1.2-alpha

解压到新目录，Windows x64，Python 3.10+ 标准库。附带 CPU 可执行文件和可续训权重。无需联网。双击 chat.cmd 使用图形界面（需要 tkinter），console.cmd 打开文本聊天，studio.cmd 进入原多模态实验。run.cmd 完整自检，build.cmd 以本机 CMake、Ninja、MinGW-w64 g++ 编译并测试。示例和 results 下的同名输出会被重建。图形界面默认调用 win64 版本。更多分类说明见 multimodal.md。

## 从项目目录运行

    python lm.py chat
    python lm.py ask "你好"
    python lm.py generate "小猫走到窗边" --model story
    python lm.py chat --temp 0.5 --top-k 12 --top-p 0.9 --limit 60 --seed 97

输入 /reset 清空上下文，/exit 退出。默认温度 0 使用贪心解码。GUI 先选对话或续写，再选模型目录。示例均为极小语料的拟合实验，建议按 dialogue.tsv 或 stories.txt 中的提示试用。训练之外的文字可能无意义。上下文仅保留最近 64 个 token，不会因聊天更新权重。多模态分类与语言生成分别使用独立权重，不能直接看图或听音聊天。

## 使用自己的 UTF-8 数据

纯文本每个非空行是一个独立样本。对话每行一个会话，以真实 Tab 交替分隔提问和回答，可在同一行继续追加多轮。请参考 dialogue.tsv。纯文本计算所有下一 token 的损失，对话只计算每轮助手回答和结束符的损失。长样本用重叠上下文切片。没有额外的审查训练阶段。

    python lm.py train stories.txt my-text --vocab 260 --epochs 140 --batch 8
    python lm.py generate "春天来了" --model my-text
    python lm.py train dialogue.tsv my-chat --epochs 60 --batch 8 --vocab 420
    python lm.py resume dialogue.tsv my-chat --epochs 10 --batch 8
    python lm.py chat --model my-chat
    python lm.py eval heldout.tsv my-chat

heldout.tsv 需另备独立数据。eval 报告 teacher forcing 交叉熵、困惑度和下一 token 命中率。模型目录必须同时保留原配的 bpe.json 和 weights.nlm，不要跨目录混搭。train 使用新目录；resume 追加训练并覆盖指定模型，请先备份。每 5 轮和最后一轮保存。建议使用英文相对路径。指定本地编译版本可在 PowerShell 设置 $env:NEULON_EXE=".\build-012\neulon.exe"。

## 实现和取舍

C++23 自研双层因果 Transformer，宽度 48，4 头，学习式位置嵌入，预归一化，tanh 前馈层，Adam、全局梯度裁剪、学习率预热及衰减。缓存每层 K/V；滑窗溢出时重算位置。NEULM003 小端检查点保存参数、优化器矩、步数、轮数。Python 管理字节 BPE、UTF-8 增量校验、采样和会话。260 表示 256 字节加四个特殊符号，适合短文本任意前缀；更大词表会合并重复字节，前缀边界可能改变分词。语料读入内存，适合小规模实验。未实现 GPU 后端。

tiny-original 为 81,348 参数，story 为 65,828 参数。两者用上述示例训练命令生成。test_lm.py 检查对话、续写、缓存一致性与断点恢复。Windows 预编译程序由 Zig Clang 交叉编译。实际训练和测试在 Linux GCC 下完成，未实机验证 Windows 界面。
