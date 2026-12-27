# 0.7.5 对话模型卡

这些权重由 neulon 训练器在 CPU 上从随机初始化训练。它们仅训练文本，图像和音频分支未训练。模型使用 NEULM050 格式，参数数目包含媒体分支及投影层。随包默认模型为 demo075/chat。

| 目录 | 参数 | 训练内容 | 同知识点改写 | 人工小测 | OASST 留出 |
|---|---:|---|---:|---:|---:|
| chat | 126,820 | 原创基础对话、多轮组合微调 | 23/39 | 2/20 | 0/26 |
| single | 126,820 | 原创基础对话、单轮扩展 | 23/39 | 3/20 | 0/26 |
| general | 560,924 | OASST 预训练、对话微调、混合练习 | 0/39 | 0/20 | 0/26 |

以上是贪心生成后规范化精确匹配。生成上限 64 token，temperature 为 0，repetition penalty 为 1。同知识点改写来自训练主题，开发期间曾用来观察效果，不能代表未见知识能力。人工小测规模很小，也参与了开发观察。OASST 测试集按对话树来源划分，未用于训练；精确匹配会漏掉其他合理回答。人工观察发现仍有不相关和不连贯输出。默认选择 chat 是为了提供多轮实验入口，通用聊天能力尚未达标。

## 训练过程

chat 和 single 使用 309 条扩展练习，micro 配置，窗口 96，梯度累积 4，学习率 0.003，预热 30，训练 80 轮。chat 在此基础上使用 549 条单轮与组合多轮记录，窗口 192，累积 8，学习率 0.001，预热 30，训练 20 轮。训练集高度重复，训练准确率不能反映聊天泛化能力。

general 使用 small 配置，先在 OASST 文本上训练 2 轮，再在 OASST 对话上微调 3 轮，最后使用混合练习训练最多 8 轮。窗口 128，梯度累积 8，按 OASST 验证损失选择最终检查点。OASST 数据授权和来源见 [NOTICE](../examples/oasst075/NOTICE.txt)。

## 使用与评估

~~~powershell
.\neulon-cli.exe chat --model .\demo075\chat
.\neulon-cli.exe chat --model .\demo075\general
python .\benchmark075.py --cli .\neulon-cli.exe --model .\demo075\chat --cases .\examples\oasst075\test-sft.jsonl --sft
python .\benchmark075.py --cli .\neulon-cli.exe --model .\demo075\chat --cases .\examples\language075\benchmark.jsonl
~~~

chat 和 single 包含续训状态。general 是最佳推理检查点，可通过 --init 开始新一轮微调。随包资料检索可单独启用，检索命中不计入上述神经模型成绩。
