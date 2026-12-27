# 0.7.12 扩层对话实验模型

基于 0.7.5 的 general 进行扩层和 OASST 对话微调。文本训练不包含图像或音频任务。该模型仍处于实验阶段，可能产生不相关、重复或不连贯回答。

| 项目 | 数值 |
|---|---|
| 原参数 | 560,924 |
| 扩层后参数 | 722,780 |
| 解码器 | 3 层扩为 6 层，宽度 64，4 个注意力头 |
| 数据 | examples/oasst075/train-sft.jsonl，按来源划分 |
| 训练 | 3 轮，context 128，累积 8，学习率 0.0002，预热 30 步 |
| 验证损失 | 原模型 4.750228，最佳 4.511512 |

## 生成评估

贪心生成，最多 64 token，规范化精确匹配。小型人工题与同主题改写在开发期间已观察过。OASST 留出集规模很小，精确匹配会漏掉其他合理答案。

| 模型 | 同主题改写 | 人工小测 | OASST 留出 |
|---|---:|---:|---:|
| 原 general | 0/39 | 0/20 | 0/26 |
| 扩层 FP32 | 0/39 | 0/20 | 0/26 |
| 扩层 Q8 | 0/39 | 0/20 | 0/26 |
| 扩层 Q4 | 0/39 | 0/20 | 0/26 |

## 文件

general 为 FP32 模型目录，可用 --init 开始微调。general-q8.nlq 和 general-q4.nlq 为同一模型的压缩推理文件，仅 CPU 解码。完整比较和 Linux 容器测试见 evaluation.json 与 bench-linux.json。不同电脑的速度和内存会变化。

~~~powershell
.\neulon-cli.exe chat --model .\demo076\general-q8.nlq
.\neulon-cli.exe compare076 .\demo076\general .\demo076\general-q8.nlq "Hello" 16
~~~

OASST 数据来源和许可证见 ../examples/oasst075/NOTICE.txt。参数增加和验证损失下降不保证通用聊天质量。原有 0.7.5 默认对话模型仍可选择。
