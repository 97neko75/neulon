# 0.3 训练与评估

## 数据

生成语料沿用 0.2 的 UTF-8 JSONL。对话记录包含 messages，角色可选 system，随后 user 和 assistant 交替，最后为 assistant。媒体生成记录包含 prompt 和一个 output_image 或 output_audio。image、audio 可作为输入附件。相对路径以该 JSONL 所在目录为基准。

配对文件每行一条，包含 text 和一个 image 或 audio 路径。不同模态分别组批，每种训练模态至少两条记录。相同文本或完全相同的媒体文件在批内视为正例。

```json
{"text":"红色横条","image":"images/red.png"}
{"text":"先低后高的声音","audio":"audio/rising.wav"}
```

对齐验证集按模态评估双向 R@1、R@5、MRR 和对比损失。每种验证模态最多 2048 条。训练配对数据至少需要两个可区分的例子。重复文本会被视为多正例，建议按对象、来源和时间划分训练、验证与测试，避免媒体泄漏。

## 新训练

```powershell
.\neulon-train.exe train30 my-dialogue.jsonl my-model --profile small --pairs my-pairs.jsonl --validation my-valid.jsonl --pair-validation my-pairs-valid.jsonl --epochs 30 --batch 4 --accum 2 --lr 0.001 --warmup 20 --decay 0.01 --align-weight 0.5 --temperature 0.07 --clip 1 --patience 5 --seed 97
```

profile 可选 micro、small、1m、3m。首次训练可设置 side、codes、merges。图像和音频输出码本由生成语料拟合。使用 `--init OLD_DIR` 可从已有模型权重开始新训练，优化器和进度会重置，词表保持不变。此时可用 `-` 代替生成语料路径，执行纯配对训练。

batch 为每批样本数，范围 2 到 16。生成样本逐条前反向传播并平均梯度。配对批同时计算对比损失。accum 表示累计几个批次后更新。训练任务按种子和轮次确定性打乱。warmup 以优化器更新次数计，必须小于计划总更新数。之后按余弦曲线下降至初始学习率的 10%。decay 为 AdamW 权重衰减，偏置不衰减。clip 为全局梯度范数上限。训练混合生成和配对任务，align-weight 控制配对损失的梯度权重。

验证选优分数为生成目标平均词元损失加上 align-weight 乘配对验证平均损失。可只提供一种验证集。patience 是连续未改善的轮数，0 关闭早停。没有验证集时不生成 best。每轮结束后保存 model.bin，验证改善时保存 best/model.bin。训练完成后不能直接延长原调度计划，可以用 --init 开始新训练。

## 续训

```powershell
.\neulon-train.exe train30 my-dialogue.jsonl my-run --pairs my-pairs.jsonl --validation my-valid.jsonl --pair-validation my-pairs-valid.jsonl --epochs 30 --limit-epochs 1
.\neulon-train.exe resume30 my-dialogue.jsonl my-run --pairs my-pairs.jsonl --validation my-valid.jsonl --pair-validation my-pairs-valid.jsonl
```

续训使用检查点中的训练设置，必须提供相同数据和引用的媒体文件。文件内容变化会被拒绝。指纹用于发现意外变化，CRC32 用于检查文件损坏。不同平台的浮点实现可能导致训练结果存在细微差异。恢复从最近完整保存的轮次开始。

## 随包实验

demo30/train.jsonl、valid.jsonl、test.jsonl 使用不同变体的合成色条与音调。replay 文件为少量对话回放。样本生成脚本为 make_pairs.py。以下命令复现训练，输出目录须不存在。

```powershell
.\neulon-train.exe train30 demo30/replay.jsonl run-030 --init demo20/model/best --pairs demo30/train.jsonl --validation demo30/replay-valid.jsonl --pair-validation demo30/valid.jsonl --epochs 20 --batch 4 --lr 0.0003 --warmup 10 --align-weight 0.5 --patience 5
.\neulon-train.exe eval30 - run-030/best --pairs demo30/test.jsonl
```

这些实验只验证合成类别对齐。相同文本的候选均算正例，因此 R@1 不衡量对同类不同实例的区分。用户应另行评估真实领域数据和生成质量。
