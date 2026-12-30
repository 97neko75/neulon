# 0.8.0–0.8.4 数据与语言训练

| 阶段 | 功能 |
|---|---|
| 0.8.0 | 生成评估、字符重合度、重复率、类别统计与训练来源检查 |
| 0.8.1 | 流式 JSONL/Gzip、来源划分、SQLite 去重、可选近重复检测、分片及 SHA-256 |
| 0.8.2 | 保持旧词表 ID 的 BPE 堆编码，支持 Unicode 字节回退 |
| 0.8.3 | 等长窗口合并成真实批量计算，按 token 加权梯度，支持梯度累积 |
| 0.8.4 | 优化器步级检查点、确定性恢复、双槽校验与恢复旧槽 |

## 准备数据

输入格式沿用 0.7 的 pretrain 或 SFT JSONL，必须包含 source 和 license。按同一个原始来源使用相同的 source。程序记录授权声明，授权真实性由数据提供者核实。支持 .gz 输入。

```powershell
python .\prepare080.py prepare .\raw.jsonl --stage sft --output .\prepared --shard-records 10000 --near-distance 2
python .\prepare080.py verify .\prepared
.\neulon-train.exe sft080 .\prepared\train.index.json new-chat --profile micro --batch 4 --accum 4 --epochs 3 --context 128 --validation .\prepared\valid.index.json --checkpoint-steps 100
.\neulon-train.exe resume080 .\prepared\train.index.json new-chat --validation .\prepared\valid.index.json
.\neulon-cli.exe chat --model .\new-chat\best
```

训练目录须尚不存在。无验证集时省略 --validation，推理使用 new-chat。小数据集可能产生空的验证或测试划分，需检查 manifest.json；空分片索引不能用于训练或验证。使用 --stage pretrain 和 pretrain080 训练纯文本，再用 --init 指定预训练目录开始 SFT。普通单文件 JSONL 也可直接用于训练。

去重按规范化内容进行，近重复选项使用字符三元组的 SimHash，距离范围为 0–3。近重复检测有误判和漏判，跨来源保留输入顺序中首次出现的记录。每个来源只进入一个划分。原始文件顺序会影响去重结果。分片索引记录字节数和 SHA-256，训练时验证内容，续训也校验输入。索引与文件需一起保存。

## 训练与恢复

每组最多 8 个等长窗口，注意力和位置编码在样本边界重置。不同长度分别组批，不引入填充损失。--accum 表示每次更新前累积的微批次数。每 32 个窗口形成一个确定性分组区块，区块末尾会完成未满的累积。--checkpoint-steps 按优化器步保存，默认 100。保存包含模型、Adam 状态、随机种子、数据游标和部分轮次统计。中断时恢复到最近一次完整保存。重新扫描数据定位游标，大数据集恢复会花费时间。

--stop-after-steps N 可在本次调用完成 N 次更新后保存并退出，适合验证恢复。恢复须提供原验证集及训练数据。默认保留原批量、学习率、调度和随机种子。换设备或后端可能出现浮点差异。

```powershell
.\neulon-train.exe help080
.\neulon-train.exe sft080 .\examples\oasst075\train-sft.jsonl trial --profile micro --epochs 1 --batch 2 --accum 2 --stop-after-steps 2
.\neulon-train.exe resume080 .\examples\oasst075\train-sft.jsonl trial
```

080 检查点可由现有推理客户端加载。resume080 需要 080 训练元数据。旧模型可用 --init 开始新训练，原优化器状态会重置。旧版训练命令仍可用。C ABI 见 nl080_train_defaults 和 nl080_train。

## 评估生成结果

```powershell
python .\benchmark080.py --cli .\neulon-cli.exe --model .\demo075\chat --cases .\examples\language075\benchmark.jsonl --details scores.jsonl
python .\benchmark080.py --cli .\neulon-cli.exe --model .\demo076\general --cases .\examples\oasst075\test-sft.jsonl --sft
```

可用 --train-index 指定 SFT 训练索引，检查来源和完全相同的对话前缀是否重叠。此检查不识别全部语义重叠。精确匹配、字符重合度和重复率仅是辅助指标，仍需人工检查回答是否正确。随包基线位于 benchmarks/quality080-*.json。该版本没有附带重新训练的高质量聊天模型，图像和音频训练沿用已有流程。
