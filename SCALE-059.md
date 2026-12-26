# 0.5.6～0.5.9 模型规模与资源

| 版本 | 配置 | 宽度 | 解码层 | 注意力头 | 参考参数量 |
|---|---|---:|---:|---:|---:|
| 0.5.6 | s42m | 384 | 18 | 12 | 41,865,863 |
| 0.5.7 | s62m | 448 | 20 | 14 | 61,525,703 |
| 0.5.8 | s100m | 512 | 26 | 16 | 100,167,175 |
| 0.5.9 | 上述配置 | | | | 验证、基准与聊天评估 |

参考值采用 4096 词表、图像和音频各 2 类、2 个转写字符。参数包括解码器、图像和音频编码器、共享投影及任务头，不含固定媒体码本。实际词表和任务类别由训练数据决定，以 info50 输出为准。0.1B 等于一亿。增加参数量本身不能保证聊天质量。

~~~powershell
.\neulon-cli.exe scale-info s100m
.\neulon-cli.exe scale-info s100m --vocab 1197 --image-classes 0 --audio-classes 0 --ctc-chars 0
.\neulon-train.exe init50 train.jsonl model-100m --profile s100m --epochs 3
.\neulon-cli.exe info50 model-100m
.\neulon-train.exe resume50 train.jsonl model-100m
~~~

## 内存和磁盘

FP32 权重为每参数 4 字节。权重、梯度和 Adam 的两个状态数组合计约 16 字节。每个检查点槽约 12 字节每参数。按参考配置计算，s100m 权重约 401 MB，训练上述数组约 1.60 GB，单槽约 1.20 GB，双槽约 2.40 GB。写入过程中还需要临时空间。激活、数据、运行时和 GPU 缓冲另计。

CPU 长序列注意力按需重算概率，避免保存完整的平方大小概率矩阵。宽模型使用层重计算。等长单轮聊天可分组计算，启用 --accum 2 或以上时，单个计算图最多合并 4 个样本。其他任务和多轮样本仍可逐个累积。数据清单在内存中读取，超大语料需预留额外内存。

可设置进程的模型数组准入预算，单位为 MiB。超出预算时在分配前报错。它不限制激活、数据和 GPU 的实际内存用量。

~~~powershell
$env:NEULON_RAM_MB = "4096"
$env:NEULON_BACKEND = "cpu"
.\neulon-train.exe train50 train.jsonl model-42m --profile s42m --epochs 3 --accum 4 --validation valid.jsonl
.\neulon-train.exe resume50 train.jsonl model-42m --validation valid.jsonl
Remove-Item Env:NEULON_RAM_MB
Remove-Item Env:NEULON_BACKEND
~~~

新规模使用新模型目录。旧模型仍可加载和续训，现有权重无法直接自动扩容。训练完成或每轮保存时会切换检查点槽。中断后用相同数据和验证集续训。

## 评估与基准

chat50 的消息文件是 UTF-8 JSON 数组，按 user、assistant 交替，最后一条为 user，可在开头放 system。dialogue 训练行的 messages 最后一条为 assistant。格式见 README。

~~~powershell
.\neulon-cli.exe chat50 model-42m messages.json --max-tokens 32
.\neulon-cli.exe bench50 model-42m "你好" --max-tokens 16 --warmup 1 --iterations 3
python .\evaluate056.py --library .\neulon.dll --model model-42m --test .\bench056\chat-test.jsonl --train-manifest train.jsonl --output scores.json --details
~~~

bench50 报告实际生成 token 数、端到端耗时、进程峰值内存和后端计数。评估按类别计算 NFKC、大小写及空白归一化后的精确匹配。示例测试集规模很小，适合回归测试。请使用独立来源的真实问答、多轮、英文与数学数据评估模型能力。来源 ID 检查无法发现所有语义重复。

## 大模型验证

源码附带可选的大规模测试。它会创建并清理临时模型，train 模式建议预留至少 3 GB 磁盘空间，vocab 模式建议 2 GB。Windows 需要安装 Python 才能运行这些脚本。

~~~powershell
python .\test_scale056_large.py .\neulon-cli.exe .\neulon-train.exe --mode train --tmp-dir D:\temp
python .\test_scale056_large.py .\neulon-cli.exe .\neulon-train.exe --mode vocab --tmp-dir D:\temp
python .\test_scale056_large.py .\neulon-cli.exe .\neulon-train.exe --mode batch --tmp-dir D:\temp
~~~

可用 --backend vulkan 选择严格 Vulkan。软件 Vulkan 和核显的速度可能低于 CPU，具体以本机测量为准。
