# 模型规模

| 阶段 | 配置 | 宽度 | 解码层 | 注意力头 | 参考参数量 |
|---|---|---:|---:|---:|---:|
| 0.5.1 | s1m | 64 | 8 | 4 | 1,116,743 |
| 0.5.2 | s3m | 128 | 8 | 8 | 3,294,343 |
| 0.5.3 | s8m | 192 | 10 | 8 | 7,499,591 |
| 0.5.4 | s13m | 256 | 10 | 8 | 12,553,991 |
| 0.5.5 | s27m | 320 | 16 | 8 | 26,894,663 |

参考值按 4096 个词表项、图像和音频各 2 类、2 个转写字符计算。包含基础模型及任务头，不含固定媒体码本。参数以可训练浮点数个数计。实际词表和任务类别由数据决定，训练时以 info50 的 params 为准。旧 micro、small、1m 配置仍可使用。

~~~powershell
.\neulon-cli.exe scale-info s27m
.\neulon-cli.exe scale-info s27m --vocab 1197 --image-classes 0 --audio-classes 0 --ctc-chars 0
.\neulon-train.exe train50 train.jsonl model-27m --profile s27m --epochs 3 --accum 4
~~~

## 内存与训练

训练时宽度达到 192 的解码层使用激活重计算。反向传播重新计算各层中间结果，降低需要长期保留的激活量。重计算增加运算量。图像和音频编码层仍使用普通计算图。

FP32 权重约为每参数 4 字节。权重、梯度和 Adam 两组状态共约 16 字节。梯度累积缓冲再约需 4 字节。27M 参考配置的这部分合计约 513 MiB。激活、临时副本、数据集、运行时和显卡缓冲另计。模型采用双槽检查点，每槽权重和 Adam 状态约需每参数 12 字节，保存期间还需要临时空间。

新配置使用增量 BPE 统计，按数据构建词表。词表采样上限为 1 MiB 文本。小数据可能无法填满词表。加载旧模型与继续训练仍使用 NEULM050 格式。新规模或超过旧版限制的词表可能无法由旧版程序加载。

可以用 init50 根据清单建立模型并保存初始检查点，随后使用 resume50 训练。

~~~powershell
.\neulon-train.exe init50 train.jsonl model-27m --profile s27m --epochs 3
.\neulon-cli.exe info50 model-27m
.\neulon-train.exe resume50 train.jsonl model-27m
~~~

已有模型可用 resume50 恢复训练。换规模需要新建模型目录，当前不提供改变现有权重形状的自动扩容。各配置的上下文上限为 512 token。CPU 和 Vulkan 的实际速度取决于设备及数据。
