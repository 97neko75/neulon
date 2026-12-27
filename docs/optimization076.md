# 0.7.6 至 0.7.12 性能与权重

本系列保留原来的训练格式和 CPU/Vulkan 后端。新的 NEULQ076 文件用于压缩权重推理，原始模型目录用于训练和 Vulkan 推理。

## 累积功能

| 阶段 | 功能 |
|---|---|
| 0.7.6 | 对解码器投影矩阵进行逐输出通道 Q8 或 Q4 权重量化 |
| 0.7.7 | 单文件 NEULQ076、CRC 校验、直接加载压缩矩阵，避免先展开全部 FP32 权重 |
| 0.7.8 | CPU FP16 KV 缓存，可独立选择 FP32，注意力计算使用 FP32 |
| 0.7.9 | 低内存配置和模型资源估算命令 |
| 0.7.10 | 保留原权重、增加恒等初始化的解码器层，重新微调 |
| 0.7.11 | 相同输入下比较原模型与压缩模型的 logits、余弦和 top-1 |
| 0.7.12 | GUI、CLI、服务、C ABI 接入压缩文件，增加转换与端到端测试 |

## 量化与比较

先选一个包含 CURRENT 的模型目录。输出必须是尚不存在的 .nlq 文件。

~~~powershell
.\neulon-cli.exe pack076 .\demo075\chat chat-q8.nlq q8
.\neulon-cli.exe pack076 .\demo075\chat chat-q4.nlq q4
.\neulon-cli.exe info50 .\chat-q8.nlq
.\neulon-cli.exe compare076 .\demo075\chat .\chat-q8.nlq "hello" 16
.\neulon-cli.exe chat --model .\chat-q8.nlq
.\neulon-server.exe --model50 .\chat-q8.nlq --port 8713
~~~

也可在 GUI 的打开模型文件对话框选择 .nlq。压缩范围为解码器线性投影，包括输出层。嵌入、编码器、任务头、偏置仍保留 FP32。Q4 使用每个输出通道一个缩放值与 4 位整数。量化会改变输出，建议比较自己的任务数据。比较命令沿原模型贪心生成的 token 逐步对照 logits，top1_agree 是指定步数中的一致次数。它无法衡量回答质量。

压缩模型的解码器在 CPU 上运行，不能续训。显式指定 Vulkan 后端时会拒绝加载。Vulkan 推理和继续训练请使用原模型。自动后端可能对媒体编码使用 Vulkan。

## 低内存

~~~powershell
$env:NEULON_MEMORY_PROFILE = "low"
.\neulon-cli.exe chat --model .\chat-q8.nlq
Remove-Item Env:\NEULON_MEMORY_PROFILE
~~~

默认 balanced 使用 FP32 KV，预填充分块默认 128。low 默认使用 FP16 KV，预填充分块 16，并将 CPU 推理工作线程限制为 2。显式设置 NEULON_THREADS 或 NEULON_PREFILL_CHUNK 可覆盖对应默认值。支持 F16C 的 CPU 使用向量指令展开缓存，其余设备使用标量转换。FP16 缓存节省 KV 数组空间，转换和注意力暂存可能增加耗时，短上下文下也可能增加总内存。NEULON_KV_FORMAT 可设为 f16、f32 或 auto。显式设置优先于配置。上述选项仅影响 CPU 解码路径。Vulkan 仍使用原有缓存格式。

~~~powershell
.\neulon-cli.exe plan076 s100m 1197 512 q8 f16 16
.\neulon-cli.exe plan076 s100m 1197 512 q4 f16 16
~~~

输出是指定配置的数组估算，使用 2 个图像类、2 个音频类和 2 个字符作为任务头估算。subtotal_bytes 包含权重、KV、半精度转换暂存和 RoPE 表。未计入预填充工作区、媒体、线程栈、分配器及进程开销，实际峰值可能更高。training_adam_bytes 为训练参数、梯度和 Adam 状态的估算，不包含激活。上下文超过训练窗口属于实验行为。NEULON_RAM_MB 仅是权重等数组的准入预算，不能限制整个进程。

## 扩层和训练

~~~powershell
.\neulon-train.exe grow076 .\demo075\chat grown-chat --layers 4
.\neulon-train.exe sft075 .\examples\core075\dialogue-mix.jsonl tuned-chat --init grown-chat --epochs 3 --context 192 --accum 8 --lr 0.0003 --warmup 30 --validation .\examples\language075\valid-sft.jsonl
.\neulon-cli.exe info50 .\tuned-chat\best
~~~

输出目录必须尚不存在。目标层数必须高于原层数且不超过 26。新增层的残差输出投影初始化为零，扩层后初始函数保持不变。保留原分词器、宽度、注意力头和媒体权重，重置优化器。参数增加本身不会产生新知识。扩层时同时驻留旧模型和新训练状态，内存需求高于普通推理。使用 --init 开始新的训练，原训练状态不能直接续训。

## 兼容性

原有 NEULM050 模型、训练命令、图文音任务与 C ABI 保留。NEULQ076 是只读推理容器，CRC 用于检测意外损坏。当前压缩权重与 FP32 计算均在 CPU 解码器使用，未实现 Vulkan Q4/Q8 内核。评估真实吞吐请使用 bench50 或 perf50，并在目标设备比较。


## 本机性能对比

~~~powershell
python .\bench076.py --cli .\neulon-cli.exe --model .\demo076\general --packed .\demo076\general-q8.nlq --packed .\demo076\general-q4.nlq --threads 2
~~~

每种格式分别在独立进程中测量 balanced 和 low。bench50 会执行一次预热，再按指定次数测量生成。峰值 RSS 包含模型加载开销，计时不包含模型加载。缓存复用、系统负载、提示词和实际生成 token 数均会影响结果。

性能策略会将内存配置和 KV 格式纳入机器签名。升级后请用 perf50 重新生成旧版策略文件。Q4 的权重更小，CPU 解包可能慢于 Q8 或 FP32。
