# neulon 0.8.4-alpha

neulon 是支持语言、图像和音频的 C++ 深度学习框架。此版在 0.7.12 基础上完善数据处理、批量训练、断点恢复和生成评估。原有多模态模型、CPU 和可选 Vulkan 后端继续保留。

**当前模型能力仍处于实验阶段。** 随包对话模型从小型原创练习训练，公开留出集表现不足，适合验证流程。另附使用公开数据训练的通用对照模型。图像和音频示例仍主要使用合成数据。请用独立测试集评估自己的模型。

## 0.8.0 至 0.8.4 累积更新

本版新增聊天生成评估、分片数据准备与校验、保持旧词表的 BPE 编码优化、等长批量训练和步级恢复。模型文件与原有 GUI、CLI、服务兼容。随包模型仍是原有实验权重，聊天能力需要更多训练与独立评估。

~~~powershell
.\neulon-train.exe help080
.\neulon-train.exe sft080 .\examples\oasst075\train-sft.jsonl trial --profile micro --epochs 1 --batch 2 --accum 2 --stop-after-steps 2
.\neulon-train.exe resume080 .\examples\oasst075\train-sft.jsonl trial
~~~

数据准备、参数、恢复限制和评估方法见 [语言训练 0.8](docs/training080.md)。

## 0.7.6 至 0.7.12 累积更新

新增 Q8/Q4 单文件推理、CPU 半精度 KV、低内存配置、资源估算、保留权重扩层和量化误差比较。压缩解码运行在 CPU，Vulkan 使用原始模型。模型的通用聊天能力仍需独立评估。完整说明见 [性能与权重](docs/optimization076.md)。

~~~powershell
.\neulon-cli.exe pack076 .\demo075\chat chat-q8.nlq q8
.\neulon-cli.exe compare076 .\demo075\chat .\chat-q8.nlq "hello" 16
$env:NEULON_MEMORY_PROFILE = "low"
.\neulon-cli.exe chat --model .\chat-q8.nlq
~~~

## 保留的 0.7.0 至 0.7.5 功能

| 阶段 | 已实现 |
|---|---|
| 0.7.0 | 固定生成评估，按类别统计匹配率、空输出和重复答案 |
| 0.7.1 | UTF-8 JSONL 校验、去重、按来源划分数据，跨语料采样训练分词器 |
| 0.7.2 | 流式读取文本预训练、梯度累积与裁剪、预热和余弦学习率 |
| 0.7.3 | 多轮对话微调，只对助手回复计算损失，支持校验、最佳检查点和续训 |
| 0.7.4 | 对话采样、UTF-8 流式输出、GUI 和本地 HTTP API、C SDK |
| 0.7.5 | 数据示例、本地资料检索、端到端测试、模型评估与 Windows 发布构建 |

## Windows 编译

准备 MinGW-w64 的 GCC/G++、CMake 3.20 以上和 Ninja。无需 Visual Studio。Python 3 用于数据准备和部分测试。Vulkan 构建另需 Vulkan SDK 头文件，运行时需显卡驱动支持 Vulkan。

~~~powershell
.\build.cmd
# 可选 Vulkan 版
.\build-vulkan.cmd
~~~

脚本执行构建、CTest 和安装，输出到 portable-cpu 或 portable-vulkan。预编译包可直接在解压目录运行。Vulkan 是否加速请在本机用 vk-bench 实测。

| 程序 | 用途 |
|---|---|
| neulon.exe | Windows 图形客户端 |
| neulon-cli.exe | 对话、模型信息与性能测试 |
| neulon-train.exe | 训练、续训与评估 |
| neulon-server.exe | 仅监听本机的 HTTP 服务 |
| neulon.dll | C ABI 框架接口 |

## 快速体验

~~~powershell
.\neulon-cli.exe --version
.\neulon-cli.exe chat --model .\demo075\chat
.\neulon-cli.exe chat075 .\demo075\chat .\examples\language075\messages.json --temp 0.7 --stream 1
.\neulon-server.exe --model50 .\demo075\chat --port 8713
.\check-lite.cmd
~~~

GUI 在找到 demo075/chat 时默认选中「0.7 基础对话实验」，也可切换到 0.5 合成示例或打开自己的 CURRENT。CLI 和服务也优先加载 demo075/chat，缺失时回退到旧版合成示例。随包权重的训练规模和实测结果见 [模型卡](demo075/MODEL-CARD.md)。

GUI 还提供「0.7 本地知识检索」，只从随包资料中返回匹配答案并显示来源。CLI 可指定自己的 JSONL 资料。检索模式的结果独立于神经模型。

## 自行训练

新训练必须使用尚不存在的输出目录。以下命令使用随包公开对话样本。训练需要时间，CPU 版可直接运行。

~~~powershell
.\neulon-train.exe pretrain075 .\examples\oasst075\train-text.jsonl my-pre --profile small --epochs 2 --context 128 --accum 8 --lr 0.0015 --warmup 30 --validation .\examples\oasst075\valid-text.jsonl
.\neulon-train.exe sft075 .\examples\oasst075\train-sft.jsonl my-chat --init my-pre --epochs 3 --context 128 --accum 8 --lr 0.001 --warmup 30 --validation .\examples\oasst075\valid-sft.jsonl --patience 2
.\neulon-train.exe resume075 .\examples\oasst075\train-sft.jsonl my-chat --validation .\examples\oasst075\valid-sft.jsonl
.\neulon-cli.exe chat --model .\my-chat\best
~~~

更多数据格式、恢复规则和评估命令见 [语言训练与对话](docs/language075.md)。训练集来源和授权见 [数据说明](examples/oasst075/NOTICE.txt)。

## 其他文档

- [多模态训练与数据格式](docs/multimodal.md)
- [模型规模和资源](docs/model-scaling.md)
- [CPU 推理](docs/cpu-inference.md) · [INT8](docs/int8.md) · [上下文缓存](docs/context.md)
- [Vulkan 后端](docs/vulkan.md) · [性能测试](docs/performance.md)
- [本地服务](docs/service.md) · [C SDK](sdk/API.md)
