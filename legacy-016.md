# neulon 0.1.6-alpha

neulon 是原生 C++ 深度学习框架和本地图文音客户端。此版增加 NEULM016 模型、彩色图像编码器、音频编码器及可变长度融合。既有 NEULM013 模型仍可加载。

## Windows 快速开始

完整解压 Windows x64 包，双击 `neulon.exe`。保留同目录 DLL、`demo16`、`joint`、`joint-1m` 和 `order`。默认加载 AV16 示例。点击“载入图文音示例”后发送，可换选 PNG、JPEG、BMP 图像及 PCM16 WAV。也可以在模型下拉框选择旧版模型，或打开自定义目录中的 model.bin。

| 文件 | 用途 |
|---|---|
| neulon.exe | Win32 图形客户端 |
| neulon-cli.exe | 本地推理和检查 |
| neulon-train.exe | 训练、续训、评估 |
| neulon-server.exe | 本机 HTTP API |
| neulon.dll | C ABI 推理、训练及矩阵运算 |

默认使用 CPU。x86-64 支持时启用 AVX2/FMA，否则使用标量实现。可设置 `NEULON_THREADS` 控制矩阵计算线程数。便携包无需安装 Visual Studio 或 Python。Windows 原生运行和界面仍需在 Windows 机器上验证，见 verification.txt。

## 命令行

在解压目录打开 PowerShell。

    .\neulon-cli.exe model-info --model demo16/model
    .\neulon-cli.exe ask "描述图像和声音" --image demo16/assets/example.png --audio demo16/assets/example.wav
    .\neulon-cli.exe ask "图里是什么？" --image demo16/assets/example.png
    .\neulon-cli.exe ask "声音怎么变？" --audio demo16/assets/example.wav
    .\neulon-cli.exe chat
    .\neulon-cli.exe generate "春天来了" --model my-model --limit 40 --temp 0.6

对话命令支持 /reset、/image 路径、/audio 路径、/clear、/exit。生成支持 --limit、--temp、--top-k、--top-p 和 --penalty。结束且非空的对话轮次可保存到上下文，截断的输出不保存。低置信度为词元概率提示，无法衡量事实正确性。

## 模型与限制

| 项目 | NEULM016 |
|---|---|
| 图像 | PNG/JPEG/BMP，RGB 8×8 patch，最长边缩至 128 像素，保留宽高比 |
| 音频 | 单/双声道 PCM16 WAV，8–192 kHz，最长 10 秒，重采样到 16 kHz |
| 音频特征 | 40 维 log-Mel，25 ms 窗，10 ms 帧移，每 8 帧组成一个 token |
| 编码 | 图像和音频各有双向注意力编码器，独立位置编码和模态标记 |
| 语言 | 因果 Transformer、RoPE、RMSNorm、SwiGLU、KV 缓存 |
| 训练 | 自动微分、Adam、梯度累积、全局梯度裁剪、优化器检查点 |
| 输入 | 每次最多一张图和一段音频，可省略任一模态 |

图像解码限制为 8192 像素单边、3200 万像素总量，单个文件最大 64 MiB。图像和音频 token 与文字共用上下文。超出模型上下文时需缩小图像或缩短音频。视频、语音转写、图像生成和音频生成尚未实现。现有实验性 Vulkan 路径仅覆盖矩阵运算，未在本次 Windows 包验证 GPU 加速。

随包 demo16/model 是 99,916 参数的合成示例，学习了四种颜色、横竖条及两段频率变化，并含少量固定文字问答。独立合成样本验证结果见 verification.txt。真实照片、人声和开放式聊天需要对应的高质量数据、更大的模型及独立评测。示例结果不能代表通用识别能力。

## 训练

    .\neulon-train.exe train demo16/train.jsonl my-model --profile av16-micro --epochs 20 --batch 8 --lr 0.002
    .\neulon-train.exe resume demo16/train.jsonl my-model --epochs 5 --batch 8 --lr 0.002
    .\neulon-train.exe eval demo16/valid.jsonl my-model
    .\neulon-cli.exe ask "描述图像和声音" --model my-model --image demo16/assets/example.png --audio demo16/assets/example.wav

UTF-8 TXT 每行是续写样本。TSV 每行以制表符分隔交替的提问和回答。JSONL 每行可使用以下一种结构，媒体路径相对语料所在目录。

    {"prompt":"图里是什么？","image":"assets/example.png","answer":"红色横条。"}
    {"prompt":"描述图像和声音","image":"assets/example.png","audio":"assets/example.wav","answer":"红色横条，声音先低后高。"}
    {"turns":["你好","你好！","你是谁？","我是 neulon。"]}
    {"text":"春天来了，树也绿了。"}

只对助手回答计算对话损失。长文本分窗，保留部分前文。训练会在临时目录写入特征和样本索引，需预留磁盘空间。单行上限 4 MiB。训练目录须为新目录。每轮结束写入检查点，续训恢复 Adam 状态。评估不更新权重。批量表示样本数，--accum 增加每次更新累计的批次数。

| 预设 | 宽度 | 解码层 | 头数 | 上下文 |
|---|---:|---:|---:|---:|
| av16-micro | 32 | 2 | 4 | 256 |
| av16-small | 64 | 3 | 4 | 512 |
| av16-1m | 96 | 5 | 8 | 512 |
| av16-3m | 160 | 6 | 8 | 512 |

预设名称表示大致参数规模，实际参数量随词表和编码器变化。旧版预设 micro、small、1m、3m 仍训练 NEULM013。新预设训练 NEULM016，两种格式均可推理和续训。示例模型先在 demo16/train.jsonl 上训练 120 轮，再在 demo16/train-long.jsonl 上续训 25 轮。两阶段批量均为 8，学习率分别为 0.002 和 0.001。浮点运算和标准库实现可能造成跨平台差异。

## 本地服务

    .\neulon-server.exe --model demo16/model --port 8713
    Invoke-RestMethod http://127.0.0.1:8713/health
    $body = @{prompt="描述图像和声音"; image=(Resolve-Path .\demo16\assets\example.png).Path; audio=(Resolve-Path .\demo16\assets\example.wav).Path} | ConvertTo-Json -Compress
    Invoke-RestMethod http://127.0.0.1:8713/v1/chat -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))

GET /v1/model 返回模型信息。POST /v1/chat 接受 prompt、可选 image、audio 本地路径和 max_tokens。请求为无历史的独立会话。服务仅监听 IPv4 回环，无鉴权，只供可信本机程序使用。带 Origin 的请求被拒绝。附件路径由服务进程读取，勿将服务转发到公网。

## 构建与验证

源码包在 Windows 安装 MinGW-w64 GCC/G++、CMake 3.20+、Ninja 后运行 build.cmd，无需 Visual Studio。构建后生成 portable-016。Python 3 可选，安装后会运行额外的端到端测试。手动构建可使用以下命令。

    cmake -S . -B build-016 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
    cmake --build build-016 -j 3
    ctest --test-dir build-016 --output-on-failure
    cmake --install build-016 --prefix portable-016

运行 check.cmd 可检查便携包。C ABI 使用说明见 sdk/API.md。第三方图像解码器许可证见 third_party/stb/LICENSE。可通过 -DNEULON_VULKAN=ON 选用需要 Vulkan SDK 的实验性矩阵后端。项目许可证见 LICENSE。
