# neulon 0.2.1-alpha

neulon 是原生 C++ 深度学习框架，面向语言、图像和音频。NEULM020 和 NEULM021 将对话、图文音问答和媒体生成放进同一个可训练检查点。旧版 NEULM013、016、017 的独立入口仍可使用。

## Windows 快速开始

完整解压 Windows x64 包，双击 `neulon.exe`。默认加载统一示例模型。输入文字后按 Enter 发送，Shift+Enter 换行。回答会逐块显示。可选择图像和 WAV 作为当前请求的附件。点击模式按钮切换对话、图像生成和音频生成。生成媒体时选择一个尚不存在的输出文件。

| 文件 | 用途 |
|---|---|
| neulon.exe | Win32 图形客户端 |
| neulon-cli.exe | 命令行对话、生成和检查 |
| neulon-train.exe | 训练、续训、验证 |
| neulon-server.exe | 本机 HTTP API |
| neulon.dll | C ABI 框架接口 |

便携包使用 CPU。包内 `SHA256SUMS.txt` 列出文件校验值。无需安装 Visual Studio 或 Python。保留同目录的 DLL、demo16、demo17、demo20 和旧模型目录。Windows x64 验证范围见 `verification-021.txt`。解压后运行 `check.cmd` 可检查本机环境和核心功能。

## 0.2.1 更新

新训练、续训和导出使用 NEULM021 检查点，写入 CRC32 校验。加载时先验证校验值，再分配模型张量。0.2.0 的 NEULM020 仍可加载和续训，旧文件没有校验值。0.2.0 程序无法读取 NEULM021。CRC32 用于发现意外损坏，不提供防篡改或身份认证。

```powershell
.\neulon-cli.exe verify20 demo20/model/best
.\neulon-cli.exe convert20 demo20/model/best upgraded-model
.\neulon-cli.exe verify20 upgraded-model
.\neulon-cli.exe chat20 upgraded-model
.\check.cmd
```

转换只写入新目录，保留权重、词表和优化器状态，不改变原模型。随包示例仍是原始 NEULM020。转换不会提高模型回答质量，也无需重新训练。

## 命令行

在解压目录打开 PowerShell。

```powershell
.\neulon-cli.exe info20 demo20/model/best
.\neulon-cli.exe chat20 demo20/model/best
.\neulon-cli.exe ask20 demo20/model/best "什么是张量？"
.\neulon-cli.exe ask20 demo20/model/best "图里是什么？" --image demo16/assets/2-1-0-4.png
.\neulon-cli.exe ask20 demo20/model/best "声音怎么变？" --audio demo16/assets/0-0-0-4.wav
.\neulon-cli.exe render20 demo20/model/best image "生成红色横条" --output red.png
.\neulon-cli.exe render20 demo20/model/best audio "生成先低后高的声音" --max-tokens 2 --output rising.wav
.\neulon-cli.exe render20 demo20/model/best image "根据声音生成图像" --audio demo16/assets/0-0-0-4.wav --output from-audio.png
```

交互命令支持 `/reset`、`/image 路径`、`/audio 路径`、`/clear` 和 `/exit`。媒体附件会用于后续请求，直到清除。对话历史只保存文字，附件需在当前请求提供。生成结束后才保存完整轮次。达到长度上限时保留已显示文字，当前轮不写入历史。

生成可设置 `--max-tokens`、`--temp`、`--top-k`、`--top-p`、`--penalty` 和 `--seed`。温度为 0 时使用贪心选择。音频每个编码块约 80 毫秒。图像尺寸由模型配置决定。媒体输出文件须为新文件。

## 训练统一模型

训练语料为 UTF-8 JSONL。文本任务使用 messages 数组，角色依次为 user 和 assistant，可在开头添加 system。每条记录以 assistant 结束。只对 assistant 的内容和结束标记计算损失。可附加 image 和 audio 作为输入。媒体生成任务使用 prompt 和恰好一个输出字段。路径相对语料文件目录。

```json
{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！我是 neulon。"}]}
{"messages":[{"role":"user","content":"我叫林舟。"},{"role":"assistant","content":"你好。"},{"role":"user","content":"我叫什么？"},{"role":"assistant","content":"你叫林舟。"}]}
{"messages":[{"role":"user","content":"图里是什么？"},{"role":"assistant","content":"红色横条。"}],"image":"assets/red.png"}
{"prompt":"生成红色横条","output_image":"assets/red.png"}
{"prompt":"根据图像生成声音","image":"assets/red.png","output_audio":"assets/rising.wav"}
```

```powershell
.\neulon-train.exe train20 demo20/train.jsonl my-model --profile small --side 16 --codes 32 --merges 384 --epochs 10 --batch 8 --lr 0.002 --validation demo20/valid.jsonl
.\neulon-train.exe resume20 demo20/train.jsonl my-model --epochs 5 --batch 8 --lr 0.001 --validation demo20/valid.jsonl
.\neulon-train.exe eval20 demo20/valid.jsonl my-model/best
.\neulon-cli.exe chat20 my-model/best
```

首次训练需要新目录。预设为 micro、small、1m、3m。分词器先按 Unicode 字符切分，再进行最多 2048 次词元对合并。未收录的字符使用 UTF-8 字节回退。每个消息最多 8192 字节，训练样本需放入 512 词元上下文。图像输出采用 RGB 8×8 块码本，尺寸须为 16 至 128 的 8 的倍数。音频输出采用 log-Mel 码本与近似波形重建。输入支持 PNG、JPEG、BMP 和最长 10 秒的 PCM16 WAV。

每轮保存包含权重、分词器、码本和 Adam 状态的 model.bin。提供验证集时，同时更新验证平均词元损失最小的 best/model.bin。平均值按目标词元数加权。更换验证集时使用 `--reset-best` 重新记录最佳值。续训固定原有分词器和码本，不能加入首次训练时没有的目标模态。梯度累积通过 `--accum` 设置。

随包 demo20 是从头训练的小型模型，数据为程序生成的简单问答、数字运算、短对话、色条和频率变化。训练过程和复现命令见 demo20/TRAINING.md。它适合验证完整流程。开放领域聊天、真实照片理解和自然语音仍需要规模更大、质量更高的数据及独立评估。训练阶段见 `verification-020.txt`，本版验证见 `verification-021.txt`。

## 本机 HTTP API

```powershell
.\neulon-server.exe --model20 demo20/model/best --port 8713
Invoke-RestMethod http://127.0.0.1:8713/v2/model
$body = @{messages=@(@{role="user";content="你好"});max_tokens=64} | ConvertTo-Json -Depth 5 -Compress
Invoke-RestMethod http://127.0.0.1:8713/v2/chat -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

GET /v2/model 返回模型信息。POST /v2/chat 接受完整 messages 数组和可选 image、audio 本地路径，返回 text 与 status。POST /v2/render 接受 kind、prompt 和可选附件路径，返回 mime、codes 与 data_base64。两者均支持 max_tokens、temperature、top_k、top_p、penalty、seed。HTTP 请求为无状态调用。服务仅监听 IPv4 回环，拒绝带 Origin 的请求。无鉴权，仅供可信本机程序使用。旧版 /v1 接口仍可用。

## 源码构建

Windows 安装 MinGW-w64 GCC/G++、CMake 3.20 以上和 Ninja，无需 Visual Studio。运行 `build.cmd`，或执行以下命令。

```powershell
cmake -S . -B build-021 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build-021 -j 3
ctest --test-dir build-021 --output-on-failure
cmake --install build-021 --prefix portable-021
```

Python 3 可选，用于端到端测试和数据生成。便携包可运行 `check.cmd`。C ABI 见 `sdk/API.md` 和 `sdk/unified_example.c`。旧版说明见 `legacy-017.md`。项目许可证见 LICENSE，图像解码器许可证见 third_party/stb/LICENSE。可通过 `-DNEULON_VULKAN=ON` 启用需要 Vulkan SDK 的实验性矩阵路径。
