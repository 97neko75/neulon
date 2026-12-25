# neulon 0.1.7-alpha

neulon 是原生 C++ 深度学习框架，支持语言、图像和音频。本版增加 NEULM017 条件图像与音频生成、媒体编解码、训练和本地 API。NEULM016 图文音问答与 NEULM013 旧模型仍可使用。

## Windows 快速开始

完整解压 Windows x64 包，双击 `neulon.exe`。保留同目录的 `neulon.dll`、`demo16`、`demo17`、`joint` 和 `joint-1m`。默认进入图文音问答。点击模式按钮可切换对话、文本续写、生成图像和生成音频。生成模式选择 AV17 示例或打开自定义模型目录中的 `model.bin`，输入提示词并选择一个尚不存在的输出文件。图像支持 PNG、JPEG、BMP，音频输入支持 PCM16 WAV。

| 程序 | 用途 |
|---|---|
| neulon.exe | Win32 图形客户端 |
| neulon-cli.exe | 问答、续写、媒体生成和检查 |
| neulon-train.exe | 训练、续训和评估 |
| neulon-server.exe | 本机 HTTP API |
| neulon.dll | C ABI 框架接口 |

便携包使用 CPU，无需安装 Python 或 Visual Studio。Windows 10/11 x64 需要系统 Universal CRT。支持 AVX2/FMA 的 CPU 可使用相应优化路径。可设置 `NEULON_THREADS` 控制矩阵计算线程数。

## 生成图像和音频

在解压目录打开 PowerShell。输出文件必须尚不存在。

```powershell
.\neulon-cli.exe synth-info --model demo17/model
.\neulon-cli.exe render-image "生成红色横条" --model demo17/model --output red.png
.\neulon-cli.exe render-audio "生成先低后高的声音" --model demo17/model --limit 2 --output rising.wav
.\neulon-cli.exe render-audio "根据图像生成声音" --model demo17/model --image demo16/assets/0-0-0-4.png --limit 2 --output image-audio.wav
.\neulon-cli.exe render-image "根据声音生成图像" --model demo17/model --audio demo16/assets/0-0-0-4.wav --output audio-image.png
.\neulon-cli.exe codec-image demo16/assets/3-0-0-4.png --model demo17/model --output reconstructed.png
.\neulon-cli.exe codec-audio demo16/assets/0-0-0-4.wav --model demo17/model --output reconstructed.wav
```

默认使用贪心生成。设置 `--temp` 大于 0 可使用温度采样，`--top-k` 和 `--seed` 控制候选数及随机种子。音频的 `--limit` 是最多生成的编码块数，每块约 80 毫秒，模型可提前结束。图像输出尺寸由模型配置决定。

## 训练生成模型

语料为 UTF-8 JSONL。每行包含 `prompt` 和恰好一个目标 `image` 或 `audio`。可选 `input_image` 和 `input_audio` 用于条件生成。相对路径以语料文件所在目录为起点。

```json
{"prompt":"生成红色横条","image":"assets/red.png"}
{"prompt":"生成先低后高的声音","audio":"assets/rising.wav"}
{"prompt":"根据图像生成声音","input_image":"assets/red.png","audio":"assets/rising.wav"}
{"prompt":"根据声音生成图像","input_audio":"assets/rising.wav","image":"assets/red.png"}
```

首次训练需同时提供图像和音频目标，各自至少包含所设码本大小数量的编码块。模型目录须为新目录。续训复用已有码本和优化器状态。

```powershell
.\neulon-train.exe synth demo17/train.jsonl my-synth --profile micro --side 16 --codes 64 --epochs 1 --batch 8 --lr 0.003
.\neulon-train.exe synth-resume demo17/train.jsonl my-synth --epochs 20 --batch 8 --lr 0.002
.\neulon-train.exe synth-eval demo17/valid.jsonl my-synth
.\neulon-cli.exe render-image "生成蓝色竖条" --model my-synth --output blue.png
```

`micro`、`small`、`1m` 分别使用宽度 32、64、96 和 2、3、5 个解码层。`--side` 范围为 16 至 128，须为 8 的倍数。`--codes` 范围为 2 至 256。`--accum` 控制梯度累积。每轮结束保存 `model.bin`。评估分别输出图像和音频的词元损失与准确率。

图像使用 RGB 8×8 块及学习得到的向量码本，输出为正方形 PNG。音频使用 40 维 log-Mel 特征，每 8 帧组成一个编码块。解码通过近似逆 Mel 和 Griffin-Lim 重建 16 kHz 单声道 PCM16 WAV。音频输入最长 10 秒。文本、输入媒体和目标共用 512 词元上下文，超出时需缩短样本。语料单行上限为 4 MiB。

随包 `demo17/model` 是 101,606 参数的合成示例，训练 301 轮、3,010 步。它学习四种颜色、横竖条、两种频率变化及少量跨模态配对。生成的 PNG 和 WAV 示例保存在 `demo17/outputs`。独立合成样本结果见 `verification.txt`。该模型尚不具备通用照片、自然语音或音乐生成能力。真实任务需要相应的训练数据、模型规模和独立评估。

## 对话与旧版模型

```powershell
.\neulon-cli.exe model-info --model demo16/model
.\neulon-cli.exe ask "描述图像和声音" --image demo16/assets/example.png --audio demo16/assets/example.wav
.\neulon-cli.exe chat
.\neulon-train.exe train demo16/train.jsonl my-chat --profile av16-micro --epochs 20 --batch 8 --lr 0.002
.\neulon-train.exe resume demo16/train.jsonl my-chat --epochs 5 --batch 8 --lr 0.002
.\neulon-train.exe eval demo16/valid.jsonl my-chat
```

对话支持 `/reset`、`/image 路径`、`/audio 路径`、`/clear` 和 `/exit`。对话模型的训练格式和旧版说明见 `legacy-016.md`。示例问答模型只学习了有限合成任务，开放式聊天需要单独训练。

## 本机 API

```powershell
.\neulon-server.exe --model demo16/model --synth-model demo17/model --port 8713
Invoke-RestMethod http://127.0.0.1:8713/v1/synth-model
$body = @{kind="image"; prompt="生成红色横条"} | ConvertTo-Json -Compress
$r = Invoke-RestMethod http://127.0.0.1:8713/v1/render -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
[IO.File]::WriteAllBytes((Join-Path $PWD "api-red.png"), [Convert]::FromBase64String($r.data_base64))
```

| 路由 | 用途 |
|---|---|
| GET /health | 服务版本 |
| GET /v1/model | 问答模型信息 |
| POST /v1/chat | 无历史问答，接受 prompt、image、audio、max_tokens |
| GET /v1/synth-model | 生成模型信息 |
| POST /v1/render | 接受 kind、prompt 及可选 image、audio、max_tokens、temperature、top_k、seed，返回 mime、codes、data_base64 |

`kind` 为 `image` 或 `audio`。媒体参数是服务所在机器上的文件路径。服务只监听 IPv4 回环，拒绝带 Origin 的请求。服务无鉴权，仅供可信本机程序访问，请勿转发到公网。

## 编译和验证

源码构建需要 MinGW-w64 GCC/G++、CMake 3.20 以上、Ninja 和 Windows PowerShell 或命令提示符。无需 Visual Studio。Python 3 可选，用于额外的端到端测试。运行 `build.cmd` 会构建、测试并安装到 `portable-017`。也可手动执行以下命令。

```powershell
cmake -S . -B build-017 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build-017 -j 3
ctest --test-dir build-017 --output-on-failure
cmake --install build-017 --prefix portable-017
```

在便携包目录运行 `check.cmd`。C ABI 示例和说明见 `sdk`。项目许可证见 `LICENSE`，图像解码器许可证见 `third_party/stb/LICENSE`。实验性 Vulkan 矩阵路径需通过 `-DNEULON_VULKAN=ON` 启用并安装 Vulkan SDK。随包生成模型使用 CPU。Windows 包的验证范围见 `verification.txt`。
