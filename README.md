# neulon 0.3.0-alpha

neulon 是原生 C++ 多模态深度学习框架，提供语言、图像、音频的训练、推理和本地服务。0.3 引入可续训的 NEULM030、图文与音文对齐训练，以及跨模态向量检索。原有 NEULM020/021 模型仍可加载。旧版模型和接口见 [README-021.md](README-021.md)。

## Windows 使用

完整解压便携包，保留所有文件夹。先在解压目录运行

```powershell
.\check.cmd
.\neulon.exe
```

图形客户端提供对话、图像和音频附件、媒体生成。也可打开自定义模型目录中的 model.bin。命令行和服务使用同一个 DLL。

| 程序 | 用途 |
|---|---|
| neulon.exe | Win32 图形客户端 |
| neulon-cli.exe | 对话、生成、向量与检索 |
| neulon-train.exe | 训练、续训和评估 |
| neulon-server.exe | 本机 HTTP API |
| neulon.dll | C ABI 框架接口 |

```powershell
.\neulon-cli.exe info20 demo30/model/best
.\neulon-cli.exe chat20 demo30/model/best
.\neulon-cli.exe search30 demo30/model/best text "红色横条" image demo16/assets/0-0-0-0.png demo16/assets/1-0-0-0.png
.\neulon-cli.exe embed30 demo30/model/best audio demo30/assets/tone-0-0-0.wav
.\neulon-train.exe eval30 - demo30/model/best --pairs demo30/test.jsonl
```

检索按归一化向量的余弦相似度从高到低排序。文本、图像和音频均可作为查询或候选。图片支持 PNG、JPEG、BMP，音频支持最长 10 秒的 PCM16 WAV。编码器会缩放图像并提取音频频谱。模型是否学会对应关系取决于训练数据。

## 训练

详细格式和参数见 [demo30/TRAINING.md](demo30/TRAINING.md)。从已有模型启动一轮新训练

```powershell
.\neulon-train.exe train30 demo30/replay.jsonl my-run --init demo20/model/best --pairs demo30/train.jsonl --validation demo30/replay-valid.jsonl --pair-validation demo30/valid.jsonl --epochs 20 --batch 4 --lr 0.0003 --warmup 10 --align-weight 0.5 --patience 5
.\neulon-train.exe resume30 demo30/replay.jsonl my-run --pairs demo30/train.jsonl --validation demo30/replay-valid.jsonl --pair-validation demo30/valid.jsonl
```

训练按轮保存 model.bin。有验证集时保存 best/model.bin。断点保留优化器、调度、早停计数和数据指纹。使用 `--limit-epochs 1` 可以主动在一轮后暂停。原模型不会被修改。0.2 程序无法读取 NEULM030。

## 本地 API

```powershell
.\neulon-server.exe --model20 demo30/model/best --port 8713
$body = @{kind="text";input="红色横条"} | ConvertTo-Json -Compress
Invoke-RestMethod http://127.0.0.1:8713/v3/embed -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

GET /v3/model 返回模型信息。POST /v3/embed 接受 kind 为 text、image 或 audio，input 为文字或本地文件路径，返回 embedding 数组和 dimensions。原有 /v2/chat、/v2/render 和 /v2/model 继续可用。服务仅监听 IPv4 回环，拒绝带 Origin 的请求，供可信本机程序使用。C 接口见 [sdk/API.md](sdk/API.md)。

## 构建

Windows 使用 MinGW-w64 GCC/G++、CMake 3.20 以上和 Ninja，无需 Visual Studio。运行 `build.cmd`。Python 3 可选，用于扩展测试和重建合成数据。CPU 便携包运行时无需 Python。可用 `-DNEULON_VULKAN=ON` 编译需要 Vulkan SDK 的实验性矩阵路径。

```powershell
cmake -S . -B build-030 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build-030 -j 3
ctest --test-dir build-030 --output-on-failure
cmake --install build-030 --prefix portable-030
```

## 模型范围

随包 030 模型从已有小型模型继续训练，使用合成色条和音调配对以及少量对话回放。检索成绩仅代表这些合成类别。开放领域聊天、真实照片和自然语音能力仍需更大规模的授权数据和独立评估。实测范围与限制见 [verification-030.txt](verification-030.txt)。许可证见 LICENSE，图像解码器许可证见 third_party/stb/LICENSE。
