# neulon 0.4.0-alpha

neulon 是原生 C++ 多模态深度学习框架，提供语言、图像、音频的训练、推理和本地服务。本版增加可选 Vulkan 计算后端，保留独立 CPU 构建。现有 NEULM030 模型和优化器检查点可在 CPU 与 Vulkan 之间加载和续训，无需转换。

## Windows 使用

解压完整便携包，保留子目录。图形客户端可直接运行。GPU 版需要支持 Vulkan 的显卡驱动，运行时不需要 Vulkan SDK 或 Visual Studio。

```powershell
.\neulon-cli.exe --version
.\neulon-cli.exe vk-info
.\neulon-cli.exe vk-check
.\neulon-cli.exe vk-bench 256 5
.\check.cmd -Vulkan
.\neulon.exe
```

| 程序 | 用途 |
|---|---|
| neulon.exe | Win32 图形客户端 |
| neulon-cli.exe | 推理、生成、检索、GPU 检查与基准 |
| neulon-train.exe | 训练、续训和评估 |
| neulon-server.exe | 本机 HTTP API |
| neulon.dll | C ABI 框架接口 |

默认自动选择可用硬件 GPU。需要强制 Vulkan 以发现错误时，可先设置下列环境变量。选回 CPU 可将值改为 `cpu`。

```powershell
$env:NEULON_BACKEND = "vulkan"
$env:NEULON_GPU_STATS = "1"
.\neulon-train.exe train30 demo30/replay.jsonl my-run --init demo20/model/best --pairs demo30/train.jsonl --validation demo30/replay-valid.jsonl --pair-validation demo30/valid.jsonl --epochs 2 --batch 4
Remove-Item Env:NEULON_BACKEND, Env:NEULON_GPU_STATS
```

后端选项、内存预算、性能限制和排错见 [VULKAN.md](VULKAN.md)。

## 模型与服务

```powershell
.\neulon-cli.exe chat20 demo30/model/best
.\neulon-cli.exe search30 demo30/model/best text "红色横条" image demo16/assets/0-0-0-0.png demo16/assets/1-0-0-0.png
.\neulon-server.exe --model20 demo30/model/best --port 8713
```

服务仅监听 IPv4 回环。GET /v3/model 返回模型信息，POST /v3/embed 支持 text、image、audio，原有 /v2/chat、/v2/render、/v2/model 继续可用。训练数据、参数与断点恢复见 [demo30/TRAINING.md](demo30/TRAINING.md)。SDK 文档见 [sdk/API.md](sdk/API.md)。

## 从源码构建

安装 MinGW-w64 GCC/G++、CMake 3.20 以上和 Ninja。Python 3 可选，用于扩展测试。无需 Visual Studio。

```powershell
.\build.cmd
# 输出 portable-040-cpu
```

GPU 版还需要 Vulkan 头文件，可安装 Vulkan SDK 并设置 `VULKAN_SDK`。源码已包含编译好的 SPIR-V，普通构建无需运行着色器编译器。

```powershell
.\build-vulkan.cmd
# 输出 portable-040-vulkan
```

也可用 CMake 的 `-DNEULON_VULKAN=ON` 启用后端，默认为 OFF。若 CMake 找不到头文件，传入 `-DNEULON_VULKAN_INCLUDE_DIR=C:\VulkanSDK\版本\Include`。修改着色器后运行 `python gpu/compile_shaders.py`，需要 glslc。

## 能力范围

随包模型主要使用合成图像、音调配对和小型对话数据训练，不能据此判断开放领域聊天、真实照片理解或语音转写能力。0.4 的 Vulkan 后端按运算传输数据，支持计算链中的主要张量算子和 AdamW，尚未实现跨算子常驻显存。小模型和核显可能因传输与同步开销变慢。请以目标设备实测为准。

旧版兼容说明见 [README-030.md](README-030.md)。验证范围见 [verification-040.txt](verification-040.txt)。许可证见 LICENSE 和 third_party/stb/LICENSE。
