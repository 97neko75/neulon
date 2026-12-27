# neulon 0.6.12-alpha 精简源码

neulon 是语言、图像和音频深度学习框架。源码提供 Windows 图形客户端、命令行、训练器、本地 HTTP 服务和 C ABI 动态库，支持 CPU 与可选 Vulkan 后端。

本包清理了历史示例权重、旧训练数据、重复脚本和过时的发布记录。当前合成示例和实际构建所需源码、测试、许可证均保留。旧模型格式的加载接口仍可使用，调用时请提供自己的模型目录。

## Windows 构建

准备 MinGW-w64 的 GCC/G++、CMake 3.20 以上和 Ninja。运行 Python 测试需要 Python 3。无需安装 Visual Studio。Vulkan 构建还需要 Vulkan SDK 头文件，运行时需要支持 Vulkan 的显卡驱动。

在源码根目录打开 PowerShell。

~~~powershell
.\build.cmd
# 可选 Vulkan 版本
.\build-vulkan.cmd
~~~

脚本编译、运行 CTest 并安装到 `portable-cpu` 或 `portable-vulkan`。在对应目录运行 `neulon.exe`。如果没有 Python，依赖 Python 的测试会被跳过。

## 程序

| 文件 | 用途 |
|---|---|
| `neulon.exe` | Windows 图形客户端 |
| `neulon-cli.exe` | 对话、推理、模型检查和性能测试 |
| `neulon-train.exe` | 训练、续训和评估 |
| `neulon-server.exe` | 仅监听本机回环的 HTTP 服务 |
| `neulon.dll` | C ABI 框架接口 |

在便携目录运行

~~~powershell
.\neulon-cli.exe --version
.\neulon-cli.exe model-info
.\neulon-cli.exe chat
.\neulon-cli.exe predict50 demo50/model-example caption demo50/samples/valid-0.png
.\neulon-train.exe train50 demo50/samples/train.jsonl my-model --epochs 2 --validation demo50/samples/valid.jsonl
.\neulon-train.exe resume50 demo50/samples/train.jsonl my-model --validation demo50/samples/valid.jsonl
.\neulon-server.exe --model50 my-model
~~~

未指定模型时，图形客户端、普通聊天 CLI 和服务使用 `demo50/model-example`。该模型只在合成色块、正弦音和少量模板对话上训练，不能代表真实照片、人声或通用聊天能力。使用自己的权重时可在 GUI 打开目录中的 `CURRENT`，或使用 `--model50 DIR`、`--model DIR` 等对应接口。

旧版模型需要显式指定。服务的 `--model`、`--synth-model`、`--model20` 分别启用对应旧接口。CLI 的旧媒体合成命令需要 `--model DIR`。原有模型文件请保留在包外。

## 检查

~~~powershell
.\check-lite.cmd
.\check.cmd
# Vulkan 便携目录中可额外检查 GPU
.\check-lite.cmd -Vulkan
~~~

## 文档

- [多模态训练与数据格式](docs/multimodal.md)
- [模型规模和资源](docs/model-scaling.md)
- [CPU 推理](docs/cpu-inference.md) · [INT8](docs/int8.md) · [上下文缓存](docs/context.md)
- [Vulkan 后端](docs/vulkan.md) · [性能测试](docs/performance.md)
- [本地服务](docs/service.md) · [C SDK](sdk/API.md)

示例媒体由脚本生成。自建模型请使用有权使用的数据，并独立评估效果。
