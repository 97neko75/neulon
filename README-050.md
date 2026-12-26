# neulon 0.5.0-alpha

neulon 是原生 C++ 多模态深度学习框架。本版加入图像分块、图像分类与描述、图文问答、音频分类和 CTC 语音转写，并将任务训练、评估、推理接入命令行、C 接口、本地服务和 Windows 客户端。保留原有语言模型、媒体生成及 Vulkan 后端。

## Windows 使用

解压便携包并保留所有子目录。运行 `neulon.exe` 打开图形客户端。便携包附带旧版示例模型和合成媒体样本。0.5 附带一个仅用合成数据训练的示例模型。真实照片与语音需要使用有授权的数据训练。

```powershell
.\neulon-cli.exe --version
.\neulon-cli.exe vk-info
.\neulon-cli.exe vk-check
.\check.cmd -Vulkan
```

先用附带样本检查 0.5 流程。模型输出目录须尚不存在。

```powershell
.\neulon-train.exe train50 demo50/samples/train.jsonl demo50-run --epochs 2 --tiles 2 --validation demo50/samples/valid.jsonl --limit-epochs 1
.\neulon-train.exe resume50 demo50/samples/train.jsonl demo50-run --validation demo50/samples/valid.jsonl
.\neulon-train.exe eval50 demo50/samples/valid.jsonl demo50-run
.\neulon-cli.exe info50 demo50-run
.\neulon-cli.exe predict50 demo50-run image_class demo50/samples/valid-0.png
.\neulon-cli.exe predict50 demo50-run transcribe demo50/samples/valid-0.wav
.\neulon-cli.exe predict50 demo50-run vqa demo50/samples/valid-0.png "这是什么颜色？"
```

可直接打开 `demo50/model-example/CURRENT` 体验合成示例。

在图形客户端单击「打开模型文件」，选择训练目录内的 `CURRENT`。点击模式按钮切换对话、图像描述、生成、转写和分类。对话模式可以对一张图片提问，或转写一个音频附件。

| 程序 | 用途 |
|---|---|
| neulon.exe | Windows 图形客户端 |
| neulon-cli.exe | 推理、生成、模型信息、GPU 检查 |
| neulon-train.exe | 训练、续训、评估 |
| neulon-server.exe | 本机 HTTP API |
| neulon.dll | C ABI 框架接口 |

## 源码构建

Windows 需要 MinGW-w64 GCC/G++、CMake 3.20 以上和 Ninja。Python 3 用于扩展测试。无需 Visual Studio。

```powershell
.\build.cmd
# portable-050-cpu
```

GPU 版需要 Vulkan 头文件，可安装 Vulkan SDK 并设置 `VULKAN_SDK`。着色器的 SPIR-V 已包含在源码中。

```powershell
.\build-vulkan.cmd
# portable-050-vulkan
```

运行 GPU 版需要支持 Vulkan 的显卡驱动。可用 `NEULON_BACKEND=cpu` 强制 CPU。详细选项见 [VULKAN.md](VULKAN.md)。

## 文档

- [示例模型说明](demo50/MODEL-EXAMPLE.md)
- [0.5 数据格式、训练与推理](REAL-MULTIMODAL-050.md)
- [C 接口](sdk/API.md)
- [0.5 变更](CHANGELOG-050.md)
- [验证记录](verification-050.txt)
- [0.4 说明](README-040.md)
