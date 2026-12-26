# neulon 0.6.2-alpha

neulon 是原生 C++ 图像、音频与语言深度学习框架。0.6.x 为性能优化系列。首个版本聚焦 CPU 推理的提示词处理、解码与加载内存，沿用 NEULM050 模型格式和已有训练流程。

## Windows 编译

使用 MinGW-w64 GCC/G++、CMake 3.20 以上和 Ninja，无需 Visual Studio。Python 3 用于扩展测试。可选 Vulkan 构建还需 Vulkan SDK 头文件和驱动。

~~~powershell
.\build.cmd
cd portable-062-cpu
.\neulon-cli.exe --version
.\neulon-infer-bench.exe --bench s100m 4 32 32 3
~~~

从源码根目录执行 .\build-vulkan.cmd 可构建 portable-062-vulkan。构建脚本会运行 CTest。图形客户端为 neulon.exe，其他程序为 neulon-cli.exe、neulon-train.exe、neulon-server.exe 和 neulon.dll。

## 推理模式

~~~powershell
$env:NEULON_BACKEND = "cpu"
$env:NEULON_INFER = "packed"
.\neulon.exe
~~~

默认 CPU 路径不复制权重。packed 模式缓存重排权重，首次生成有额外耗时并增加内存占用。reference 模式保留原始逐 token 路径。性能随硬件和模型而变化。

## 文档

- [CPU 推理构建、基准和测试](INFERENCE-CPU.md)
- [0.6.x 性能路线](PERFORMANCE-ROADMAP.md)
- [0.6.0 变更](CHANGELOG-060.md)
- [Linux 验证记录](verification-060.txt)
- [训练和模型配置](SCALE-059.md)
- [图文音任务与数据格式](REAL-MULTIMODAL-050.md)
- [Vulkan](VULKAN.md)
- [C 接口](sdk/API.md)

随机初始化模型可用于测量运行速度。聊天质量需要经过训练并独立评估的权重。随包的示例权重为小型合成示例。

## 0.6.2 INT8

可设置 NEULON_INFER=int8 或 int8-compact。后者在打开推理句柄时量化并释放部分 FP32 权重。量化误差、内存限制和基准命令见 [INT8-062.md](INT8-062.md)。

## 版本记录

- [0.6.1 内核优化](CHANGELOG-061.md)
- [0.6.1 验证与基准](verification-061.txt)
- [0.6.2 变更](CHANGELOG-062.md)
- [0.6.2 验证与基准](verification-062.txt)
