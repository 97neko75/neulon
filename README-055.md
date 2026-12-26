# neulon 0.5.5-alpha

neulon 是原生 C++ 图文音深度学习框架。本次合并交付 0.5.0 至 0.5.5 的开发成果，重点是模型规模、训练内存和参数核验。保留图形客户端、CLI、训练器、本地 HTTP 服务、C ABI 和可选 Vulkan 后端。

## Windows 使用

解压整个便携包，运行 neulon.exe。无需 Visual Studio。先运行检查，再选择模型规模。

~~~powershell
.\check.cmd
.\neulon-cli.exe --version
.\neulon-cli.exe scale-info
.\neulon-cli.exe scale-info s27m --vocab 1197
~~~

检查 GPU 时使用 .\check.cmd -Vulkan。图形客户端可通过打开模型文件选择训练目录中的 CURRENT。

## 训练

使用带 task、source、license 的 JSONL 清单。样本格式见 demo50/samples。输出目录须尚不存在。

~~~powershell
.\neulon-train.exe train50 demo50/samples/train.jsonl my-s1m --profile s1m --epochs 2 --accum 4 --validation demo50/samples/valid.jsonl --limit-epochs 1
.\neulon-train.exe resume50 demo50/samples/train.jsonl my-s1m --validation demo50/samples/valid.jsonl
.\neulon-cli.exe info50 my-s1m
.\neulon-cli.exe predict50 my-s1m chat "你好"
~~~

合成示例只用于流程验证。请用有授权的真实图像、语音及对话数据训练和独立评估。scale-info 给出配置的参考参数量，info50 显示模型实际参数量。词表根据训练数据构建，实际数目可能小于参考值。

## 源码编译

Windows 需要 MinGW-w64 GCC/G++、CMake 3.20 以上和 Ninja。Python 3 用于扩展测试。GPU 构建还需要 Vulkan 头文件及支持 Vulkan 的驱动。

~~~powershell
.\build.cmd
.\build-vulkan.cmd
~~~

CPU 构建输出到 portable-055-cpu，GPU 构建输出到 portable-055-vulkan。构建脚本分别运行对应测试。精简源码包可以运行 .\build-code.cmd。

## 文档

- [参数规模与内存](SCALE-055.md)
- [版本变更](CHANGELOG-055.md)
- [图文音任务与数据格式](REAL-MULTIMODAL-050.md)
- [Vulkan](VULKAN.md)
- [C 接口](sdk/API.md)
- [验证记录](verification-055.txt)
- [0.5.0 原始说明](README-050.md)
