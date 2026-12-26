# neulon 0.6.5-alpha

本版聚焦本地服务并发调度，沿用 NEULM050 模型与原有训练流程。

## Windows 编译

需要 MinGW-w64 GCC/G++、CMake 3.20 以上和 Ninja。无需 Visual Studio。Vulkan 构建另需 Vulkan SDK 头文件及可用驱动。

~~~powershell
.\build.cmd
cd portable-065-cpu
.\neulon-cli.exe --version
.\check-lite.cmd
~~~

从源码根目录运行 .\build-vulkan.cmd 可生成 portable-065-vulkan。构建脚本运行 CTest 后安装客户端、CLI、训练器、服务和 DLL。

## 本版内容

- 本地 HTTP 服务增加有界工作线程和等待队列，过载返回 503。
- 工作线程共享只读 CPU 权重，分别保留生成结果和 KV 缓存。
- 增加 /v5/chat、/stats、请求超时及 NEULM050 的协作取消。
- 提供共享权重的 SDK 句柄分叉、KV 预算和取消回调。

## 相关文档

- [变更记录](CHANGELOG-065.md)
- [性能路线](PERFORMANCE-ROADMAP.md)
- [长上下文说明](CONTEXT-063.md)
- [Vulkan 驻留说明](VULKAN-064.md)
- [本地服务说明](SERVICE-065.md)
- [SDK 接口](sdk/API.md)
- [验证记录](verification-065.txt)

其他历史功能与格式见随包的 README-050.md、INFERENCE-CPU.md 和历史变更记录。
