# Vulkan 后端

## 运行与选择

GPU 版动态加载 Windows 的 vulkan-1.dll，或 Linux 的 libvulkan.so.1。显卡驱动需要提供 Vulkan 计算队列、至少 104 字节 push constants、满足工作组限制的设备和可映射的存储缓冲区。默认优先选独立 GPU，其次集成 GPU、虚拟 GPU。软件设备需通过设备编号显式选择。

| 环境变量 | 值 | 作用 |
|---|---|---|
| NEULON_BACKEND | auto、cpu、vulkan | 默认 auto。auto 遇到不支持的运算、预算不足或 Vulkan 错误时回退 CPU。vulkan 遇到错误立即报错。 |
| NEULON_VK_DEVICE | 从 0 开始的设备编号 | 指定 Vulkan 枚举顺序中的设备，也允许显式选择软件设备。 |
| NEULON_VK_MEMORY_MB | 4 至 1024 | 单个复用存储缓冲区的预算，默认 128 MiB，并受设备存储范围和主机可见堆限制。进程总内存可能更高。 |
| NEULON_GPU_STATS | 任意非空值 | train30、resume30、eval30 和 train50、resume50、eval50 结束后向标准错误输出设备与计算统计。 |
| NEULON_THREADS | 1 至 32 | CPU 并行线程数，默认 4。 |

```powershell
.\neulon-cli.exe vk-info
.\neulon-cli.exe vk-check
.\neulon-cli.exe vk-bench 256 5
$env:NEULON_BACKEND = "vulkan"
.\neulon-cli.exe chat20 demo30/model/best
Remove-Item Env:NEULON_BACKEND
```

vk-info 显示设备、预算和当前模式。vk-check 使用相同输入比对 CPU 与 GPU 的前向、梯度、KV 缓存和 AdamW 更新，失败时进程返回非零。vk-bench 测量端到端矩阵乘法，包含上传、调度、同步和下载。统计中的 dispatch_ms 为累计调度耗时，peak_bytes 为缓冲区峰值分配量，fallbacks 为回退次数。独立运行 vk-stats 只显示该新进程的统计。

## 实现范围

GPU 支持矩阵乘法和转置梯度、逐元素运算、广播、层归一化、RMSNorm、RoPE、SwiGLU、嵌入查表和梯度、带掩码注意力前向与反向、增量 KV 注意力、卷积前向与输入及权重梯度、最大与平均池化、交叉熵、对比损失、向量归一化、梯度裁剪所需计算和 AdamW 更新。

同一进程复用映射缓冲区、命令缓冲区及计算管线。GPU 调度串行执行。张量和优化器的主副本仍在主机内存，每个算子进行必要的数据拷贝与同步。模型加载、数据解码、数据读取、采样和部分归约仍在 CPU 上进行。训练按现有样本循环与梯度累积执行，尚无全图常驻显存或跨算子融合。速度取决于设备和张量大小。

## 构建与排错

CPU 构建无 Vulkan 头文件或运行时依赖。GPU 构建只需 Vulkan 头文件，预编译着色器已嵌入源码。更改 `gpu/*.comp` 后用 SDK 的 glslc 执行 `python gpu/compile_shaders.py`。可用 `--compiler 路径` 指定工具。

vk-info 若提示 loader unavailable，检查显卡驱动。若没有合适设备，确认 Vulkan 驱动支持计算队列。默认模式会忽略软件设备。若严格模式报告预算不足，可在设备允许范围内增大 NEULON_VK_MEMORY_MB，或切回 CPU。预算变更须在启动进程前设置。

同一模型格式可在 CPU 和 GPU 加载。浮点运算顺序可能不同，训练结果不保证逐位一致。报告 GPU 问题时附上 vk-info、vk-check、vk-bench 和显卡驱动版本。

gpu/vulkan.hpp、matmul.comp 和 kernel.inc 保留为旧版实现记录。0.4 使用 gpu/backend.hpp、compute.comp 和 gemm.comp。
