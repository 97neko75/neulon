# neulon 0.6.4-alpha

Vulkan 驻留推理

- NEULM050 的 FP32 解码器支持 Vulkan 权重、KV 和中间激活驻留。
- 计算图按 token 记录到命令缓冲，完成后只取回最后的 logits。媒体编码仍在原有路径执行。
- 支持 CPU 自动回退、严格 Vulkan 模式、设备内存预算和独立数值对照。
- 驻留路径使用主机可见的 Vulkan 存储缓冲。独显上的速度需实测。
