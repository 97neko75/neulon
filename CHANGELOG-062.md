# 0.6.2-alpha

- 增加按输出通道对称量化的 INT8 解码器投影，激活、累加、归一化和注意力保留 FP32。
- CPU 支持 AVX2/FMA 与标量 INT8 权重解码。
- int8-compact 推理句柄转换后释放解码器 FP32 投影权重，支持聊天与媒体生成。
- 增加 INT8 数值误差、缓存开销、量化耗时和吞吐基准。
- 沿用 NEULM050 文件格式。训练、原始模型及显式 Vulkan 路径保持原有行为。

## 源码包清理

移除与 model/model.bin 字节相同的 demo20、demo30 的 best 副本，并将随包引用指向保留的 model 目录。移除 Python 缓存。
