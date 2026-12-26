# 0.4.0-alpha

- 增加可选 Vulkan 计算后端，支持矩阵、归一化、RoPE、注意力、卷积、池化、嵌入、损失和 AdamW 的主要训练计算。
- 增加可复用缓冲区、设备选择、内存预算、严格模式和自动 CPU 回退。
- 增加 vk-info、vk-check、vk-bench、vk-stats 和对应 C ABI，训练器可输出 GPU 统计。
- 保留 NEULM030 检查点及既有模型兼容性，增加 GPU 续训与 CPU 加载测试。
- 提供无需 Visual Studio 的 CPU 与 Vulkan Windows 构建脚本。
- 当前实现逐算子同步与传输，实际设备性能需单独测量。
