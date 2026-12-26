# 0.6.1-alpha

- AVX2/FMA 提示词矩阵内核增加六行计算块，保留余数与标量路径。
- 重排 FP32 解码的 Q/K/V 和 gate/up 共享输入向量加载。
- 注意力点积在支持 AVX2/FMA 时使用多累加器内核。
- 保留 reference、fast 和 packed 模式及原模型格式。

性能取决于处理器和模型。请用 neulon-infer-bench 分别测量提示词与解码，尤其留意六行计算块在不同线程数下的表现。
