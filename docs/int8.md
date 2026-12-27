# INT8 混合精度推理

在 PowerShell 中设置 CPU 后端并选择模式。

~~~powershell
$env:NEULON_BACKEND = "cpu"
$env:NEULON_INFER = "int8-compact"
.\neulon-cli.exe predict50 .\demo50\model-example chat "你好" --max-tokens 16
~~~

- auto / fast 保持 FP32 推理。packed 使用额外的 FP32 重排缓存。
- int8 在首次生成时量化解码器投影，原 FP32 权重保留。首次转换有耗时，内存会增加。
- int8-compact 在打开 NEULM050 推理句柄时转换投影并释放对应 FP32 数组。模式固定在句柄上，切换环境变量后须重新打开模型。图像与音频编码器、嵌入、偏置和其余计算仍为 FP32。
- reference 保留原路径。compact 句柄无法切换回原路径。显式 Vulkan 与 compact 不兼容。
- 模型文件仍是原始 NEULM050。打开时需要先加载并校验原始权重，转换期间的峰值内存会高于稳态。没有生成可独立加载的压缩文件。
- NEULON_RAM_MB 限制模型数组和量化转换估计值，工作缓冲与其他分配另计。

测量误差与速度。

~~~powershell
.\neulon-infer-bench.exe --check-int8
.\neulon-infer-bench.exe --check-int8-model .\demo50\model-example
.\neulon-infer-bench.exe --bench-int8 s100m 4 64 16 3
~~~

基准使用固定随机权重与 token，比较优化 FP32 和 INT8。量化时间单独报告，解码速度不包含量化时间。真实模型的质量应使用独立任务数据评估。logits 对照和少量 top1 一致不能证明聊天质量保持不变。
