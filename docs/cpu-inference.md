# CPU 推理

NEULM050 的推理路径可按需选择计算和内存模式。模型能力取决于权重训练。

## Windows 构建

使用原有的 MinGW-w64 GCC/G++、CMake 和 Ninja。在源码目录的 PowerShell 中运行

~~~powershell
.\build.cmd
cd .\portable-cpu
$env:NEULON_BACKEND = "cpu"
.\neulon-cli.exe info50 .\demo50\model-example
.\neulon-cli.exe bench50 .\demo50\model-example "你好" --max-tokens 16 --warmup 1 --iterations 3
~~~

可选 Vulkan 构建需要 Vulkan SDK 头文件

~~~powershell
.\build-vulkan.cmd
~~~

生成到 portable-vulkan。要使用 CPU 路径，设置 NEULON_BACKEND=cpu。严格 Vulkan 模式仍使用原有 GPU 路径。

## 运行模式

| NEULON_INFER | 行为 |
|---|---|
| auto，默认 | CPU 构建启用批量提示词处理。Vulkan 构建保持原有后端选择 |
| fast | 在 CPU 或自动后端下使用优化的 CPU 解码器 |
| packed | 同 fast，并在第一次生成时缓存转置后的 FP32 解码权重 |
| reference | 使用原逐 token 解码器，便于比较 |

显式选择 NEULON_BACKEND=vulkan 时始终使用原 Vulkan 路径。需要纯 CPU 执行时设置 NEULON_BACKEND=cpu。使用完可清除环境变量

~~~powershell
$env:NEULON_BACKEND = "cpu"
$env:NEULON_INFER = "packed"
$env:NEULON_THREADS = "4"
.\neulon-cli.exe bench50 .\demo50\model-example "你好" --max-tokens 16 --iterations 3
Remove-Item Env:NEULON_INFER
Remove-Item Env:NEULON_BACKEND
Remove-Item Env:NEULON_THREADS
~~~

fast 不复制模型权重。packed 额外缓存转置的 FP32 权重，首次生成有重排开销。s100m 的额外权重约 346 MiB。该缓存只用于推理句柄，训练不使用。NEULON_THREADS 控制批量处理的工作线程数，优化路径最多使用 8 个线程。逐 token 重排解码使用单线程，避免每层同步开销。

## 实现范围

- 提示词按层批量计算，复用矩阵权重，并填充后续生成所需的 KV 缓存。
- 生成时复用 KV 缓存与工作缓冲。提示词中间位置不计算词表输出。
- 推理加载跳过 Adam 状态并释放参数梯度。校验和及权重有限值检查仍保留。
- 训练、旧格式模型和显式 Vulkan 计算路径保持原有实现。

推理加载时仍会扫描检查点校验和，构建模型时也会短暂分配梯度。NEULON_RAM_MB 是模型数组准入估计，工作缓冲和其他内存另计。

## 基准与验证

portable 包中包含 neulon-infer-bench.exe。基准使用固定种子的随机初始化模型和固定输入 token，分别测量提示词和固定步数解码。它不会评估回答质量。

~~~powershell
.\neulon-infer-bench.exe --bench s100m 4 32 32 3
.\neulon-infer-bench.exe --bench-packed s100m 4 128 32 3
.\neulon-infer-bench.exe --check
.\neulon-infer-bench.exe --check-large
~~~

参数依次为配置、提示词线程数、提示词 token 数、解码 token 数和重复次数。大型检查会分配约数 GB 内存。packed 基准单独报告权重重排耗时，稳态耗时不含重排。

基准耗时随硬件、模型规模和负载变化。请在目标机器上运行并记录结果。
