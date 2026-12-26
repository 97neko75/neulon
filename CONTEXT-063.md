# 0.6.3 长上下文

默认使用模型训练时的上下文长度。NEULON_CONTEXT 可设置 16 至 8192 的推理窗口，RoPE 按绝对位置计算。超过训练窗口可能降低回答质量，需要独立评测。原有训练和 reference 路径保持原窗口。

~~~powershell
$env:NEULON_BACKEND = "cpu"
$env:NEULON_CONTEXT = "2048"
$env:NEULON_PREFILL_CHUNK = "128"
$env:NEULON_KV_MB = "256"
~~~

CPU 预填充分块范围为 1 至 1024，默认 128。KV 内存约为 2 × 层数 × 容量 × 隐藏宽度 × 4 字节，不包含临时激活和模型权重。启用跨请求缓存时，超过预算的请求会报错。设置 NEULON_KV_REUSE=0 可关闭跨请求缓存。

nl50_cache_stats 返回请求数、命中数、复用和预填充 token 数、容量与 KV 字节。nl50_cache_clear 释放当前缓存。句柄不能并发调用。
