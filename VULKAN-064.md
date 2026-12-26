# 0.6.4 Vulkan 驻留推理

运行 build-vulkan.cmd 构建 Vulkan 版本。默认 auto 模式尝试可用硬件设备，失败时回退 CPU。严格模式遇到错误会返回错误。

~~~powershell
$env:NEULON_BACKEND = "vulkan"
$env:NEULON_VK_MEMORY_MB = "128"
.\neulon-cli.exe vk-info
.\neulon-cli.exe vk-check
.\neulon-vulkan-resident-check.exe
~~~

NEULON_VK_DEVICE 可指定设备序号。软件设备需要显式选择，适用于开发验证。NEULON_VK_RESIDENT=0 可关闭驻留解码。INT8 和 packed 模式使用 CPU。

驻留路径覆盖 NEULM050 的 FP32 文字解码，权重、KV 和临时激活保存在单个 Vulkan 存储缓冲。每步读取 logits，输入 embedding 由主机上传。预填充按 8 个位置提交。图像和音频编码、训练及媒体生成仍使用原有计算路径。

nl50_cache_stats 中的 gpu 字段记录设备、权重和 KV 字节、缓冲分配及上传下载计数。预算同时受设备 storage buffer 上限约束。每个独立句柄的驻留缓冲分别占用设备内存。集成显卡和独显的实际速度需分别测量。
