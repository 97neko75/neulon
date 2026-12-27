# 性能与开销测试

使用 `perf50` 查看 CPU 与 Vulkan 的测量结果。Vulkan 构建和可用设备是 GPU 测量的前提。不同设备可能产生细微浮点差异。

~~~powershell
.\neulon-cli.exe perf50 demo50/model-example "你好" --max-tokens 16 --warmup 1 --iterations 3
.\neulon-cli.exe vk-info
.\neulon-cli.exe vk-bench 256 5
~~~

对照测试会先检查输出和后端，再交替计时。示例模型很小，测得的收益可能有限。

~~~powershell
python .\bench072.py --cli .\neulon-cli.exe --model .\demo50\model-example --feature prefill
python .\bench072.py --cli .\neulon-cli.exe --model .\demo50\model-example --feature sampler
python .\bench072.py --cli .\neulon-cli.exe --model .\demo50\model-example --feature barriers
~~~

屏障对照需 Vulkan 版本。服务空闲 KV 回收由 `--kv-idle-ms` 控制，设为 0 可关闭。模型权重和其他工作缓冲不随该缓存一起回收。
