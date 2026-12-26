# 0.6.5 本地服务

~~~powershell
.\neulon-server.exe --model50 .\my-model --workers 2 --queue 16 --timeout-ms 30000 --kv-budget-mb 512
~~~

服务只监听 127.0.0.1。工作线程数为 1 至 8，队列长度为 1 至 1024。队列满时返回 503。超时返回 504。默认超时包含排队时间。连接关闭后，支持取消的任务在下一个 token 或音频窗口边界停止。长时间的单次预填充、媒体解码和旧版接口无法立即中断。

POST /v5/chat 接受 messages、max_tokens 和可选 timeout_ms。也可在 /v5/predict 和 /v5/render 中传入 timeout_ms。GET /stats 返回队列、活动数、拒绝、取消、超时和最近 1024 次请求的延迟分位数。GET /health 返回版本。

KV 预算在工作线程间均分，约束 NEULM050 聊天的 KV。模型权重、临时激活和 Vulkan 缓冲另计。Vulkan 驻留缓冲按工作线程分别分配，核显建议先用一个工作线程测量。CPU 推理可按机器情况设置 NEULON_THREADS，避免工作线程与计算线程过量叠加。

SDK 的 nl50_fork、nl20_fork 和 nl_synth_fork 创建独立推理句柄并共享只读权重。不能并发使用同一个句柄。nl50_complete_ex、nl50_predict_ex 和 nl50_render_ex 接受取消回调。nl50_set_kv_budget 设置单句柄 KV 上限并清空已有缓存。

## 压力测试

服务启动后运行以下命令。脚本记录成功请求吞吐、延迟分位数及 HTTP 状态码。重复提示词会使用服务端缓存，测量冷启动时请重启服务并设定预热次数。

~~~powershell
python .\bench_service065.py --requests 32 --concurrency 2 --max-tokens 32
~~~
