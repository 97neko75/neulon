# neulon C ABI 0.8.4-alpha

接口使用 UTF-8 字符串、C 调用约定和 32 位 int、float。DLL 与程序置于同目录。句柄不可跨线程并发调用，也不可在执行期间关闭。失败时检查空指针或负值，然后读取同线程的 `nl_error()`。DLL 返回的字符串由 DLL 管理。

Windows 可用 MinGW-w64 编译示例。旧格式接口仍可读取调用方已有的模型，源码包不再附带旧示例权重。

## 对话与计算

| 接口 | 说明 |
|---|---|
| nl_version / nl_error | 版本和当前线程的错误信息 |
| nl_open / nl_close | 打开或关闭 NEULM016、NEULM013 模型目录 |
| nl_info | 返回模型结构与训练步数的 JSON |
| nl_generate | 输入提示词、可选图像与音频路径、参数，返回句柄持有的文本 |
| nl_reset | 清除对话历史 |
| nl_history_saved / nl_uncertain | 上一轮是否写入历史及是否触发不确定提示 |
| nl_confidence | 上次生成中最小的选中词元概率，不代表事实可信度 |
| nl_train | 同步训练、续训或评估对话模型 |
| nl_matmul | FP32 行主序矩阵乘法，三个缓冲区须互不重叠 |
| nl_legacy | 旧版命令行入口，使用标准输入输出 |

`nl_options` 的 raw=1 用于续写，stateless=1 禁用历史。附件须在当前请求重新提供。对话返回文本如需保留，请在下一次调用前复制。

## 媒体生成

| 接口 | 说明 |
|---|---|
| nl_synth_open / nl_synth_close | 打开或关闭包含 NEULM017 model.bin 的目录 |
| nl_synth_info | 返回模型信息 JSON |
| nl_synth_render | kind 为 0 生成 PNG，为 1 生成 WAV。可选输入媒体路径用 NULL 表示缺省。成功返回生成的编码块数 |
| nl_synth_reconstruct | 对输入媒体编码后重建，参数 kind 同上 |
| nl_synth_train | 模式为 synth、synth-resume 或 synth-eval。同步执行并打印进度，成功返回 0 |

`nl_synth_options` 包含 max_tokens、top_k、temperature、seed。NULL 参数使用贪心生成。输出文件须尚不存在。生成失败时返回 -1。训练参数 side 和 codes 只在首次训练时使用。更多语料格式见根目录说明。

## NEULM020 / NEULM021 / NEULM030 统一接口

`nl20_open` 加载包含 model.bin 的目录，`nl20_close` 释放句柄。`nl20_info` 返回 JSON 信息。一个句柄不能并发调用。字符串均为 UTF-8。

`nl20_integrity` 返回 1 表示 NEULM021 或 NEULM030 的 CRC32 已验证，0 表示旧版 NEULM020 未提供校验，空句柄返回 -1。`nl20_export` 将模型及优化器状态写入一个必须尚不存在的目录，成功返回 0，失败返回 -1。030 模型导出时保留 NEULM030，其余模型导出为 NEULM021。句柄的完整性状态仍反映最初加载的文件。

`nl20_complete` 接受完整消息数组，最后一条须为 user。可在开头提供 system，其余角色交替。可选 image 和 audio 是当前请求的文件路径。该函数无隐藏历史。 `nl20_chat` 接受单条用户消息，完整结束后保存文字历史，`nl20_reset` 清除历史。

两个函数返回 0 表示正常结束，1 表示达到长度或上下文上限，2 表示回调取消，-1 表示错误。可选回调逐块接收完整 UTF-8 字符串，返回非零可取消。回调内不要再次调用同一句柄。调用后可通过 `nl20_text` 读取本次输出。指针由句柄管理，下次调用前自行复制。

`nl20_render` 的 kind 为 0 时输出 PNG，为 1 时输出 WAV。成功返回编码块数，失败返回 -1。输出路径必须尚不存在。 `nl20_train` 接受 train20、resume20 或 eval20，使用 `nl20_train_options` 配置预设、验证文件、码本、分词合并数和优化器参数。reset_best 非零时重置验证最佳值，需要提供验证文件。



## 向量与训练接口

NEULM030 使用与 020/021 相同的 nl20_open、nl20_close、nl20_complete、nl20_chat 和 nl20_render。nl20_info 的 format 为 NEULM030，trainer 对象提供 completed、epochs、steps、total_steps 和 stale。nl20_export 保留训练状态和格式。使用 nl20_train 续训 030 会报错。

nl30_embed 接受已有 nl20 句柄。kind 为 0 时 input 是 UTF-8 文本，1 为图像路径，2 为 WAV 路径。out 为 NULL 且 capacity 为 0 时返回向量维数，随后分配足够的 float 缓冲区再调用。成功返回维数，失败返回 -1 并设置 nl_error。向量做 L2 归一化。只有经过配对训练的模型才适合跨模态相似度检索。

nl30_default_options 初始化 nl30_options。修改所需字段后调用 nl30_train。mode 为 train30、resume30 或 eval30。corpus 为生成 JSONL 路径，纯配对训练使用 "-"。directory 为模型目录。init、pairs、validation、pair_validation 为可选 UTF-8 路径，NULL 表示缺省。resume30 使用检查点内保存的训练设置，调用方只需提供相同数据路径和可选 limit_epochs。成功返回 0，失败返回 -1。调用同步执行，进度写到标准输出。


## 后端接口

`nl_backend_set` 接受 auto、cpu、vulkan，设置当前线程的计算后端，成功返回 0，失败返回 -1。CPU 构建拒绝 vulkan。auto 允许算子失败后回退 CPU。严格模式会将错误传给调用方。

`nl_backend_info` 返回设备、模式、预算等 JSON。`nl_backend_stats(reset)` 返回进程级调度次数、传输字节、峰值分配、调度耗时和回退次数，reset 非零时清零累计计数，保留峰值。两者的字符串归当前线程所有，下次调用前复制。

`nl_backend_check` 执行 CPU 和 Vulkan 数值对照。`nl_backend_bench(size, iterations)` 比较端到端矩阵乘法，size 为 16 至 1024，iterations 为 1 至 30。失败返回 NULL 并设置 nl_error。调用期间临时切换后端，结束后恢复当前线程原模式。

Windows SDK 调用方在所有调用结束、卸载 neulon.dll 之前调用 nl_backend_release()，释放进程级 Vulkan 资源。释放时不得有其他线程正在调用框架。后续计算可重新初始化后端。随包程序退出时自动释放。

## 多模态接口

`nl50_default_options` 初始化带 size 字段的 nl50_options。训练调用 `nl50_train(mode, manifest, directory, &options)`，mode 为 init50、train50、resume50 或 eval50。成功返回 0，失败返回 -1 并设置 nl_error。字符串使用 UTF-8。训练同步执行并打印进度。续训使用检查点中的设置，validation 须与首次训练一致。

`nl50_open` 加载包含 CURRENT 的模型目录，`nl50_close` 释放句柄。`nl50_info` 返回模型信息 JSON。`nl50_predict` 的 task 为 image_class、audio_class、transcribe、caption、vqa 或 chat。input 为媒体路径，question 用于 vqa 和 chat。返回 JSON 字符串由句柄拥有，下次调用前复制。句柄不能并发调用。max_tokens 范围为 1–512。

`nl50_render` 的 kind 为 0 时生成 PNG，为 1 时生成 WAV。输出文件须尚不存在。成功返回 0，失败返回 -1。输出质量依赖对应生成任务的训练。

```powershell
gcc -std=c11 sdk/real050_example.c ./neulon.dll -o real050-example.exe
.\real050-example.exe my-model image_class photos/cat.jpg ""
```

`nl50_complete` 和 `nl50_bench` 分别用于对话和基准测试。前者接收 `nl20_message` 数组，角色交替，最后一条必须为 user，开头可有 system。返回由句柄持有的 JSON，包含 text 字段。后者接收提示词、最大 token 数、预热次数和测量次数，返回 JSON 格式的生成耗时、吞吐、峰值进程内存和后端计数。失败均返回 NULL，可通过 nl_error 查询原因。调用方应在下一次调用前复制结果。

GUI 在 0.5 模型的纯文字对话中保留最近 32 轮。新对话、切换模型或模式会清空历史。图像问答、语音转写和生成任务各自处理当前附件。

## 缓存接口

nl50_cache_stats 返回当前句柄的缓存统计 JSON。nl50_cache_clear 释放缓存。参考 ../docs/context.md 设置推理窗口和预算。

## Vulkan 驻留

Vulkan 构建的 nl50_cache_stats 包含 gpu 字段。详细限制和环境变量见 ../docs/vulkan.md。

## 并发与取消

nl50_fork 创建共享只读权重的独立推理句柄。nl20_fork 和 nl_synth_fork 提供对应功能。每个句柄由调用方独立关闭，不能并发使用同一句柄。

nl50_set_kv_budget 设置字节数并清空缓存，最小 1 MiB。nl50_complete_ex、nl50_predict_ex、nl50_render_ex 的取消回调返回非零时停止。取消在 token 或音频窗口边界检查。失败时通过 nl_error 获取错误。服务配置见 ../docs/service.md。

## 性能分析

nl50_profile 返回 CPU/Vulkan 对比 JSON。可选策略路径仅在输出一致且满足校准条件时写入。详见 ../docs/performance.md。结果由句柄持有，下一次调用该句柄前请复制需要的数据。

## KV 查询

`uint64_t nl50_cache_bytes(nl50 *model)` 返回当前句柄的 KV 分配字节数。空句柄返回零并设置错误信息。句柄遵循原有的单会话调用约定。

## 0.7 语言训练和聊天

调用 nl070_train_defaults 初始化 nl070_train_options，再修改字段。nl070_train 支持 pretrain、sft、resume、eval-pretrain 和 eval-sft。训练数据为 UTF-8 JSONL。resume 必须提供与原训练相同的文件和验证集。成功返回 0，失败返回 -1 并设置 nl_error。调用同步执行。

用 nl50_open 打开训练输出或 best 目录，使用 nl070_chat_defaults 初始化聊天选项。nl070_chat 接收交替排列的消息，可在开头添加 system，最后一条应为 user。temperature 为 0 时使用贪心。回调为 NULL 时只返回结果，非空时逐段接收完整 UTF-8 内容。回调或取消函数返回非零会终止生成。结果归模型句柄所有，下次调用前请复制。失败返回 NULL。

示例源码位于 chat075_example.c。每个句柄同一时间只由一个线程使用。


## 0.7.12 压缩与扩层

nl076_pack(source, output, bits) 将模型目录导出到新 .nlq 文件，bits 为 4 或 8。nl50_open 可打开该文件用于推理。nl076_grow(source, output, layers) 生成新模型目录，随后使用 nl070_train 的 init 选项微调。两者成功返回 0，失败返回 -1。nl076_compare(source, packed, prompt, steps) 在 CPU 上返回 JSON，字符串由线程局部缓冲区持有，下次调用前复制。失败返回 NULL。压缩格式不支持训练或 Vulkan 解码。详情见 docs/optimization076.md。

## 0.8 语言训练

调用 nl080_train_defaults 初始化 nl080_train_options，设置 batch 为 1–8。nl080_train 的 mode 为 pretrain、sft 或 resume。输入可以是 JSONL 或对应的 .index.json。resume 需要相同验证文件，checkpoint_steps 为 0 时使用保存值。stop_steps 为 0 表示训练到结束。函数同步执行，成功返回 0，失败返回 -1 并设置 nl_error。示例见 train080_example.c。
