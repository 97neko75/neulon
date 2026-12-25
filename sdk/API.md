# neulon C ABI 0.2.0-alpha

接口使用 UTF-8 字符串、C 调用约定和 32 位 int、float。DLL 与程序置于同目录。句柄不可跨线程并发调用，也不可在执行期间关闭。失败时检查空指针或负值，然后读取同线程的 `nl_error()`。DLL 返回的字符串由 DLL 管理。

在 Windows 上可用 MinGW-w64 编译示例。

```powershell
gcc -std=c11 sdk/example.c ./neulon.dll -o example.exe
.\example.exe demo16/model
gcc -std=c11 sdk/synth_example.c ./neulon.dll -o synth-example.exe
.\synth-example.exe demo17/model
.\synth-example.exe demo17/model example-red.png
```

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

## NEULM020 统一接口

`nl20_open` 加载包含 model.bin 的目录，`nl20_close` 释放句柄。`nl20_info` 返回 JSON 信息。一个句柄不能并发调用。字符串均为 UTF-8。

`nl20_complete` 接受完整消息数组，最后一条须为 user。可在开头提供 system，其余角色交替。可选 image 和 audio 是当前请求的文件路径。该函数无隐藏历史。 `nl20_chat` 接受单条用户消息，完整结束后保存文字历史，`nl20_reset` 清除历史。

两个函数返回 0 表示正常结束，1 表示达到长度或上下文上限，2 表示回调取消，-1 表示错误。可选回调逐块接收完整 UTF-8 字符串，返回非零可取消。回调内不要再次调用同一句柄。调用后可通过 `nl20_text` 读取本次输出。指针由句柄管理，下次调用前自行复制。

`nl20_render` 的 kind 为 0 时输出 PNG，为 1 时输出 WAV。成功返回编码块数，失败返回 -1。输出路径必须尚不存在。 `nl20_train` 接受 train20、resume20 或 eval20，使用 `nl20_train_options` 配置预设、验证文件、码本、分词合并数和优化器参数。reset_best 非零时重置验证最佳值，需要提供验证文件。

```powershell
gcc -std=c11 sdk/unified_example.c ./neulon.dll -o unified-example.exe
.\unified-example.exe demo20/model/best
```
