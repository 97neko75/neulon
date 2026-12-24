# neulon C ABI · 0.1.6-alpha

从包根目录执行以下命令，可用 MinGW-w64 编译示例。DLL 与程序同目录。sdk 下的导入库用于 Windows x64，并不包含模型。MinGW 也可以直接链接 neulon.dll。

    gcc -std=c11 sdk/example.c ./neulon.dll -o example.exe
    .\example.exe joint-1m

接口使用 UTF-8 字符串、C 调用约定和 32 位 int、float。每个会话对应一个 nl_model。不要跨线程并发调用同一个句柄，也不要在生成过程中关闭它。使用 nl_close 归还句柄。请勿释放 DLL 返回的字符串，下一次调用前需自行复制。出错时检查空指针或 -1，再读同线程 nl_error()。

| 接口 | 说明 |
|---|---|
| nl_version | 返回版本字符串 |
| nl_open | 传入含 model.bin 和 config.json 的目录，加载 NEULM016 或 NEULM013 |
| nl_info | 返回模型结构和训练步数的 JSON |
| nl_generate | 传入句柄、提示词、可选 PNG/JPEG/BMP 和 PCM16 WAV 文件名、可选参数。NULL 附件表示缺省。NULL 参数采用 48 token 贪心生成 |
| nl_history_saved | 返回上一轮是否写入历史 |
| nl_confidence | 上次生成中最小的选中词元原始概率，不代表事实可信度 |
| nl_uncertain | 截断、空输出或低于阈值时为 1 |
| nl_reset / nl_close | 清除当前历史或关闭会话 |
| nl_train | 模式 train、resume、eval，输入语料路径、模型目录、配置名、轮数、批量、梯度累积和学习率。同步执行并打印进度。成功返回 0 |
| nl_matmul | 传入互不重叠的 FP32 行主序连续缓冲区 A[n,k]、B[k,d]、out[n,d]，自行保证缓冲区长度 |
| nl_legacy | 为旧工具保留的命令行入口，适用于独立进程，使用标准输入输出 |

nl_options 的 raw=1 用于续写，stateless=1 禁用历史。对话模式可保存含附件的已完成轮次。历史只保留文字，附件须在当前请求再次提供。自定义模型无 links.json 时使用上下文内完整的历史轮次。若需要 C++ 计算图和自动微分，请使用源码中的 neulon.hpp 和 layers.hpp。
