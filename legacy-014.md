# neulon 0.1.4-alpha · Windows x64

解压全部文件，双击 neulon.exe。图形客户端、命令行、训练器和服务都调用同目录的 neulon.dll。便携版使用 CPU，不需要 Python、Visual Studio 或管理员权限。请保留 DLL、模型目录和 order 目录。若想用旧版自己的 0.1.3 模型，请保留同一组 model.bin 和 config.json，点击“打开模型文件”并选择 model.bin。

## 首次运行

点击“载入图文音示例”，再点“发送”。默认模型对随包样例应生成「竖条,先高后低。」。图像选择 order/test0.bmp 后再点“描述图像和声音”并发送，答案应改为「横条,先高后低。」。点击“移除附件”，再输入文字。按 Enter 发送，Shift+Enter 换行。“新对话”清除对话历史，附件会保留，需单独移除。

运行 check.cmd 可直接检查模型、原生推理及引擎自检。图形界面和命令行默认使用 joint-1m。示例模型在条纹、双音和少量短句上训练。不能可靠识别真实场景、转写人声或回答通用知识问题。此版本重用 0.1.3 权重，未扩大训练语料。模型输出可出现错误。常用拼音和英文大小写会预处理，示例目录 links.json 提供上下轮问题匹配规则。纯文本中低置信度输出不写入历史。

## 命令行推理

从解压目录打开 PowerShell。

    .\neulon-cli.exe chat
    .\neulon-cli.exe model-info --model joint
    .\neulon-cli.exe ask "你好"
    .\neulon-cli.exe ask "描述图像和声音" --image order/test2.bmp --audio order/test1.wav
    .\neulon-cli.exe generate "春天来了" --model my-text --limit 30 --temp 0.6
    .\neulon-cli.exe bench

chat 模式使用 /reset 清空上下文，/image 文件路径 和 /audio 文件路径 添加附件，/clear 移除附件，/exit 退出。支持 --limit、--top-k、--top-p、--temp、--penalty。最多接受 64 MiB 的单个附件。输入支持未压缩 24/32 位 BMP、单声道或双声道 PCM16 WAV。图像转为 16×16 灰度，音频取首秒并计算 Mel 特征。模型在本地运行。

## 独立训练器

    .\neulon-train.exe train stories.txt my-text --profile micro --epochs 60 --batch 4
    .\neulon-train.exe train joint.jsonl my-model --profile micro --epochs 40 --batch 16 --lr 0.003
    .\neulon-train.exe resume joint.jsonl my-model --epochs 5 --batch 4 --accum 4
    .\neulon-train.exe eval joint.jsonl my-model
    .\neulon-cli.exe ask "声音怎么变？" --model my-model --audio order/test1.wav

训练输入请用 UTF-8。TXT 每行是独立续写样本。TSV 每行以制表符分隔交替的提问和回答。JSONL 每行是一个对象，支持以下格式。相对媒体路径从语料文件目录解析。训练器只读自己信任的本地语料和附件。

    {"prompt":"描述图像和声音","image":"order/train0.bmp","audio":"order/train0.wav","answer":"横条，先低后高。"}
    {"turns":["我喜欢猫","猫很可爱。","我喜欢什么？","你喜欢猫。"]}
    {"text":"春天来了，树也绿了。"}

train 拒绝覆盖已有权重。resume 每 5 轮和最后一轮替换检查点，先备份重要模型。eval 不更新参数。用训练语料做 eval 只能衡量拟合，建议另留独立测试集。训练器每行最多 4 MiB，使用临时磁盘文件和 512 条洗牌缓冲区。保留原始配置和原词表。内存不足时降低 --batch 并提高 --accum。

| 预设 | 宽度 | 层数 | 注意力头 | 上下文 |
|---|---:|---:|---:|---:|
| micro | 32 | 2 | 4 | 128 |
| small | 64 | 3 | 4 | 256 |
| 1m | 128 | 5 | 8 | 512 |
| 3m | 192 | 6 | 8 | 512 |

## 本地 HTTP API

    .\neulon-server.exe --model joint-1m --port 8713

另开 PowerShell 窗口。

    Invoke-RestMethod http://127.0.0.1:8713/health
    Invoke-RestMethod http://127.0.0.1:8713/v1/model
    $body = @{prompt="你好"; max_tokens=48} | ConvertTo-Json -Compress
    Invoke-RestMethod -Uri http://127.0.0.1:8713/v1/chat -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))

服务按顺序处理请求，Ctrl+C 退出。只监听 IPv4 回环地址，不提供鉴权，供同机受信任程序使用。每次请求独立，不读取客户端提供的文件路径，不接受带 Origin 的请求。POST /v1/chat 使用带 Content-Length 的 HTTP/1.1 JSON，最多 32 KiB，仅接受 prompt 和可选的 max_tokens（1–256）。返回 text、uncertain 和 min_token_probability。本地 API 当前只接收文字，多模态可用客户端、CLI 或 DLL。

## 嵌入应用与构建

参阅 sdk/API.md 和 sdk/neulon.h。便携包附 C 示例与 Windows 导入库。源码包双击 build.cmd，依赖 PATH 中的 MinGW-w64 GCC、G++、Ninja 和 CMake 3.20+。生成 portable-014。CMake 检测到 Python 3 时额外执行跨版本测试。旧 Python 工具仅作兼容用途，在源码根目录设置 $env:NEULON_EXE=(Resolve-Path .\build-014\neulon-cli.exe).Path。历史文档中的程序名以本页为准。源码可用 -DNEULON_VULKAN=ON 单独构建实验版本，需 Vulkan SDK。

发布测试见 verification.txt。Windows 程序为交叉编译产物，实测在 Linux 同源实现完成。Win32 界面及 Windows 原生启动尚待实机验证。
