# neulon 0.1.3-alpha

> 开发一个同时支持语言、图像、音频的通用深度学习框架，因为不想当一个瞎子、聋子AI

## Windows x64 快速体验

完整解压到新目录。需要 Python 3.10+ 和 PATH 中的 python，界面另外需要 Tk。默认使用 CPU，附带编译好的 Windows x64 程序。

1. 双击 chat.cmd，默认使用 joint-1m。按发送，模型应输出「横条,先低后高。」。
2. 只换成竖条，点「描述图像和声音」，再发送。观察描述的前半部分。
3. 只切换「高到低」并重复发送，观察后半部分。
4. 保持文件不动，选择「图里是什么？」或「声音怎么变？」。选择本地 BMP 和 WAV 也可以运行，但当前示例只训练过条纹和双音。图像为 16×16 灰度预览，声音显示 16 帧 Mel 频谱。
5. 自由聊天先移除两个附件，或双击 console.cmd。试试「我喜欢猫」「我喜欢什么？」。附件只参与当前有附件的请求，不写入聊天记忆。

不需要图形界面的检查可双击 check-013.cmd。run.cmd 执行新旧演示并重建 demo、order 和 results 下的示例输出。请将个人数据放在其他目录。build.cmd 使用 MinGW-w64 GCC、CMake 和 Ninja 构建 CPU 版本到 build-013。无需 Visual Studio。用户原有目录和模型不需要覆盖。

## PowerShell 命令

以下命令从解压目录中执行。图形和控制台默认用百万参数版，omni.py 不指定模型时使用轻量版 joint。

    python omni.py ask "描述图像和声音" --model joint-1m --image order/test2.bmp --audio order/test1.wav
    python omni.py ask "图里是什么？" --image order/test0.bmp
    python omni.py ask "声音怎么变？" --audio order/test1.wav
    python omni.py chat --model joint-1m
    .\win64\neulon.exe omni-info joint-1m/model.bin
    .\win64\neulon.exe omni-check joint-1m/model.bin
    python test_omni.py

控制台 /image 路径、/audio 路径 选择附件，/image - 或 /audio - 移除。/reset 清空文字历史，/exit 退出。--temp 0 默认贪心，支持 --top-p、--top-k、--penalty、--seed、--limit。模型生成的词元中只要有一步原始概率低于 0.45，或未正常结束，就显示低置信度并保留先前历史。分数不表示事实正确性。

## 两套权重

| 目录 | 参数 | 层数 | 宽度 | 注意力头 | 上下文 | 训练轮数 |
|---|---:|---:|---:|---:|---:|---:|
| joint | 71,466 | 2 | 32 | 4 | 128 | 40 |
| joint-1m | 1,247,274 | 5 | 128 | 8 | 512 | 10 |

两个模型都从随机权重开始，使用随包 joint.jsonl 的 484 个训练序列。合成任务包含 128 对训练素材，40 对同分布测试素材。训练和测试有相同问题模板，测试只检验这些任务的组合、顺序和对噪声的适应。没有通用图片理解、语音识别、开放域知识问答能力。陌生输入可能产生乱码或高置信错误。

文本经过 NFKC 规范化，纯 ASCII 问句转小写，少量常用拼音由 question 函数转成汉字，例如 nihao。模型使用常用字符表和 UTF-8 字节回退，旧 BPE 通道独立保留。示例目录的 links.json 从训练会话提取前后问句关系，只选择关联的上一轮，不含答案。使用 --full-history 可对照完整历史。新训练的自定义模型默认使用能容纳的完整轮次。超过窗口的输入会提示，不会默默截断。

## 训练自有模型

每行一个样本。UTF-8 TXT 用于续写，TSV 为问答交替的单行会话。JSONL 可以混用下列格式，媒体路径相对清单。图像、声音均可缺省。

    {"prompt":"描述图像和声音","image":"order/train0.bmp","audio":"order/train0.wav","answer":"横条，先低后高。"}
    {"prompt":"图里是什么？","image":"order/train2.bmp","answer":"竖条。"}
    {"prompt":"声音怎么变？","audio":"order/train1.wav","answer":"先高后低。"}
    {"turns":["我喜欢猫","猫很可爱。","我喜欢什么？","你喜欢猫。"]}
    {"text":"春天来了，山坡上长出了绿色的小草。"}

    python omni.py train joint.jsonl my-model --profile micro --vocab 1000 --epochs 40 --batch 16 --lr .003
    python omni.py train joint.jsonl my-large --profile 1m --vocab 1000 --epochs 10 --batch 16 --lr .0015
    python omni.py resume joint.jsonl my-model --epochs 5 --batch 4 --accum 4 --lr .001
    python omni.py eval joint.jsonl my-model --batch 4
    python omni.py train stories.txt my-text --epochs 60
    python omni.py generate "小猫走到窗边" --model my-text

eval 使用训练清单只能衡量拟合，建议另建独立清单。可选 micro、small、1m、3m 或 --width、--layers、--heads、--context，宽度 16–256 且须为头数两倍的整倍数，层数 1–10，头数 1–16，窗口 16–512（含两个媒体位置）。长文本重叠切片。大窗口注意力内存按长度平方增长，内存紧张时从 --batch 1 --accum 8 开始。训练按行转换为临时二进制文件，每次最多打乱 512 条。留出临时磁盘空间。config.json 和 model.bin 必须成对保存。每 5 轮和最后一轮原子替换检查点，保存 Adam 状态、步数和轮数。续训使用原词表，不要混用旧权重。

## 实现与测试

omni.hpp 中两个可训练投影分别接收 256 个灰度值和 256 个时频值，作为前两个位置进入因果 Transformer。文本损失能同时反传到两路投影，生成直接来自词表 logits。RoPE、无仿射 RMSNorm、SwiGLU、逐层 KV 缓存、按目标 token 加权的梯度累积和 Adam。图片支持未压缩 24/32 位 BMP。音频支持单声道或双声道 PCM16 WAV，取首秒，线性重采样到 8 kHz。实验素材生成见 media.py order 和 prepare.py。

    cmake -S . -B build-013 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
    cmake --build build-013
    ctest --test-dir build-013 --output-on-failure
    $env:NEULON_EXE=".\build-013\neulon.exe"

Vulkan 为可选实验路径。双击 vulkan-check.cmd 对照 CPU 和 Vulkan 非整块矩阵乘法。若通过，可在 PowerShell 使用下列设置，仅对当前窗口有效。设备需支持 Vulkan，默认选择第一个有计算队列的设备。仅将大于等于一百万次乘加、打包小于等于 32 MiB 的前向矩阵乘法交给 Vulkan，反向传播及小矩阵仍在 CPU 上。小批量聊天通常不会触发。未承诺加速。

    $env:NEULON_EXE=".\win64\neulon-vk.exe"
    $env:NEULON_VULKAN="1"
    python omni.py eval joint.jsonl joint-1m --batch 8
    Remove-Item Env:NEULON_EXE, Env:NEULON_VULKAN

从源码构建 Vulkan 版本可安装 Vulkan SDK 并在单独构建目录使用 -DNEULON_VULKAN=ON。gpu/matmul.comp 编译后的 SPIR-V 已嵌入 gpu/kernel.inc。CPU 程序不加载 Vulkan。

旧模型仍使用 lm.py、legacy-chat.cmd、legacy-console.cmd 和 studio.cmd。旧说明见 legacy-012.md 和 multimodal.md。验证记录见 verification.txt。Windows 程序使用 Zig Clang 交叉编译，测试在 Linux 上完成，图形窗口、Windows 本机与 Intel 核显待实测。
