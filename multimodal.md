# neulon 0.1.2-alpha

Windows x64 · C++23 · CPU · Python 3.10+ 标准库。请完整解压到新目录。可直接使用附带的 win64/neulon.exe，无需 VS、CUDA 或第三方 Python 包。

## 三个入口

- 双击 studio.cmd 打开本地顺序实验窗口，需要 Python 的 Tk 组件。切换“猫追狗 / 狗追猫”、横竖条、音调顺序，点击预测。窗口固定加载 order.model。自定义文件仍只能分到这八类，Softmax 分数不代表真实世界识别率。
- 双击 run.cmd 执行自检、旧版训练、CPU 基准、新版训练、断点续训、遮挡评估和八组合测试。日志为 results/run-012.log。会重写 demo 和 order 下的同名示例以及 results 下的本版输出，请把个人数据放在其他目录。
- 双击 build.cmd 用 PATH 下的 MinGW-w64 g++、CMake 和 Ninja 构建到 build-012，自动运行同样流程。窗口默认使用随包的 win64 程序。完整回归可运行 python verify.py win64/neulon.exe。

## 用已有模型（PowerShell，项目根目录）

    $n = ".\win64\neulon.exe"
    & $n --help
    & $n info order.model
    & $n score order.model order/test.n2
    & $n infer order.model order/test.n2
    & $n score fusion.model demo/test.n2
    & $n eval demo.model demo/test.dat

infer 每行输出类别编号和该类 Softmax 分数。score 输出完整输入和逐路清零后的准确数。order.model 使用“猫追狗/狗追猫”、横条/竖条、低到高/高到低。fusion.model 使用猫/狗、横条/竖条、低频/高频。每对的前者为 0，后者为 1，编号为 4×文字位 + 2×图像位 + 音频位。两套模型只对应各自任务。

旧版 NEULON01 继续使用 media.py、.dat 和 train/eval/predict。新一代 NEULON02 用 features.py、.n2 和 fit/resume/score/infer。不要混用。原有模型可直接用 eval 读取，无需覆盖或重新训练。

## 自定义数据

使用 UTF-8 TSV，无表头，每行四列，以真实 Tab 分开，文件路径相对清单。类别从 0 开始，推理占位可写 0。缺失输入可用单个减号表示。训练和推理应保持相同格式、采样分布及标签约定。

    0	猫追狗	a.bmp	a.wav
    1	狗追猫	b.bmp	b.wav

以下命令以二分类为例。分别准备 train.tsv 和 test.tsv，建议按原始样本来源划分，避免同一原始素材跨集合。

    python features.py train.tsv train.n2
    python features.py test.tsv test.n2
    $n = ".\win64\neulon.exe"
    & $n fit train.n2 2 30 16 mine.model
    & $n resume mine.model train.n2 10 16 continued.model
    & $n score continued.model test.n2
    & $n infer continued.model test.n2

fit 参数依次为数据、类别数、总轮数、批量、输出。resume 输入检查点、数据、追加轮数、批量、输出。每 5 轮及最后一轮保存，包含权重、Adam 一阶和二阶矩、步数和轮数，使用小端 32 位浮点和整数。训练集顺序及批量保持不变时同一构建可复现续训。每轮确定性洗牌，学习率 0.002，全局梯度范数裁剪 1。类别数 2 到 4096，批量 1 到 512。数据读入内存，推荐小数据集。请为输出指定独立文件名。

## 模型与限制

- 文本取前 24 个 UTF-8 字节（可能截断字符），字节编号为 1–256，0 为补齐，257 为汇总位。可学习位置嵌入，16 维双头自注意力，带残差、层归一化和前馈网络。遮挡时只保留汇总位。
- 图片支持未压缩 24/32 位 BMP。采样为 16×16 灰度，3×3 有效卷积、tanh、2×2 平均池化和线性投影。
- 音频支持单声道或双声道 PCM16 WAV，首秒混合声道、线性重采样到 8 kHz，取 16 个均匀分布的 128 点 Hann 窗，经 FFT 和 16 个 Mel 滤波器形成对数能量图。使用独立卷积编码器。重采样没有专用抗混叠滤波，推荐 8 kHz。
- 三路向量作为三个位置送入第二个 Transformer 块再分类。八分类共 17,056 参数。尚不支持开放域问答、语音转写、图像描述、GPU 或生成式训练。
- .n2 每行是标签、24 个字节编号、256 个灰度值和 256 个声谱值，以空格分隔。features.py 不带参数时转换 demo 下的两份清单。python media.py order 重新生成顺序数据。

## C++ 接口与性能

包含 layers.hpp，命名空间 neulon。tensor(Shape{2,3,8,8}) 支持连续 FP32 多维布局，n、d 分别是前面各轴乘积和末轴长度。reshape 会复制数据并保留梯度。broadcast(a,b) 为右对齐广播加法，第三参数 true 为乘法。conv2d 输入 NCHW，权重 OIHW，不填充。pool2d 默认 2×2 平均池化，true 切换最大池化。Block 提供双向和因果掩码。完整示例在 multimodal.hpp，梯度验证见 checks.hpp。不要在反传前修改节点数据。

    .\win64\neulon.exe bench
    $env:NEULON_THREADS = "1"
    $env:NEULON_SCALAR = "1"
    .\win64\neulon.exe bench
    Remove-Item Env:NEULON_THREADS, Env:NEULON_SCALAR

CPU 自动检测 AVX2、FMA 和 OS 支持。矩阵乘加支持向量路径，达到 200 万次乘加时按行并行，默认最多 4 线程。小模型多数运算低于阈值。bench 只测 256 阶矩阵乘法。设 NEULON_SCALAR 会关闭显式 AVX2 内核。

## 验证

verification.txt 包含 Linux GCC 14.2 Release 测试、示例和训练记录。附带 Windows x64 程序由 Zig 0.13 Clang 交叉编译，已检查 PE 格式和导入表，尚未在 Windows 实机运行。窗口的输入转换和推理调用已独立测试，界面及播放需 Windows 核验。
