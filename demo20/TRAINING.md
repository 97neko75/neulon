# 统一示例模型训练

示例模型从随机权重开始训练。文字、图像和音频共用一个解码器。输入图像为合成色条，音频为两段频率变化的合成音。训练数据由本目录脚本生成，未使用外部预训练权重。

## 复现数据

从项目根目录执行。脚本使用 Python 标准库。

```powershell
python demo20/make_demo.py
python demo20/make_augmented.py
python demo20/make_text_extra.py
python demo20/make_focus.py
python demo20/make_test.py --final
```

final-train.jsonl 是第一阶段训练集。focus-train.jsonl 增加了位置、颜色和频率变化的媒体样本。augmented-valid.jsonl 用于选择检查点。final-test.jsonl 的问法和媒体样本单独生成，未参与训练或检查点选择。数据是受限的合成任务，不能用这些指标推断开放领域聊天或真实照片的能力。

## 复现模型

在项目根目录运行，输出目录须尚不存在。CPU 训练可能需要较长时间。为尽量复现随包结果，可设置单线程。不同编译器和数学库可能造成数值差异。

```powershell
$env:NEULON_THREADS="1"
.\neulon-train.exe train20 demo20/final-train.jsonl run-base --profile small --side 16 --codes 32 --merges 256 --epochs 20 --batch 8 --lr 0.002 --validation demo20/augmented-valid.jsonl
```

第二条命令运行前，将第一阶段验证集最佳检查点复制到新目录的 model.bin 和 best/model.bin。这样会保留 Adam 状态和第一阶段最佳验证损失。可用以下命令复制。

```powershell
New-Item -ItemType Directory -Force run-tuned/best | Out-Null
Copy-Item run-base/best/model.bin run-tuned/model.bin
Copy-Item run-base/best/model.bin run-tuned/best/model.bin
.\neulon-train.exe resume20 demo20/focus-train.jsonl run-tuned --epochs 12 --batch 8 --lr 0.0006 --validation demo20/augmented-valid.jsonl
.\neulon-train.exe eval20 demo20/augmented-valid.jsonl run-tuned/best
```

随包模型从上述验证集最佳检查点中选出。训练摘要、独立测试结果和测试环境见项目根目录 verification.txt。要重新测量精确回答和合成媒体类别，使用 Python 和编译出的共享库。

```powershell
python demo20/evaluate.py .\neulon.dll demo20/model/best demo20/final-test.jsonl
```
