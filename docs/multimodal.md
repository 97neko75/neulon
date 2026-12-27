# 多模态训练

## 数据

使用 UTF-8 JSONL，每行一个对象。所有样本须包含 `task`、`source` 和 `license`。路径相对于清单所在目录，也可使用绝对路径。为同一原始照片、录音或采集来源指定相同的 source，先按来源划分训练集和验证集。程序拒绝重叠的来源 ID 和字节内容相同的媒体文件。它无法识别裁剪、转码或近似重复，也不会核实许可证声明。请自行确认数据授权。

```jsonl
{"task":"image_class","source":"photo-001","license":"your-license","image":"photos/cat.jpg","label":"猫"}
{"task":"caption","source":"photo-002","license":"your-license","image":"photos/street.png","text":"街道上有一辆自行车。"}
{"task":"vqa","source":"photo-003","license":"your-license","image":"photos/park.jpg","question":"树在哪里？","text":"树在小路旁。"}
{"task":"transcribe","source":"speaker-001-clip-01","license":"your-license","audio":"speech/clip.wav","text":"早上好。","start":0.0,"end":2.0}
{"task":"audio_class","source":"recording-002","license":"your-license","audio":"sounds/rain.wav","label":"雨声"}
{"task":"chat","source":"dialogue-001","license":"your-license","question":"什么是张量？","text":"张量是多维数组。"}
{"task":"generate_image","source":"photo-004","license":"your-license","prompt":"一张红色横条图片","image":"photos/stripes.png"}
{"task":"generate_audio","source":"sound-003","license":"your-license","prompt":"短促的低音","audio":"sounds/tone.wav"}
```

多轮对话使用 dialogue 任务，训练样本的最后一条消息为 assistant。

```jsonl
{"task":"dialogue","source":"dialogue-002","license":"your-license","messages":[{"role":"user","content":"我喜欢绿色。"},{"role":"assistant","content":"记住了。"},{"role":"user","content":"我喜欢什么颜色？"},{"role":"assistant","content":"你喜欢绿色。"}]}
```

分类任务的每种模态至少需要两个类别。图像支持 PNG、JPEG、BMP。音频需要 16 位 PCM WAV，单声道或双声道，8–192 kHz。训练音频区间最长 10 秒，start 和 end 为秒，省略时使用整个文件。转写文本最多 512 个 Unicode 字符。不同任务可以混合训练。图像和音频生成分别需要足够的目标块以拟合 8 个码本条目。新建模型的图像生成输出为 64×64 PNG，音频生成使用 log-Mel 码本和近似波形重建。

附带的 demo50/samples 为程序生成的色块和正弦音，仅供验证流程。运行 `python demo50/make_demo.py 新目录` 可生成同类样本。真实照片、语音和音频生成质量需要用独立的授权数据训练和评估。

## 训练和恢复

```powershell
.\neulon-train.exe train50 data/train.jsonl my-model --profile small --epochs 10 --accum 4 --lr 0.001 --tile-side 128 --tiles 4 --validation data/valid.jsonl --limit-epochs 2
.\neulon-train.exe resume50 data/train.jsonl my-model --validation data/valid.jsonl
.\neulon-train.exe eval50 data/test.jsonl my-model
```

profile 可选 micro、small、1m。训练从零开始时可选 `--init 旧模型目录` 从 NEULM020、021 或 030 的 model.bin 初始化，重置优化器和训练进度。tile-side 为 64 或 128，tiles 为 1–16，分块超过上限时缩小覆盖范围内的每块图像，并在多块时添加全局缩略图。每个样本单独执行前后向，accum 控制每次更新累计的样本数。使用 AdamW、梯度裁剪和预热后余弦衰减。

每轮保存两个轮换检查点中的一个，再更新 CURRENT。中断后恢复到最近完整轮次。检查点保留模型、优化器、轮次、步数和数据指纹。当前槽校验失败时尝试前一槽。续训须提供原训练清单及原验证清单。数据或媒体内容改变会拒绝恢复。数据指纹用于变化检测，不能代替安全签名。清单和索引保存在内存，媒体按样本读取。

评估输出分类准确率、转写字符错误率 CER、描述与问答的精确匹配率及适用的损失。生成任务的 accuracy 为教师强制下的 token 准确率。验证集包含训练时未见的转写字符时，CER 仍统计这些字符，相应样本不计入 CTC loss。

## 推理

```powershell
.\neulon-cli.exe predict50 my-model audio_class sounds/rain.wav
.\neulon-cli.exe predict50 my-model caption photos/cat.jpg --max-tokens 48
.\neulon-cli.exe predict50 my-model chat "你好"
.\neulon-cli.exe render50 my-model image "红色横条" new.png
.\neulon-cli.exe render50 my-model audio "低音" new.wav --max-tokens 64
```

转写按 4 秒窗口读取长 WAV，窗口之间重叠 0.8 秒，裁去边缘并执行 CTC 贪心合并。拼接可能在边界产生漏字或重复。图像分类和问答使用分块特征。生成输出文件须尚不存在。未训练的任务不会产生可靠结果。

## 本地 HTTP

```powershell
.\neulon-server.exe --model50 my-model --port 8713
Invoke-RestMethod http://127.0.0.1:8713/v5/model
$body = @{task="vqa"; input="C:\data\cat.jpg"; question="图里是什么？"; max_tokens=32} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8713/v5/predict -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

POST /v5/predict 接受 task、input、question 和 max_tokens。chat 使用 question，其他任务使用文件路径 input，vqa 另需 question。POST /v5/render 接受 kind 为 image 或 audio、prompt 和可选 max_tokens，返回 MIME 类型和 base64 数据。服务只监听本机回环，接口允许读取调用方指定的本机文件，请勿直接暴露到公网。

## 计算后端

Vulkan 版复用 0.4 的张量运算后端。音频解码、特征提取、图像预处理和 CTC 动态规划在 CPU 执行。其余张量算子按后端支持情况运行。严格模式可用 `$env:NEULON_BACKEND="vulkan"`，自动模式允许回退 CPU。设备和速度以实机为准。
