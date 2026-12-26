# 合成示例模型

model-example 使用 samples/train.jsonl 训练 160 轮，共 640 次参数更新。使用 micro、accum 4、tiles 2、lr 0.004 和默认种子 97。模型只见过合成色块、正弦波和少量模板问答。

```powershell
.\neulon-cli.exe info50 demo50/model-example
.\neulon-cli.exe predict50 demo50/model-example caption demo50/samples/valid-0.png
.\neulon-train.exe eval50 demo50/samples/valid.jsonl demo50/model-example
```

图形客户端可通过打开 demo50/model-example/CURRENT 使用该模型。合成验证集每项仅有 2 个样本。图像与音频分类准确率均为 2/2，描述、问答与模板对话精确匹配均为 2/2。转写 CER 为 0.5，生成结果尚无感知质量评估。这些数值无法代表真实照片或人声的表现。

从源码根目录复现训练

```powershell
.\neulon-train.exe train50 demo50/samples/train.jsonl new-example --profile micro --epochs 160 --accum 4 --tiles 2 --lr 0.004
```
