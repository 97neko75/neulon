# Windows 精简便携包

解压完整目录后运行 neulon.exe。目录包含四个程序、DLL、SDK、0.5 合成示例模型和测试样本。先运行 check.cmd，使用 check.cmd -Vulkan 额外检查 GPU。图形客户端可载入合成示例，或打开其他模型目录中的 CURRENT。纯文字聊天会保留最近 32 轮。

~~~powershell
.\neulon-cli.exe scale-info s100m
.\neulon-train.exe train50 demo50/samples/train.jsonl my-model --epochs 2 --tiles 2 --validation demo50/samples/valid.jsonl
.\neulon-cli.exe predict50 my-model image_class demo50/samples/valid-0.png
.\neulon-cli.exe chat50 demo50/model-example bench056/chat-messages.json --max-tokens 16
~~~

精简包省略旧版其他示例模型与训练数据。完整便携包包含旧版示例及全部检查。真实照片、语音和通用聊天能力需要用授权数据训练并独立评估。参数、内存及评估方法见 SCALE-059.md。
