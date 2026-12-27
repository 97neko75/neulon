# 语言训练与对话

## 数据

预训练每行是一个 UTF-8 JSON 对象。source 是稳定的来源标识，license 记录授权信息。

~~~json
{"source":"doc-001","license":"Apache-2.0","text":"清晨，街道渐渐热闹起来。"}
~~~

对话微调支持多轮，末尾必须是 assistant。可在开头放 system。用户和系统消息参与上下文，只有助手回复及其结束标记参与损失计算。

~~~json
{"source":"dialog-001","license":"Apache-2.0","messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"},{"role":"user","content":"介绍一下自己"},{"role":"assistant","content":"我是 neulon。"}]}
~~~

也可使用 question 和 text 作为单轮问答。单条消息上限 8192 UTF-8 字节，单行上限 4 MiB。长文本和长回复按上下文窗口分段。授权字段由数据提供者填写，程序无法替代授权审查。

prepare075.py 校验格式，在临时 SQLite 中去除规范化后完全相同的内容，再按 source 确定性划分。相同来源使用同一划分。它不能识别全部近义重复或不同来源的转载。

~~~powershell
python .\prepare075.py .\raw.jsonl --stage sft --output .\prepared
~~~

公开示例来自 OpenAssistant OASST1，选取中文和英文树各若干条，保留每棵树的一条对话路径。复现转换可使用 prepare_oasst075.py，输入官方 ready trees gzip 文件。见 examples/oasst075/NOTICE.txt。

examples/core075 包含原创双语练习、简单加法和多轮记忆样本。mixed-sft.jsonl 将这些样本与 150 条 OASST 训练记录混合。expanded-sft.jsonl 扩展常见问法，dialogue-mix.jsonl 加入跨话题的多轮练习。paraphrase-test.jsonl 测试已见事实的新问法，不能作为独立知识测试。使用 make_core075.py 可重新生成练习。

~~~powershell
python .\make_core075.py --output .\core-new --oasst .\examples\oasst075\train-sft.jsonl
~~~

## 本地资料检索

GUI 的「0.7 本地知识检索」从随包单轮资料返回答案并显示来源。CLI 可读取自己的 JSONL 文件。

~~~powershell
.\neulon-cli.exe search075 .\examples\core075\train-sft.jsonl "你叫什么"
~~~

检索支持 messages 中的一问一答，也支持 question 和 text 字段。多轮记录会跳过。结果中的 score 是字符片段相似度，不表示答案正确概率。遇到匹配歧义、数字不一致或相似度不足时返回 found 为 false。相近问法仍可能匹配错误，使用前请检查返回的 question 和 source。

## 训练与恢复

pretrain075 从文本学习语言，sft075 从对话学习回复。两者均可通过 --init 从已有 050 模型开始。初始化会重置优化器和轮数，并保留已有模型的媒体参数。未提供 --init 时按 profile 从零创建。分词器只在新建模型时拟合。

~~~powershell
.\neulon-train.exe help075
.\neulon-train.exe eval-sft075 .\examples\oasst075\test-sft.jsonl .\demo075\chat --context 128
.\neulon-train.exe resume075 .\examples\oasst075\train-sft.jsonl my-chat --validation .\examples\oasst075\valid-sft.jsonl --limit-epochs 1
~~~

训练使用有限大小的窗口缓冲进行确定性洗牌，逐窗口累积梯度。--accum 控制更新前的窗口数。训练时记录 token 加权损失、困惑度和准确率。检查点在每轮结束后保存。中途退出会从最近完成的一轮恢复。恢复时数据内容和验证集须与原来一致，训练参数从检查点读取。检查点双槽保存并校验，损坏时尝试上一槽。提供验证集时，best 子目录保存验证损失最低的模型。best 用于推理或 --init，不用于 resume075。--patience 需要验证集。

可选规模包括 micro、small、1m、s1m、s3m、s8m、s13m、s27m、s42m、s62m 和 s100m。实际参数量取决于词表和模型头。大模型训练需要更多内存和磁盘，参见 model-scaling.md。配置可容纳一亿参数不代表随包权重具有该规模。

## 推理

chat075 接受 UTF-8 JSON 消息数组。--temp 0 使用贪心，其他值启用采样。可设置 --top-k、--top-p、--penalty、--seed、--max-tokens 和 --stream 1。流式模式仅接受单个文件，输出完整 UTF-8 片段。将文件参数写为 - 可从标准输入逐行读取消息数组，每行输出一个 JSON 对象。

~~~powershell
.\neulon-cli.exe chat075 .\demo075\chat .\examples\language075\messages.json --temp 0 --max-tokens 64
~~~

POST /v7/chat 接受 messages 和可选的 max_tokens、temperature、top_k、top_p、repetition_penalty、seed、stream、timeout_ms。stream 为 true 时返回逐行 NDJSON，内容片段使用 text 字段，结束使用 done 字段。取消或超时可能返回 error 字段。服务只监听本机。

C SDK 提供 nl070_train_defaults、nl070_train、nl070_chat_defaults 和 nl070_chat。训练模式为 pretrain、sft、resume、eval-pretrain、eval-sft。聊天结果是句柄持有的 JSON，回调收到完整 UTF-8 字符片段。回调返回非零会取消。详情见 sdk/neulon.h。

## 评估

~~~powershell
python .\benchmark075.py --cli .\neulon-cli.exe --model .\demo075\chat --cases .\examples\oasst075\test-sft.jsonl --sft --details scores.jsonl
python .\benchmark075.py --cli .\neulon-cli.exe --model .\demo075\chat --cases .\examples\language075\benchmark.jsonl
~~~

生成评估统计规范化后的精确匹配、空输出和不同答案数。自由回答可能有多种正确写法，精确匹配不能代表语义质量。请人工检查输出，并增加独立来源的中文、英文、多轮和数学测试。验证集用于选择检查点，测试集应保留到最终评估。

## 随包权重

demo075/chat 是默认的基础对话实验模型。demo075/single 是多轮微调前的模型，demo075/general 是使用公开数据训练的较大对照模型。三个目录都包含 CURRENT。训练配置、实测结果和局限见 [模型卡](../demo075/MODEL-CARD.md)。

重新生成扩展练习时，输出路径必须尚不存在。

~~~powershell
python .\expand_focus075.py --input .\examples\core075ocus-sft.jsonl --output .\expanded-new.jsonl
python .\make_dialogue075.py --input .\examples\core075\expanded-sft.jsonl --output .\dialogue-new
~~~
