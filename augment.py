from pathlib import Path
import random
rows=Path('dialogue.tsv').read_text(encoding='utf8').splitlines()
rows.extend("""什么是	你想问什么概念？
什么是？	你想问什么概念？
从	能把这句话说完整吗？
为什么	你想问哪件事？
你	请继续说。
什么	能说得具体一点吗？
怎么	你想做什么？
我	请继续说。
你好呀	你好！我是 neulon。
嗨	你好！
你好吗	我在运行中。你呢？
你叫什么	我叫 neulon。
什么是模型	模型是从数据中学到的函数。
什么是神经网络	神经网络由多层可学习的计算组成。
什么是损失	损失衡量预测和目标的差距。
什么是注意力	注意力机制根据相关程度对信息加权。
什么是向量	向量可以用一列数表示。
什么是矩阵	矩阵是按行列排列的数表。
什么是词元	词元是模型处理的一段文字或字节。
什么是上下文	上下文是当前输入和之前的对话信息。
你喜欢什么	我没有个人喜好。
你记得我吗	我只能看到有限的对话记录。
你能看见我吗	这个聊天模型只接收文字。
我喜欢音乐	你喜欢听什么音乐？	我喜欢什么	你喜欢音乐。
我喜欢画画	画画很有趣。	我喜欢什么	你喜欢画画。
我叫小明	你好，小明。	我叫什么	你叫小明。
我叫小红	你好，小红。	我叫什么	你叫小红。""".splitlines())
pairs=list(dict.fromkeys('\t'.join(r.split('\t')[:2]) for r in rows))
rng=random.Random(97)
with open('mixed.tsv','w',encoding='utf8') as f:
    for row in rows:
        print(row,file=f)
        if row.count('\t')>1:
            for _ in range(4):
                print(row,file=f)
    for b in pairs:
        for a in rng.sample(pairs,5)+[b]:
            print(a,b,sep='\t',file=f)
