import lm
c=lm.Chat('tiny')
try:
    for group in [['你好','什么是？','从','你好','你好','几点了？'],['我喜欢猫','我喜欢什么'],['我喜欢狗','我喜欢什么'],['你好','什么是张量？','你是谁','你好'],['你好','今天天气如何','你好']]:
        c.history=[lm.BOS]
        for prompt in group:
            print(prompt, '->', lm.reply(c,prompt))
finally:
    c.close()
