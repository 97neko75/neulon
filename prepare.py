"""Reproducible training/evaluation manifests. No labels are sent to inference."""
import json, random
from pathlib import Path
from itertools import product

def example(question, target, image='', audio=''):
    return dict(prompt=question,answer=target,image=image,audio=audio)

def create():
    rng=random.Random(13)
    rows=[]
    for line in Path('order/train.tsv').read_text(encoding='utf8').splitlines():
        label,_,bmp,wav=line.split('\t')
        n=int(label)
        image='order/'+bmp
        audio='order/'+wav
        v=['横条','竖条'][n//2%2]
        a=['先低后高','先高后低'][n%2]
        rows.extend([example('图里是什么？',v+'。',image,audio if n<4 else ''),
                     example('声音怎么变？',a+'。',image if n<4 else '',audio),
                     example('描述图像和声音',v+'，'+a+'。',image,audio)])
    for line in Path('dialogue.tsv').read_text(encoding='utf8').splitlines():
        parts=line.split('\t')
        rows.append(dict(turns=parts))
    for q,a in [('你好','你好！我是 neulon。'),('早上好','早上好！'),('下午好','下午好！'),
                ('晚安','晚安。'),('你是谁','我是 neulon。'),('hello','Hello! I am neulon.'),
                ('我喜欢猫','猫很可爱。'),('我喜欢狗','狗很可爱。'),
                ('什么是张量','张量是多维数组。'),('谢谢','不客气！')]:
        rows.extend([example(q,a)]*4)
    for animal in ('猫','狗'):
        rows.extend([dict(turns=['我喜欢'+animal,animal+'很可爱。','我喜欢什么','你喜欢'+animal+'。'])]*6)
    rng.shuffle(rows)
    Path('joint.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')

if __name__=='__main__':
    create()

def links():
    # Only prompt-to-prompt links. No responses are stored in the routing table.
    from omni import question
    pairs={}
    for line in Path('joint.jsonl').read_text(encoding='utf8').splitlines():
        fields=json.loads(line).get('turns',[])
        for i in range(2,len(fields),2):
            pairs.setdefault(question(fields[i]).rstrip('?'),set()).add(question(fields[i-2]))
    return {q:sorted(prev) for q,prev in pairs.items()}
