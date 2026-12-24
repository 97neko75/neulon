from pathlib import Path
import tempfile, subprocess, sys, os
import lm
root=Path(__file__).resolve().parent
os.chdir(root)
if len(sys.argv)>1:
    lm.EXE=os.environ['NEULON_EXE']=str(Path(sys.argv[1]).resolve())
for model in ['tiny','story']:
    subprocess.run([lm.EXE,'lm-check',model+'/weights.nlm'],check=True)
    c=lm.Chat(model)
    try:
        if model=='tiny':
            for animal in '猫狗':
                c.history=[lm.BOS]
                print(c.generate('我喜欢'+animal))
                answer=c.generate('我喜欢什么')
                print(answer)
                if animal not in answer:
                    raise RuntimeError('Context test failed')
        else:
            answer=c.generate('小猫走到窗边',True)
            print(answer)
            if '看见' not in answer:
                raise RuntimeError('Completion failed')
        s='你好，neulon! 🌍'
        if b''.join(c.bpe.parts[i] for i in c.bpe.encode(s)).decode()!=s:
            raise RuntimeError('UTF8 roundtrip')
    finally:
        c.close()
with tempfile.TemporaryDirectory(dir='.') as tmp:
    def execute(cmd,model,epochs):
        subprocess.run([sys.executable,'lm.py',cmd,'stories.txt',str(Path(tmp)/model),'--epochs',str(epochs)],check=True)
    execute('train','direct',3)
    execute('train','split',1)
    execute('resume','split',2)
    if (Path(tmp)/'direct/weights.nlm').read_bytes()!=(Path(tmp)/'split/weights.nlm').read_bytes():
        raise RuntimeError('Resume mismatch')
print('Language tests passed')
