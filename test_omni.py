from pathlib import Path
import tempfile,sys,subprocess,os
import omni
os.chdir(omni.ROOT)
if len(sys.argv)>1:
    omni.EXE=os.environ['NEULON_EXE']=str(Path(sys.argv[1]).resolve())

def cmd(*args):
    subprocess.run([sys.executable,'omni.py',*args],check=True)
def require(cond,label):
    if not cond:
        raise RuntimeError(label)
def check_model(path):
    subprocess.run([omni.EXE,'omni-check',path+'/model.bin'],check=True)
    with omni.Chat(path) as c:
        scores=[0,0,0]
        for line in Path('order/test.tsv').read_text(encoding='utf8').splitlines():
            n,_,img,aud=line.split('\t')
            n=int(n)
            v=['横条','竖条'][n//2%2]
            a=['先低后高','先高后低'][n%2]
            for j,(q,expected) in enumerate([('图里是什么？',v+'。'),('声音怎么变？',a+'。'),('描述图像和声音',v+','+a+'。')]):
                scores[j]+=c.generate(q,Path('order')/img,Path('order')/aud)==expected
        print(path,'40 synthetic holdout pairs x 3 prompts',scores)
        require(scores==[40]*3,'media generation')
        for i in (0,2):
            for j in (0,1):
                ans=c.generate('描述图像和声音',Path(f'order/test{i}.bmp'),Path(f'order/test{j}.wav'))
                print('crossed inputs',i,j,ans)
                require(ans==['横条','竖条'][i//2]+','+['先低后高','先高后低'][j]+'。','swapped attachments')
        for q in ('nihao','hello','Hello'):
            print(q,c.generate(q))
        for animal in '猫狗':
            c.generate('我喜欢'+animal)
            old=c.history.copy()
            c.generate('unknownXYZ',limit=1)
            require(c.history==old,'lost context')
            ans=c.generate('我喜欢什么？')
            print('followup',ans)
            require(animal in ans,'incorrect preference')
        c.history.clear()
        c.generate('哈'*3,limit=2,raw=True)
        require(not c.history,'raw text affected history')

if __name__=='__main__':
    for p in ('joint','joint-1m'):
        check_model(p)
    with tempfile.TemporaryDirectory(dir='.') as folder:
        d=Path(folder)
        (d/'example.txt').write_text('蓝天与白云'*35+'\n星空🌌\n',encoding='utf8')
        for name,batch,acc in [('full','2','2'),('split','2','2')]:
            cmd('train',d/'example.txt',d/name,'--context','32','--epochs','2' if name=='full' else '1','--batch',batch,'--accum',acc)
        cmd('resume',d/'example.txt',d/'split','--epochs','1','--batch','2','--accum','2')
        require((d/'full/model.bin').read_bytes()==(d/'split/model.bin').read_bytes(),'resume mismatch')
        cmd('eval',d/'example.txt',d/'full','--batch','1')
        print('Streaming, gradient accumulation and resume checks passed.')
