"""neulon 0.1.3 • trainable text, image and audio decoder."""
import argparse, codecs, json, math, os, random, re, struct, subprocess, sys, tempfile, unicodedata
from collections import Counter
from pathlib import Path
import features
ROOT=Path(__file__).resolve().parent
EXE=os.environ.get('NEULON_EXE',str(ROOT/'build-014/neulon-cli.exe'))
BOS,EOS,USER,BOT=range(4)
PROFILES={'micro':(32,2,4,128),'small':(64,3,4,256),'1m':(128,5,8,512),'3m':(192,6,8,512)}
def normalize(text):
    text=unicodedata.normalize('NFKC',text).strip()
    return text

def question(text):
    text=normalize(text)
    if text.isascii():
        text=text.lower()
        key=re.sub(r'[ !?0-9-]','',text)
        text={'nihao':'你好','nihaoma':'你好吗','zaoshanghao':'早上好','wanan':'晚安','xiexie':'谢谢','zaijian':'再见','nishishui':'你是谁'}.get(key,text)
    return text

class Tokens:
    def __init__(self,chars):
        self.chars=chars
        self.parts=[b'']*4+[bytes([i]) for i in range(256)]+[x.encode() for x in chars]
        self.index={c:260+i for i,c in enumerate(chars)}
    def encode(self,text):
        ids=[]
        for c in text:
            if c in self.index:
                ids.append(self.index[c])
            else:
                ids.extend(x+4 for x in c.encode())
        return ids

def records(path):
    with path.open(encoding='utf-8-sig') as f:
        for idx,line in enumerate(f,1):
            if not line.strip():
                continue
            try:
                if path.suffix.lower()=='.jsonl':
                    r=json.loads(line)
                    if 'text' in r:
                        fields=[r['text']]
                    elif 'turns' in r:
                        fields=r['turns']
                    else:
                        fields=[r['prompt'],r['answer']]
                else:
                    fields=line.rstrip('\r\n').split('\t') if path.suffix.lower()=='.tsv' else [line]
                    r={}
                if not isinstance(fields,list) or not fields or (len(fields)>1 and len(fields)%2) or not all(isinstance(x,str) and x.strip() for x in fields):
                    raise ValueError('Expected text or alternating turns')
                yield [question(x) if len(fields)>1 and i%2==0 else normalize(x) for i,x in enumerate(fields)],r
            except (ValueError,KeyError,TypeError) as exc:
                raise ValueError(f'{path} line {idx}: {exc}') from exc

def windows(ids,start,ctx):
    while start<len(ids):
        left=0 if start<ctx-1 else start-ctx//2
        end=min(len(ids),left+ctx-1)
        yield ids[left:end],start-left
        start=end

def samples(fields,tok,ctx):
    if len(fields)==1:
        yield from windows([BOS]+tok.encode(fields[0])+[EOS],1,ctx)
    else:
        history=[BOS]
        for q,a in zip(fields[::2],fields[1::2]):
            history.extend([USER,*tok.encode(q),BOT])
            start=len(history)
            history.extend([*tok.encode(a),EOS])
            yield from windows(history,start,ctx)

def pack(path,dest,tok,ctx):
    count=0
    with dest.open('wb') as f:
        for fields,r in records(path):
            media=[]
            mask=0
            for j,(name,reader) in enumerate([('image',features.image),('audio',features.audio)]):
                if r.get(name):
                    media.extend(reader(path.parent/r[name]))
                    mask|=1<<j
            payload=struct.pack(f'<{len(media)}f',*media)
            for ids,start in samples(fields,tok,ctx):
                f.write(struct.pack(f'<3i{len(ids)}i',len(ids),start,mask,*ids))
                f.write(payload)
                count+=1
    if not count:
        raise ValueError('Empty corpus')
    return count

def dataset(a):
    folder=Path(a.model)
    cfg=folder/'config.json'
    weights=folder/'model.bin'
    src=Path(a.data)
    if a.cmd=='train':
        if cfg.exists() or weights.exists():
            raise ValueError('Choose a new directory or resume')
        counts=Counter()
        for fields,_ in records(src):
            for text in fields:
                counts.update(c for c in text if ord(c)>127)
        d,l,h,ctx=PROFILES[a.profile]
        chars=[c for c,_ in counts.most_common(a.vocab-260)]
        config=dict(chars=chars,width=a.width or d,layers=a.layers or l,heads=a.heads or h,context=a.context or ctx)
    else:
        config=json.loads(cfg.read_text(encoding='utf8'))
    tok=Tokens(config['chars'])
    if not 16<=config['context']<=512:
        raise ValueError('Context must be 16..512')
    with tempfile.TemporaryDirectory(dir='.') as temp:
        data=Path(temp)/'packed'
        count=pack(src,data,tok,config['context'])
        print(f'{count} sequences, {data.stat().st_size} bytes on disk',flush=True)
        if a.cmd=='train':
            folder.mkdir(parents=True,exist_ok=True)
            subprocess.run([EXE,'omni-new',weights,str(len(tok.parts)),*[str(config[k]) for k in ('width','layers','heads','context')]],check=True)
            cfg.write_text(json.dumps(config,ensure_ascii=False),encoding='utf8')
        subprocess.run([EXE,'omni-eval' if a.cmd=='eval' else 'omni-fit',weights,os.path.relpath(data),str(a.epochs),str(a.batch),str(a.accum),str(a.lr)],check=True)

class Chat:
    def __init__(self,folder='joint',seed=97):
        folder=Path(folder)
        cfg=json.loads((folder/'config.json').read_text(encoding='utf8'))
        self.tok=Tokens(cfg['chars'])
        self.ctx=cfg['context']
        with (folder/'model.bin').open('rb') as f:
            header=struct.unpack('<8s5i',f.read(28))
        if header!=(b'NEULM013',len(self.tok.parts),cfg['width'],cfg['layers'],cfg['heads'],self.ctx):
            raise ValueError('Incompatible config and checkpoint')
        self.history=[]
        links=folder/'links.json'
        self.links=json.loads(links.read_text(encoding='utf8')) if links.exists() else None
        self.rng=random.Random(seed)
        self.proc=subprocess.Popen([EXE,'omni-serve',folder/'model.bin'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.close()
    def request(self,line):
        self.proc.stdin.write(line+'\n')
        self.proc.stdin.flush()
        logits=list(map(float,self.proc.stdout.readline().split()))
        if len(logits)!=len(self.tok.parts):
            raise RuntimeError('Invalid decoder response. Check the executable and model versions.')
        return logits
    def generate(self,text,image=None,audio=None,raw=False,limit=48,temp=0,k=24,p=.9,penalty=1.08,remember=True):
        if not (0<=temp<=5 and 0<p<=1 and k>0 and 1<=limit<=2048 and 1<=penalty<=3):
            raise ValueError('Invalid sampling options')
        img=features.image(Path(image)) if image else [0]*256
        snd=features.audio(Path(audio)) if audio else [0]*256
        prefix='! '+' '.join(format(x,'.8g') for x in img+snd)+' '
        q=self.tok.encode(normalize(text) if raw else question(text))
        turn=q if raw else [USER,*q,BOT]
        cap=self.ctx-2
        if len(turn)+1>cap:
            raise ValueError(f'输入 {len(q)} tokens，当前窗口可用 {cap-(1 if raw else 3)}。')
        ids=[BOS]+turn
        # Media attachments belong to this request. Preserve earlier text turns separately.
        if not raw and not image and not audio and remember:
            for prior,pair in reversed(self.history):
                if self.links is not None and prior not in self.links.get(question(text).rstrip('?'),[]):
                    continue
                if len(ids)+len(pair)>cap:
                    break
                ids[1:1]=pair
                if self.links is not None:
                    break
        out=[]
        carry=b''
        min_prob=1.
        ended=False
        for step in range(limit):
            reset=step==0 or len(ids)>cap
            ids=ids[-cap:]
            scores=self.request(prefix+' '.join(map(str,ids)) if reset else str(ids[-1]))
            peak=max(scores)
            norm=sum(math.exp(x-peak) for x in scores)
            adjusted=scores.copy()
            for i in set(out[-24:]):
                adjusted[i]=adjusted[i]/penalty if adjusted[i]>0 else adjusted[i]*penalty
            candidates=[]
            for i in sorted(range(len(scores)),key=adjusted.__getitem__,reverse=True):
                if i==EOS and not carry:
                    rest=b''
                elif i>=4:
                    data=carry+self.tok.parts[i]
                    try:
                        decoded,n=codecs.utf_8_decode(data,'strict',False)
                    except UnicodeDecodeError:
                        continue
                    if any(ord(x)<32 and x not in '\n\t' for x in decoded):
                        continue
                    rest=data[n:]
                else:
                    continue
                candidates.append((i,rest))
                if not temp or len(candidates)>=k:
                    break
            choice=0
            if temp:
                weights=[math.exp((adjusted[i]-adjusted[candidates[0][0]])/temp) for i,_ in candidates]
                cutoff=sum(weights)*p
                mass=0.
                for j,w in enumerate(weights):
                    mass+=w
                    if mass>=cutoff:
                        break
                choice=self.rng.choices(range(j+1),weights[:j+1])[0]
            token,carry=candidates[choice]
            min_prob=min(min_prob,math.exp(scores[token]-peak)/norm)
            if token==EOS:
                ended=True
                break
            ids.append(token)
            out.append(token)
        answer=b''.join(self.tok.parts[i] for i in out).decode('utf8','ignore')
        self.confidence=min_prob
        self.uncertain=not ended or min_prob<.45 or not answer.strip()
        if remember and not (raw or image or audio or self.uncertain):
            self.history.append((question(text),turn+out+[EOS]))
            while sum(len(pair) for _,pair in self.history)>=cap:
                self.history.pop(0)
        return answer

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='cmd',required=True)
    for cmd in ['train','resume','eval']:
        t=sub.add_parser(cmd)
        t.add_argument('data')
        t.add_argument('model')
        t.add_argument('--batch',type=int,default=4)
        t.set_defaults(epochs=1,lr=.002,accum=1)
        if cmd!='eval':
            t.add_argument('--epochs',type=int,default=10)
            t.add_argument('--lr',type=float,default=.002)
            t.add_argument('--accum',type=int,default=1)
        if cmd=='train':
            t.add_argument('--profile',choices=PROFILES,default='micro')
            t.add_argument('--vocab',type=int,default=2048,choices=range(260,4097),metavar='260..4096')
            for option in ('layers','heads','width','context'):
                t.add_argument('--'+option,type=int)
    for cmd in ['ask','chat','generate']:
        t=sub.add_parser(cmd)
        if cmd!='chat':
            t.add_argument('prompt')
        t.add_argument('--model',default='joint')
        t.add_argument('--full-history',action='store_true')
        for option in ('image','audio'):
            t.add_argument('--'+option)
        for flag,kind,default in [('temp',float,0),('top-k',int,24),('top-p',float,.9),('penalty',float,1.08),('limit',int,48),('seed',int,97)]:
            t.add_argument('--'+flag,type=kind,default=default)
    a=parser.parse_args()
    if a.cmd in ['train','resume','eval']:
        return dataset(a)
    with Chat(a.model,a.seed) as c:
        if a.full_history:
            c.links=None
        while True:
            if a.cmd=='chat':
                try:
                    text=input('you > ').strip()
                except EOFError:
                    break
                if text=='/exit':
                    break
                if text=='/reset':
                    c.history.clear()
                    continue
                if text.startswith('/image ') or text.startswith('/audio '):
                    key,value=text.split(' ',1)
                    setattr(a,key[1:],None if value=='-' else value.strip('"'))
                    continue
                if not text:
                    continue
            else:
                text=a.prompt
            try:
                reply=c.generate(text,a.image,a.audio,a.cmd=='generate',a.limit,a.temp,a.top_k,a.top_p,a.penalty)
                print(('neulon > ' if a.cmd=='chat' else '')+('[低置信度，未写入历史] ' if c.uncertain else '')+reply)
            except (ValueError,OSError) as exc:
                if a.cmd!='chat':
                    raise
                print(exc)
            if a.cmd!='chat':
                break
if __name__=='__main__':
    main()
