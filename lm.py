"""Local byte-BPE training and inference driver for neulon."""
from pathlib import Path
from collections import Counter
import sys, os, json, math, random, subprocess, argparse, tempfile, codecs
ROOT=Path(__file__).resolve().parent
EXE=os.environ.get('NEULON_EXE',str(ROOT/'build-014/neulon-cli.exe'))
BOS,EOS,USER,BOT=range(4)

def merge(seq,pair,new):
    out=[]
    i=0
    while i<len(seq):
        if i+1<len(seq) and (seq[i],seq[i+1])==pair:
            out.append(new)
            i+=2
        else:
            out.append(seq[i])
            i+=1
    return out

class BPE:
    def __init__(self,pairs):
        self.pairs=[tuple(x) for x in pairs]
        self.parts=[b'']*4+[bytes([x]) for x in range(256)]
        for a,b in self.pairs:
            if not 4<=a<len(self.parts) or not 4<=b<len(self.parts) or len(self.parts[a])+len(self.parts[b])>16:
                raise ValueError('invalid BPE')
            self.parts.append(self.parts[a]+self.parts[b])
    def encode(self,s):
        ids=[x+4 for x in s.encode()]
        for i,p in enumerate(self.pairs,260):
            ids=merge(ids,p,i)
        return ids
    @classmethod
    def learn(cls,fields,limit):
        seqs=[[x+4 for x in s.encode()] for s in fields]
        pairs=[]
        sizes=[1]*260
        for i in range(260,limit):
            counts=Counter((a,b) for s in seqs for a,b in zip(s,s[1:]) if sizes[a]+sizes[b]<=16)
            if not counts:
                break
            p,n=counts.most_common(1)[0]
            if n<2:
                break
            pairs.append(p)
            sizes.append(sum(sizes[x] for x in p))
            seqs=[merge(s,p,i) for s in seqs]
        return cls(pairs)

def windows(ids,start):
    while start<len(ids):
        left=max(0,start-32) if start>=65 else 0
        end=min(len(ids),left+65)
        yield ids[left:end],start-left
        start=end

def examples(lines,bpe):
    for fields in lines:
        if len(fields)==1:
            yield from windows([BOS]+bpe.encode(fields[0])+[EOS],1)
        else:
            if len(fields)%2 or not all(fields):
                raise ValueError('Expected tab-separated pairs of user and assistant turns')
            history=[BOS]
            for q,a in zip(fields[::2],fields[1::2]):
                history.extend([USER,*bpe.encode(q),BOT])
                start=len(history)
                history.extend([*bpe.encode(a),EOS])
                yield from windows(history,start)

def dataset(args):
    lines=[line.split('\t') for line in Path(args.data).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not lines:
        raise ValueError('empty corpus')
    path=Path(args.model)
    path.mkdir(exist_ok=True,parents=True)
    tok=path/'bpe.json'
    ck=path/'weights.nlm'
    if args.cmd=='train':
        if tok.exists() or ck.exists():
            raise ValueError('Use a new model folder or resume')
        bpe=BPE.learn((s for row in lines for s in row),args.vocab)
    else:
        bpe=BPE(json.loads(tok.read_text()))
    with tempfile.TemporaryDirectory(dir='.') as work:
        data=Path(work)/'tokens'
        with data.open('w') as f:
            print(len(bpe.parts),file=f)
            for ids,start in examples(lines,bpe):
                print(len(ids),start,*ids,file=f)
        if args.cmd=='train':
            tok.write_text(json.dumps(bpe.pairs))
        subprocess.run([EXE,'lm-eval' if args.cmd=='eval' else 'lm-fit',os.path.relpath(data),str(args.epochs),str(args.batch),'-' if args.cmd=='train' else ck,ck],check=True)

class Chat:
    def __init__(self,folder,seed=97):
        path=Path(folder)
        self.bpe=BPE(json.loads((path/'bpe.json').read_text()))
        self.history=[BOS]
        self.short=(path/'one-turn').exists()
        self.clock=True
        self.rng=random.Random(seed)
        self.proc=subprocess.Popen([EXE,'lm-serve',path/'weights.nlm'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()
    def logits(self,ids,reset):
        self.proc.stdin.write(('!' if reset else '')+' '.join(map(str,ids))+'\n')
        self.proc.stdin.flush()
        values=list(map(float,self.proc.stdout.readline().split()))
        if len(values)!=len(self.bpe.parts):
            raise RuntimeError('Check model, tokenizer and executable version')
        return values
    def generate(self,text,raw=False,limit=60,temp=0,k=20,p=.9):
        if not (1<=limit<=2048 and 0<=temp<=10 and 0<p<=1 and k>=1):
            raise ValueError('Invalid generation parameters')
        # Only the mixed demo was trained with one prior complete turn.
        if not raw and self.short:
            text=text.strip()
            if text.endswith(('？','?')) and text not in ('什么是？','What is your name?'):
                text=text[:-1] or text
        enc=self.bpe.encode(text)
        if not raw and self.short and len(enc)>61:
            raise ValueError('当前示例模型最多接收 61 个输入 token。')
        if not raw and self.short and len(self.history)+len(enc)+2>64:
            self.history=[BOS]
        ids=([BOS]+enc if raw else self.history+[USER,*enc,BOT])[-64:]
        self.uncertain=False
        out=[]
        carry=b''
        for step in range(limit):
            reset=not step or len(ids)>64
            ids=ids[-64:]
            values=self.logits(ids if reset else ids[-1:],reset)
            valid=[]
            for i in sorted(range(len(values)),key=values.__getitem__,reverse=True):
                if i==EOS and not carry:
                    rest=b''
                elif i>=4:
                    try:
                        decoded,n=codecs.utf_8_decode(carry+self.bpe.parts[i],'strict',False)
                    except UnicodeDecodeError:
                        continue
                    rest=(carry+self.bpe.parts[i])[n:]
                else:
                    continue
                valid.append((i,rest))
                if len(valid)>=k or temp==0:
                    break
            selected=0
            if temp:
                weights=[math.exp((values[i]-values[valid[0][0]])/temp) for i,_ in valid]
                cutoff=sum(weights)*p
                mass=0
                for j,w in enumerate(weights):
                    mass+=w
                    if mass>=cutoff:
                        break
                selected=self.rng.choices(range(j+1),weights[:j+1])[0]
            token,carry=valid[selected]
            if self.short and not raw:
                mx=max(values)
                prob=math.exp(values[token]-mx)/sum(math.exp(v-mx) for v in values)
                if prob<.45:
                    self.uncertain=True
            if token==EOS:
                break
            ids.append(token)
            out.append(token)
        answer=b''.join(self.bpe.parts[i] for i in out).decode('utf-8','ignore')
        if not raw:
            if self.short:
                turn=[BOS,USER,*enc,BOT,*out,EOS]
                self.uncertain |= token!=EOS or not answer.strip()
                self.history=turn if not self.uncertain and len(turn)<=64 else [BOS]
            else:
                self.history=(ids+[EOS])[-64:]
        return answer

def reply(session,text,raw=False,**params):
    if not raw and session.clock and text.strip().rstrip('？?。！!') in ('几点了','现在几点','现在几点了','现在是什么时间','现在时间','几点','报时','/time'):
        from datetime import datetime
        return '[本机时钟] '+datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')
    answer=session.generate(text,raw,**params)
    return ('[低置信度，已清空上下文] ' if session.uncertain else '')+answer

def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest='cmd',required=True)
    for name in ('train','resume','eval'):
        q=commands.add_parser(name)
        q.add_argument('data')
        q.add_argument('model')
        q.add_argument('--batch',type=int,default=8)
        q.set_defaults(epochs=1)
        if name!='eval':
            q.add_argument('--epochs',type=int,default=20)
        if name=='train':
            q.add_argument('--vocab',type=int,default=420,choices=range(260,4097),metavar='260..4096')
    for name in ('chat','ask','generate'):
        q=commands.add_parser(name)
        q.add_argument('--model',default='tiny')
        q.add_argument('--no-clock',action='store_true')
        if name!='chat':
            q.add_argument('prompt')
        q.add_argument('--temp',type=float,default=0)
        q.add_argument('--top-k',type=int,default=20)
        q.add_argument('--top-p',type=float,default=.9)
        q.add_argument('--limit',type=int,default=60)
        q.add_argument('--seed',type=int,default=97)
    a=parser.parse_args()
    if a.cmd in ('train','resume','eval'):
        if not 1<=a.batch<=64 or not 1<=a.epochs<10000000:
            parser.error('batch 1..64, epochs 1..9999999')
        return dataset(a)
    session=Chat(a.model,a.seed)
    session.clock=not a.no_clock
    try:
        while True:
            if a.cmd=='chat':
                try:
                    prompt=input('you > ').strip()
                except EOFError:
                    break
                if prompt=='/exit':
                    break
                if prompt=='/reset':
                    session.history=[BOS]
                    continue
                if not prompt:
                    continue
            else:
                prompt=a.prompt
            try:
                answer=reply(session,prompt,a.cmd=='generate',limit=a.limit,temp=a.temp,k=a.top_k,p=a.top_p)
            except ValueError as exc:
                if a.cmd!='chat':
                    raise
                print(exc)
                continue
            print('neulon >' if a.cmd=='chat' else '',answer,sep=' ')
            if a.cmd!='chat':
                break
    finally:
        session.close()

if __name__=='__main__':
    main()
