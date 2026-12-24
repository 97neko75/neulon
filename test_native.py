from pathlib import Path
import json, sys, subprocess, tempfile, socket, urllib.request as http, urllib.error, os
root=Path(__file__).resolve().parent
os.chdir(root)
cli=Path(sys.argv[1]).resolve()
train=cli.with_name('neulon-train'+cli.suffix)
server=cli.with_name('neulon-server'+cli.suffix)

def run(*args,expect=0,input=None):
    p=subprocess.run(args,input=input,text=True,encoding='utf8',capture_output=True,timeout=90)
    if p.returncode!=expect:
        raise RuntimeError(f'{args}: {p.returncode} {p.stdout} {p.stderr}')
    return p.stdout

def require(ok):
    if not ok:
        raise RuntimeError('native regression failed')
require(json.loads(run(cli,'model-info','--model','joint-1m'))['params']==1247274)
for folder in ['joint','joint-1m']:
    for i in [0,2]:
        for j in [0,1]:
            answer=run(cli,'ask','描述图像和声音','--model',folder,'--image',f'order/test{i}.bmp','--audio',f'order/test{j}.wav').strip()
            print(folder,i,j,answer)
            require(answer==('横条' if not i else '竖条')+','+('先低后高。' if not j else '先高后低。'))
    require('你喜欢猫' in run(cli,'chat','--model',folder,input='我喜欢猫\n我喜欢什么？\n/exit\n'))
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'中文 path'
    a=p/'one'
    b=p/'two'
    run(train,'train','stories.txt',a,'--profile','micro','--epochs','2','--batch','2','--accum','2')
    run(train,'train','stories.txt',b,'--profile','micro','--epochs','1','--batch','2','--accum','2')
    run(train,'resume','stories.txt',b,'--epochs','1','--batch','2','--accum','2')
    require((a/'model.bin').read_bytes()==(b/'model.bin').read_bytes())
    run(train,'train','stories.txt',a,'--epochs','1',expect=1)
    run(train,'eval','dialogue.tsv',a)
    run(cli,'generate','小猫','--model',a,'--limit','4')
    (p/'bad.bmp').write_text('bad')
    run(cli,'ask','hello','--image',p/'bad.bmp','--model',a,expect=1)
    (p/'bad.jsonl').write_text('{"turns":[]}')
    run(train,'train',p/'bad.jsonl',p/'bad',expect=1)
    require('sequences=484' in run(train,'eval','joint.jsonl','joint','--batch','8'))
    print('Native training, resume, evaluation, error handling and UTF-8 paths passed')
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
s=subprocess.Popen([server,'--port',str(port),'--model','joint-1m'],stdout=subprocess.PIPE)
try:
    require(b'127.0.0.1' in s.stdout.readline())
    def request(path,body=None):
        r=http.Request(f'http://127.0.0.1:{port}/'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with http.build_opener(http.ProxyHandler({})).open(r,timeout=10) as response:
            return json.load(response)
    require(request('health')['ok'])
    require(request('v1/model')['params']==1247274)
    answer=request('v1/chat',{'prompt':'你好'})
    print('Loopback API',answer)
    require('neulon' in answer['text'])
    try:
        request('v1/chat',{'prompt':'x','image':'private'})
    except urllib.error.HTTPError as e:
        require(e.code==400)
    else:
        raise RuntimeError('invalid request accepted')
finally:
    s.terminate()
    s.wait()
