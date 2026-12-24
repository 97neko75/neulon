from pathlib import Path
import sys, subprocess, tempfile

exe = Path(sys.argv[1]).resolve()
root = Path(__file__).resolve().parent

def run(*args, code=0):
    p = subprocess.run([exe, *args], cwd=folder, capture_output=True, text=True, errors='replace')
    if p.returncode != code:
        raise RuntimeError(f'{args} exit {p.returncode & 0xffffffff:#010x}\n{p.stderr}\n{p.stdout}')
    return p.stdout

with tempfile.TemporaryDirectory(prefix='neulon test ') as folder:
    subprocess.run([sys.executable, root/'media.py'], cwd=folder, check=True)
    train, test = 'demo/train.dat', 'demo/test.dat'
    run('eval','missing.model',test,code=1)
    run('train','missing.dat','8','1','m',code=1)
    Path(folder,'bad').write_bytes(b'1 2 3\r\n')
    run('train','bad','8','1','m',code=1)
    run('predict','bad',test,code=1)
    run('train',train,'2','1','m',code=1)
    for path in [train,test]:
        p = Path(folder,path)
        p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))
    print(run('train',train,'8','100','trained.model'))
    for model in ['trained.model',root/'demo.model']:
        result = run('eval',model,test)
        print(result)
        ids = run('predict',model,test).splitlines()
        labels = [row.split()[0] for row in Path(folder,test).read_text().splitlines()]
        if ids != labels or not result.startswith('all 40/40'):
            raise RuntimeError('prediction mismatch')
    subprocess.run([sys.executable,root/'features.py'],cwd=folder,check=True)
    data, test2 = 'demo/train.n2', 'demo/test.n2'
    run('fit',data,'8','2','19','full')
    run('fit',data,'8','1','19','split')
    run('resume','split',data,'1','19','split')
    if Path(folder,'full').read_bytes()!=Path(folder,'split').read_bytes():
        raise RuntimeError('resumed optimizer state differs')
    run('fit','bad','8','2','16','tmp',code=1)
    run('fit',data,'8','1','0','tmp',code=1)
    run('score','bad',test2,code=1)
    Path(folder,'short').write_bytes(Path(folder,'full').read_bytes()[:-4])
    run('score','short',test2,code=1)
    for split,model in [('demo','fusion.model'),('order','order.model')]:
        if split=='order':
            subprocess.run([sys.executable,root/'media.py','order'],cwd=folder,check=True)
        test2=split+'/test.n2'
        results = run('infer',root/model,test2).splitlines()
        labels = [line.split()[0] for line in Path(folder,test2).read_text().splitlines()]
        if [line.split()[0] for line in results]!=labels:
            raise RuntimeError('incorrect n2 predictions')
        print(run('score',root/model,test2))
    print('Checkpoint resume, malformed inputs and sequence tests passed')
