from pathlib import Path
import subprocess, sys, os

os.chdir(Path(__file__).resolve().parent)
os.environ['PYTHONIOENCODING']='utf-8'
exe = Path(sys.argv[1] if len(sys.argv)>1 else 'build-014/neulon-cli.exe').resolve()
out = Path('results')
out.mkdir(exist_ok=True)
with (out/'run-014.log').open('w', encoding='utf-8') as log:
    def echo(line):
        print(line,flush=True)
        print(line,file=log,flush=True)

    def run(*cmd):
        echo('> '+subprocess.list2cmdline(cmd))
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace') as p:
            for line in p.stdout:
                echo(line.rstrip())
        echo(f'exit 0x{p.returncode & 0xffffffff:08X}')
        if p.returncode:
            raise SystemExit(1)

    run(exe,'selftest')
    run(sys.executable,'media.py')
    run(exe,'train','demo/train.dat','8','100','results/legacy-014.model')
    run(exe,'eval','results/legacy-014.model','demo/test.dat')
    run(exe,'predict','results/legacy-014.model','demo/test.dat')
    run(exe,'bench')
    run(sys.executable,'features.py')
    run(exe,'fit','demo/train.n2','8','15','16','results/fusion-014.model')
    run(exe,'resume','results/fusion-014.model','demo/train.n2','5','16','results/fusion-014.model')
    run(exe,'info','results/fusion-014.model')
    run(exe,'score','results/fusion-014.model','demo/test.n2')
    run(sys.executable,'media.py','order')
    run(exe,'score','order.model','order/test.n2')
    run(sys.executable,'studio.py',exe)
    run(sys.executable,'test_lm.py',exe)
    run(sys.executable,'test_omni.py',exe)
