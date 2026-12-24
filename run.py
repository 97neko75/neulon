from pathlib import Path
import subprocess, sys, os

os.chdir(Path(__file__).resolve().parent)
exe = Path(sys.argv[1] if len(sys.argv)>1 else 'win64/neulon.exe').resolve()
out = Path('results')
out.mkdir(exist_ok=True)
with (out/'run-012.log').open('w', encoding='utf-8') as log:
    def echo(line):
        print(line,flush=True)
        print(line,file=log,flush=True)

    def run(*cmd):
        echo('> '+subprocess.list2cmdline(cmd))
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors='replace') as p:
            for line in p.stdout:
                echo(line.rstrip())
        echo(f'exit 0x{p.returncode & 0xffffffff:08X}')
        if p.returncode:
            raise SystemExit(1)

    run(exe)
    run(sys.executable,'media.py')
    run(exe,'train','demo/train.dat','8','100','results/legacy-012.model')
    run(exe,'eval','results/legacy-012.model','demo/test.dat')
    run(exe,'predict','results/legacy-012.model','demo/test.dat')
    run(exe,'bench')
    run(sys.executable,'features.py')
    run(exe,'fit','demo/train.n2','8','15','16','results/fusion-012.model')
    run(exe,'resume','results/fusion-012.model','demo/train.n2','5','16','results/fusion-012.model')
    run(exe,'info','results/fusion-012.model')
    run(exe,'score','results/fusion-012.model','demo/test.n2')
    run(sys.executable,'media.py','order')
    run(exe,'score','order.model','order/test.n2')
    run(sys.executable,'studio.py',exe)
    run(sys.executable,'test_lm.py',exe)
