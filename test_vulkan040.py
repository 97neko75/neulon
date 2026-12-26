"""Opt-in Vulkan parity and end-to-end training test. Exit 77 when unavailable."""
import ctypes as C
import json, os, subprocess, sys, tempfile
from pathlib import Path

cli=Path(sys.argv[1]).resolve()
train=cli.with_name("neulon-train"+cli.suffix)
root=Path(__file__).resolve().parent
def run(*args, backend="auto", fail=False, extra=None):
    env=os.environ.copy()
    env["NEULON_BACKEND"]=backend
    if extra: env.update(extra)
    p=subprocess.run(list(map(str,args)),cwd=root,env=env,capture_output=True,
                     text=True,encoding="utf8",errors="replace",timeout=180)
    if (p.returncode!=0)!=fail:
        raise AssertionError((args,p.returncode,p.stdout,p.stderr))
    return p

if len(sys.argv)>2 and sys.argv[2]=="--budget-child":
    lib=C.CDLL(str(cli.with_name("neulon.dll" if os.name=="nt" else "libneulon.so")))
    lib.nl_backend_set.argtypes=[C.c_char_p];lib.nl_backend_set.restype=C.c_int
    lib.nl_backend_stats.argtypes=[C.c_int];lib.nl_backend_stats.restype=C.c_char_p
    lib.nl_error.restype=C.c_char_p
    ptr=C.POINTER(C.c_float)
    lib.nl_matmul.argtypes=[ptr,ptr,ptr,C.c_int,C.c_int,C.c_int]
    lib.nl_matmul.restype=C.c_int
    small=(C.c_float*1)(2)
    result=(C.c_float*1)()
    assert lib.nl_backend_set(b"vulkan")==0
    assert lib.nl_matmul(small,small,result,1,1,1)==0 and result[0]==4
    n=1100
    a=(C.c_float*n)(*([1]*n));b=(C.c_float*n)(*([2]*n))
    out=(C.c_float*(n*n))()
    assert lib.nl_matmul(a,b,out,n,1,n)==-1
    assert b"budget" in lib.nl_error()
    assert lib.nl_backend_set(b"auto")==0
    assert lib.nl_matmul(a,b,out,n,1,n)==0 and all(x==2 for x in out)
    stats=json.loads(lib.nl_backend_stats(0))
    assert stats["dispatches"]>=1 and stats["fallbacks"]>=2
    lib.nl_backend_release.restype=C.c_int
    assert lib.nl_backend_release()==0
    assert lib.nl_backend_set(b"vulkan")==0
    assert lib.nl_matmul(small,small,result,1,1,1)==0 and result[0]==4
    assert lib.nl_backend_release()==0
    print("Budget rejection, CPU fallback and backend reinitialization passed")
    sys.exit(0)

info=json.loads(run(cli,"vk-info").stdout)
if not info.get("available"):
    print("Vulkan device unavailable:",info)
    sys.exit(77)
check=json.loads(run(cli,"vk-check",backend="vulkan").stdout)
assert check["passed"] and check["cases"]>=16 and check["stats"]["dispatches"]>0
assert check["stats"]["fallbacks"]==0
run(sys.executable,Path(__file__).resolve(),cli,"--budget-child",backend="auto",
    extra={"NEULON_VK_MEMORY_MB":"4"})
with tempfile.TemporaryDirectory(prefix="neulon-vulkan-测试-") as tmp:
    d=Path(tmp)
    corpus=d/"对话.jsonl"
    corpus.write_text("".join(json.dumps({"messages":[{"role":"user","content":q},
        {"role":"assistant","content":a}]},ensure_ascii=False)+"\n"
        for q,a in [("你好","你好！"),("一加一？","二。")]),encoding="utf8")
    pairs=d/"配对.jsonl"
    rows=[{"text":"红色横条","image":str(root/"demo16/assets/0-0-0-0.png")},
          {"text":"绿色横条","image":str(root/"demo16/assets/1-0-0-0.png")},
          {"text":"先低后高","audio":str(root/"demo16/assets/0-0-0-0.wav")},
          {"text":"先高后低","audio":str(root/"demo16/assets/0-0-1-0.wav")}]
    pairs.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    common=["--profile","micro","--side","16","--codes","2","--merges","8",
            "--epochs","2","--batch","2","--warmup","1","--pairs",pairs,
            "--validation",corpus,"--pair-validation",pairs]
    cpu=d/"cpu"; vk=d/"vk"
    run(train,"train30",corpus,cpu,*common,backend="cpu")
    p=run(train,"train30",corpus,vk,*common,"--limit-epochs","1",backend="vulkan",
          extra={"NEULON_GPU_STATS":"1"})
    assert "backend_stats=" in p.stderr
    stats=json.loads(p.stderr.split("backend_stats=")[-1].strip())
    assert stats["dispatches"]>0 and stats["fallbacks"]==0
    run(train,"resume30",corpus,vk,"--pairs",pairs,"--validation",corpus,
        "--pair-validation",pairs,backend="vulkan")
    for model in (cpu,vk):
        info=json.loads(run(cli,"info20",model,backend="cpu").stdout)
        assert info["format"]=="NEULM030" and info["trainer"]["completed"]==2
        run(cli,"verify20",model,backend="cpu")
    a=json.loads(run(cli,"embed30",cpu,"text","你好",backend="cpu").stdout)
    b=json.loads(run(cli,"embed30",vk,"text","你好",backend="cpu").stdout)
    assert max(abs(x-y) for x,y in zip(a,b))<.015
    run(train,"eval30","-",vk,"--pairs",pairs,backend="vulkan")
print("Vulkan parity, multimodal training, resume and CPU checkpoint loading passed")
