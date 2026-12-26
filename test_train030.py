"""End-to-end NEULM030 training, resumption, retrieval and local API tests."""
import ctypes as C
import json, math, socket, subprocess, sys, tempfile, urllib.request, zlib, struct
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"demo20"))
from binding import Library, library_beside
cli=Path(sys.argv[1]).resolve()
train=cli.with_name("neulon-train"+cli.suffix)
server=cli.with_name("neulon-server"+cli.suffix)
lib=Library(library_beside(cli)).lib
lib.nl30_embed.argtypes=[C.c_void_p,C.c_int,C.c_char_p,C.POINTER(C.c_float),C.c_int]
lib.nl30_embed.restype=C.c_int
def run(*args,fail=False):
    p=subprocess.run(list(map(str,args)),capture_output=True,text=True,encoding="utf8",
                     errors="replace",timeout=180,cwd=root)
    assert (p.returncode!=0)==fail,(args,p.returncode,p.stdout,p.stderr)
    return p
with tempfile.TemporaryDirectory(prefix="neulon030-测试-") as tmp:
    d=Path(tmp)
    corpus=d/"gen.jsonl"
    corpus.write_text("".join(json.dumps({"messages":[{"role":"user","content":q},
        {"role":"assistant","content":a}]},ensure_ascii=False)+"\n"
        for q,a in [("你好","你好！"),("一加一？","二。"),("谢谢","不客气。")]),encoding="utf8")
    pairs=d/"pairs.jsonl"
    rows=[{"text":f"{color}色{shape}","image":str(root/f"demo16/assets/{c}-{k}-0-0.png")}
          for c,color in enumerate(["红","绿"]) for k,shape in enumerate(["横条","竖条"])]
    rows += [{"text":f"先{x}后{y}","audio":str(root/f"demo16/assets/0-0-{p}-0.wav")}
             for p,(x,y) in enumerate([("低","高"),("高","低")])]
    pairs.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    opts=["--profile","micro","--side","16","--codes","2","--merges","8","--epochs","3",
          "--batch","2","--accum","2","--warmup","1","--lr",".001","--pairs",pairs,
          "--validation",corpus,"--pair-validation",pairs]
    full,split=d/"full",d/"split"
    run(train,"train30",corpus,full,*opts)
    run(train,"train30",corpus,split,*opts,"--limit-epochs","1")
    before=(split/"model.bin").read_bytes()
    assert before[:8]==b"NEULM030" and before[-12:-4]==b"NLCRC030"
    assert struct.unpack("<I",before[-4:])[0]==zlib.crc32(before[:-12])
    bad=d/"changed.jsonl";bad.write_bytes(corpus.read_bytes()+corpus.read_bytes().splitlines(keepends=True)[0])
    run(train,"resume30",bad,split,"--pairs",pairs,"--validation",corpus,"--pair-validation",pairs,fail=True)
    assert (split/"model.bin").read_bytes()==before
    run(train,"resume30",corpus,split,"--pairs",pairs,"--validation",corpus,"--pair-validation",pairs)
    assert (full/"model.bin").read_bytes()==(split/"model.bin").read_bytes()
    assert (full/"best/model.bin").exists()
    info=json.loads(run(cli,"info20",full).stdout)
    assert info["format"]=="NEULM030" and info["trainer"]["completed"]==3
    run(train,"resume20",corpus,full,"--epochs","1",fail=True)
    run(cli,"convert20",full,d/"copy")
    assert (d/"copy/model.bin").read_bytes()==(full/"model.bin").read_bytes()
    damaged=bytearray((full/"model.bin").read_bytes());damaged[-40]^=1
    badmodel=d/"bad";badmodel.mkdir();(badmodel/"model.bin").write_bytes(damaged)
    run(cli,"verify20",badmodel,fail=True)
    assert "pair_eval" in run(train,"eval30","-",full,"--pairs",pairs).stdout
    h=lib.nl20_open(str(full).encode())
    assert h and lib.nl20_integrity(h)==1
    n=lib.nl30_embed(h,0,None,None,0);assert n==32
    buf=(C.c_float*n)()
    assert lib.nl30_embed(h,0,"你好".encode(),buf,n)==n
    assert abs(sum(x*x for x in buf)-1)<1e-4
    assert lib.nl30_embed(h,0,b"x",buf,n-1)==-1
    lib.nl20_close(h)
    vec=json.loads(run(cli,"embed30",full,"image",root/"demo16/assets/0-0-0-0.png").stdout)
    assert len(vec)==n and all(math.isfinite(x) for x in vec)
    search=run(cli,"search30",full,"text","红色横条","image",
               root/"demo16/assets/0-0-0-0.png",root/"demo16/assets/1-0-0-0.png").stdout
    assert len(search.splitlines())==2
    with socket.socket() as sock: sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    proc=subprocess.Popen([str(server),"--port",str(port),"--model",str(root/"demo16/model"),
        "--model20",str(full)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        assert b"127.0.0.1" in proc.stdout.readline()
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        base=f"http://127.0.0.1:{port}"
        with opener.open(base+"/v3/model",timeout=30) as r: assert json.load(r)["format"]=="NEULM030"
        req=urllib.request.Request(base+"/v3/embed",data=json.dumps({"kind":"text","input":"你好"}).encode(),
            headers={"Content-Type":"application/json"})
        with opener.open(req,timeout=30) as r: assert len(json.load(r)["embedding"])==n
    finally: proc.terminate();proc.wait(timeout=10)
print("NEULM030 training, deterministic resume, signatures, retrieval, C ABI and HTTP passed")
