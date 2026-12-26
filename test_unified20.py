import ctypes as C
import json, socket, subprocess, sys, tempfile, urllib.request, urllib.error, base64
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"demo20"))
from binding import Library, Message, Options, Callback, library_beside
cli=Path(sys.argv[1]).resolve()
train=cli.with_name("neulon-train"+cli.suffix)
server=cli.with_name("neulon-server"+cli.suffix)
lib=Library(library_beside(cli));l=lib.lib
def run(*a,fail=False):
    p=subprocess.run(list(map(str,a)),capture_output=True,text=True,encoding="utf8",
                     errors="replace",timeout=120,cwd=root)
    assert (p.returncode!=0)==fail,(a,p.returncode,p.stdout,p.stderr)
    return p.stdout
with tempfile.TemporaryDirectory(prefix="neulon20-测试-") as tmp:
    d=Path(tmp); corpus=d/"train.jsonl"
    image=str(root/"demo16/assets/0-0-0-0.png")
    audio=str(root/"demo16/assets/0-0-0-0.wav")
    rows=[
      {"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"}]},
      {"messages":[{"role":"user","content":"我叫林舟。"},{"role":"assistant","content":"你好，林舟。"},
                   {"role":"user","content":"我叫什么？"},{"role":"assistant","content":"你叫林舟。"}]},
      {"prompt":"生成红色横条","output_image":image},
      {"prompt":"生成先低后高的声音","output_audio":audio},
      {"messages":[{"role":"user","content":"图里是什么？"},{"role":"assistant","content":"红色横条。"}],
       "image":image}]
    corpus.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    a,b=d/"full",d/"split"
    opts=["--profile","micro","--side","16","--codes","2","--merges","16","--batch","2","--lr",".002"]
    run(train,"train20",corpus,a,*opts,"--epochs","2")
    run(train,"train20",corpus,b,*opts,"--epochs","1")
    run(train,"resume20",corpus,b,"--epochs","1","--batch","2","--lr",".002")
    assert (a/"model.bin").read_bytes()==(b/"model.bin").read_bytes()
    run(train,"eval20",corpus,a)
    run(train,"resume20",corpus,b,"--reset-best",fail=True)
    run(train,"resume20",corpus,b,"--epochs","1","--validation",corpus,"--reset-best")
    assert (b/"best/model.bin").exists()
    run(train,"train20",corpus,a,*opts,"--epochs","1",fail=True)
    h=lib.open(a)
    try:
        info=json.loads(l.nl20_info(h));assert info["format"]=="NEULM021" and info["flags"]==7
        assert info["integrity"]=="crc32" and l.nl20_integrity(h)==1
        text,rc=lib.complete(h,[{"role":"user","content":"你好"}])
        assert rc in (0,1);text.encode("utf8")
        bad=(Message*1)(Message(b"assistant",b"x"))
        assert l.nl20_complete(h,bad,1,b"",b"",None,None,None)==-1
        opt=Options(2,24,0,.9,1.08,97)
        for kind,ext,magic in [(0,"png",b"\x89PNG"),(1,"wav",b"RIFF")]:
            path=d/("out."+ext)
            assert l.nl20_render(h,kind,b"test",b"",b"",str(path).encode(),C.byref(opt))>0
            assert path.read_bytes().startswith(magic)
            assert l.nl20_render(h,kind,b"test",b"",b"",str(path).encode(),C.byref(opt))==-1
        l.nl20_reset(h)
        # Callback chunks must each be valid UTF-8 and concatenate to nl20_text.
        chunks=[]
        @Callback
        def cb(chunk,_): chunks.append(chunk.decode("utf8"));return 0
        l.nl20_chat(h,"你好".encode(),b"",b"",C.byref(opt),C.cast(cb,C.c_void_p),None)
        assert "".join(chunks)==l.nl20_text(h).decode("utf8")
    finally: l.nl20_close(h)
    bad=d/"bad";bad.mkdir();(bad/"model.bin").write_bytes((a/"model.bin").read_bytes()[:60])
    run(cli,"info20",bad,fail=True)
    with socket.socket() as sock: sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    proc=subprocess.Popen([str(server),"--port",str(port),"--model",str(root/"demo16/model"),
                           "--model20",str(a)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        assert b"127.0.0.1" in proc.stdout.readline()
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url=f"http://127.0.0.1:{port}"
        def request(path,data=None,origin=None):
            headers={"Content-Type":"application/json"}
            if origin: headers["Origin"]=origin
            req=urllib.request.Request(url+path,data=json.dumps(data,ensure_ascii=False).encode() if data is not None else None,headers=headers)
            with opener.open(req,timeout=30) as r:return json.load(r)
        assert request("/v2/model")["format"]=="NEULM021"
        answer=request("/v2/chat",{"messages":[{"role":"user","content":"你好"}],"temperature":0.0,"top_p":0.9})
        assert answer["status"] in (0,1)
        result=request("/v2/render",{"kind":"image","prompt":"生成红色横条"})
        assert base64.b64decode(result["data_base64"]).startswith(b"\x89PNG")
        try: request("/v2/chat",{"messages":[{"role":"user","content":"你好"}]},"https://example.com")
        except urllib.error.HTTPError as e: assert e.code==400
        else: raise AssertionError("Origin accepted")
    finally: proc.terminate();proc.wait(timeout=10)
# The shipped checkpoint provides a deterministic nonempty response for cancellation tests.
pre=lib.open(root/"demo20/model/best")
try:
    chunks=[]
    @Callback
    def cancel(chunk,_):
        chunks.append(chunk.decode("utf8"))
        return 1
    assert l.nl20_chat(pre,"你好".encode(),b"",b"",None,C.cast(cancel,C.c_void_p),None)==2
    assert chunks and "".join(chunks)==l.nl20_text(pre).decode("utf8")
    # A cancelled reply must not enter the conversation history.
    expected,status=lib.complete(pre,[{"role":"user","content":"你好"}])
    assert l.nl20_chat(pre,"你好".encode(),b"",b"",None,None,None)==status
    assert l.nl20_text(pre).decode("utf8")==expected
    l.nl20_reset(pre)
    assert l.nl20_chat(pre,"🐾".encode(),b"",b"",None,None,None) in (0,1)
    l.nl20_text(pre).decode("utf8")
    assert l.nl20_chat(pre,b"x"*8193,b"",b"",None,None,None)==-1
finally: l.nl20_close(pre)
print("NEULM020 training, resume, validation, C ABI, UTF-8 streaming, codecs and HTTP passed")
