from pathlib import Path
import base64, json, socket, subprocess, sys, tempfile, urllib.request, urllib.error, wave
root=Path(__file__).resolve().parent
cli=Path(sys.argv[1]).resolve()
train=cli.with_name("neulon-train"+cli.suffix)
server=cli.with_name("neulon-server"+cli.suffix)
def run(*args,fail=False):
    p=subprocess.run(list(map(str,args)),capture_output=True,text=True,encoding="utf8",
                     errors="replace",timeout=90,cwd=root)
    if (p.returncode!=0)!=fail:
        raise AssertionError((args,p.returncode,p.stdout,p.stderr))
    return p.stdout
with tempfile.TemporaryDirectory(prefix="neulon-17-测试-") as tmp:
    d=Path(tmp)
    rows=[json.loads(x) for x in (root/"demo17/train.jsonl").read_text(encoding="utf8").splitlines()]
    picked=[rows[0],next(r for r in rows if "audio" in r and "input_image" not in r)]
    for r in picked:
        for k in ("image","audio","input_image","input_audio"):
            if k in r: r[k]=str((root/"demo17"/r[k]).resolve())
    corpus=d/"tiny.jsonl"
    corpus.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in picked),encoding="utf8")
    a,b=d/"full",d/"split"
    opts=["--side","16","--codes","2","--profile","micro","--batch","2","--lr",".002"]
    run(train,"synth",corpus,a,*opts,"--epochs","2")
    run(train,"synth",corpus,b,*opts,"--epochs","1")
    run(train,"synth-resume",corpus,b,"--epochs","1","--batch","2","--lr",".002")
    assert (a/"model.bin").read_bytes()==(b/"model.bin").read_bytes()
    assert "image_tokens=" in run(train,"synth-eval",corpus,a)
    run(train,"synth",corpus,a,*opts,"--epochs","1",fail=True)
    info=json.loads(run(cli,"synth-info","--model",a)); assert info["format"]=="NEULM017"
    image=d/"out.png"; audio=d/"out.wav"
    run(cli,"render-image","生成红色横条","--model",a,"--output",image)
    run(cli,"render-audio","生成先低后高的声音","--model",a,"--output",audio,"--limit","2")
    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with wave.open(str(audio)) as f: assert f.getframerate()==16000 and f.getnframes()>0
    original=image.read_bytes()
    run(cli,"render-image","x","--model",a,"--output",image,fail=True)
    assert image.read_bytes()==original
    run(cli,"render-image","x","--model",a,"--output",d/"bad.jpg",fail=True)
    run(cli,"codec-image",root/"demo16/assets/example.png","--model",a,"--output",d/"recon.png")
    run(cli,"codec-audio",root/"demo16/assets/example.wav","--model",a,"--output",d/"recon.wav")
    bad=d/"bad"; bad.mkdir(); (bad/"model.bin").write_bytes((a/"model.bin").read_bytes()[:-20])
    run(cli,"synth-info","--model",bad,fail=True)
    with socket.socket() as s: s.bind(("127.0.0.1",0)); port=s.getsockname()[1]
    proc=subprocess.Popen([str(server),"--port",str(port),"--model",str(root/"demo16/model"),
                           "--synth-model",str(a)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        assert b"127.0.0.1" in proc.stdout.readline()
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def request(body,origin=None):
            headers={"Content-Type":"application/json"}
            if origin: headers["Origin"]=origin
            req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/render",
                                       data=json.dumps(body).encode(),headers=headers)
            with opener.open(req,timeout=20) as f: return json.load(f)
        result=request({"kind":"image","prompt":"生成红色横条"})
        assert result["mime"]=="image/png" and base64.b64decode(result["data_base64"]).startswith(b"\x89PNG")
        result=request({"kind":"audio","prompt":"生成先低后高的声音","max_tokens":2})
        assert result["mime"]=="audio/wav" and base64.b64decode(result["data_base64"]).startswith(b"RIFF")
        try: request({"kind":"image","prompt":"x"},"https://example.com")
        except urllib.error.HTTPError as e: assert e.code==400
        else: raise AssertionError("Origin accepted")
    finally: proc.terminate(); proc.wait(timeout=10)
print("NEULM017 training, resume, codecs, output validation and API passed")
