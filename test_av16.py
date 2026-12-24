"""End-to-end AV16 format, media decoding, resume, and local API checks."""
from pathlib import Path
import json, shutil, socket, subprocess, sys, tempfile, urllib.request, urllib.error, wave
root = Path(__file__).resolve().parent
cli = Path(sys.argv[1]).resolve()
train = cli.with_name("neulon-train" + cli.suffix)
server = cli.with_name("neulon-server" + cli.suffix)

def run(*args, fail=False):
    p = subprocess.run([str(a) for a in args], cwd=root, capture_output=True,
                       text=True, encoding="utf8", errors="replace", timeout=90)
    if (p.returncode != 0) != fail:
        raise RuntimeError(f"{args}: {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p.stdout

with tempfile.TemporaryDirectory(prefix="neulon-音图-") as tmp:
    d = Path(tmp)
    rows = [json.loads(x) for x in (root/"demo16/train.jsonl").read_text(encoding="utf8").splitlines()[:6]]
    for row in rows:
        for key in ("image", "audio"):
            if key in row:
                row[key] = str(root/"demo16"/row[key])
    corpus = d/"train.jsonl"
    corpus.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf8")
    full, split = d/"full", d/"split"
    options = ["--profile", "av16-micro", "--batch", "2", "--accum", "2", "--lr", "0.002"]
    run(train, "train", corpus, full, *options, "--epochs", "2")
    run(train, "train", corpus, split, *options, "--epochs", "1")
    run(train, "resume", corpus, split, "--epochs", "1", "--batch", "2", "--accum", "2", "--lr", "0.002")
    assert (full/"model.bin").read_bytes() == (split/"model.bin").read_bytes(), "resume differs"
    info = json.loads(run(cli, "model-info", "--model", full))
    assert info["format"] == "NEULM016" and info["epochs"] == 2
    assert "eval=" in run(train, "eval", corpus, full)
    run(train, "train", corpus, full, *options, "--epochs", "1", fail=True)
    wav = root/"demo16/assets/example.wav"
    for image in [root/"demo16/assets/example.png", root/"demo16/fixtures/example.jpg",
                  root/"demo16/fixtures/example.bmp"]:
        run(cli, "ask", "描述图像和声音", "--model", full, "--image", image, "--audio", wav)
    bad = d/"bad.png"
    bad.write_bytes(b"not an image")
    run(cli, "ask", "图里是什么？", "--model", full, "--image", bad, fail=True)
    long = d/"long.wav"
    with wave.open(str(long), "wb") as f:
        f.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        f.writeframes(b"\0\0" * (8000 * 11))
    run(cli, "ask", "声音怎么变？", "--model", full, "--audio", long, fail=True)
    broken = d/"broken"
    shutil.copytree(full, broken)
    data = (broken/"model.bin").read_bytes()
    (broken/"model.bin").write_bytes(data[:-12])
    run(cli, "model-info", "--model", broken, fail=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([server, "--port", str(port), "--model", full],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert b"127.0.0.1" in proc.stdout.readline()
        body = json.dumps(dict(prompt="描述图像和声音", image=str(root/"demo16/assets/example.png"),
                               audio=str(wav))).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=15) as r:
            assert "text" in json.load(r)
        req.add_header("Origin", "https://example.com")
        try:
            opener.open(req, timeout=15)
        except urllib.error.HTTPError as e:
            assert e.code == 400
        else:
            raise AssertionError("Origin was accepted")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
print("AV16 training, resume, evaluation, codecs, validation and loopback API passed")
