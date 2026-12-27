"""End-to-end checks for text pretraining, SFT, resume, CLI and HTTP."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

train, cli, server, prepare = map(str, sys.argv[1:5])


def run(args, ok=True, stdin=None):
    p = subprocess.run(args, input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=180)
    if (p.returncode == 0) != ok:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p.stdout


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def slot_model(path):
    slot = (path / "CURRENT").read_text()
    return (path / f"slot{slot}" / "base" / "model.bin").read_bytes()


with tempfile.TemporaryDirectory(prefix="neulon075-") as tmp:
    root = Path(tmp)
    pre = root / "预训练.jsonl"
    valid = root / "验证.jsonl"
    sft = root / "对话.jsonl"
    write(pre, [{"source": "a", "license": "test", "text": "小河流过山谷。"},
                {"source": "b", "license": "test", "text": "The garden has a gate."}])
    write(valid, [{"source": "c", "license": "test", "text": "A bird sits on a branch."}])
    write(sft, [{"source": "d", "license": "test", "messages": [
        {"role": "system", "content": "请简短回答。"},
        {"role": "user", "content": "我叫小林。"},
        {"role": "assistant", "content": "你好，小林。"},
        {"role": "user", "content": "我叫什么？"},
        {"role": "assistant", "content": "你叫小林。"}]},
        {"source": "e", "license": "test", "question": "What is ice?", "text": "Frozen water."}])
    full, split, tuned = root / "full", root / "split", root / "tuned"
    opts = ["--epochs", "2", "--context", "32", "--accum", "2", "--warmup", "2",
            "--validation", str(valid)]
    assert "0.7.12-alpha" in run([cli, "--version"])
    run([train, "pretrain075", str(pre), str(full), *opts])
    run([train, "pretrain075", str(pre), str(split), *opts, "--limit-epochs", "1"])
    run([train, "resume075", str(pre), str(split), "--validation", str(valid)])
    assert slot_model(full) == slot_model(split), "resume must be deterministic"
    assert "loss=" in run([train, "eval-pretrain075", str(valid), str(full), "--context", "32"])
    run([train, "sft075", str(sft), str(tuned), "--init", str(full),
         "--epochs", "1", "--context", "32", "--accum", "2"])
    result = run([train, "eval-sft075", str(sft), str(tuned), "--context", "32"])
    # The two assistant turns and the English reply are targets; user/system
    # tokens must never be counted as SFT labels.
    assert "windows=3" in result, result
    assert '"params"' in run([cli, "info50", str(tuned)])
    messages = root / "messages.json"
    messages.write_text(json.dumps([{"role": "user", "content": "你好"}], ensure_ascii=False), encoding="utf-8")
    args = [cli, "chat075", str(tuned), str(messages), "--temp", "0", "--penalty", "1", "--max-tokens", "8"]
    answer = json.loads(run(args))["text"]
    streamed = run(args + ["--stream", "1"])
    assert streamed.rstrip("\n") == answer.rstrip("\n"), (streamed, answer)
    batch = run([cli, "chat075", str(tuned), "-", "--temp", "0", "--max-tokens", "4"],
                stdin=messages.read_text(encoding="utf-8") + "\n")
    assert isinstance(json.loads(batch)["text"], str)
    run(args + ["--temp", "-1"], ok=False)
    # Reject modified input and validation on resume.
    changed = root / "changed.jsonl"
    changed.write_bytes(pre.read_bytes() + b"\n")
    run([train, "resume075", str(changed), str(split), "--validation", str(valid)], ok=False)
    run([train, "resume075", str(pre), str(split)], ok=False)
    # A corrupt newest language metadata slot recovers the prior complete epoch.
    current = (split / "CURRENT").read_text()
    (split / f"slot{current}" / "language075.bin").write_bytes(b"broken")
    recovered = run([train, "resume075", str(pre), str(split), "--validation", str(valid)])
    assert "training_status=complete" in recovered
    assert slot_model(full) == slot_model(split)
    # A streaming split never assigns the same source to two partitions.
    source = root / "raw.jsonl"
    rows = [{"source": f"group-{i % 10}", "license": "test", "text": f"text {i}"} for i in range(50)]
    write(source, rows + [rows[0]])
    splitdir = root / "prepared"
    run([sys.executable, prepare, str(source), "--stage", "pretrain", "--output", str(splitdir),
         "--valid", ".2", "--test", ".2"])
    report = json.loads((splitdir / "report.json").read_text())
    assert report["counts"]["duplicates"] == 1
    groups = []
    for name in ("train", "valid", "test"):
        groups.append({json.loads(line)["source"] for line in (splitdir / (name + ".jsonl")).read_text().splitlines()})
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    # Test the actual loopback service, including NDJSON completion.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([server, "--model50", str(tuned), "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=.2):
                    break
            except OSError:
                if proc.poll() is not None:
                    raise AssertionError("server exited")
                time.sleep(.05)
        else:
            raise AssertionError("server did not start")
        body = {"messages": [{"role": "user", "content": "你好"}], "max_tokens": 4, "temperature": 0}
        def request(stream):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v7/chat",
                data=json.dumps({**body, "stream": stream}).encode(),
                headers={"Content-Type": "application/json"})
            return urllib.request.urlopen(req, timeout=30).read().decode()
        assert isinstance(json.loads(request(False))["text"], str)
        lines = [json.loads(line) for line in request(True).splitlines()]
        assert lines[-1] == {"done": True}, lines
    finally:
        proc.terminate()
        proc.wait(timeout=10)
print("language075 pipeline passed")
