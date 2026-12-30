"""Integration checks for sharding, batch training, recovery and evaluation."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

cli, train, root = sys.argv[1:4]
root = Path(root)
env = dict(os.environ, NEULON_BACKEND="cpu", NEULON_THREADS="1")

def run(*args, ok=True):
    p = subprocess.run(list(map(str,args)), capture_output=True, text=True, encoding="utf-8",
                       env=env, timeout=300)
    if (p.returncode == 0) != ok:
        raise AssertionError((args,p.returncode,p.stdout,p.stderr))
    return p.stdout

def model_bytes(path):
    slot=(path/"CURRENT").read_text()
    return tuple((path/("slot"+slot)/p).read_bytes() for p in ("base/model.bin","heads.bin"))

with tempfile.TemporaryDirectory(prefix="neulon080-") as tmp:
    d=Path(tmp); raw=d/"数据.jsonl.gz"
    with gzip.open(raw,"wt",encoding="utf-8") as f:
        for i in range(96):
            row={"source":f"source-{i}","license":"test","messages":[
                {"role":"user","content":f"问答 {i:03d}"},
                {"role":"assistant","content":f"回答 {i%7}。"}]}
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
        f.write(json.dumps(row,ensure_ascii=False)+"\n")
    prepared=d/"prepared"
    command=[sys.executable,root/"prepare080.py","prepare",raw,"--stage","sft",
             "--shard-records","5","--valid",".15","--test",".15"]
    run(*command,"--output",prepared)
    run(sys.executable,root/"prepare080.py","verify",prepared)
    manifest=json.loads((prepared/"manifest.json").read_text())
    assert manifest["counts"]["duplicates"]==1 and manifest["counts"]["valid"]>0
    again=d/"again";run(*command,"--output",again)
    assert (prepared/"train.index.json").read_bytes()==(again/"train.index.json").read_bytes()
    train_index=prepared/"train.index.json";valid=prepared/"valid.index.json"
    opts=["--profile","micro","--epochs","2","--context","32","--batch","3","--accum","2",
          "--checkpoint-steps","3","--validation",valid,"--seed","42"]
    full=d/"full";split=d/"split"
    run(train,"sft080",train_index,full,*opts)
    paused=run(train,"sft080",train_index,split,*opts,"--stop-after-steps","2")
    assert "training_status=paused" in paused,paused
    broken=d/"broken";shutil.copytree(split,broken)
    slot=(broken/"CURRENT").read_text()
    meta=broken/("slot"+slot)/"training080.bin"
    data=bytearray(meta.read_bytes());data[-1]^=1;meta.write_bytes(data)
    run(train,"resume080",train_index,broken,"--validation",valid)
    run(train,"resume080",train_index,split,"--validation",valid)
    assert model_bytes(full)==model_bytes(split)==model_bytes(broken),"resume differs from continuous training"
    run(train,"resume080",train_index,split,ok=False)
    run(train,"sft080",train_index,d/"invalid","--batch","9",ok=False)
    # A same-size mutation must be rejected by the native SHA-256 check.
    index=json.loads(train_index.read_text());shard=prepared/index["shards"][0]["path"]
    contents=shard.read_bytes();shard.write_bytes(contents.replace(b"source-",b"Source-",1))
    run(train,"resume080",train_index,split,"--validation",valid,ok=False)
    run(sys.executable,root/"prepare080.py","verify",prepared,ok=False)
    shard.write_bytes(contents)
    report=run(sys.executable,root/"benchmark080.py","--cli",cli,"--model",full,
               "--cases",root/"examples/language075/benchmark.jsonl","--max-tokens","4")
    assert json.loads(report)["samples"]>0
    overlap=d/"overlap.jsonl"
    first=json.loads(shard.read_text(encoding="utf-8").splitlines()[0])
    overlap.write_text(json.dumps(first,ensure_ascii=False)+"\n",encoding="utf-8")
    run(sys.executable,root/"benchmark080.py","--cli",cli,"--model",full,
        "--cases",overlap,"--sft","--train-index",train_index,ok=False)
    # Pretraining uses the same index and resume machinery.
    pre=d/"pre.jsonl"
    pre.write_text("".join(json.dumps({"source":str(i),"license":"test","text":f"hello world {i}。"},
                                     ensure_ascii=False)+"\n" for i in range(8)),encoding="utf-8")
    run(train,"pretrain080",pre,d/"pre","--profile","micro","--epochs","1","--context","32","--batch","2")
    run(cli,"info50",full)
print("080 training, recovery, shard integrity and evaluation passed.")
