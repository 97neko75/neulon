"""Checkpoint integrity, legacy migration and error-path regression tests."""
import json
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "demo20"))
from binding import Library, library_beside

cli = Path(sys.argv[1]).resolve()
train = cli.with_name("neulon-train" + cli.suffix)
lib = Library(library_beside(cli)).lib


def run(*args, fail=False):
    p = subprocess.run(list(map(str, args)), capture_output=True, text=True,
                       encoding="utf8", errors="replace", timeout=120, cwd=root)
    assert (p.returncode != 0) == fail, (args, p.returncode, p.stdout, p.stderr)
    return p


def check_file(data):
    assert data[:8] == b"NEULM021" and data[-12:-4] == b"NLCRC021"
    assert struct.unpack("<I", data[-4:])[0] == zlib.crc32(data[:-12])


with tempfile.TemporaryDirectory(prefix="neulon-021-测试-") as tmp:
    d = Path(tmp)
    corpus = d / "train.jsonl"
    corpus.write_text(json.dumps({"messages": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！"}]}, ensure_ascii=False) + "\n",
        encoding="utf8")
    model = d / "new"
    run(train, "train20", corpus, model, "--profile", "micro", "--side", "16",
        "--codes", "2", "--merges", "0", "--epochs", "1", "--batch", "1",
        "--validation", corpus)
    data = (model / "model.bin").read_bytes()
    check_file(data)
    check_file((model / "best/model.bin").read_bytes())
    assert "CRC32 verified" in run(cli, "verify20", model).stdout
    h = lib.nl20_open(str(model).encode())
    assert h and lib.nl20_integrity(h) == 1
    lib.nl20_close(h)
    assert lib.nl20_integrity(None) == -1

    bad = d / "bad"
    bad.mkdir()
    target = bad / "model.bin"
    damaged = bytearray(data)
    damaged[-32] ^= 1
    for invalid in (damaged, data[:-1], data[:-12], data + b"junk",
                    data[:-12] + b"NLCRC021" + b"\0" * 4):
        target.write_bytes(invalid)
        run(cli, "verify20", bad, fail=True)
    target.write_bytes(damaged)
    assert "CRC32" in run(cli, "verify20", bad, fail=True).stderr

    # A 020 payload remains readable and can be resumed into a checked 021 file.
    legacy = b"NEULM020" + data[8:-12]
    target.write_bytes(legacy)
    assert "legacy-unverified" in run(cli, "verify20", bad).stdout
    h = lib.nl20_open(str(bad).encode())
    assert h and lib.nl20_integrity(h) == 0
    lib.nl20_close(h)
    invalid = bytearray(legacy)
    invalid[48:56] = struct.pack("<d", float("nan"))
    target.write_bytes(invalid)
    run(cli, "verify20", bad, fail=True)
    target.write_bytes(legacy + b"unexpected")
    run(cli, "verify20", bad, fail=True)
    target.write_bytes(legacy)
    converted = d / "converted"
    run(cli, "convert20", bad, converted)
    check_file((converted / "model.bin").read_bytes())
    assert (converted / "model.bin").read_bytes()[8:-12] == legacy[8:]
    run(cli, "convert20", bad, converted, fail=True)
    run(train, "resume20", corpus, bad, "--epochs", "1", "--batch", "1")
    check_file(target.read_bytes())
    assert "CRC32 verified" in run(cli, "verify20", bad).stdout
    # The shipped 020 checkpoint is unchanged and can still be opened.
    assert "legacy-unverified" in run(cli, "verify20", root / "demo20/model/best").stdout
print("NEULM021 CRC32, corruption rejection, legacy loading and migration passed")
