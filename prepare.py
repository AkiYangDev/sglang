"""Expand the measured GSM8K row and resolve local paths for native AISBench 3.1."""
import gzip
import hashlib
import os
from pathlib import Path

root = Path(__file__).resolve().parent
model = Path(os.environ.get("MODEL_PATH", "/weights")).resolve(strict=True)
if not (model / "tokenizer.json").is_file():
    raise SystemExit("Set MODEL_PATH to the W4A8 checkpoint containing tokenizer.json")
row = gzip.decompress((root / "prefix-line.gz").read_bytes())
if hashlib.sha256(row).hexdigest() != "7e3916511299c2a1cb4c1b4b252bbf15583004483bf06a8dba4ba3a4783f4b02":
    raise SystemExit("GSM8K prefix checksum mismatch")
for name, count in [("warm", 16), ("perf", 2432)]:
    folder = root / name
    folder.mkdir(exist_ok=True)
    (folder / "train.jsonl").write_bytes(b"")
    with (folder / "test.jsonl").open("wb") as f:
        for _ in range(count):
            f.write(row)
    template = (root / (name + ".py.in")).read_text(encoding="utf-8")
    config = template.replace("MODEL_DIR", repr(str(model))).replace("DATA_DIR", repr(str(folder)))
    (root / (name + ".py")).write_text(config, encoding="utf-8")
    print(name, count, "requests", folder)
