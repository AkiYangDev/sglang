"""Generate the exact input IDs and AISBench sample index for the hot-prefix test."""
import hashlib
import json
import os
import random
from pathlib import Path

model = Path(os.environ["MODEL_PATH"]).resolve(strict=True)
if not (model / "tokenizer.json").is_file():
    raise SystemExit("MODEL_PATH must contain tokenizer.json")
link = Path("tokenizer")
if not link.exists() and not link.is_symlink():
    link.symlink_to(model, target_is_directory=True)
if link.resolve() != model:
    raise SystemExit("Existing tokenizer path points to a different model")

ids = random.Random(100).choices(range(129280), k=131072)
data = json.dumps(ids, separators=(",", ":")).encode()
if hashlib.sha256(data).hexdigest() != "c1064f39716624d1dba3bf35313dab80f00562efb8ba521c87f16e2251261c71":
    raise SystemExit("Prompt checksum mismatch")
Path("prompt.ids.json").write_bytes(data)
with Path("ais_samples.jsonl").open("w", encoding="utf-8", newline="\n") as f:
    for i in range(3072):
        print(json.dumps(dict(question=str(i), answer="", max_out_len=1024)), file=f)
print("Ready: 3072 requests, 131072 input IDs, 1024 output tokens")

from itertools import islice
with open("ais_samples.jsonl", encoding="utf-8") as src, open("warm448.jsonl","w",encoding="utf-8") as out:
    out.writelines(islice(src,448))
for template in sorted(Path.cwd().glob("d[0-9]*.template")):
    cfg = template.read_text(encoding="utf-8")
    for name in ("ais_samples.jsonl", "tokenizer"):
        cfg = cfg.replace(repr("./"+name), repr(str(Path.cwd()/name)))
    template.with_suffix(".py").write_text(cfg, encoding="utf-8")
    print(template.with_suffix(".py").name)

warm = Path("d448.py").read_text(encoding="utf-8").replace("ais_samples.jsonl", "warm448.jsonl")
Path("warm448.py").write_text(warm, encoding="utf-8")
