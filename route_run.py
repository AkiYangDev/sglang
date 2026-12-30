from pathlib import Path
from repeat import flush
from client import batch
import sys, json

folder = Path(sys.argv[1])
if folder.name != "router-native":
    flush()
    (folder / "sample").touch()
    batch(256, 1, 1558)
    assert len((folder / "detail.jsonl").read_text().splitlines()) == 40
flush()
for size, length in [(256, 1), (256, 128), (2048, 1)]:
    start = 1302 + size if length == 1 else 900
    for seed in range(start - 2, start):
        batch(size, length, seed)
    with (folder / f"{size}-{length}.jsonl").open("x") as f:
        for seed in range(start, start + 12):
            print(json.dumps(batch(size, length, seed)), file=f, flush=True)
print("DONE")

from choices17 import run

run(folder)

if folder.name != "router-native":
    import subprocess

    with (folder / "boundary.log").open("w") as stream:
        test = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("boundary17.py")),
                str(folder),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=140,
        )
        print("boundary result", test.returncode)
