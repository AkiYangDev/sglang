from pathlib import Path
from repeat import flush
from client import batch
import sys,json
folder=Path(sys.argv[1])
flush()
for size,length in [(256,1),(256,128),(2048,1)]:
    start=1302+size if length==1 else 900
    for seed in range(start-2,start):
        batch(size,length,seed)
    with (folder/f'{size}-{length}.jsonl').open("x") as f:
        for seed in range(start,start+12):
            print(json.dumps(batch(size,length,seed)),file=f,flush=True)
print('DONE')
