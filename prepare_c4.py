from pathlib import Path
root=Path.cwd()
d=root/'holdout'
d.mkdir(exist_ok=True)
(d/'train.jsonl').touch()
with open(root/'p128/test.jsonl','rb') as src,open(d/'test.jsonl','wb') as out:
    for _ in range(8):next(src)
    for _ in range(16):out.write(next(src))
s=Path('p128.py').read_text().replace(str(root/'p128'),str(d)).replace('batch_size=16','batch_size=4')
assert str(d) in s and 'batch_size=4' in s
Path('c4.py').write_text(s)
