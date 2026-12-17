from pathlib import Path
root=Path.cwd()
d=root/'short43'
d.mkdir(exist_ok=True)
(d/'train.jsonl').touch()
rows=(root/'p128/test.jsonl').read_bytes().splitlines(keepends=True)[:48]
assert len(rows)==48
(d/'test.jsonl').write_bytes(b''.join(rows))
s=Path('p128.py').read_text().replace(str(root/'p128'),str(d)).replace('batch_size=16','batch_size=12')
assert str(d) in s and 'batch_size=12' in s
Path('c12.py').write_text(s)
