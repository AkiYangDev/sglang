"""Recompute the two-request comparison from sanitized streaming events."""
import json
from pathlib import Path

runs = json.loads(Path('events.json').read_text())
print('run          short at arrival   +500ms   gain   long TTFT   short E2E   longest short gap')
for name, run in runs.items():
    a, b = run['short'], run['long']
    for req, prompt, out in [(a, 128, 512), (b, 8192, 32)]:
        assert req['cached_tokens'] == 0 and req['prompt_tokens'] == prompt
        assert req['completion_tokens'] == req['events'][-1][1] == out
    chunks = [384] + [511]*15 + [143] if name.startswith('mixed') else [512]*16
    assert run['prefill'] == [[str(n), 'False'] for n in [128] + chunks]
    ext = [m for m in run['markers'] if m.startswith('M43_EXT')]
    assert ext == ([f'M43_EXT [{n}, 1]' for n in chunks] if name.startswith('mixed') else [])
    def received(dt):
        return max(n for t, n in a['events'] if t <= b['start'] + dt)
    ttft = b['events'][0][0] - b['start']
    assert ttft > .5
    gap = max(y[0]-x[0] for x,y in zip(a['events'], a['events'][1:]))
    e2e = a['events'][-1][0] - a['start']
    print(f'{name:12} {received(0):12} {received(.5):8} {received(.5)-received(0):7} {1000*ttft:9.1f}ms {1000*e2e:9.1f}ms {1000*gap:12.2f}ms')
for tag in ['short', 'long']:
    assert len({run[tag]['sha256'] for run in runs.values()}) == 1
print('Output ID hashes match across all four runs for each request.')
print('mixed-1 worker trace (consecutive records grouped):')
from itertools import groupby
for marker, items in groupby(runs['mixed-1']['markers']):
    print(f'{len(list(items)):3} x {marker}')
