"""Show exact response counts and unmodified native table blocks for the terminal."""
import json
import re
import sys
from pathlib import Path

folder = Path(sys.argv[1])
log = folder.with_suffix('.log').read_bytes()
# The original byte sequences include table rules, units and all percentile columns.
tables = re.findall(rb'(?m)^' + '╒'.encode() + rb'[^\n]*\n(?:[^\n]*\n)*?'
                    + '╘'.encode() + rb'[^\n]*', log)
for index, table in enumerate(tables, 1):
    folder.with_name(f'{folder.name}-native-{index}.txt').write_bytes(table + b'\n')
    print(f'AISBench table {index}: {len(table.splitlines())} lines')

detail, = folder.glob('*/performances/*/*_details.jsonl')
records = [json.loads(line) for line in detail.read_text().splitlines()]
print('row  success   input  output   cached   device     host  storage  source')
for no, r in enumerate(records, 1):
    extra = r.get('extra_details_data') or {}
    tiers = extra.get('tiers') or {}
    cache = extra.get('prefix_cache_usage') or {}
    print(f"{no:3}  {str(r['success']):7} {r['input_tokens']:7} {r['output_tokens']:7} "
          f"{cache.get('cached_tokens', 'N/A'):>8} {tiers.get('device','N/A'):>8} "
          f"{tiers.get('host','N/A'):>8} {tiers.get('storage','N/A'):>8} "
          f"{tiers.get('storage_backend','N/A')}")
print('P worker metrics over the benchmark window (tokens)')
for name in ['storage_prefetch_hit_tokens_total', 'prefetched_tokens_total', 'backuped_tokens_total']:
    def read(point):
        data = (folder / ('31151.' + point)).read_text().splitlines()
        matches = [float(s.split()[-1]) for s in data if s.startswith('sglang:' + name + '{')]
        return sum(matches) if matches else None
    start, end = read('before'), read('after')
    value = end - start if None not in (start, end) else 'NOT_OBSERVED'
    print(f'{name:39} {value}')
