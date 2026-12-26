"""Read unmodified SGLang step annotations from two torch_npu trace_view.json files."""
import csv
import json
from decimal import Decimal
from pathlib import Path

with open('forward.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run','relative_start_us','host_duration_us','annotation'])
    for tag in ['mixed','interval']:
        events = json.loads(next(Path(tag).glob('**/trace_view.json')).read_bytes(),parse_float=Decimal)
        spans = sorted((Decimal(e['ts']),e['dur'],e['name']) for e in events
                       if e.get('ph')=='X' and e.get('name','').startswith('step['))
        for t,d,n in spans:
            w.writerow([tag,t-spans[0][0],d,n])

