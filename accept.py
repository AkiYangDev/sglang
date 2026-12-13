"""Validate a five-request sample. Uses only public evidence and Python stdlib."""
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

if not __debug__:
    raise RuntimeError("Do not use python -O for validation")

def check(case):
    def read(suffix):
        return Path(case + '-' + suffix).read_text(encoding="utf-8-sig")
    data = json.loads(read('verified.json'))
    rows = list(csv.DictReader(read('rows.csv').splitlines()))
    assert data['n'] == data['c'] == data['peak'] == len(rows) == 5
    assert len({r['id'] for r in rows}) == 5
    assert data['l3_confirmed'] and data['latency_pass']
    assert sorted(int(r['storage']) for r in rows) == [114688] + [118784]*4
    assert all(r['device'] == r['host'] == '0' and r['cached'] == r['storage'] for r in rows)
    assert data['tiers']['cached'] == data['tiers']['storage'] == 589824
    assert re.search(r'^storage_prefetch_hit_tokens_total\s+589824(?:\.0+)?$', read('audit.txt'), re.M)
    for p in ('31151', '31152'):
        delta = data['delta'][p]
        assert delta['num_requests_total'] == 5 and delta['prompt_tokens_total'] == 655360
        assert delta['cached_tokens_total'] == 589824
    assert data['delta']['31152']['generation_tokens_total'] == 5120
    for key in ('ttft_ms','e2e_ms','tpot_ms'):
        assert math.isclose(data[key], mean(float(r[key]) for r in rows))
    assert all(abs(float(r['e2e_ms']) - float(r['ttft_ms']) - 1023*float(r['tpot_ms'])) < 1e-5 for r in rows)
    assert data['ttft_ms'] < 7000 and data['tpot_ms'] < 20
    duration = max(float(r['end']) for r in rows) - min(float(r['start']) for r in rows)
    assert math.isclose(5120 / duration, data['output_tps'])
    assert data['failures'] == 0
    table = read('native-2.txt')
    assert re.search(r'Failed Requests\s*│\s*total\s*│\s*0\s*│', table)
    assert re.search(r'Success Requests\s*│\s*total\s*│\s*5\s*│', table)
    print(case, "PASS", "storage=589824/655360", "success=5/5",
          "TTFT=%.2f ms TPOT=%.3f ms E2E=%.2f ms output=%.4f tok/s" %
          tuple(data[k] for k in ('ttft_ms', 'tpot_ms', 'e2e_ms', 'output_tps')))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit("python3 accept.py evidence/formal7 evidence/formal8")
    for case in sys.argv[1:]:
        check(case)
