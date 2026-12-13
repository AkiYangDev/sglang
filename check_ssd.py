"""Check P-side Store and I/O snapshots paired with each AISBench window."""
from ast import literal_eval
from pathlib import Path
import re
import sys

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

def snapshot(text):
    data = [literal_eval(s) for s in text.splitlines() if s.startswith("{'master_allocated_bytes'")]
    io = re.findall(r"^P worker read_bytes (\d+)$", text, re.M)
    if not data or len(io)!=1:
        raise ValueError("Incomplete snapshot")
    return data[-1], int(io[0])

def check(case):
    before = Path(case+"-before.txt").read_text(encoding="utf-8-sig")
    after = Path(case+"-after.txt").read_text(encoding="utf-8-sig")
    assert "L1/L2 flushed. Mooncake Store retained." in before
    assert re.search(r"^bucket_count [1-9]\d* bytes [1-9]\d*",before,re.M)
    a, io0 = snapshot(before)
    b, io1 = snapshot(after)
    assert a['master_allocated_bytes']==0
    assert a['master_key_count']>0 and a['master_allocated_file_size_bytes']>0
    assert all(s['sglang:num_running_reqs']==s['sglang:num_queue_reqs']==0 for s in (a,b))
    hit='sglang:storage_prefetch_hit_tokens_total'
    assert b[hit]-a[hit]==589824
    assert io1>io0
    print(case, "Store DRAM=0 B, disk=",a['master_allocated_file_size_bytes'],
          "B, P worker read_bytes delta=",io1-io0,"storage hit delta=",b[hit]-a[hit])

if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit("python3 check_ssd.py mcf1 mcf2")
    for case in sys.argv[1:]:
        check(case)
