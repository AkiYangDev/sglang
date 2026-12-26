"""Recompute PR #59599 results from the exported H20 logs. Python 3.9+."""
import json
from decimal import Decimal, ROUND_HALF_UP, getcontext
from pathlib import Path
from statistics import mean

getcontext().rounding = ROUND_HALF_UP
root = Path(__file__).resolve().parent


def lines(name):
    return (root / name).read_text().splitlines()


def records(name):
    return [json.loads(s, parse_float=Decimal) for s in lines(name) if s]


prior = set()
acceptance = []
print("SWA cache         before    capture    sampled    new at capture    new in sampling")
for tag in ("base", "head"):
    capture = set(lines(f"{tag}-capture.txt"))
    sampled = set(lines(f"{tag}-sampled.txt"))
    keys = records(f"{tag}-keys.jsonl")
    assert prior <= capture <= sampled
    for phase, delta in [("startup", capture - prior), ("sampling", sampled - capture)]:
        assert {r["key"] for r in keys if r["phase"] == phase} == delta
    print(f"{tag:16}{len(prior):8}{len(capture):11}{len(sampled):11}"
          f"{len(capture - prior):18}{len(sampled - capture):19}")
    prior = sampled

print("\nRun      BS    batches    output tok/s    full-batch tok/s    accept length")
for tag in ("base", "head"):
    rows = records(f"{tag}warm.jsonl")
    assert [r["batch_size"] for r in rows] == [8, 16, 32] * 12
    acceptance.append([r["acc_length"] for r in rows])
    for bs in (8, 16, 32):
        group = [r for r in rows if r["batch_size"] == bs]
        assert all(r["input_len"] == 256 and r["total_output_tokens"] == bs * 256
                   and r["num_early_stopped"] == 0 for r in group)
        values = [mean(r[k] for r in group) for k in
                  ("output_throughput", "steady_state_output_throughput", "acc_length")]
        print(f"{tag:6}{bs:5}{len(group):11}{values[0]:16.2f}{values[1]:20.2f}{values[2]:17.2f}")
assert acceptance[0] == acceptance[1]
print()
for tag in ("base", "head"):
    storage, *decode = lines(f"{tag}-tp0.log")
    assert "worker=draft, storage=paged" in storage
    graphs = sum("cuda graph: True" in line for line in decode)
    print(f"{tag}   paged draft SWA    CUDA Graph decode records   {graphs}/{len(decode)}")

