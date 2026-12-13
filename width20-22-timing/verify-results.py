"""Recompute the client metrics from exported per-request AISBench timestamps."""
import csv
import json
from pathlib import Path
from statistics import mean

with open("results.csv", encoding="utf-8") as f:
    runs = list(csv.DictReader(f))

for run in runs:
    name = run["run"]
    with open(name + "-rows.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    report = json.loads(Path(name + "-verified.json").read_text())
    counts = report["delta"]
    assert len(rows) == len({x["id"] for x in rows}) == counts["num_requests_total"] == 1024
    assert counts["prompt_tokens_total"] == 1024 * 131072
    assert counts["cached_tokens_total"] == 1024 * 130944
    assert counts["generation_tokens_total"] == 1024 * 1024
    verifies = int(run["verify_after"]) - int(run["verify_before"])
    assert verifies == int(run["verify_calls"]) and verifies > 0
    assert abs(float(run["AL"]) - counts["generation_tokens_total"] / verifies) < 1e-8
    assert run["strict_acceptance"] == "NOT_OBSERVED"
    with open(name + "-prefill.csv", encoding="utf-8") as f:
        batches = list(csv.DictReader(f))
    assert {int(x['rank']) for x in batches} == set(range(16))
    assert sum(int(x['requests']) for x in batches) == len(rows)
    for x in batches:
        n = int(x['requests'])
        assert n > 0 and int(x['fresh_tokens']) == n * 128
        assert int(x['cached_tokens']) == n * 130944
    if name in ('verify20', 'repeat20', 'confirm20', 'wide22', 'repeat22',):
        def total(stage, key):
            lines = Path(f"{name}-{stage}.prom").read_text().splitlines()
            values = [int(float(s.split()[-1])) for s in lines if s.startswith("sglang:" + key + "{")]
            assert values
            return sum(values)

        for key, value in counts.items():
            assert total("after", key) - total("before", key) == value
        for stage in ("before", "after"):
            assert total(stage, "spec_verify_calls_total") == int(run["verify_" + stage])
    seconds = max(float(x["end"]) for x in rows) - min(float(x["start"]) for x in rows)
    rate = counts["generation_tokens_total"] / seconds
    e2e = [1000 * (float(x["end"]) - float(x["start"])) for x in rows]
    ttft = [float(x["ttft_ms"]) for x in rows]
    tpot = [(duration - first) / 1023 for duration, first in zip(e2e, ttft)]
    for key, value in (
        ("ttft_ms", mean(ttft)),
        ("tpot_ms", mean(tpot)),
        ("e2e_ms", mean(e2e)),
        ("output_tps", rate),
        ("per_card", rate / 8),
    ):
        assert abs(value - float(run[key])) < 1e-5, (name, key)
    print(f"{name}: TTFT {mean(ttft):.2f} ms, TPOT {mean(tpot):.2f} ms, "
          f"E2E {mean(e2e):.2f} ms, output {rate:.2f} tok/s, {rate / 8:.2f} tok/s/card")
