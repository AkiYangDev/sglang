"""Verify completeness of an sgl-eval GPQA Diamond pass without re-grading."""
import collections
import json
import pathlib
import statistics
import sys

run = pathlib.Path(sys.argv[1])
preds, = run.glob("output*.jsonl")
data = [json.loads(s) for s in preds.read_text().splitlines()]
source = [json.loads(s) for s in pathlib.Path("diamond.jsonl").read_text().splitlines()]
assert len(source) == len(data) == len({r["id"] for r in data}) == 198
assert collections.Counter((r["problem"], r["expected_answer"]) for r in source) == collections.Counter(
    (r["problem"], r["expected_answer"]) for r in data
)
assert all(isinstance(r["symbolic_correct"], bool) for r in data)
correct = sum(r["symbolic_correct"] for r in data)
status = collections.Counter(r["finish_reason"] for r in data)
answers = sum(r.get("predicted_answer") in ("A", "B", "C", "D") for r in data)
reasoned = sum(bool(r.get("reasoning_content")) for r in data)
print("GPQA Diamond | sgl-eval | one sample per question")
print(f"Unique questions verified: {len(data)}/198")
print(f"Correct (sgl-eval symbolic_correct): {correct}/198 ({100*correct/198:.2f}%)")
print(f"Valid choices: {answers}/198 | With reasoning: {reasoned}/198")
print(f"Stop: {status['stop']} | Token limit: {status['length']} | Other: {len(data)-status['stop']-status['length']}")
for k in ("num_generated_tokens", "num_reasoning_tokens"):
    v = [r[k] or 0 for r in data]
    print(f"{k}: mean {statistics.mean(v):.1f}, median {statistics.median(v):g}, max {max(v)}")
print(f"Request window: {max(r['generation_end_time'] for r in data) - min(r['generation_start_time'] for r in data):.2f} s")

