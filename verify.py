"""Check archive integrity and recompute GPQA scores from per-item grades."""
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = {
    "29d2f97b": [("full4", "", 185)],
    "90c5d2d4": [("cann4", "off_", 183), ("cann3", "on_", 182), ("full5", "combined_", 182)],
    "dadc3af5": [("cann0", "off_", 186), ("cann1", "on_", 185), ("full4", "combined_", 182)],
}


def check_run(folder, rows, prefix, expected):
    metrics = json.loads((folder / "metrics.json").read_bytes())
    log = (folder / "eval.log").read_text(encoding="utf-8")
    audit = (folder / "audit.txt").read_text(encoding="utf-8")
    assert metrics["timestamp"] in log
    assert metrics["num_examples"] == len(rows) == 198
    assert metrics["n_repeats"] == 1
    assert {int(r["item_number"]) for r in rows} == set(range(1, 199))
    assert all(r[prefix + "correct"] in ("1", "0") for r in rows)
    count = sum(int(r[prefix + "correct"]) for r in rows)
    assert count == expected
    score = count / len(rows)
    agg = metrics["aggregate"]
    assert abs(score - agg["score"]) < 1e-10
    assert agg["error_rate"] == agg["truncated_rate"] == 0
    assert agg["stop_rate"] == 1
    assert all(r[prefix + "stop"] == ("stop" if prefix else "1") for r in rows)
    token_key = prefix + "tokens" if prefix else "generated_tokens"
    assert sum(int(r[token_key]) for r in rows) == metrics["total_completion_tokens"]
    assert re.search(r"\* score\s*=\s*([\d.]+%)", log).group(1) == f"{score:.2%}"
    assert f"{count}/198 ({score:.2%})" in audit
    if not prefix:
        assert sum(int(r["valid_choice"]) for r in rows) == 196
    print(folder.relative_to(ROOT).as_posix(), metrics["timestamp"], f"{count}/198 ({score:.2%})")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled (omit -O).")
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf-8")
    for line in manifest.splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    print("SHA-256 verified for", len(manifest.splitlines()), "files")
    for tree, runs in RUNS.items():
        table = "outcomes.csv" if len(runs) == 1 else "paired.csv"
        with (ROOT / tree / table).open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        for tag, prefix, expected in runs:
            check_run(ROOT / tree / tag, rows, prefix, expected)
