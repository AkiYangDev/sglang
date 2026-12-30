"""Recompute the matched comparisons without access to model weights or questions."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean


def read(name):
    with Path("router-" + name + ".csv").open(newline="") as f:
        return list(csv.DictReader(f))


times = defaultdict(list)
ids = {}
for b in read("batches"):
    key = (b["case"], b["seed"])
    assert ids.setdefault(key, b["input_sha256"]) == b["input_sha256"]
    times[b["run"], b["case"]].append(b)
answers = defaultdict(dict)
for x in read("outputs"):
    answers[x["run"], x["case"]][x["seed"], x["item"]] = x

assert len(ids) == 36 and len(times) == 9
for (name, case), batches in times.items():
    rows = answers[name, case]
    ref = answers["native", case]
    assert len(batches) == len({x["seed"] for x in batches}) == 12
    assert set(rows) == set(ref) and len(rows) == 192
    inp, out = map(int, case.split("-"))
    tps = (
        len(rows)
        * (inp if out == 1 else out)
        / sum(float(b["seconds"]) for b in batches)
    )
    matches = [
        sum(rows[k][field] == ref[k][field] for k in ref)
        for field in ("dp", "first_token", "output_sha256")
    ]
    print(
        name,
        case,
        round(tps, 3),
        "tok/s",
        round(mean(float(b["mean_e2e_ms"]) for b in batches), 3),
        "ms",
        "DP/first/full",
        matches,
    )
for name in ("fp32", "bf16"):
    layers = [r for r in read("layers") if r["run"] == name]
    assert sorted(int(x["layer"]) for x in layers) == list(range(40))
    print(
        name,
        {
            key: sum(int(x[key]) for x in layers)
            for key in [
                "rows",
                "same",
                "same_order",
                "native_stable",
                "gate_stable",
                "gate32",
                "rounded",
            ]
        },
    )
    boundary = [r for r in read("boundaries") if r["run"] == name]
    assert len(boundary) == 48
    print(
        name,
        "boundary",
        sum(x["native_choice"] == x["fused_choice"] for x in boundary),
        "/",
        len(boundary),
    )
for x in read("choice-summary"):
    assert int(x["questions"]) == 198 and int(x["cached_tokens"]) == 0
    print(
        x["run"],
        "MCQ aggregate",
        x["correct"],
        "of",
        x["questions"],
        "matches",
        x["same_choice_as_native"],
    )

splits = read("split")
assert len({r["seed"] for r in splits}) == len(splits) == 256
print(
    "Split-K",
    {
        k: sum(int(x[k]) for x in splits)
        for k in (
            "full_vs_native",
            "split_vs_native",
            "changed_selected_rows",
            "full_errors",
            "split_errors",
            "recovered",
        )
    },
)
compiled = defaultdict(dict)
for r in read("jit"):
    compiled[r["variant"]][r["source_hash"]] = r["binary_hash"]
assert set(compiled["fp32"]) == set(compiled["bf16"]) and len(compiled["bf16"]) == 8
assert all(v != compiled["bf16"][k] for k, v in compiled["fp32"].items())
trials = defaultdict(dict)
for r in read("intervention"):
    trials[r["variant"]][r["sha256"], r["index"], r["dp"]] = r["token"]
assert len(trials) == 8 and len(trials["native"]) == 192
assert trials["native"] == trials["copy"]
assert trials["fused"] == trials["again"]
for mode, run in [("native", "native"), ("fused", "bf16")]:
    prior = {
        (ids["256-1", seed], item, row["dp"]): row["first_token"]
        for (seed, item), row in answers[run, "256-1"].items()
    }
    assert trials[mode] == prior
    print(mode, "cross-launch matches", len(prior))
for mode, values in trials.items():
    assert values.keys() == trials["native"].keys()
    print(
        mode,
        {
            k: sum(values[i] == trials[k][i] for i in values)
            for k in ("native", "fused")
        },
    )
audit = read("audit")
assert all(int(r["valid"]) == int(r["n"]) for r in audit)
for rank in range(8):
    for layer in range(40):
        assert sum(
            int(r["n"])
            for r in audit
            if int(r["rank"]) == rank and int(r["layer"]) == layer
        ) == 2 * 256
print(
    "Audit",
    {
        k: sum(int(r[k]) for r in audit)
        for k in ("valid", "equal", "sets", "small", "large")
    },
)
