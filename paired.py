import json
import math
import sys


def read(name):
    with open(name + ".gsm.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    data = {row["i"]: row for row in rows}
    assert len(rows) == 1000 and set(data) == set(range(1000))
    for r in rows:
        assert r["ok"] == (r["ans"] == r["ref"])
    print(
        name,
        "correct",
        sum(r["ok"] for r in rows),
        "hit_limit",
        sum(r["n"] == 512 for r in rows),
        "empty_number",
        sum(r["ans"] is None for r in rows),
    )
    return data


a = read("base93")
for name in sys.argv[1:]:
    b = read(name)
    assert all(a[i]["ref"] == b[i]["ref"] for i in a)
    diff = [int(b[i]["ok"]) - int(a[i]["ok"]) for i in a]
    d = sum(diff) / len(a)
    se = math.sqrt(
        (sum(t * t for t in diff) - len(a) * d * d) / (len(a) * (len(a) - 1))
    )
    print(
        "gained",
        diff.count(1),
        "lost",
        diff.count(-1),
        "paired diff (pp) %.2f, approximate 95%% CI [%.2f, %.2f]"
        % (100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se)),
    )
    print(
        "same numeric output",
        sum(a[i]["ans"] == b[i]["ans"] for i in a),
        "same text",
        sum(a[i]["text"] == b[i]["text"] for i in a),
    )
