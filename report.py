import statistics as s, random, ast, json
from pathlib import Path


def compare(pairs):
    a, b = zip(*pairs)
    d = [(y / x - 1) * 100 for x, y in pairs]
    r = random.Random(184)
    boot = sorted(s.median(r.choices(d, k=len(d))) for _ in range(5000))
    return f"{s.median(a):.4f} -> {s.median(b):.4f}  {s.median(d):+.2f}% [{boot[124]:+.2f},{boot[4874]:+.2f}] n={len(d)}"


for tag in ["p48a", "d48a"]:
    text = Path(tag + ".log").read_text()
    assert "DONE" in text
    note = "ht vs single"
    for l in text.splitlines():
        if l.startswith("DECODE_"):
            note = l.split()[0]
        if l.startswith("ALLOC"):
            print(tag, l)
        if l.startswith("PAIRS"):
            n, rows = l.split(" ", 2)[1:]
            pairs = ast.literal_eval(rows)
            if tag == "d48a":
                pairs = [(x / 8, y / 8) for x, y in pairs]
            print(tag, n, note, compare(pairs))
        if l.startswith("JIT ") and l.split()[2] == "0":
            print(l)
