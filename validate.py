import json
import random
from pathlib import Path

from cost import SIZES, estimate


def inputs():
    yield from SIZES
    for w in range(728, 841):
        yield w, 420
    for n in range(1290, 1350):
        yield n, n
    for w, h in [(1, 1), (1, 16384), (16384, 1), (16384, 16384), (1, 1200), (1200, 1)]:
        yield w, h
    rng = random.Random(1214)
    for _ in range(600):
        yield rng.randint(1, 16384), rng.randint(1, 16384)


def check(w, h):
    r = estimate(w, h)
    a = estimate(2 * w, h)
    b = estimate(w, h * 2)
    return [
        w,
        h,
        *r["grid"],
        *r["cells"],
        r["positions"],
        r["total"],
        a["positions"],
        a["total"],
        b["positions"],
        b["total"],
    ]


cases = [check(w, h) for w, h in sorted(set(inputs()))]
print(len(cases))
Path("validation.json").write_text(json.dumps(cases))
