"""Offline analysis of the four-device DS1214 mixed workload in issue 51."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ORDERS = ("cycle", "shuffle")
ROUTES = ("auto", "fixed")
LENGTHS = (128, 512, 1024, 128, 512, 128, 512)


def read_records(name):
    with ZipFile(Path(__file__).with_name("observations.zip")) as data:
        return [json.loads(line) for line in data.read(name).splitlines()]


def check_rows(rows):
    assert all(r["ok"] and r["finish"] == "length" for r in rows)
    assert all(r["cached"] == 0 and r["output"] == r["target"] for r in rows)


def read_replay():
    warmup, *runs = read_records("mixed.jsonl")
    assert warmup["trial"] == 0 and len(warmup["rows"]) == 48
    windows = {(w["trial"], w["mode"]): w for w in runs}
    assert len(windows) == len(runs) == 8
    for trial in (1, 2):
        reference = None
        for order in ORDERS:
            sequences = []
            for route in ROUTES:
                rows = windows[trial, f"{order}-{route}"]["rows"]
                check_rows(rows)
                assert [r["position"] for r in rows] == list(range(84))
                sequences.append([r["serial"] for r in rows])
                inputs = {
                    r["serial"]: (r["digest"], r["prompt"], r["output"])
                    for r in rows
                }
                assert len(inputs) == 84
                if reference is None:
                    reference = inputs
                assert inputs == reference
                for r in rows:
                    expected = r["client"] % 4 if route == "fixed" else None
                    assert r["rank"] == expected
            assert sequences[0] == sequences[1]
    return windows


def collect(windows, mode):
    return [r for trial in (1, 2) for r in windows[trial, mode]["rows"]]


def p95(rows):
    times = [r["ttft_ms"] for r in rows]
    return statistics.quantiles(times, n=20, method="inclusive")[-1]


def late(rows):
    return sum(r["ttft_ms"] > 5000 for r in rows)


def overview(windows):
    steady = sorted(read_records("steady.jsonl"), key=lambda r: r["serial"])
    check_rows(steady)
    assert [r["serial"] for r in steady] == list(range(5000, 7890))
    print("steady:", len(steady), "over 5s:", late(steady))
    print("slot  output  count  over_5s")
    for k, length in enumerate(LENGTHS):
        group = steady[k::len(LENGTHS)]
        assert all(r["output"] == length for r in group)
        print(f"{k + 1:4} {length:7} {len(group):6} {late(group):8}")
    print("mode              n   p95_ms  over_5s   tok/s")
    for order in ORDERS:
        for route in ROUTES:
            mode = f"{order}-{route}"
            rows = collect(windows, mode)
            seconds = sum(windows[i, mode]["seconds"] for i in (1, 2))
            rate = sum(r["output"] for r in rows) / seconds
            print(f"{mode:14} {len(rows):4} {p95(rows):8.2f} {late(rows):8} {rate:7.2f}")


def compare(windows, order):
    auto, fixed = (collect(windows, f"{order}-{route}") for route in ROUTES)
    print("output   n  earlier_first  earlier_end  auto_end_ms  fixed_end_ms")
    for length in (128, 512, 1024, None):
        pairs = [(x, y) for x, y in zip(auto, fixed)
                 if length is None or x["output"] == length]
        first = sum(y["ttft_ms"] < x["ttft_ms"] for x, y in pairs)
        end = sum(y["e2e_ms"] < x["e2e_ms"] for x, y in pairs)
        medians = [statistics.median(pair[k]["e2e_ms"] for pair in pairs)
                   for k in (0, 1)]
        print(f"{length or 'all':>6} {len(pairs):3} {first:14} {end:12}"
              f" {medians[0]:12.2f} {medians[1]:13.2f}")


def joint(windows, order):
    """Compare the first chunk and completion on the same requests."""
    pairs = list(zip(*(collect(windows, f"{order}-{route}") for route in ROUTES)))
    print("output  both  first_only  end_only  neither")
    for length in (128, 512, 1024, None):
        counts = Counter()
        for x, y in pairs:
            if length is not None and x["output"] != length:
                continue
            earlier = y["ttft_ms"] < x["ttft_ms"]
            shorter = y["e2e_ms"] < x["e2e_ms"]
            counts[earlier, shorter] += 1
        print(f"{length or 'all':>6} {counts[True, True]:5} {counts[True, False]:11}"
              f" {counts[False, True]:9} {counts[False, False]:8}")


def inspect(windows, serial):
    print("mode           pos  prompt  output  first_ms   end_ms")
    found = 0
    for order in ORDERS:
        for route in ROUTES:
            mode = f"{order}-{route}"
            for r in collect(windows, mode):
                if r["serial"] == serial:
                    found += 1
                    print(f"{mode:14} {r['position']:3} {r['prompt']:7} {r['output']:7}"
                          f" {r['ttft_ms']:9.2f} {r['e2e_ms']:8.2f}")
    if not found:
        raise SystemExit("Serial must be in the replay range 14084..14251")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--order", choices=ORDERS)
    options.add_argument("--serial", type=int)
    options.add_argument("--joint", choices=ORDERS)
    args = parser.parse_args()
    replay = read_replay()
    if args.serial is not None:
        inspect(replay, args.serial)
    elif args.joint:
        joint(replay, args.joint)
    elif args.order:
        compare(replay, args.order)
    else:
        overview(replay)
