"""DeepInfer-style 128K/4K steady-state prefill on one SGLang Ascend P8 node."""

import argparse
import datetime as dt
import itertools
import json
import random
import re
import secrets
import statistics
import time
import urllib.error
import urllib.request
from concurrent import futures
from pathlib import Path

DP, CONTEXT, SUFFIX = 8, 131072, 4096
PREFIX = CONTEXT - SUFFIX
WINDOW, WARM = 10, 5
RANKS = range(DP)
PREFILL = re.compile(
    r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) [^\]]*?\bDP(\d+)\b[^\]]*\]"
    r" Prefill batch \[(\d+)\], #new-seq: \d+, #new-token: (\d+),"
    r" [^\r\n]*?#queue-req: (\d+)(?:,|$)"
)
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(url, data=None, timeout=900):
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with HTTP.open(req, timeout=timeout) as res:
        return json.load(res)


def prefix_bytes(rank, seed):
    # A shared, page-aligned private prefix per DP rank. Encode once for all requests.
    rng = random.Random(seed + rank)
    ids = rng.choices(range(1000, 50000), k=PREFIX)
    return (json.dumps(ids, separators=(",", ":"))[:-1] + ",").encode()


def payload(prefix, rank, index, seed, run_id):
    # The prime's last partial page is private; its last complete page ends at PREFIX.
    if index < 0:
        tail = [50000]
    else:
        rng = random.Random((seed + 1) * 100000 + rank * 1000 + index)
        tail = [50001 + index] + rng.choices(range(1000, 50000), k=SUFFIX - 1)
    fields = {
        "rid": f"{run_id}-{rank}-{index}",
        "routed_dp_rank": rank,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0, "ignore_eos": True},
    }
    head = json.dumps(fields)[:-1].encode() + b',"input_ids":'
    return head + prefix + json.dumps(tail, separators=(",", ":")).encode()[1:] + b"}"


def check_reply(meta, rank, index):
    finish = meta.get("finish_reason") or {}
    if finish.get("type") not in ("length", "stop"):
        raise RuntimeError(f"Unsuccessful request: {meta.get('id')} {finish}")
    expected = PREFIX + 1 if index < 0 else CONTEXT
    if meta.get("prompt_tokens") != expected or meta.get("dp_rank") != rank:
        raise ValueError(
            f"Rank/length mismatch: {meta.get('dp_rank')}, {meta.get('prompt_tokens')}"
        )
    if meta.get("completion_tokens") != 1 or meta.get("spec_verify_ct", 0) != 0:
        raise ValueError(
            f"Expected first token only and zero verify steps: rank {rank}, request {index}"
        )
    if index >= 0 and meta.get("cached_tokens") != PREFIX:
        raise ValueError(
            f"rank {rank} request {index}: cached={meta.get('cached_tokens')}, expected {PREFIX}"
        )


def workload(a, plan, logfile, out):
    # Keep a backlog on every rank and keep client timing distinct from scheduler timing.
    seed = 20261202
    run_id = secrets.token_hex(6)
    prefixes = [prefix_bytes(rank, seed) for rank in RANKS]
    url = f"http://127.0.0.1:{a.port}/generate"

    def send(rank, index):
        data = payload(prefixes[rank], rank, index, seed, run_id)
        start = time.perf_counter()
        try:
            reply = call(url, data)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"rank {rank} request {index}: HTTP {exc.code}, {exc.read(500)!r}"
            ) from exc
        elapsed = time.perf_counter() - start
        meta = reply["meta_info"]
        check_reply(meta, rank, index)
        return {
            "rank": rank,
            "index": index,
            "cached": meta["cached_tokens"],
            "elapsed_s": elapsed,
        }

    with futures.ThreadPoolExecutor(max_workers=DP * a.in_flight_per_rank) as pool:
        for task in [pool.submit(send, r, -1) for r in RANKS]:
            task.result()
        print("PRIMED", flush=True)
        probes = [pool.submit(send, r, plan["requests_per_rank"]) for r in RANKS]
        write_json(out / "cache_probes.json", [probe.result() for probe in probes])
        print("PROBED", flush=True)
        offset = logfile.stat().st_size
        start = time.perf_counter()
        tasks = [
            pool.submit(send, r, i)
            for i in range(plan["requests_per_rank"])
            for r in RANKS
        ]
        rows = []
        with (out / "requests.jsonl").open("x") as stream:
            try:
                for task in futures.as_completed(tasks):
                    row = task.result()
                    rows.append(row)
                    print(json.dumps(row), file=stream)
            finally:
                for task in tasks:
                    task.cancel()
        wall = time.perf_counter() - start
    with logfile.open("rb") as log:
        log.seek(offset)
        window = measure_window(
            log.read().decode(errors="replace").splitlines(), a.chunk
        )
    return dict(
        **window,
        requests=len(rows),
        failures=0,
        cached_per_request=PREFIX,
        client_wall_s=wall,
        client_e2e_mean_ms=statistics.mean(r["elapsed_s"] for r in rows) * 1000,
        client_new_tok_s_per_card=len(rows) * SUFFIX / (DP * wall),
        verify_steps=0,
        actual_draft_acceptance=None,
        actual_accept_length=None,
    )


def measure_window(lines, chunk):
    # DeepInfer publishes DP0. Count new tokens between 11 consecutive completed
    # full chunks, after skipping 5 warmup steps. The overlap scheduler can
    # report the last batch while draining with a short interval, even when
    # that batch is full. Require queued work at both ends of every interval.
    by_rank = {rank: [] for rank in RANKS}
    for line in lines:
        if "Decode batch" in line:
            raise ValueError("Decode batch in pure-P measurement")
        m = PREFILL.search(line)
        if m:
            by_rank[int(m[2])].append(
                (int(m[3]), dt.datetime.fromisoformat(m[1]), int(m[4]), int(m[5]))
            )
    records = by_rank[0]
    valid = []
    for i in range(WARM, len(records) - WINDOW):
        sample = records[i : i + WINDOW + 1]
        if all(row[2] == chunk and row[3] > 0 for row in sample) and all(
            b[0] == a[0] + 1 and b[1] > a[1] for a, b in itertools.pairwise(sample)
        ):
            valid = sample
    if not valid:
        raise ValueError(
            f"No 10 consecutive full steady DP0 intervals with queued work after warmup; "
            f"{len(records)} DP0 batches, observed new-token counts {sorted({r[2] for r in records})}"
        )
    seconds = (valid[-1][1] - valid[0][1]).total_seconds()
    tokens = sum(row[2] for row in valid[1:])
    first, last = valid[0][0], valid[-1][0]
    same_steps = {
        rank: [row for row in rows if first < row[0] <= last]
        for rank, rows in by_rank.items()
    }
    # Only publish the eight-card average if all ranks expose every matching forward.
    complete = all(
        [row[0] for row in rows] == list(range(first + 1, last + 1))
        for rows in same_steps.values()
    )
    all_tokens = sum(row[2] for rows in same_steps.values() for row in rows)
    return {
        "rank": 0,
        "first_forward": valid[0][0],
        "last_forward": valid[-1][0],
        "prefill_window_steps": WINDOW,
        "prefill_window_tokens": tokens,
        "prefill_window_seconds": seconds,
        "prefill_step_ms": seconds * 1000 / WINDOW,
        "prefill_tokens_per_s_per_gpu": tokens / seconds,
        "eight_rank_mean_tokens_per_s_per_card": all_tokens / (DP * seconds)
        if complete
        else None,
        "rank_window_tokens": {
            r: sum(row[2] for row in rows) for r, rows in same_steps.items()
        },
    }


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunk",
        type=int,
        required=True,
        choices=[4096, 8192, 16384, 32768],
        help="New tokens per rank per prefill step after DP adjustment",
    )
    parser.add_argument(
        "--in-flight-per-rank",
        type=int,
        default=48,
        help="Client worker budget per DP rank (48 or 112 in the 32K comparisons)",
    )
    parser.add_argument("--port", type=int, default=30178)
    parser.add_argument(
        "--log",
        type=Path,
        required=True,
        help="Active SGLang server log with ms timestamps",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if not args.log.is_file():
        parser.error("The server log must exist before starting the run.")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = {"requests_per_rank": max(48, 26 * (args.chunk // SUFFIX))}
    print("START", args, plan, flush=True)
    result = workload(args, plan, args.log, args.out)
    write_json(args.out / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
