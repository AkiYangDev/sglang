#!/usr/bin/env python3
"""Verify one native Prefill result directory using its per-rank records."""

import argparse
import json
import math
import re
from pathlib import Path

PREFILL_BATCH = re.compile(
    r"DP(\d+) TP\d+ EP\d+ PID\d+\] Prefill batch, #new-seq: (\d+), "
    r"#new-token: (\d+), #cached-token: (\d+)"
)
AFFINITY = re.compile(r"steady-prefill: NPU (\d+) PID \d+ CPUs (\[[^\]]+\])")
RANKS, REQUESTS_PER_RANK = 8, 128
CACHED_TOKENS, NEW_TOKENS = 126976, 4096
WARMUP_STEPS, MEASURED_STEPS = 5, 10
CHUNKS = (2048, 4096, 8192, 16384, 32768)


def check_point(point: Path) -> tuple[int, float, float]:
    if (point / "exit").read_text().strip() != "0":
        raise ValueError("The benchmark did not exit successfully")
    result = json.loads((point / "result.jsonl").read_text(encoding="utf-8"))
    chunk = int(point.name)
    if chunk not in CHUNKS:
        raise ValueError(f"Expected a chunk directory named one of {CHUNKS}")
    expected = {
        "mode": "prefill",
        "context_length": CACHED_TOKENS + NEW_TOKENS,
        "cached_tokens": CACHED_TOKENS,
        "non_cached_tokens": NEW_TOKENS,
        "prefill_batch_size": chunk,
        "attn_dp_size": RANKS,
        "ep_size": RANKS,
        "cp": 1,
        "num_extra_experts": 32,
        "force_load_balance": True,
        "enable_eplb": False,
        "profile": False,
        "nextn": 0,
        "requests_per_dp": REQUESTS_PER_RANK,
        "total_requests": RANKS * REQUESTS_PER_RANK,
        "prefill_warmup_steps": WARMUP_STEPS,
        "prefill_steps_per_rank": [MEASURED_STEPS] * RANKS,
        "prefill_tokens_per_rank": [chunk * MEASURED_STEPS] * RANKS,
    }
    for name, value in expected.items():
        if result[name] != value:
            raise ValueError(f"{name}: expected {value}, got {result[name]}")

    log = (point / "terminal.log").read_text(encoding="utf-8", errors="replace")
    cached_requests = [0] * RANKS
    for row in PREFILL_BATCH.findall(log):
        rank, count, new, cached = map(int, row)
        if (
            rank < RANKS
            and cached == CACHED_TOKENS * count
            and new == min(chunk, NEW_TOKENS * count)
        ):
            cached_requests[rank] += count
    if cached_requests != [REQUESTS_PER_RANK] * RANKS:
        raise ValueError(f"Unexpected cached-prefix admissions per rank: {cached_requests}")

    # CPU IDs are specific to the target machine. Verify that the worker
    # reported eight distinct 12-CPU groups, regardless of the machine's numbering.
    masks = {int(npu): set(json.loads(cpus)) for npu, cpus in AFFINITY.findall(log)}
    all_cpus = set().union(*masks.values())
    if (
        len(masks) != RANKS
        or any(len(cpus) != 12 for cpus in masks.values())
        or len(all_cpus) != RANKS * 12
    ):
        raise ValueError("Expected eight non-overlapping worker masks of 12 CPUs")

    durations = []
    for rank in range(RANKS):
        raw = json.loads((point / "raw" / f"rank-{rank}.json").read_text(encoding="utf-8"))
        if len(raw["ttft_pairs"]) != REQUESTS_PER_RANK:
            raise ValueError(f"Rank {rank}: unexpected number of completed requests")
        full = [row[2] for row in raw["samples"] if row[3] == chunk]
        start = WARMUP_STEPS - 1
        completed = full[start : start + MEASURED_STEPS + 1]
        if len(completed) != MEASURED_STEPS + 1 or any(
            not math.isfinite(ts) for ts in completed
        ) or any(a >= b for a, b in zip(completed, completed[1:])):
            raise ValueError(f"Rank {rank}: invalid full-step completion timestamps")
        duration = completed[-1] - completed[0]
        if not math.isclose(duration, result["prefill_seconds_per_rank"][rank]):
            raise ValueError(f"Rank {rank}: raw timer differs from the native summary")
        durations.append(duration)

    elapsed = max(durations)
    throughput = chunk * MEASURED_STEPS / elapsed
    step_ms = elapsed * 1000 / MEASURED_STEPS
    if not math.isclose(throughput, result["prefill_tokens_per_s_per_device"]) or not math.isclose(
        step_ms, result["prefill_avg_step_ms"]
    ):
        raise ValueError("The summary does not match the slowest-rank completion window")
    return chunk, throughput, step_ms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    args = parser.parse_args()
    try:
        chunk, throughput, step_ms = check_point(args.point)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        raise SystemExit(f"Result verification failed: {exc}") from None
    print(f"{chunk}: 8 ranks, 1,024 cached-prefix requests, {throughput:,.2f} tokens/s/NPU, {step_ms:,.2f} ms/step")
