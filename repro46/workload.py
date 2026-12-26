"""Recreate #49424 workload shapes on an isolated, already running server."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import httpx

from prometheus_client.parser import text_string_to_metric_families

COUNTERS = (
    "mixed_verify_steps",
    "mixed_decode_graph_steps",
)


async def read_metrics(client, out, label):
    response = await client.get("/metrics")
    response.raise_for_status()
    (out / f"metrics-{label}.txt").write_text(response.text, encoding="utf-8")
    names = {f"sglang:{key}_total" for key in COUNTERS}
    samples = {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name in names
    }
    if not samples and __import__("os").getenv("BASE46") == "1": return samples
    for key in COUNTERS:
        if not any(name == f"sglang:{key}_total" for name, _ in samples):
            raise RuntimeError(
                f"Missing {key} from /metrics. Check --enable-metrics and the server revision."
            )
    return samples


def metric_deltas(before, after):
    if before.keys() != after.keys():
        raise RuntimeError("The set of mixed metric series changed during the run")
    if not before and not after: return {}
    totals = dict.fromkeys(COUNTERS, 0)
    for (name, labels), value in after.items():
        start = before[name, labels]
        if (
            not 0 <= start <= value
            or not float(start).is_integer()
            or not float(value).is_integer()
        ):
            raise RuntimeError(f"Counter reset or invalid sample: {name} {labels}")
        totals[name.removeprefix("sglang:").removesuffix("_total")] += int(
            value - start
        )
    return totals


def check_target(totals, expect_mixed, expect_target):
    if expect_mixed:
        assert totals["mixed_verify_steps"] > 0
        assert 0 < totals["mixed_decode_graph_steps"] <= totals["mixed_verify_steps"]
    else:
        assert not totals or not totals["mixed_verify_steps"]



def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def make_case(case):
    cold = case == "cold128"
    n = 2080 if cold else int(case) * 1024
    cached = 2048 if cold else n * 7 // 8
    rng = random.Random(49424)

    def ids(length):
        return rng.choices(range(1000, 50000), k=length)

    def req(rank, prompt, count):
        return dict(
            routed_dp_rank=rank,
            input_ids=prompt,
            sampling_params=dict(
                temperature=0, sampling_seed=1, max_new_tokens=count, ignore_eos=True
            ),
            stream=True,
        )

    prefixes = [ids(cached) for _ in range(8)]
    # A priming request extends past the desired prefix, ensuring the last
    # complete cache page is eligible even on a last-token cache miss.
    prime = [req(rank, prefix + [101], 1) for rank, prefix in enumerate(prefixes)]
    short = [
        req(
            i % 8,
            prefixes[i % 8] + [200 + i] + ids(n - cached - 1),
            256 if cold else 1000,
        )
        for i in range(32)
    ]
    long_req = req(0, [99] + ids(131072 - 1), 128) if cold else None
    return prime, short, long_req, cached


def percentile(v, p):
    return sorted(v)[math.ceil(p * len(v)) - 1]


def summarize(rows):
    start = min(r["start"] for r in rows)
    end = max(r["end"] for r in rows)
    gaps, itls = [], []
    for row in rows:
        for (t0, n0), (t1, n1) in zip(row["events"], row["events"][1:]):
            gaps.append(t1 - t0)
            itls.extend([(t1 - t0) / (n1 - n0)] * (n1 - n0))
    totals = {}
    for key in [
        "spec_verify_ct",
        "spec_num_correct_drafts",
        "spec_num_proposed_drafts",
    ]:
        values = [r["meta"].get(key) for r in rows]
        totals[key] = sum(values) if all(v is not None for v in values) else None
    proposed, verified = totals["spec_num_proposed_drafts"], totals["spec_verify_ct"]
    output = sum(r["count"] for r in rows)
    return dict(
        requests=len(rows),
        output_tokens=output,
        seconds=end - start,
        tokens_s=output / (end - start),
        ttft_ms=1000 * statistics.mean(r["events"][0][0] - r["start"] for r in rows),
        tpot_ms=1000
        * statistics.mean(
            (r["end"] - r["events"][0][0]) / (r["count"] - 1) for r in rows
        ),
        e2e_ms=1000 * statistics.mean(r["end"] - r["start"] for r in rows),
        itl_p99_ms=1000 * percentile(itls, 0.99) if itls else None,
        max_sse_gap_s=max(gaps, default=None),
        al=output / verified if verified else None,
        strict_ar=(
            totals["spec_num_correct_drafts"] / proposed
            if proposed and totals["spec_num_correct_drafts"] is not None
            else None
        ),
        **totals,
    )


async def run_stream(client, req, name, cached, progress, zero):
    count = req["sampling_params"]["max_new_tokens"]
    events, last, done = [], None, False
    output = []
    start = time.perf_counter() - zero
    async with client.stream("POST", "/generate", json=req) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            last = json.loads(payload)
            if "error" in last or "meta_info" not in last:
                raise RuntimeError(f"{name}: {str(last)[:256]}")
            n = last["meta_info"]["completion_tokens"]
            ids = last.get("output_ids")
            if not isinstance(ids, list) or n < len(output) or n > count:
                raise RuntimeError(f"{name}: invalid progress or missing token IDs")
            if len(ids) == n:
                if ids[: len(output)] != output:
                    raise RuntimeError(f"{name}: inconsistent cumulative output")
                output = ids
            elif len(output) + len(ids) == n:
                output.extend(ids)
            else:
                raise RuntimeError(
                    f"{name}: token ID count differs from completion_tokens"
                )
            if n > (events[-1][1] if events else 0):
                events.append([time.perf_counter() - zero, n])
                if progress:
                    progress(name, n)
    end = time.perf_counter() - zero
    if not done or not events or events[-1][1] != count:
        raise RuntimeError(f"{name}: incomplete SSE stream")
    meta = last["meta_info"]
    if "dp_rank" in meta and meta["dp_rank"] != req["routed_dp_rank"]:
        raise RuntimeError(f"{name}: unexpected DP rank {meta['dp_rank']}")
    if (
        meta["prompt_tokens"] != len(req["input_ids"])
        or meta["completion_tokens"] != count
        or (meta.get("finish_reason") or {}).get("type") != "length"
        or (cached is not None and meta.get("cached_tokens") != cached)
    ):
        raise RuntimeError(f"{name}: unexpected lengths, cache or abort {meta}")
    return dict(
        name=name,
        start=start,
        end=end,
        count=count,
        events=events,
        meta=meta,
        output=output,
        dp=req["routed_dp_rank"],
    )


async def execute(client, case_data, folder, target, warmup=False):
    prime, base, long_req, cached = case_data
    (await client.get("/flush_cache?timeout=30")).raise_for_status()
    await asyncio.gather(
        *(
            run_stream(client, req, f"prime-{i}", 0, None, 0)
            for i, req in enumerate(prime)
        )
    )
    if not warmup:
        before = await read_metrics(client, folder, "before")
    trigger = asyncio.Event()
    counts = {}

    def progress(name, n):
        counts[name] = n
        if len(counts) == 32 and max(counts.values()) >= 128:
            trigger.set()

    print(folder,"start",time.time(),flush=True)
    zero = time.perf_counter()

    async def inject():
        await asyncio.wait_for(trigger.wait(), timeout=300)
        if min(counts.values()) <= 0 or max(counts.values()) >= 256:
            raise RuntimeError("No running population at injection")
        return await run_stream(client, long_req, "long", 0, None, zero)

    async with asyncio.TaskGroup() as tasks:
        short_tasks = [
            tasks.create_task(run_stream(client, req, str(i), cached, progress, zero))
            for i, req in enumerate(base)
        ]
        long_task = tasks.create_task(inject()) if long_req and not warmup else None
    if warmup:
        return
    print(folder,"end",time.time(),flush=True)
    after = await read_metrics(client, folder, "after")
    rows = [task.result() for task in short_tasks]
    summary = {"short": summarize(rows)}
    if long_task:
        long_row = long_task.result()
        start, stop = long_row["start"], long_row["events"][0][0]
        summary["long_ttft_s"] = stop - start
        summary["completed_during_long_prefill"] = sum(
            start <= r["end"] <= stop for r in rows
        )
        rows.append(long_row)
    dump(folder / "requests.json", rows)
    summary["reported_dp_ranks"] = sum("dp_rank" in r["meta"] for r in rows)
    totals = metric_deltas(before, after)
    dump(folder / "counters.json",totals)
    check_target(
        totals, target != "off", target if target in ("shared", "split") else None
    )
    whole = summarize(rows)
    if not whole["spec_verify_ct"] or whole["strict_ar"] is None:
        raise RuntimeError("Missing speculative verification counters")
    fingerprints = {
        r["name"]: hashlib.sha256(json.dumps(r["output"]).encode()).hexdigest()
        for r in rows
    }
    summary.update(whole=whole, counters=totals, failures=0, outputs=fingerprints)
    dump(folder / "round.json", summary)
    return summary


async def run(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    if args.rounds <= 0:
        raise ValueError("Expected positive rounds")
    data = make_case(args.case)
    raw = json.dumps(data, separators=(",", ":")).encode()
    (root / "payloads.json").write_bytes(raw)
    async with httpx.AsyncClient(
        base_url=args.url, timeout=900, trust_env=False
    ) as client:
        response = await client.get("/server_info")
        response.raise_for_status()
        info = response.json()
        config = {
            key: info.get(key)
            for key in (
                "version",
                "device",
                "quantization",
                "attention_backend",
                "model_path",
                "speculative_draft_model_path",
                "speculative_algorithm",
                "speculative_num_draft_tokens",
                "speculative_dspark_block_size",
                "tp_size",
                "ep_size",
                "attn_dp_size",
                "page_size",
                "moe_a2a_backend",
                "deepep_mode",
                "enable_dp_lm_head",
                "enable_mixed_chunk",
                "prefill_decode_interval",
                "chunked_prefill_size",
                "max_total_tokens",
                "cuda_graph_config",
                "mem_fraction_static",
                "max_running_requests",
                "context_length",
                "stream_interval",
                "disable_overlap_schedule",
                "disable_radix_cache",
                "max_prefill_tokens",
                "random_seed",
            )
        }
        dump(root / "config.json", config)
        expected = dict(
            device="npu",
            attention_backend="dsv4",
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=6,
            attn_dp_size=8,
            tp_size=8,
            ep_size=8,
            enable_dp_lm_head=True,
            moe_a2a_backend="deepep",
            deepep_mode="auto",
        )
        if (
            any(config[k] != v for k, v in expected.items())
            or not config["model_path"]
            or not config["speculative_draft_model_path"]
        ):
            raise ValueError(
                f"Expected DSV4 TP8 DP8 EP8 DeepEP auto DSPARK W6, got {config}"
            )
        graph = config["cuda_graph_config"] or {}
        if (
            graph.get("decode", {}).get("backend") != "full"
            or graph.get("prefill", {}).get("backend") != "disabled"
        ):
            raise ValueError(
                f"Expected full decode and disabled prefill graphs, got {graph}"
            )
        if args.target != "off" and not config["enable_mixed_chunk"]:
            raise ValueError("Mixed mode is not enabled")
        await execute(client, data, root, args.target, True)
        runs = []
        for i in range(args.rounds):
            folder = root / f"round-{i}"
            folder.mkdir()
            summary = await execute(client, data, folder, args.target)
            runs.append(summary)
            print(json.dumps(summary), flush=True)
        dump(
            root / "summary.json",
            dict(
                case=args.case,
                payload_sha256=hashlib.sha256(raw).hexdigest(),
                target=args.target,
                runs=runs,
                config=config,
            ),
        )



if __name__=="__main__":
    import os
    p=argparse.ArgumentParser(description="Use a dedicated server. This benchmark flushes its cache.")
    p.add_argument("--url", default="http://127.0.0.1:32480")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case",choices=["32","cold128"],required=True)
    p.add_argument("--target",choices=["off","split"],required=True)
    p.add_argument("--rounds",type=int,default=2)
    args=p.parse_args()
    os.environ["BASE46"]="1" if args.target=="off" else "0"
    asyncio.run(run(args))
