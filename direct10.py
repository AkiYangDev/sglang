#!/usr/bin/env python3
"""直连 P，仅检查 D 就绪状态。默认不清缓存。"""
import os, state10 as state_mc
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json
import math
import random
import secrets
import time
from urllib.request import Request, ProxyHandler, build_opener

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=31151)
p.add_argument("--rank", type=int, default=0)
p.add_argument("--p90", action="store_true", help="直连 Prefill 服务，128K/1，8 路并发")
p.add_argument("--seed", type=int)
p.add_argument("--flush-local", action="store_true",
               help="仅限独占的空闲 L3 测试实例。清掉整个实例的 L1/L2 后重放")
a = p.parse_args()
url = f"http://{os.environ['P_HOST']}:{a.port}"
http = build_opener(ProxyHandler({}))
NA = "NOT_OBSERVED"
seed = a.seed if a.seed is not None else secrets.randbits(48)
ids = random.Random(seed).choices(range(1000, 30000), k=32768)
print(f"seed={seed} p90={a.p90} flush_local={a.flush_local}", flush=True)

def counter():
    name = "sglang:backuped_tokens_total"
    with http.open(url + "/metrics", timeout=10) as r:
        values = []
        for line in r:
            fields = line.decode().strip().split()
            if not fields or fields[0].split("{")[0] != name:
                continue
            sample = line.decode().rsplit("}", 1)[-1].split()
            values.append(float(sample[0] if "{" in fields[0] else sample[1]))
    return sum(values) if values and all(map(math.isfinite, values)) else None

def generate(stage, ids=ids, target=a.rank, barrier=None):
    payload = {"input_ids": ids, "routed_dp_rank": target, "stream": True, "return_cached_tokens_details": True,
               "sampling_params": {"temperature": 0, "max_new_tokens": 1}}
    req = Request(url + "/generate", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    first, token, meta = None, None, {}
    if barrier:
        barrier.wait(timeout=60)
    start = time.perf_counter()
    with build_opener(ProxyHandler({})).open(req, timeout=300) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            meta.update(obj.get("meta_info") or {})
            out = obj.get("output_ids") or []
            if first is None and (out or meta.get("completion_tokens", 0) > 0):
                first = time.perf_counter()
            if token is None and out:
                token = out[0]
    end = time.perf_counter()
    if first is None or meta.get("completion_tokens") != 1 or meta.get("prompt_tokens") != len(ids):
        raise SystemExit(f"{stage} 请求未按 {len(ids)}/1 完成，请检查返回字段和服务日志")
    reason = meta.get("finish_reason")
    if isinstance(reason, dict) and reason.get("type") == "abort":
        raise SystemExit(f"{stage} 服务端中止了请求")
    rank = meta.get("dp_rank")
    if rank is not None and rank != target:
        raise SystemExit(f"实际 DP rank 为 {rank}，预期 {target}")
    details = meta.get("cached_tokens_details") or {}
    total = meta.get("cached_tokens")
    row = {k: details.get(k, NA) for k in ("device", "host", "storage", "storage_backend")}
    row.update(stage=stage, rank=rank if rank is not None else NA,
               cached_tokens=total if total is not None else NA,
               hit_pct=round(100 * total / len(ids), 2) if total is not None else NA,
               ttft_ms=1000 * (first - start), e2e_ms=1000 * (end - start),
               sent_rank=target, prompt=len(ids),
               output=meta["completion_tokens"], first_id=token if token is not None else NA)
    print(json.dumps(dict(row,t0=start,t1=end)), flush=True)
    return dict(row, t0=start, t1=end)

def flush_after_backup(before,expected):
    deadline = time.monotonic() + 60
    while True:
        now = counter()
        if now is None or now < before:
            raise SystemExit("写入计数缺失或重置，未清缓存")
        if now >= before+expected:
            print(f"backuped_tokens_total delta={now-before:g}")
            break
        if time.monotonic() >= deadline:
            raise SystemExit("60 秒内未观察到写入增量，未清缓存。检查备份日志或更换 seed")
        time.sleep(1)
    state_mc.flush()

def pure_p():
    with http.open(url + "/server_info", timeout=30) as r:
        info = json.load(r)
    expected = dict(disaggregation_mode="prefill", disaggregation_transfer_backend="mooncake",
                    enable_hierarchical_cache=True, hicache_storage_backend="mooncake",
                    tp_size=8, attn_dp_size=8, attn_cp_size=1, pp_size=1, page_size=128)
    for key, want in expected.items():
        if info.get(key) != want:
            raise SystemExit(f"核对 P 端 /server_info，{key}={info.get(key)}，预期 {want}")
    # 每个 rank 一条底稿。保留前 n 个 token，第 n+1 个必定不同。
    rng = random.Random(seed)
    base = [rng.choices(range(1000, 30000), k=131072) for _ in range(8)]
    def wave(label, prompts):
        gate = Barrier(8)
        with ThreadPoolExecutor(max_workers=8) as workers:
            jobs = [workers.submit(generate, label, seq, rank, gate)
                    for rank, seq in enumerate(prompts)]
            errors = [(i, str(job.exception())) for i, job in enumerate(jobs) if job.exception()]
            if errors:
                raise SystemExit(f"{label} 批失败 {len(errors)}/8，停止验收 {errors}")
            return [job.result() for job in jobs]

    before = counter() if a.flush_local else None
    if a.flush_local and before is None:
        raise SystemExit("未采到写入计数，不执行清理")
    expected_backup=8*131072
    warm = wave("prime", base)
    if any(x["cached_tokens"] != 0 for x in warm):
        raise SystemExit("预置请求已有命中或缺少计数，换新 seed 检查")
    rows, mismatches = [], 0
    for i, pages in enumerate((928,928,928,928,896)):
        n = pages * 128
        prompts = [prefix[:n] + [100 + i] + rng.choices(range(1000, 30000), k=131071-n)
                   for prefix in base]
        if a.flush_local:
            flush_after_backup(before,expected_backup)
            expected_backup=8*(131072-n)
            before = counter()
            if before is None:
                raise SystemExit("清理后写入计数不可用")
        if a.flush_local:
            print('before', state_mc.collect(),flush=True)
            state_mc.io()
        batch = wave(f"measure-{i+1}", prompts)
        if a.flush_local:
            print('after', state_mc.collect(),flush=True)
            state_mc.io()
        rows.extend(batch)
        mismatches += sum(r["cached_tokens"] != n for r in batch)
    def total(key):
        vals = [r[key] for r in rows]
        return sum(vals) if all(isinstance(x, int) for x in vals) else None
    if any(r["storage_backend"] not in (NA, None) and
           "mooncake" not in str(r["storage_backend"]).lower() for r in rows):
        raise SystemExit("运行时出现其他存储后端，停止验收")
    c = total("cached_tokens")
    times = sorted(x["ttft_ms"] for x in rows)
    avg = math.fsum(times) / len(times)
    layers = {k: total(k) for k in ("device", "host", "storage")}
    if any(x["rank"] == NA for x in rows):
        print("服务未逐条回传 dp_rank，仅能确认发送时指定的 rank")
    window = max(x["t1"] for x in rows) - min(x["t0"] for x in rows)
    ok = len(rows) == 40 and mismatches == 0 and avg < 7000
    print(json.dumps(dict(n=len(rows), failures=0, input_tokens=40*131072,
        cached_tokens=c, hit_pct=100*c/(40*131072) if c is not None else NA,
        layer_tokens={k:v if v is not None else NA for k,v in layers.items()},
        storage_input_pct=100*layers["storage"]/(40*131072) if layers["storage"] is not None else NA,
        ttft_avg_ms=avg, ttft_p95_ms=times[37], mismatches=mismatches,
        e2e_avg_ms=math.fsum(x["e2e_ms"] for x in rows)/40,
        output_tps=40/window if not a.flush_local else NA,
        input_tps=40*131072/window if not a.flush_local else NA,
        test="forced" if a.flush_local else "natural",
        target_met=ok and (not a.flush_local or (layers["storage"]==c and layers["host"]==layers["device"]==0)))))
    if a.flush_local:
        if not ok or layers["storage"]!=c or layers["host"]!=0 or layers["device"]!=0:
            raise SystemExit("未通过 L3 回读或时延校验")
        if not all(isinstance(x["storage"], int) and x["storage"] > 0 for x in rows):
            raise SystemExit("并非每条重放都有 L3 命中证据")
    elif not ok:
        raise SystemExit("命中数不符或平均 TTFT 未达标")

for endpoint in [url, 'http://'+os.environ['D_HOST']+':31152']:
    with http.open(endpoint+'/ready',timeout=12) as res:
        print('ready',res.status)
if a.p90:
    pure_p()
else:
    print('direct P short probe')
    generate('smoke',ids[:1024])


