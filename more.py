import hashlib, csv, json, statistics, itertools
from pathlib import Path

p = Path("public")
data = {}
rows = []
for name in ["ref2", "stack2"]:
    data[name] = {}
    original = list(
        map(json.loads, Path(name, "256-128.jsonl").read_text().splitlines())
    )
    extra = list(map(json.loads, Path(name, "extra.jsonl").read_text().splitlines()))
    assert len(original) == 12 and len(extra) == 24
    raw = Path(name, "extra.log").read_text()
    assert len(raw.splitlines()) == 26 and all(
        line.startswith("256/128 ") for line in raw.splitlines()
    )
    (p / f"{name}-extra.log").write_text(raw)
    for item in original + extra:
        assert len(item["rows"]) == 16
        for r in item["rows"]:
            m = r["meta_info"]
            assert (
                m["cached_tokens"],
                m["num_retractions"],
                m["completion_tokens"],
                m["prompt_tokens"],
            ) == (0, 0, 128, 256)
        key = item["seed"]
        data[name][key] = item
        meta = [r["meta_info"] for r in item["rows"]]
        rows.append(
            [
                name,
                key,
                item["input_sha256"],
                item["seconds"],
                2048 / item["seconds"],
                1000 * statistics.mean(m["e2e_latency"] for m in meta),
                1000
                * statistics.mean(
                    m["prefill_finished_time"] - m["forward_entry_time"] for m in meta
                ),
                1000
                * statistics.mean(
                    m["response_sent_to_client_ts"] - m["prefill_finished_time"]
                    for m in meta
                ),
            ]
        )
with open(p / "extended.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "run",
            "seed",
            "batch_sha256",
            "seconds",
            "output_tok_s",
            "mean_e2e_ms",
            "forward_entry_to_prefill_end_ms",
            "prefill_end_to_send_ms",
        ]
    )
    w.writerows(rows)
a, b = data.values()
assert set(a) == set(b) and all(a[k]["input_sha256"] == b[k]["input_sha256"] for k in a)
r = []
for keys in [list(a)[i : i + 12] for i in [0, 12, 24]] + [list(a)]:
    x, y = [2048 * len(keys) / sum(t[k]["seconds"] for k in keys) for t in [a, b]]
    wins = sum(a[k]["seconds"] > b[k]["seconds"] for k in keys)
    label = f"{min(keys)}–{max(keys)}" if len(keys) == 12 else "三组汇总"
    r.append(
        f"| {label} | {16 * len(keys)} | {x:.2f} | {y:.2f} | {100 * (y / x - 1):+.2f}% | {wins}/{len(keys)} |"
    )
print(*r, sep="\n")
Path("extended.md").write_text(
    """### 1202 和最新组合的 256/128 补测

第一组和上表是同一份数据。第二、三组在各自的 profiling 结束后继续用同一服务跑，每组先预热一批，另换 12 批输入。三组汇总用所有输出 token 除以总时间。两版各启动一次，能观察输入变化和批次波动，不能估计跨重启方差。

| 输入种子 | 每版请求数 | 1202 输出 tok/s | 组合版输出 tok/s | 组合版相对变化 | 组合版更快的批次 |
|---|---:|---:|---:|---:|---:|
"""
    + "\n".join(r)
    + """

[36 批计时与输入摘要](RAW/extended.csv) · [1202 原始输出](RAW/ref2-extra.log) · [组合版原始输出](RAW/stack2-extra.log)

在下文终端二完成采集后，留在同一目录，继续运行 `python3 -u ../../extra_decode.py "$PWD" 2>&1 | tee extra.log`，仅用于这两版。"""
)
