"""Closed-loop client. Build all input bytes before starting each window."""

import base64, io, json, secrets, sys, time, statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from PIL import Image

url = "http://127.0.0.1:30361"
clock = time.perf_counter


def make(case, i, limit=32):
    count = {"text": 0, "one": 1, "three": 3, "large": 1}[case]
    size = (2400, 1700) if case == "large" else (640, 384)
    content = []
    for j in range(count):
        # Unique RGB in each request, stable dimensions. Rotate the dominant channel.
        c = [237, i % 181, i // 181]
        buf = io.BytesIO()
        Image.new("RGB", size, tuple(c[-j:] + c[:-j])).save(buf, "PNG")
        data = base64.b64encode(buf.getvalue()).decode()
        content.append(
            dict(type="image_url", image_url={"url": "data:image/png;base64," + data})
        )
    prompt = (
        "Describe the images and their colors in detail in at least 100 words."
        if count
        else "Explain primary colors in detail in at least 100 words."
    )
    content.append(dict(type="text", text=prompt))
    payload = dict(
        model="dsv41-1214",
        messages=[dict(role="user", content=content)],
        temperature=0,
        chat_template_kwargs={"thinking": False,"enable_thinking": False},
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=limit,
        ignore_eos=True,
        cache_salt=secrets.token_hex(16),
    )
    return Request(
        url + "/v1/chat/completions",
        json.dumps(payload).encode(),
        headers={"Content-Type": "application/json","X-data-parallel-rank":str(i % 4)},
    )


def send(req):
    t = clock()
    first = last = None
    finish = None
    u = {}
    done = False
    events = 0
    with urlopen(req, timeout=480) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            obj = json.loads(data)
            if obj.get("error"):
                raise RuntimeError(str(obj["error"])[:140])
            if obj.get("usage"):
                u = obj["usage"]
            for ch in obj.get("choices", []):
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                if ch.get("delta", {}).get("content"):
                    last = clock()
                    if first is None:
                        first = last
                    events += 1
    end = clock()
    assert done and finish and first and last, (done, finish)
    n = u["completion_tokens"]
    return dict(
        prompt=u["prompt_tokens"],
        output=n,
        cached=u["prompt_tokens_details"]["cached_tokens"],
        finish=finish,
        events=events,
        ttft_ms=(first - t) * 1000,
        tpot_ms=(last - first) * 1000 / (n - 1),
        e2e_ms=(end - t) * 1000,
    )


def admin(path, payload=None):
    payload = {}
    req = Request(
        url + "/" + path,
        json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=900) as r:
        print(path, r.status, r.read().decode()[:100], flush=True)


def profile(run, case):
    req = make(case, 2000 + int(run), 4)
    admin(
        "start_profile",
        dict(
            output_dir="/out/prof" + run,
            activities=["CPU", "GPU"],
            with_stack=False,
            record_shapes=True,
        ),
    )
    try:
        out = send(req)
        print(
            case,
            "prompt",
            out["prompt"],
            "output",
            out["output"],
            "cached",
            out["cached"],
            out["finish"],
            flush=True,
        )
    finally:
        admin("stop_profile")


def bench(run, configs):
    print("SSE, greedy, 32 output tokens   |   ms/request   |   output tokens/s")
    print(
        "case   C   ok/N   input  cached   TTFT50  TTFT95  TPOT50   E2E50   E2E95    tok/s",
        flush=True,
    )
    i = int(run) * 300
    with open("/out/bench" + run + ".jsonl", "x") as dst:
        for cfg in configs:
            case, c, n = cfg.split("/")
            c, n = int(c), int(n)
            reqs = [make(case, i + k) for k in range(c + n)]
            i += c + n
            with ThreadPoolExecutor(c) as pool:
                warm = list(pool.map(send, reqs[:c]))
                t = clock()
                rows = list(pool.map(send, reqs[c:]))
                dt = clock() - t
            result = dict(case=case, c=c, n=n, seconds=dt, warm=warm, rows=rows)
            print(json.dumps(result), file=dst, flush=True)
            good = sum(r["output"] == 32 and r["finish"] == "length" for r in rows)

            def p(field, index=49):
                return statistics.quantiles(
                    [r[field + "_ms"] for r in rows], n=100, method="inclusive"
                )[index]

            print(
                f"{case:6} {c:2} {good:2}/{n:<2} {rows[0]['prompt']:6} {sum(r['cached'] for r in rows):6} {p('ttft'):8.1f} {p('ttft', 94):7.1f} {p('tpot'):7.2f} {p('e2e'):8.1f} {p('e2e', 94):7.1f} {sum(r['output'] for r in rows) / dt:8.2f}",
                flush=True,
            )
            assert good == n


if __name__ == "__main__":
    if sys.argv[1] == "profile":
        profile(*sys.argv[2:])
    else:
        bench(sys.argv[1], sys.argv[2:])
