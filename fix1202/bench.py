"""SGLang /generate benchmark. Python 3.12, aiohttp. One independent HTTP stream per request."""
import asyncio, datetime, hashlib, json, random, statistics, sys, time
from pathlib import Path
import aiohttp

url = "http://127.0.0.1:30178"
clock = time.perf_counter
mean = statistics.fmean
length = 16384

def quantile(xs, p):
    xs = sorted(xs)
    k = p * (len(xs)-1)
    lo = int(k)
    return xs[lo] + (xs[min(lo+1,len(xs)-1)] - xs[lo])*(k-lo)

def summarize(rows):
    waves = {(r["wave"],r["seed"]):r["wall_s"] for r in rows}
    wall = sum(waves.values())
    metrics = {"n":len(rows), "seconds":wall, "input_tps":sum(x["input"] for x in rows)/wall,
               "output_tps":sum(x["output"] for x in rows)/wall}
    for key in ("ttft_ms","tpot_ms","e2e_ms"):
        xs = [r[key] for r in rows if r[key] is not None]
        if xs:
            metrics[key] = [mean(xs),quantile(xs,.5),quantile(xs,.95),quantile(xs,.99)]
    return metrics

async def request(session, body, out, idx):
    times = []
    tokens = []
    done = False
    t0 = clock()
    async with session.post(url+"/generate", data=body, headers={"Content-Type":"application/json"}) as rsp:
        if rsp.status != 200:
            raise RuntimeError(rsp.status,(await rsp.text())[:250])
        async for line in rsp.content:
            now = clock()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            obj = json.loads(data)
            meta = obj["meta_info"]
            count = meta["completion_tokens"]
            if count and (not times or count > times[-1][0]):
                times.append((count, (now-t0)*1000))
                tokens.extend(obj.get("output_ids",[])[-(count-len(tokens)):])
    end = clock()
    assert done and times and times[0][0]==1 and times[-1][0]==out, (done,times[:2],times[-1:])
    assert meta["prompt_tokens"]==length and meta["cached_tokens"]==0
    assert meta["completion_tokens"]==out and meta["finish_reason"]["type"]=="length", meta["finish_reason"]
    ttft = times[0][1]
    return dict(index=idx,input=length,output=out,cached=meta["cached_tokens"],http=rsp.status,
                finish="length",ttft_ms=ttft,e2e_ms=1000*(end-t0),
                tpot_ms=(times[-1][1]-ttft)/(out-1) if out>1 else None,
                events=len(times),last_ms=times[-1][1],output_ids=tokens,start=t0,end=end)

async def wave(session, tag, c, out, rep, seed, path):
    rng = random.Random(seed)
    bodies = [json.dumps(dict(input_ids=rng.choices(range(1000,20000),k=length),
              sampling_params=dict(temperature=0,max_new_tokens=out,ignore_eos=True),stream=True),
              separators=(",",":")).encode() for _ in range(c)]
    sha = hashlib.sha256(b"".join(bodies)).hexdigest()
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t = clock()
    batch = await asyncio.gather(*(request(session,b,out,i) for i,b in enumerate(bodies)),return_exceptions=True)
    wall = clock()-t
    errors = [r for r in batch if isinstance(r,BaseException)]
    if errors:
        print(f"FAILED c={c} out={out} errors={len(errors)} first={str(errors[0])[:300]}")
        raise errors[0]
    for r in batch:
        r.update(variant=tag,concurrency=c,wave=rep,seed=seed,utc=stamp,requests_sha256=sha,
                 wall_s=wall,launch_ms=1000*(r.pop("start")-t),finish_ms=1000*(r.pop("end")-t))
    with (path/("requests.jsonl" if rep else "warmup.jsonl")).open("a") as f:
        for r in batch:
            print(json.dumps(r,separators=(",",":")),file=f)
    print(f"{'warm' if not rep else rep:>4} {c:3} {out:4} {len(batch):4} {wall:9.3f} {c*length/wall:11.1f} "
          f"{c*out/wall:10.2f} {mean(x['ttft_ms'] for x in batch):10.2f} "
          f"{(format(mean(x['tpot_ms'] for x in batch),'.3f') if out>1 else '-'):>9} "
          f"{mean(x['e2e_ms'] for x in batch):10.2f}")
    return batch

async def main(tag,path):
    path.mkdir(parents=True,exist_ok=True)
    assert not (path/"requests.jsonl").exists()
    print(f"{tag}  /generate  streaming  input={length}  temperature=0  ignore_eos=1  rate=inf")
    print("wave   C  out   ok    wall_s     in_toks   out_toks    TTFT_ms   TPOT_ms     E2E_ms")
    all_rows = []
    shapes = [(16,1),(32,1),(16,128),(32,128)]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        await wave(session,tag,32,128,0,61681,path)
        for rep in range(1,5):
            for c,out in shapes[rep-1:]+shapes[:rep-1]:
                all_rows += await wave(session,tag,c,out,rep,100000*rep+c*1000+out,path)
    summary = {f"{c}x{out}":summarize([x for x in all_rows if x["concurrency"]==c and x["output"]==out])
               for c,out in shapes}
    (path/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"PASS  {len(all_rows)}/{len(all_rows)} measured  failures=0  cached_tokens=0  warmup excluded")
    print("  C  out    n     in_tok/s   out_tok/s   TTFT_p50   TTFT_p95   TPOT_avg    E2E_p95  (ms)")
    for (c,out),s in zip(shapes,summary.values()):
        tpot = format(s["tpot_ms"][0],".3f") if out>1 else "-"
        print(f"{c:3} {out:4} {s['n']:4} {s['input_tps']:12.2f} {s['output_tps']:11.2f} "
              f"{s['ttft_ms'][1]:10.2f} {s['ttft_ms'][2]:10.2f} {tpot:>10} {s['e2e_ms'][2]:10.2f}")

if __name__=="__main__":
    asyncio.run(main(sys.argv[1],Path(sys.argv[2])))
    from capture_steps import capture
    capture(Path(sys.argv[2]))
