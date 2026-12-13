import asyncio
import json
import os
from pathlib import Path

import aiohttp



async def run():
    case = "dp16-"+str(os.getpid())
    prompt = json.loads(Path('prompt.ids.json').read_text())
    url = "http://127.0.0.1:30000/generate"
    timeout = aiohttp.ClientTimeout(total=900)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
        async with session.get("http://127.0.0.1:30000/server_info") as res:
            res.raise_for_status()
            cfg = await res.json()
            for key, expected in dict(init_expert_location="trivial", ep_dispatch_algorithm="dynamic",
                    enable_eplb=True, eplb_rebalance_num_iterations=256,
                    expert_distribution_recorder_buffer_size=64, eplb_rebalance_layers_per_chunk=4,
                     ep_num_redundant_experts=0, tp_size=16, attn_dp_size=16,
                    ep_size=16, disable_radix_cache=False, speculative_algorithm="DSPARK").items():
                if key not in cfg or cfg[key] != expected:
                    raise ValueError(f"{key} expected {expected}, got {cfg.get(key)}")
        async def prime(rank):
            payload = {"input_ids": prompt, "routed_dp_rank": rank, "sampling_params": {
                "temperature": 0, "max_new_tokens": 32, "ignore_eos": True}}
            async with session.post(url, json=payload) as response:
                response.raise_for_status()
                meta = (await response.json())["meta_info"]
                assert meta["prompt_tokens"] == 131072 and meta["completion_tokens"] == 32, meta
                return {"rank":rank, **meta}
        with Path(f"{case}.ais-warmup.jsonl").open("x", buffering=1) as stream:
            for wave in range(2):
                for record in await asyncio.gather(*(prime(rank) for rank in range(16))):
                    stream.write(json.dumps({"wave": wave+1, **record})+"\n")
                    print(wave+1,record["rank"],record["prompt_tokens"],record.get("cached_tokens"),record["completion_tokens"],flush=True)
                    if wave==1: assert record["cached_tokens"]==130944,record.get("cached_tokens")

if __name__ == "__main__":
    asyncio.run(run())
