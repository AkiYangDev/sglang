"""Run against SGLang 602cb49845. Only the CPU preprocessing cache is exercised."""
import asyncio

from sglang.srt.multimodal.cache.preprocess_cache import (
    CacheLookup,
    MultimodalPreprocessCache,
)


def turn(cache, *keys):
    # Stand in for one processor request. Each input has a different key.
    results = cache.lookup_or_claim_many(list(keys), record_seen=True)
    seen_any = any(isinstance(r, CacheLookup) or r.seen_before for r in results)
    actions = []
    for key, result in zip(keys, results):
        if isinstance(result, CacheLookup):
            actions.append(key + ":hit")
            continue
        assert result.should_compute
        retain = cache.admits(seen_before=result.seen_before, request_seen_any=seen_any)
        # One byte per item to make the capacity experiment easy to follow.
        cache.complete_miss(result, key.encode(), size_bytes=1, retain=retain)
        actions.append(key + (":write" if retain else ":skip"))
    stats = cache.stats()
    counts = tuple(stats[k] for k in ("seen", "entries", "hits", "misses", "evictions"))
    print(" ".join(actions), *counts)
    return counts


async def overlap():
    cache = MultimodalPreprocessCache(2)
    owner, follower = cache.lookup_or_claim_many(["A", "A"], record_seen=True)
    assert owner.should_compute and not follower.should_compute
    cache.complete_miss(owner, b"A", retain=False)
    assert await cache.wait_for_miss(follower) == b"A"
    s = cache.stats()
    print("overlap: misses, joins, hits", s["misses"], s["singleflight_joins"], s["hits"])
    assert (s["misses"], s["singleflight_joins"], s["hits"]) == (2, 1, 0)


if __name__ == "__main__":
    print("action  seen entries hits misses evictions")
    cache = MultimodalPreprocessCache(2, admission="reuse")
    sequence = [turn(cache, "A") for _ in range(3)]
    assert sequence == [(1, 0, 0, 1, 0), (1, 1, 0, 2, 0), (1, 1, 1, 2, 0)]

    print("mixed request")
    cache = MultimodalPreprocessCache(2, admission="reuse")
    turn(cache, "A")
    turn(cache, "A", "B")
    assert turn(cache, "B")[2] == 1

    print("LRU, two entries fit")
    cache = MultimodalPreprocessCache(2, admission="all")
    for key in "ABAC":
        turn(cache, key)
    assert "A" in cache and "C" in cache and "B" not in cache
    asyncio.run(overlap())
    print("PASS")
