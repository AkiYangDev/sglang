"""Device-local side stream for DSV4.1 metadata, Engram prefetch and KV stores.

The model enqueues all Engram prefetches before entering the decoder layers.
KV stores can therefore follow those prefetches on the same FIFO, retaining
their overlap with the main stream. Each consumer still joins its own event
or stream prefix. Do not enqueue a layer's KV wait before Engram prefetch:
the main stream may need that Engram result before producing the KV input.
Metadata glue graphs also capture here when sharing is enabled. Early target
staging waits for draft metadata completion, runs beside the draft forward,
and finishes before the target graph enqueues Engram/KV work.
"""

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _stream_for_device(device_index: int):
    return torch.npu.Stream(device=device_index)


def get_dsv41_aux_stream(device=None):
    """Keep the same stream through eager warm-up, graph capture and replay.

    Resolve an unspecified index before caching: changing the current device
    must not reuse another device's stream, and explicit/implicit spellings
    of the same device must not create separate KV and Engram streams.
    """
    index = None if device is None else torch.device(device).index
    if index is None:
        index = torch.npu.current_device()
    return _stream_for_device(index)
