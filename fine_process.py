import multiprocessing as mp
import os
import sys
from multiprocessing import resource_tracker
import msgspec
import torch
from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.multimodal.transport.staged_shm import stage_feature_in_shm
from sglang.srt.utils.msgpack_utils import enc_hook, ext_hook


def receiver(pipe):
    while True:
        request = pipe.recv()
        if request is None:
            break
        wire, dtype, value = request
        p = msgspec.msgpack.decode(wire, ext_hook=ext_hook)
        assert p.precomputed_hash == value
        x = p.materialize()
        assert x.dtype == dtype and x.shape == (512, 3, 14, 14)
        assert torch.all(x == value)
        x.zero_()
        pipe.send((os.getpid(), p.shm_name))


def test_process():
    torch.set_num_threads(1)
    resource_tracker.ensure_running()
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=receiver, args=(child,))
    proc.start()
    try:
        start = set(os.listdir("/dev/shm"))
        for i in range(1, 51):
            dtype = torch.uint8 if i % 2 else torch.bfloat16
            x = torch.full((512, 3, 14, 14), i, dtype=dtype)
            staged = stage_feature_in_shm(x)
            assert staged is not x
            requests = [ShmPointerMMData(staged, precomputed_hash=i) for _ in range(3)]
            requests.pop().close_and_unlink()
            del staged
            for p in reversed(requests):
                parent.send((msgspec.msgpack.encode(p, enc_hook=enc_hook), dtype, i))
                assert parent.poll(10)
                assert parent.recv() == (proc.pid, p.shm_name)
                assert not os.path.exists("/dev/shm/" + p.shm_name)
        assert set(os.listdir("/dev/shm")) == start
        parent.send(None)
        proc.join(10)
        assert proc.exitcode == 0
        print("50 sources, 50 cancellations, 100 deliveries, no names left")
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
