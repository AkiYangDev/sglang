"""One tokenizer and one CUDA receiver, local ZMQ, four requests per wave."""
import asyncio
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import tempfile
from time import perf_counter_ns as clock
import zmq

from net_t4 import (ORDER, LABELS, torch, methods, mm_utils, setup, prepare, inputs, ImageData, SHM, wrap_shm_features,
                    unwrap_shm_features, _sources)
from sglang.srt.managers.io_struct import sock_send, sock_recv

COUNT = 4
WARMUP = 6
PAIRS = int(os.getenv("IPC_PAIRS", "30"))
CASES = ["cat", "dog", "pair", "mixed"]


def socket(address, bind):
    sock = zmq.Context.instance().socket(zmq.PAIR)
    sock.setsockopt(zmq.RCVTIMEO, 120000)
    sock.setsockopt(zmq.SNDTIMEO, 120000)
    (sock.bind if bind else sock.connect)(address)
    return sock


def receiver(address):
    setup()
    torch.cuda.init()
    sock = socket(address, False)
    sock.send_string(torch.cuda.get_device_name())
    for case in CASES:
        gold = None
        for _ in range((WARMUP+PAIRS)*len(LABELS)):
            outputs = []
            for _ in range(COUNT):
                req = sock_recv(sock)
                unwrap_shm_features(req)
                items = req.mm_inputs.mm_items
                tensors = [torch.as_tensor(i.feature, device="cuda") for i in items]
                outputs.append((req.input_ids,[(i.n_vit_h,i.n_vit_w,i.offsets) for i in items],tensors))
            torch.cuda.synchronize()
            end = clock()
            sock.send_string(str(end))
            if gold is None:
                gold = outputs[0]
            for ids,grids,tensors in outputs:
                assert ids == gold[0] and grids == gold[1]
                assert all(torch.equal(x,y) for x,y in zip(tensors,gold[2],strict=True))
            sock.send(b"ok")
    sock.close()


async def send_one(proc,images,sock):
    req = await prepare(proc, images)
    begin = clock()
    wrap_shm_features(req)
    sock_send(sock,req)
    return (clock() - begin)/1e6


async def run(address):
    procs = setup()
    dispatch = methods()
    ready = inputs()
    sock = socket(address, True)
    child = mp.get_context("spawn").Process(target=receiver,args=(address,))
    child.start()
    print("Receiver",sock.recv_string(),"| local ZMQ |",COUNT,"requests per wave")
    print(f"PIL, parent / patch / packing only, CPU features, cache off, {WARMUP} warmups + {PAIRS} balanced waves per arm")
    print("Wall time from image processing to last synchronized CUDA copy in ms")
    baseline = set(SHM.glob("sgl_shm_*"))
    raw = {}
    for case in CASES:
        urls = ready[case]
        rows = [[],[],[]]
        for repeat in range(WARMUP+PAIRS):
            for stage in ORDER[repeat % len(ORDER)]:
                mm_utils.ShmPointerMMData._create_posix_segment = dispatch[stage]
                batch = [[ImageData(url=url) for url in urls] for _ in range(COUNT)]
                start = clock()
                sends = await asyncio.gather(*(send_one(procs[stage],imgs,sock) for imgs in batch))
                end = int(sock.recv_string())
                assert sock.recv() == b"ok"
                assert not _sources and not (set(SHM.glob("sgl_shm_*")) - baseline)
                if repeat >= WARMUP:
                    rows[stage].append([sum(sends),(end-start)/1e6])
        print(case, "| summed wrap+send P50 / wave P50 / wave P95")
        for label,vals in zip(LABELS,rows):
            sends,waves = zip(*vals)
            print(label," ".join(f"{v:8.3f}" for v in [statistics.median(sends),statistics.median(waves),
                  statistics.quantiles(waves,n=100,method="inclusive")[94]]))
        raw[case] = rows
        Path(os.getenv("SAMPLES","ipc.json")).write_text(json.dumps(raw))
    child.join(30)
    assert child.exitcode == 0
    sock.close()
    print("PASS | all CUDA values, token IDs, image order, offsets and SHM cleanup")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(run("ipc://"+d+"/shm.sock"))
