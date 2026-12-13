import torch, torch_npu
import sys

sys.path.insert(0, "r37/python/sglang/srt/hardware_backend/npu/attention")
from dsv41_a3_paged_indexer import (
    build_a3_candidate_page_plan,
    score_a3_candidate_pages,
)
from sgl_kernel_npu.operators.indexer import lightning_indexer_v2
from sgl_kernel_npu.operators.indexer import sparse_lightning_indexer
import time, importlib.util, statistics

spec = importlib.util.spec_from_file_location("original", "previous_indexer.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
torch.manual_seed(42)
dev = "npu:9" if len(sys.argv) == 1 else sys.argv[1]
torch.npu.set_device(dev)
k = torch.randn(2691, 64, 1, 128, dtype=torch.bfloat16).to(dev)
table = torch.randperm(2691, dtype=torch.int32)[:2180][None, :].repeat(16, 1).to(dev)
for bs, width in [(16, 16), (2, 128)]:
    t = bs * width
    lengths = torch.tensor(
        [131072 + (i % 5) + width for i in range(bs)], dtype=torch.int32
    ).to(dev)
    bounds = (torch.arange(bs + 1, dtype=torch.int32) * width).to(dev)
    q = torch.randn(t, 32, 128, dtype=torch.bfloat16).to(dev)
    w = torch.randn(t, 32, dtype=torch.float32).to(dev)
    blocks = (
        torch.stack(
            [
                torch.cat(
                    [
                        torch.randperm(16384, dtype=torch.int32)[:2047],
                        torch.tensor([16384], dtype=torch.int32),
                    ]
                )
                for _ in range(t)
            ]
        )
        .unsqueeze(1)
        .to(dev)
    )
    if width == 10:
        src = lightning_indexer_v2(
            q,
            k,
            w,
            512,
            candidate_topk_blocks=2048,
            candidate_block_size=8,
            cu_seqlens_q=bounds,
            seqused_k=lengths,
            block_table=table[:bs],
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
        )
        print("publisher", [(x.shape, x.dtype) if x is not None else None for x in src])

    def ref():
        return sparse_lightning_indexer(
            q,
            k,
            w,
            512,
            blocks,
            candidate_block_size=8,
            cu_seqlens_q=bounds,
            seqused_k=lengths,
            cmp_residual_k=None,
            block_table=table[:bs],
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
        )[0].view(t, -1)

    def candidate():
        return score_a3_candidate_pages(
            lightning_indexer_v2,
            q,
            k,
            w,
            build_a3_candidate_page_plan(
                blocks, bounds, lengths, table[:bs], k.shape[0]
            ),
            512,
        )

    def previous():
        return old.score_a3_candidate_pages(
            lightning_indexer_v2,
            q,
            k,
            w,
            old.build_a3_candidate_page_plan(
                blocks, bounds, lengths, table[:bs], k.shape[0]
            ),
            512,
        )

    base = blocks.clone()
    saved = k.clone()
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        graphs = []
        for fn in (previous, candidate):
            for _ in range(3):
                fn()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                out = fn()
            graphs.append((graph, out))
        reference = None
        for step in range(3):
            blocks.copy_(base)
            k.copy_(saved)
            if step == 1:
                blocks[::2].fill_(-1)
                k.neg_()
            oracle = previous().cpu()
            for g, out in graphs:
                g.replay()
                assert torch.equal(out.cpu(), oracle), step
            if step == 0:
                reference = oracle
            elif step == 1:
                assert (oracle[::2] == -1).all()
                assert not torch.equal(oracle[1::2], reference[1::2])
            else:
                assert torch.equal(oracle, reference)
        print("A-B-A passed", bs, width)
        timings = [[], []]
        for j in range(9):
            for i in (j % 2, 1 - j % 2):
                g, _ = graphs[i]
                g.replay()
                torch.npu.synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    g.replay()
                torch.npu.synchronize()
                timings[i].append(round((time.perf_counter() - t0) * 50, 4))
        print(
            "graph rescore", bs, width, "ms", *[statistics.median(x) for x in timings]
        )
        print("samples", timings)
        native = []
        for i in range(5):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(4):
                ref()
            torch.npu.synchronize()
            native.append(round((time.perf_counter() - t0) * 250, 4))
        print("native sparse eager", bs, width, "ms", statistics.median(native), native)
print("PASSED")
