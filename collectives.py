"""Two real local CPU ranks. Each result is checked on its owner."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def run(rank, folder):
    store = dist.FileStore(str(Path(folder) / "group"), 2)
    dist.init_process_group(
        "gloo", store=store, world_size=2, rank=rank, timeout=timedelta(seconds=30)
    )
    try:
        x = torch.tensor([[1, 2], [10, 20]], dtype=torch.int64)[rank].clone()
        log = []

        def check(label, y, values):
            assert y.tolist() == values
            log.append(f"rank {rank} {label} {values}")

        joined = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(joined, x)
        check("all_gather", torch.cat(joined), [1, 2, 10, 20])
        total = x.clone()
        dist.all_reduce(total)
        check("all_reduce", total, [11, 22])
        part = torch.empty(1, dtype=x.dtype)
        dist.reduce_scatter_tensor(part, x)
        check("reduce_scatter", part, [[11], [22]][rank])
        joined = [torch.empty_like(part) for _ in range(2)]
        dist.all_gather(joined, part)
        torch.testing.assert_close(torch.stack(joined)[:, 0], total)
        swapped = torch.empty_like(x)
        dist.all_to_all_single(swapped, x)
        check("all_to_all", swapped, [[1, 10], [2, 20]][rank])
        # Rows are grouped by destination at each sender.
        rows = [torch.tensor([10, 11, 12]), torch.tensor([20, 21, 22, 23])][rank]
        sends = [[2, 1], [2, 2]][rank]
        receives = [[2, 2], [1, 2]][rank]
        out = rows.new_empty(sum(receives))
        dist.all_to_all_single(
            out, rows, output_split_sizes=receives, input_split_sizes=sends
        )
        check("uneven", out, [[10, 11, 20, 21], [12, 22, 23]][rank])
        # Downstream order differs from the source-rank order.
        perm = torch.tensor([[2, 0, 3, 1], [1, 2, 0]][rank])
        ordered = out[perm]
        check("consumer", ordered, [[20, 10, 21, 11], [22, 23, 12]][rank])
        inverse = ordered[perm.argsort()]
        restored = torch.empty_like(rows)
        dist.all_to_all_single(
            restored, inverse, output_split_sizes=sends, input_split_sizes=receives
        )
        torch.testing.assert_close(restored, rows)
        check("returned", restored, rows.tolist())
        (Path(folder) / str(rank)).write_text("\n".join(log))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        mp.spawn(run, args=(folder,), nprocs=2, join=True)
        for rank in [0, 1]:
            print((Path(folder) / str(rank)).read_text())
