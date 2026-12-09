"""Direct 528B Draft metadata must match the unfused replay on every bucket row."""

import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=20, suite="extra-a-test-npu")


class TestDraftSwaMetadata(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("requires NPU")
        if not torch.npu.is_available():
            raise unittest.SkipTest("requires NPU")

    def test_eager_and_replay_match_unfused_metadata(self):
        """Dirty padding, eviction floors and ring/page boundaries must stay exact.

        The unfused slot builder receives only the live prefix. The fused
        builder receives dirty full-bucket lengths, exercising its raw-batch
        mask. Writer slots intentionally retain the padded row geometry.
        """
        from sglang.kernels.ops.attention.dsv4.draft_swa_indices import (
            build_draft_swa_slots,
        )

        bs, width, window, page_size, ring = 3, 4, 128, 128, 256
        rows, pages = bs * width, 1025
        cases = (
            ([130, 0, 900], [2, 0, 1], [0, 0, 127]),
            ([255, 258, 999], [0, 2, 1], [126, 0, 255]),
            ([131072, 17, 777], [2, 0, 1], [25, 0, 131010]),
            # The block straddles the captured page capacity (131200 tokens).
            ([131199, 131200, 555], [0, 2, 1], [0, 0, 0]),
            ([1, 17, 42], [2, 0, 1], [25, 0, 0]),
            ([0, 0, 0], [1, 2, 0], [0, 0, 0]),
        )
        for dtype, use_floor, raw_bs in (
            (torch.int32, False, 2),
            (torch.int64, True, 2),
            (torch.int32, True, 3),
            (torch.int64, False, 0),
        ):
            with self.subTest(dtype=dtype, floor=use_floor, raw_bs=raw_bs):
                seq = torch.zeros(bs, dtype=dtype, device="npu")
                req = torch.arange(bs, dtype=torch.int64, device="npu")
                pos = torch.arange(rows, dtype=torch.int64, device="npu")
                floors = torch.zeros(bs, dtype=torch.int64, device="npu")
                valid_from = floors if use_floor else None
                # Direct ring addressing must not read page-table contents.
                table = torch.full((bs, pages), -1, dtype=torch.int32, device="npu")
                slots = torch.empty((rows, 1, 256), dtype=torch.int32, device="npu")
                lengths = torch.empty((rows, 1), dtype=torch.int32, device="npu")
                swa_loc = torch.empty(rows, dtype=torch.int64, device="npu")
                actual_kv = torch.empty(bs, dtype=torch.int32, device="npu")
                ref_slots, ref_lengths = (
                    torch.empty_like(slots),
                    torch.empty_like(lengths),
                )

                def fused():
                    build_draft_swa_slots(
                        seq,
                        req,
                        valid_from,
                        table,
                        slots,
                        lengths,
                        window=window,
                        draft_width=width,
                        page_size=page_size,
                        ring_size=ring,
                        positions=pos,
                        swa_loc_out=swa_loc,
                        actual_seq_lengths_kv_out=actual_kv,
                        raw_batch_size=raw_bs,
                    )

                fused()
                fused()
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    fused()

                for prefixes, requests, marks in cases:
                    seq.copy_(torch.tensor(prefixes, dtype=dtype))
                    req.copy_(torch.tensor(requests))
                    floors.copy_(torch.tensor(marks))
                    positions = torch.tensor(prefixes).repeat_interleave(width)
                    positions += torch.arange(width).repeat(bs)
                    pos.copy_(positions)

                    build_draft_swa_slots(
                        seq[:raw_bs],
                        req[:raw_bs],
                        valid_from,
                        table,
                        ref_slots,
                        ref_lengths,
                        window=window,
                        draft_width=width,
                        page_size=page_size,
                        ring_size=ring,
                    )
                    # These are the original graph replay's torch operations.
                    live = torch.zeros(bs, dtype=torch.int32, device="npu")
                    live[:raw_bs].copy_(seq[:raw_bs])
                    expected_kv = torch.where(live > 0, live + width, live).clamp(min=1)
                    expected_swa = req.repeat_interleave(width) * ring + pos % ring

                    # Independent CPU slot oracle protects shared reader math.
                    expected_slots = torch.full_like(slots, -1, device="cpu")
                    expected_lengths = torch.zeros_like(lengths, device="cpu")
                    for request in range(raw_bs):
                        prefix = prefixes[request]
                        start = max(prefix - window, 0)
                        if use_floor:
                            start = max(start, marks[requests[request]])
                        history = list(range(start, prefix))
                        positions_read = history + list(range(prefix, prefix + width))
                        if prefix == 0:
                            positions_read = []
                        mapped = [
                            (
                                requests[request] * ring + p % ring
                                if p < pages * page_size
                                else -1
                            )
                            for p in positions_read
                        ]
                        lo = request * width
                        expected_slots[lo : lo + width, 0, : len(mapped)] = (
                            torch.tensor(mapped, dtype=torch.int32)
                        )
                        expected_lengths[lo : lo + width] = len(mapped)
                    torch.testing.assert_close(
                        ref_slots.cpu(), expected_slots, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        ref_lengths.cpu(), expected_lengths, rtol=0, atol=0
                    )

                    for run in (fused, graph.replay):
                        for output in (slots, lengths, swa_loc, actual_kv):
                            output.fill_(71)
                        run()
                        torch.testing.assert_close(
                            slots.cpu(), expected_slots, rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            lengths.cpu(), expected_lengths, rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            swa_loc.cpu(), expected_swa.cpu(), rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            actual_kv.cpu(), expected_kv.cpu(), rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
