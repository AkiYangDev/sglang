"""CPU coverage of direct Draft routing and graph-owned output bindings."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.draft_metadata import (
    refresh_direct_draft_metadata,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Mode:
    def __init__(self, name="verify"):
        self.name = name

    def is_target_verify(self):
        return self.name == "verify"

    def is_idle(self):
        return self.name == "idle"


def _cpu_slots(
    seq_lens,
    requests,
    valid_from,
    page_table,
    slots,
    lengths,
    *,
    window,
    draft_width,
    page_size,
    ring_size,
    positions,
    swa_loc_out,
    actual_seq_lengths_kv_out,
    raw_batch_size,
):
    """Replace only the accelerator boundary with scalar address arithmetic."""
    slots.fill_(-1)
    lengths.zero_()
    for request in range(actual_seq_lengths_kv_out.numel()):
        prefix = int(seq_lens[request]) if request < raw_batch_size else 0
        actual_seq_lengths_kv_out[request] = max(
            prefix + draft_width if prefix > 0 else prefix, 1
        )
        slot = int(requests[request])
        start = max(prefix - window, 0)
        if valid_from is not None:
            start = max(start, int(valid_from[slot]))
        keys = (
            list(range(start, prefix)) + list(range(prefix, prefix + draft_width))
            if prefix > 0
            else []
        )
        for query in range(request * draft_width, (request + 1) * draft_width):
            # Padding still writes the graph's dummy request ring.
            swa_loc_out[query] = slot * ring_size + int(positions[query]) % ring_size
            lengths[query] = len(keys)
            for column, position in enumerate(keys):
                if position < page_table.shape[1] * page_size:
                    slots[query, 0, column] = slot * ring_size + position % ring_size


def _case():
    fm = SimpleNamespace(
        actual_seq_lengths_kv=torch.full((3,), -77, dtype=torch.int32),
        swa_loc=torch.full((12,), -77, dtype=torch.int64),
        ori_sparse_indices=torch.full((12, 1, 256), -77, dtype=torch.int32),
        ori_topk_length=torch.full((12, 1), -77, dtype=torch.int32),
        swa_page_table=torch.full((3, 4), -1, dtype=torch.int32),
    )
    backend = SimpleNamespace(
        _is_dspark_draft_worker=True,
        _dsv4_is_v41_model=True,
        _draft_uses_528b=True,
        _draft_direct_swa_ring_size=256,
        _dsv4_has_low_ratio=False,
        _dsv4_has_c4=False,
        _dsv4_has_c128=False,
        _dsv4_graph_tokens_per_req=4,
        _dsv4_sliding_window_size=128,
        page_size=128,
        forward_metadata=fm,
        token_to_kv_pool=SimpleNamespace(
            swa_valid_from=torch.tensor([0, 0, 127], dtype=torch.int64)
        ),
    )
    batch = SimpleNamespace(
        batch_size=3,
        num_padding=1,
        forward_mode=_Mode(),
        ragged_verify_layout=None,
        seq_lens=torch.tensor([130, 0, 999], dtype=torch.int64),
        req_pool_indices=torch.tensor([2, 0, 1], dtype=torch.int64),
        positions=torch.tensor([130, 131, 132, 133, 0, 1, 2, 3, 999, 1000, 1001, 1002]),
    )
    return backend, batch


_OUTPUTS = (
    "actual_seq_lengths_kv",
    "swa_loc",
    "ori_sparse_indices",
    "ori_topk_length",
)


class TestDirectDraftMetadata(CustomTestCase):
    def setUp(self):
        self.enterContext(envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(True))
        self.kernel = types.ModuleType(
            "sglang.kernels.ops.attention.dsv4.draft_swa_indices"
        )
        self.kernel.build_draft_swa_slots = _cpu_slots
        self.enterContext(patch.dict(sys.modules, {self.kernel.__name__: self.kernel}))

    def test_padding_request_reorder_and_graph_output_identity(self):
        """A stale padded prefix must not become a readable Draft window."""
        backend, batch = _case()
        fm = backend.forward_metadata
        buffers = {name: getattr(fm, name) for name in _OUTPUTS}
        self.assertTrue(refresh_direct_draft_metadata(backend, batch))
        self.assertTrue(fm.dsv41_draft_glue_filled)
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [134, 1, 1])
        self.assertEqual(
            fm.swa_loc.tolist(), [642, 643, 644, 645, 0, 1, 2, 3, 487, 488, 489, 490]
        )
        self.assertEqual(fm.ori_topk_length.flatten().tolist(), [7] * 4 + [0] * 8)
        expected = torch.full_like(fm.ori_sparse_indices, -1)
        expected[:4, 0, :7] = torch.tensor([639, 640, 641, 642, 643, 644, 645])
        self.assertTrue(torch.equal(fm.ori_sparse_indices, expected))

        batch.seq_lens.copy_(torch.tensor([0, 258, 888]))
        batch.req_pool_indices.copy_(torch.tensor([1, 2, 0]))
        batch.positions.copy_(
            torch.tensor([0, 1, 2, 3, 258, 259, 260, 261, 4, 5, 6, 7])
        )
        backend.token_to_kv_pool.swa_valid_from[2] = 255
        self.assertTrue(refresh_direct_draft_metadata(backend, batch))
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [1, 262, 1])
        self.assertEqual(
            fm.swa_loc.tolist(), [256, 257, 258, 259, 514, 515, 516, 517, 4, 5, 6, 7]
        )
        self.assertEqual(
            fm.ori_topk_length.flatten().tolist(), [0] * 4 + [7] * 4 + [0] * 4
        )
        expected.fill_(-1)
        expected[4:8, 0, :7] = torch.tensor([767, 512, 513, 514, 515, 516, 517])
        self.assertTrue(torch.equal(fm.ori_sparse_indices, expected))
        for name, original in buffers.items():
            self.assertIs(getattr(fm, name), original)

    def test_other_layouts_and_invalid_geometry_preserve_owned_buffers(self):
        """Generic/window owners must retain their buffers when fusion declines."""
        cases = [
            ("disabled", "flag", None, False),
            ("kernel_failed", "backend", "_draft_glue_failed", True),
            ("target", "backend", "_is_dspark_draft_worker", False),
            ("low_ratio", "backend", "_dsv4_has_low_ratio", True),
            ("c4", "backend", "_dsv4_has_c4", True),
            ("legacy_rows", "backend", "_draft_uses_528b", False),
            ("paged", "backend", "_draft_direct_swa_ring_size", 0),
            ("window", "fm", "request_window_layout", object()),
            ("live_mask", "fm", "dsv41_live_mask_buf", torch.zeros(12)),
            ("cycle_table", "fm", "dsv4_cycle_state_block_table", torch.zeros(3)),
            ("compressor", "fm", "dsv4_explicit_state_block_tables", {4: object()}),
            ("idle", "batch", "actual_forward_mode", _Mode("idle")),
            ("decode", "batch", "forward_mode", _Mode("decode")),
            ("ragged", "batch", "ragged_verify_layout", object()),
            ("positions", "batch", "positions", torch.zeros(11)),
            ("missing_positions", "batch", "positions", None),
            ("requests", "batch", "req_pool_indices", torch.zeros(2)),
            ("prefixes", "batch", "seq_lens", torch.zeros(1)),
            ("padding", "batch", "num_padding", 4),
            ("write_locations", "fm", "swa_loc", torch.zeros(11)),
        ]
        for name, owner, field, value in cases:
            with self.subTest(name=name):
                backend, batch = _case()
                fm = backend.forward_metadata
                if owner != "flag":
                    setattr(
                        {"backend": backend, "batch": batch, "fm": fm}[owner],
                        field,
                        value,
                    )
                snapshots = {name: getattr(fm, name).clone() for name in _OUTPUTS}

                def unexpected_kernel(*args, **kwargs):
                    raise AssertionError("unsupported metadata reached the NPU kernel")

                with (
                    patch.object(
                        self.kernel, "build_draft_swa_slots", unexpected_kernel
                    ),
                    envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.override(
                        owner != "flag"
                    ),
                ):
                    self.assertFalse(refresh_direct_draft_metadata(backend, batch))
                for output, snapshot in snapshots.items():
                    self.assertTrue(torch.equal(getattr(fm, output), snapshot))
                self.assertFalse(getattr(fm, "dsv41_draft_glue_filled", False))


if __name__ == "__main__":
    unittest.main()
