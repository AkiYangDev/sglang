"""CPU checks for the fixed-size Engram Prefill exchange."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.layers import engram
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Group:
    def __init__(self, exchanges):
        self.exchanges = list(exchanges)

    def all_to_all_single(self, output, input_):
        sent, received = self.exchanges.pop(0)
        torch.testing.assert_close(input_, sent, rtol=0, atol=0)
        output.copy_(received)


class TestEngramColumnExchange(unittest.TestCase):
    def setUp(self):
        self.embed = engram.EngramEmbedding.__new__(engram.EngramEmbedding)
        torch.nn.Module.__init__(self.embed)
        self.embed.tp_size = 8
        self.embed._cols_per_rank = 3
        self.embed.dim = 4
        self.embed.lookup = engram.EngramLookup.ALL_REDUCE
        self.embed.host_table = None
        self.parallel = SimpleNamespace(nnodes=1, attn_cp_size=1, attn_dp_size=8)
        self.disagg = SimpleNamespace(
            disaggregation_mode="prefill", enable_pd_role_switch=False
        )
        self.spec = SimpleNamespace(speculative_algorithm=None)
        self.execution = SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(backend=engram.Backend.DISABLED)
                )
            ),
            overlap=SimpleNamespace(
                enable_single_batch_overlap=False, enable_two_batch_overlap=False
            ),
        )
        self.batch = SimpleNamespace(
            is_extend_in_batch=True, dp_padding_mode=engram.DpPaddingMode.SUM_LEN
        )
        self.counts = [5] * 8
        self.enterContext(engram.envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False))
        self.enterContext(
            engram.envs.SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE.override(True)
        )
        self.enterContext(
            patch.object(engram, "get_parallel", return_value=self.parallel)
        )
        self.enterContext(patch.object(engram, "get_disagg", return_value=self.disagg))
        self.enterContext(patch.object(engram, "get_spec", return_value=self.spec))
        self.enterContext(patch.object(engram, "get_exec", return_value=self.execution))
        self.enterContext(
            patch.object(engram, "world_dp_gather_enabled", return_value=False)
        )
        self.enterContext(patch.object(npu_utils, "is_npu_arch35", return_value=True))
        self.enterContext(
            patch.object(
                engram, "get_dp_global_num_tokens", side_effect=lambda: self.counts
            )
        )

    def test_request_and_reply_layout_matches_reference(self):
        world, rows, cols = len(self.counts), self.counts[0], self.embed._cols_per_rank
        # Each column has a disjoint ID range and each source sends distinct rows.
        ids = torch.arange(world * rows).reshape(world, rows, 1) + torch.arange(
            world * cols
        ) * (world * rows)
        dim = self.embed.dim
        table = (
            torch.arange(world * rows * world * cols * dim).view(-1, dim) % 509
        ).to(torch.bfloat16)
        table[0, 0] = -0.0
        expected = table[ids] + 0.0

        for rank in range(world):
            with self.subTest(rank=rank):
                shards = [slice(i * cols, (i + 1) * cols) for i in range(world)]
                local_ids = ids[rank]
                ids_for_owner = torch.cat(
                    [ids[source, :, shards[rank]] for source in range(world)]
                )
                group = _Group(
                    [
                        (
                            torch.cat(
                                [local_ids[:, part] for part in shards]
                            ).flatten(),
                            ids_for_owner.flatten(),
                        ),
                        (
                            (table[ids_for_owner] + 0.0).flatten(),
                            torch.cat(
                                [expected[rank, :, part] for part in shards]
                            ).flatten(),
                        ),
                    ]
                )
                self.parallel.tp_group = group
                self.parallel.attn_dp_rank = rank

                def lookup(hashed):
                    torch.testing.assert_close(hashed, ids_for_owner, rtol=0, atol=0)
                    return table[hashed]

                shaped_ids = local_ids.reshape(rows, 2, -1).transpose(0, 1).contiguous()
                shaped_ids = shaped_ids.transpose(0, 1)
                with patch.object(self.embed, "_owned_rows", side_effect=lookup):
                    output = self.embed._dp_sharded_lookup(shaped_ids, self.batch)
                self.assertEqual(output.shape, (*shaped_ids.shape, dim))
                self.assertTrue(
                    torch.equal(
                        output.view(rows, -1, dim).view(torch.int16),
                        expected[rank].view(torch.int16),
                    )
                )
                self.assertFalse(group.exchanges)

    def test_ineligible_batches_use_default_lookup(self):
        self.assertEqual(self.embed._dp_column_exchange_sizes(self.batch), self.counts)
        cases = [
            (self, "counts", [0] * 8),
            (self, "counts", [0] + [5] * 7),
            (self, "counts", [4] + [5] * 7),
            (self.batch, "dp_padding_mode", engram.DpPaddingMode.MAX_LEN),
            (self.batch, "is_extend_in_batch", False),
            (self.parallel, "attn_cp_size", 2),
            (self.disagg, "enable_pd_role_switch", True),
            (self.spec, "speculative_algorithm", "DSPARK"),
            (self.embed, "host_table", object()),
        ]
        ids = torch.zeros((0, 24), dtype=torch.int64)
        for target, field, value in cases:
            with (
                self.subTest(field=field, value=value),
                patch.object(target, field, value),
                patch.object(
                    self.embed, "_dp_global_buffer_lookup", return_value=ids
                ) as baseline,
            ):
                self.assertIs(self.embed._dp_sharded_lookup(ids, self.batch), ids)
                baseline.assert_called_once_with(ids, self.batch)

    def test_disabled_flag_uses_default_lookup(self):
        ids = torch.zeros((5, 24), dtype=torch.int64)
        with (
            engram.envs.SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE.override(False),
            patch.object(
                self.embed, "_dp_global_buffer_lookup", return_value=ids
            ) as baseline,
        ):
            self.assertIs(self.embed._dp_sharded_lookup(ids, self.batch), ids)
            baseline.assert_called_once_with(ids, self.batch)


if __name__ == "__main__":
    unittest.main()
