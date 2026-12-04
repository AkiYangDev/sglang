"""CPU checks for the fixed-size Engram Prefill exchange."""

import unittest
from dataclasses import replace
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
        self.embed._offload_backend = None
        self.embed.peer = None
        self.config = engram.EngramConfig(lookup=engram.EngramLookup.ALL_REDUCE)
        self.parallel = SimpleNamespace(
            nnodes=1, attn_cp_size=1, attn_dp_size=8, tp_size=8
        )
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
            is_extend_in_batch=True,
            dp_padding_mode=engram.DpPaddingMode.SUM_LEN,
            original_global_num_tokens_cpu=[5] * 8,
            global_num_tokens_padded_cpu=[5] * 8,
        )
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
        self.embed._prefill_column_exchange = (
            engram._engram_prefill_column_exchange_enabled(
                self.config, self.embed._cols_per_rank
            )
        )

    def test_request_and_reply_layout_matches_reference(self):
        for rows in (1, 5):
            with self.subTest(rows=rows):
                self.batch.original_global_num_tokens_cpu = [rows] * self.embed.tp_size
                self.batch.global_num_tokens_padded_cpu = [rows] * self.embed.tp_size
                self._check_request_and_reply_layout(rows)

    def _check_request_and_reply_layout(self, rows):
        world, cols = self.embed.tp_size, self.embed._cols_per_rank
        # Each column has a disjoint ID range and each source sends distinct rows.
        ids = torch.arange(world * rows).reshape(world, rows, 1) + torch.arange(
            world * cols
        ) * (world * rows)
        dim = self.embed.dim
        table = (
            torch.arange(world * rows * world * cols * dim).view(-1, dim) % 509
        ).to(torch.bfloat16)
        table[0, 0] = -0.0
        rank_owners = torch.arange(world).reshape(-1, 1, 1, 1, 1)
        from_owner = ids[None, ..., None] // (cols * world * rows) == rank_owners
        # Reference behavior is a sparse local lookup followed by reduction.
        expected = torch.where(from_owner, table[ids], 0.0).sum(dim=0)
        shards = [slice(i * cols, (i + 1) * cols) for i in range(world)]

        for rank in range(world):
            with self.subTest(rank=rank):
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
                self.embed.row_start = rank * cols * world * rows

                def lookup(hashed):
                    torch.testing.assert_close(
                        hashed, ids_for_owner - self.embed.row_start, rtol=0, atol=0
                    )
                    return (
                        table[hashed + self.embed.row_start]
                        .transpose(1, 2)
                        .contiguous()
                        .transpose(1, 2)
                    )

                shaped_ids = local_ids.reshape(rows, 2, -1)
                shaped_ids = shaped_ids.transpose(0, 1).contiguous().transpose(0, 1)
                with patch.object(
                    self.embed, "_dequant_device_rows", side_effect=lookup
                ):
                    output = self.embed(shaped_ids, self.batch)
                self.assertEqual(output.shape, (*shaped_ids.shape, dim))
                self.assertTrue(
                    torch.equal(
                        output.view(rows, -1, dim).view(torch.int16),
                        expected[rank].view(torch.int16),
                    )
                )
                self.assertFalse(group.exchanges)

    def test_dequant_device_rows_matches_masked_lookup(self):
        self.embed.dim = engram.FP8_BLOCK_SIZE * 2
        self.embed.row_start, self.embed.rows = 101, 7
        local_ids = torch.tensor([[0, 6, 3], [2, 5, 1]])
        weight = torch.arange(self.embed.rows * self.embed.dim).reshape(
            self.embed.rows, self.embed.dim
        )
        self.embed.weight = ((weight % 7) - 3).float().to(torch.float8_e4m3fn)
        self.embed.scale = torch.arange(114, 128, dtype=torch.uint8).view(7, 2)
        actual = self.embed._dequant_device_rows(local_ids)
        expected = self.embed._owned_rows(local_ids + self.embed.row_start)
        self.assertTrue(
            torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        )
        outside = torch.tensor(
            [self.embed.row_start - 1, self.embed.row_start + self.embed.rows]
        )
        self.assertEqual(torch.count_nonzero(self.embed._owned_rows(outside)).item(), 0)

    def test_hash_ids_stay_inside_the_routed_column_shard(self):
        primes = torch.tensor(
            [
                [31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79],
                [83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139],
            ]
        )
        sizes = primes.flatten()
        bounds = torch.cat((torch.zeros(1, dtype=torch.long), sizes.cumsum(0)))
        tokens = torch.tensor([[8, 1, 2], [11, 8, 1], [13, 11, 8], [0, 0, 0]])
        ids = engram.compute_engram_hash_ids(
            tokens=tokens,
            blocked=torch.tensor(
                [[False, True, True], [False, False, True], [False] * 3, [True] * 3]
            ),
            pad_id=0,
            token_map=torch.arange(16),
            multipliers=torch.tensor([[2**62 + 1, 13, 17]]),
            primes=primes.unsqueeze(0),
            offsets=bounds[:-1].unsqueeze(0),
        ).squeeze(1)
        for rank, columns in enumerate(ids.split(3, dim=-1)):
            lo, hi = engram.shard_range(
                int(bounds[-1]), tuple(bounds.tolist()), rank, self.embed.tp_size
            )
            self.assertTrue(torch.all((lo <= columns) & (columns < hi)))

    def test_ineligible_batches_use_default_lookup(self):
        balanced = [5] * 8
        uneven = [4] + [5] * 7
        cases = {
            "empty": ([0] * 8, [0] * 8),
            "idle": ([0] + [5] * 7, [0] + [5] * 7),
            "uneven": (uneven, uneven),
            "padded": (uneven, balanced),
            "rewritten": (balanced, [8] * 8),
            "missing": (None, balanced),
        }
        ids = torch.zeros((5, 24), dtype=torch.int64)
        for name, (original, padded) in cases.items():
            batch = SimpleNamespace(
                is_extend_in_batch=True,
                dp_padding_mode=engram.DpPaddingMode.SUM_LEN,
                original_global_num_tokens_cpu=original,
                global_num_tokens_padded_cpu=padded,
            )
            with (
                self.subTest(name=name),
                patch.object(
                    self.embed, "_dp_global_buffer_lookup", return_value=ids
                ) as baseline,
            ):
                self.assertIs(self.embed(ids, batch), ids)
                baseline.assert_called_once_with(ids, batch)

        with patch.object(self.batch, "dp_padding_mode", engram.DpPaddingMode.MAX_LEN):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)
        with patch.object(engram, "world_dp_gather_enabled", return_value=True):
            self.assertEqual(self.embed._dp_column_exchange_rows(self.batch), 0)

    def test_startup_configuration(self):
        enabled = engram._engram_prefill_column_exchange_enabled
        cols = self.embed._cols_per_rank
        self.assertTrue(enabled(self.config, cols))
        self.assertFalse(
            enabled(replace(self.config, placement=engram.EngramPlacement.CPU), cols)
        )
        self.assertFalse(enabled(self.config, None))
        cases = [
            (self.parallel, "nnodes", 2),
            (self.parallel, "attn_dp_size", 4),
            (self.parallel, "attn_cp_size", 2),
            (self.disagg, "disaggregation_mode", "null"),
            (self.disagg, "enable_pd_role_switch", True),
            (self.spec, "speculative_algorithm", "DSPARK"),
            (self.execution.overlap, "enable_single_batch_overlap", True),
        ]
        for target, field, value in cases:
            with self.subTest(field=field), patch.object(target, field, value):
                self.assertFalse(enabled(self.config, cols))
        with engram.envs.SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE.override(False):
            self.assertFalse(enabled(self.config, cols))
        with patch.object(npu_utils, "is_npu_arch35", return_value=False):
            self.assertFalse(enabled(self.config, cols))


if __name__ == "__main__":
    unittest.main()
