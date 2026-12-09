"""NPU replay smoke for shared draft/target metadata and Engram/KV streams.

Run in the SGLang NPU environment:
    PYTHONPATH=python python test/manual/test_npu_dsv41_aux_stream.py

Uses real NPU lookup/copy operations in place of MemFabric and the KV kernel.
Full model numerical/performance validation still uses steady-decode with
SGLANG_OPT_NPU_DSV41_SHARE_AUX_STREAM=0 and =1 in separate launches.
"""

import unittest
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.aux_stream import get_dsv41_aux_stream
from sglang.srt.hardware_backend.npu.modules.engram_offload import (
    EngramOffloadManager,
    NpuEngramOffloadBackend,
)
from sglang.srt.model_executor.runner.early_verify_metadata import (
    EarlyVerifyMetadata,
    VerifyInputSources,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.test_utils import CustomTestCase


class TestNPUSharedAuxStream(CustomTestCase):
    def test_eager_and_replay_with_changing_inputs(self):
        for shared in (False, True):
            with (
                self.subTest(shared=shared),
                envs.SGLANG_OPT_NPU_DSV41_SHARE_AUX_STREAM.override(shared),
                torch.no_grad(),
            ):
                self._exercise(shared)

    def _exercise(self, shared):
        device = torch.device("npu", torch.npu.current_device())
        main = torch.npu.Stream(device=device)
        kv_stream = get_dsv41_aux_stream(device)
        manager = EngramOffloadManager(None, 1, 0, 0, [], [0])
        self.assertEqual(manager.prefetch_stream(device) == kv_stream, shared)
        table_cpu = torch.arange(128 * 32, dtype=torch.float32).reshape(128, 32)
        table = table_cpu.to(device)
        ids = torch.arange(8, device=device)
        source = torch.zeros(8, 32, device=device)
        kv, output = torch.empty_like(source), torch.empty_like(source)
        draft_meta, target_meta = torch.empty_like(source), torch.empty_like(source)
        draft_output = torch.empty_like(source)
        metadata_stream = kv_stream if shared else None
        draft_glue = MetadataGlueGraph(
            device, strict=True, capture_stream=metadata_stream, publish_ready=shared
        )
        target_glue = MetadataGlueGraph(
            device, strict=True, capture_stream=metadata_stream
        )

        def metadata_backend(dst, offset):
            return SimpleNamespace(
                requires_eager_metadata=False,
                attn_backend_list=None,
                forward_metadata=SimpleNamespace(),
                init_forward_metadata_out_graph=lambda fb: dst.copy_(source + offset),
            )

        draft_backend = metadata_backend(draft_meta, 1)
        target_backend = metadata_backend(target_meta, 2)
        main.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(main):
            for _ in range(3):
                draft_glue.run(draft_backend, None, "draft")
                target_glue.run(target_backend, None, "target")
        torch.npu.synchronize()
        draft_graph = torch.npu.NPUGraph()
        with torch.npu.graph(draft_graph, stream=main):
            draft_output.copy_(draft_meta * 3)
        with torch.npu.stream(main):
            draft_graph.replay()

        def backend(offset):
            b = NpuEngramOffloadBackend.__new__(NpuEngramOffloadBackend)
            b._manager = manager
            b._finalized = True
            b._mapped_bases = None
            b._buffers = SimpleNamespace(capacity=ids.numel())
            b._pending = None
            b._gather_now = lambda indices: table.index_select(0, indices) + offset
            return b

        first, second = backend(0), backend(1)

        def forward():
            first.prefetch(ids)
            second.prefetch(ids)
            a = first.gather(ids)
            producer = source * 2
            kv_stream.wait_stream(main)
            with torch.npu.stream(kv_stream):
                kv.copy_(producer)
            b = second.gather(ids)
            main.wait_stream(kv_stream)
            output.copy_(a + b + kv + draft_output + target_meta)

        main.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(main):
            for _ in range(3):
                forward()
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), 2 * table_cpu[:8] + 6)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=main):
            forward()
        early = EarlyVerifyMetadata(
            device=device, log_every=1000, stream=metadata_stream
        )
        sources = VerifyInputSources(
            positions=ids, req_pool_indices=ids, out_cache_loc=ids, seq_lens=source
        )
        fb = SimpleNamespace(
            positions=ids, req_pool_indices=ids, out_cache_loc=ids, seq_lens=source
        )
        # Inputs already have stable addresses in this synthetic graph fixture.
        registry = SimpleNamespace(copy_slots=lambda slots: None)
        head = torch.npu.Event()
        for step in range(100):
            rows = (torch.arange(8) + step) % 128
            ids.copy_(rows)
            source.fill_(step)
            main.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(main):
                head.record()
                draft_glue.replay("draft")
                draft_graph.replay()
                early.stage(
                    glue=target_glue,
                    key="target",
                    registry=registry,
                    sources=sources,
                    after=head,
                    after_draft_metadata=draft_glue.ready_event,
                )
                self.assertTrue(early.take(key="target", forward_batch=fb))
                graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), 2 * table_cpu[rows] + 6 + 6 * step)


if __name__ == "__main__":
    unittest.main()
