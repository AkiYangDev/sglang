"""Exercise the Engram/KV FIFO and consumer fences without NPU hardware."""

import contextlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4 import aux_stream
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_dsa_projection as projection
from sglang.srt.hardware_backend.npu.modules import engram_offload
from sglang.srt.model_executor.runner import early_verify_metadata as early_mod
from sglang.srt.model_executor.runner import metadata_glue_graph as glue_mod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Task:
    def __init__(self, dependencies, callback):
        self.dependencies = [dep for dep in dependencies if dep is not None]
        self.callback = callback
        self.done = False
        self.visiting = False

    def run(self):
        if self.done:
            return
        if self.visiting:
            raise AssertionError("cyclic stream dependency")
        self.visiting = True
        for dep in self.dependencies:
            dep.run()
        self.callback()
        self.done = True
        self.visiting = False


class _Stream:
    def __init__(self, device):
        self.device = device
        self.tail = None

    def enqueue(self, callback=lambda: None, dependency=None):
        self.tail = _Task([self.tail, dependency], callback)

    def wait_stream(self, stream):
        self.enqueue(dependency=stream.tail)

    def record_event(self):
        return self.tail

    def wait_event(self, event):
        self.enqueue(dependency=event.task if isinstance(event, _Event) else event)


class _Event:
    def __init__(self, npu):
        self.npu = npu
        self.task = None

    def record(self):
        self.task = self.npu.current.tail


class _NPU:
    def __init__(self):
        self.device = 0
        self.current = _Stream(0)
        self.created = []

    def current_device(self):
        return self.device

    def current_stream(self):
        return self.current

    def Stream(self, device=None):
        stream = _Stream(device)
        self.created.append(stream)
        return stream

    @contextlib.contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class TestDSV41AuxStream(CustomTestCase):
    def setUp(self):
        self.npu = _NPU()
        self.enterContext(patch.object(torch, "npu", self.npu, create=True))
        aux_stream._stream_for_device.cache_clear()
        self.addCleanup(aux_stream._stream_for_device.cache_clear)

    def test_device_aliases_and_switches_do_not_split_or_cross_streams(self):
        first = aux_stream.get_dsv41_aux_stream()
        # CPU PyTorch calls the unregistered NPU backend privateuseone.
        explicit = torch.device("privateuseone:0")
        self.assertIs(first, aux_stream.get_dsv41_aux_stream(explicit))
        self.npu.device = 1
        second = aux_stream.get_dsv41_aux_stream()
        self.assertIsNot(first, second)
        self.assertIs(first, aux_stream.get_dsv41_aux_stream(explicit))
        self.assertEqual([s.device for s in self.npu.created], [0, 1])

    def test_metadata_fence_orders_target_prep_without_waiting_for_draft_forward(self):
        for mode in ("warmup", "cached", "replay"):
            with self.subTest(mode=mode):
                self._run_metadata(mode)

    def _run_metadata(self, mode):
        npu, completed = self.npu, []
        npu.current = main = _Stream(0)
        aux = _Stream(0)

        def task(label, requires=()):
            def complete():
                self.assertTrue(set(requires) <= set(completed), (label, completed))
                completed.append(label)

            npu.current.enqueue(complete)

        with (
            patch.object(
                glue_mod, "create_device_event", side_effect=lambda _: _Event(npu)
            ),
            patch.object(
                early_mod, "create_device_event", side_effect=lambda _: _Event(npu)
            ),
            patch.object(
                early_mod, "current_device_stream", side_effect=lambda _: npu.current
            ),
            patch.object(early_mod, "device_stream_context", side_effect=npu.stream),
            patch.object(torch.Tensor, "record_stream"),
        ):
            draft = glue_mod.MetadataGlueGraph(
                "cpu", capture_stream=aux, publish_ready=True
            )
            target = glue_mod.MetadataGlueGraph("cpu", capture_stream=aux)
            self.assertIsNone(draft.ready_event)
            backend = SimpleNamespace(
                attn_backend_list=None,
                requires_eager_metadata=False,
                init_forward_metadata_out_graph=lambda fb: task(
                    "draft_metadata", ("head",)
                ),
            )
            key = "decode"
            if mode != "warmup":
                draft._states[key] = {
                    "meta": [],
                    "graph": SimpleNamespace(
                        replay=lambda: task("draft_metadata", ("head",))
                    ),
                }
            target._states[key] = {
                "meta": [],
                "graph": SimpleNamespace(
                    replay=lambda: task("target_metadata", ("draft_metadata", "inputs"))
                ),
            }
            task("head")
            head = _Event(npu)
            head.record()
            if mode == "replay":
                draft.replay(key)
            else:
                draft.run(backend, None, key)
            task("draft_forward", ("draft_metadata",))
            sources = early_mod.VerifyInputSources(
                **{name: torch.arange(2) for name in early_mod.STAGED_SLOTS}
            )
            early = early_mod.EarlyVerifyMetadata(
                device="cpu", log_every=100, stream=aux
            )
            early.stage(
                glue=target,
                key=key,
                registry=SimpleNamespace(
                    copy_slots=lambda slots: task("inputs", ("head",))
                ),
                sources=sources,
                after=head,
                after_draft_metadata=draft.ready_event,
            )
            # Drain only the auxiliary work. It must bring in draft metadata,
            # but not the draft forward queued after that metadata's fence.
            aux.tail.run()
            self.assertIn("target_metadata", completed)
            self.assertNotIn("draft_forward", completed)
            fb = SimpleNamespace(
                **{name: getattr(sources, name) for name in early_mod.STAGED_SLOTS}
            )
            self.assertTrue(early.take(key=key, forward_batch=fb))
            task("target_forward", ("draft_forward", "target_metadata"))
            main.tail.run()
            self.assertIn("target_forward", completed)
            draft.reset()
            self.assertIsNone(draft.ready_event)
            self.assertIs(draft._capture_stream, aux)

    def test_failed_metadata_prep_does_not_publish_a_ready_event(self):
        with patch.object(
            glue_mod, "create_device_event", side_effect=lambda _: _Event(self.npu)
        ):
            glue = glue_mod.MetadataGlueGraph(
                "cpu", capture_stream=_Stream(0), publish_ready=True
            )

            def fail(fb):
                raise RuntimeError("metadata prep failed")

            backend = SimpleNamespace(
                attn_backend_list=None,
                requires_eager_metadata=False,
                init_forward_metadata_out_graph=fail,
            )
            with self.assertRaisesRegex(RuntimeError, "metadata prep failed"):
                glue.run(backend, None, "decode")
            self.assertIsNone(glue.ready_event)

    def test_prefetch_and_projection_share_fifo_without_losing_consumer_fences(self):
        for shared, kv_overlap, side_first in (
            (False, True, False),
            (True, True, False),
            (True, True, True),
            (True, False, False),
        ):
            with self.subTest(
                shared=shared, kv_overlap=kv_overlap, side_first=side_first
            ):
                aux_stream._stream_for_device.cache_clear()
                self.npu.current = _Stream(0)
                self.npu.created.clear()
                self._run_forward(shared, kv_overlap, side_first)

    def _run_forward(self, shared, kv_overlap, side_first):
        npu, ready, executed = self.npu, set(), []
        main = npu.current
        manager = engram_offload.EngramOffloadManager(None, 1, 0, 0, [], [0])
        ids = torch.zeros((2, 1), dtype=torch.int64)

        def enqueue(label, requires=()):
            def complete():
                self.assertTrue(set(requires) <= ready, (label, ready))
                ready.add(label)
                executed.append(label)

            npu.current.enqueue(complete)

        def backend(label):
            b = engram_offload.NpuEngramOffloadBackend.__new__(
                engram_offload.NpuEngramOffloadBackend
            )
            b._manager = manager
            b._finalized = True
            b._mapped_bases = None
            b._buffers = SimpleNamespace(capacity=ids.numel())
            b._pending = None

            def gather_now(indices):
                enqueue(label, ("hash",))
                return SimpleNamespace(label=label)

            b._gather_now = gather_now
            return b

        first, second = backend("engram1"), backend("engram2")
        deep_gemm = types.ModuleType("deep_gemm")

        def gemm(*args, **kwargs):
            args[-1].zero_()
            enqueue("projection")

        deep_gemm.bf16_gemm_nt = deep_gemm.fp8_gemm_nt = gemm
        quant = types.ModuleType("tile_kernels.quant")
        quant.norm_forward_and_per_token_cast = lambda x, *a, **kw: (
            x,
            None,
            None,
            None,
        )

        def transform(heads, width, rotary_dim, eps, store, *args):
            def kernel(**kwargs):
                enqueue("kv" if store else "index_q", ("projection",))

            return kernel

        layer = SimpleNamespace(
            indexer=SimpleNamespace(n_heads=1, index_head_dim=128, rope_head_dim=2),
            q_lora_rank=4,
            head_dim=4,
            n_local_heads=1,
            _dsa_head_weight=None,
            _v41f_qkv_w=None,
            _v41f_qb_w=None,
            _v41f_cos_sin=torch.zeros(2, 2),
            kv_norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
            q_norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
        )
        with (
            envs.SGLANG_OPT_NPU_DSV41_SHARE_AUX_STREAM.override(shared),
            patch.dict(
                sys.modules, {"deep_gemm": deep_gemm, "tile_kernels.quant": quant}
            ),
            patch.object(projection, "_transform", side_effect=transform),
            patch.object(
                projection, "decode_fast_path_enabled", return_value=kv_overlap
            ),
        ):
            enqueue("hash")
            self.assertTrue(first.prefetch(ids))
            self.assertTrue(second.prefetch(ids))
            prefetch_stream = manager.prefetch_stream(ids.device)
            out = first.gather(ids)
            enqueue("consume_first", (out.label,))
            projection.split_dsa_projection(
                layer,
                torch.zeros(2, 4),
                None,
                torch.zeros(2, dtype=torch.int64),
                torch.zeros(2, dtype=torch.int32),
                torch.zeros(1, 128, 1, 4),
            )
            enqueue("attention", ("kv", "index_q"))
            out = second.gather(ids)
            enqueue("consume_second", (out.label,))
            # Executing only the main tail must drain all required side work.
            # Missing waits produce stale reads; a wrong FIFO can form a cycle.
            if side_first:
                prefetch_stream.tail.run()
            main.tail.run()
            self.assertIn("attention", ready)
            self.assertIn("consume_second", ready)
            if shared and kv_overlap:
                self.assertIs(
                    prefetch_stream, aux_stream.get_dsv41_aux_stream(ids.device)
                )
                self.assertLess(executed.index("engram2"), executed.index("kv"))
            self.assertEqual(len(npu.created), 2 if not shared and kv_overlap else 1)
            # A second capture/eager use retains the same resource.
            self.assertIs(prefetch_stream, manager.prefetch_stream(ids.device))


if __name__ == "__main__":
    unittest.main()
