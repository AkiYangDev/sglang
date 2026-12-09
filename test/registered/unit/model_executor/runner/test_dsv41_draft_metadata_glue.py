"""The DSpark draft runner's metadata prep through the glue graph. Only a backend that declares its prep host-free accepts it
(the DSV4 backend, then taking the draft block's extend lengths from device
constants), and the runner hands the graph the registry's out_cache_loc slot instead
of the step's own tensor."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import deepseek_v4_backend as dsv4
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as mod
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _backend(**overrides):
    backend = dsv4.DeepseekV4AttnBackend.__new__(dsv4.DeepseekV4AttnBackend)
    fields = dict(
        is_dspark_draft=True,
        trtllm_attn=False,
        online_c128_mtp=SimpleNamespace(enabled=lambda: False),
        token_to_kv_pool=SimpleNamespace(request_window=None),
        draft_metadata_glued=False,
        _draft_extend_lens={},
    )
    fields.update(overrides)
    for name, value in fields.items():
        setattr(backend, name, value)
    return backend


def _parallel(cp=1):
    return mock.patch.object(
        dsv4, "get_parallel", return_value=SimpleNamespace(attn_cp_size=cp)
    )


class TestHostFreeDraftPrep(CustomTestCase):
    def test_the_audited_setup_accepts_and_glues(self):
        backend = _backend()
        with _parallel():
            self.assertEqual(backend.glue_draft_metadata(), "")
        self.assertTrue(backend.draft_metadata_glued)

    def test_every_other_setup_says_why(self):
        cases = {
            "not the DSpark draft runner": dict(is_dspark_draft=False),
            "host sequence lengths": dict(needs_cpu_seq_lens=True),
            "trtllm-gen attention": dict(trtllm_attn=True),
            "online c128 MTP": dict(
                online_c128_mtp=SimpleNamespace(enabled=lambda: True)
            ),
            "a request window": dict(
                token_to_kv_pool=SimpleNamespace(request_window=object())
            ),
        }
        for why, overrides in cases.items():
            backend = _backend(**overrides)
            with _parallel(), self.subTest(why=why):
                self.assertEqual(backend.glue_draft_metadata(), why)
                self.assertFalse(backend.draft_metadata_glued)
        with _parallel(cp=2):
            self.assertEqual(_backend().glue_draft_metadata(), "context parallelism")


class TestDraftExtendLengths(CustomTestCase):
    def _moving(self, backend):
        moved = []

        def move(values):
            moved.append(list(values))
            return torch.tensor(values, dtype=torch.int32)

        backend._move_to_device = move
        return moved

    def test_glued_keeps_one_constant_per_batch_size(self):
        backend = _backend(draft_metadata_glued=True)
        moved = self._moving(backend)
        first = backend._draft_block_extend_lens([6, 6])
        self.assertIs(backend._draft_block_extend_lens([6, 6]), first)
        backend._draft_block_extend_lens([6])
        self.assertEqual(moved, [[6, 6], [6]])
        self.assertEqual(first.tolist(), [6, 6])

    def test_glued_refuses_a_new_constant_inside_a_capture(self):
        backend = _backend(draft_metadata_glued=True)
        self._moving(backend)
        backend._draft_block_extend_lens([6])
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            # a warm-up made this one: the capture reads it by address
            backend._draft_block_extend_lens([6])
            with self.assertRaisesRegex(RuntimeError, "first seen inside"):
                backend._draft_block_extend_lens([6, 6])


class TestGlueCaptureFailure(CustomTestCase):
    def _run_through_capture(self, glue):
        backend = mock.Mock(attn_backend_list=None, requires_eager_metadata=False)
        with (
            mock.patch("torch.cuda.Stream"),
            mock.patch("torch.cuda.CUDAGraph"),
            mock.patch("torch.cuda.graph", side_effect=RuntimeError("host read")),
        ):
            for _ in range(glue.NUM_WARMUP + 1):
                glue.run(backend, fb_view=None, key=1)

    def test_strict_raises(self):
        glue = MetadataGlueGraph("cpu", strict=True)
        with self.assertRaisesRegex(RuntimeError, "host read"):
            self._run_through_capture(glue)
        self.assertFalse(glue.disabled)


def _runner(*, draft=True, backend=None):
    runner = mod.DecodeCudaGraphRunner.__new__(mod.DecodeCudaGraphRunner)
    runner.model_runner = SimpleNamespace(is_draft_worker=draft)
    runner.attn_backend = backend if backend is not None else _backend()
    return runner


class TestRunnerGluesTheDraft(CustomTestCase):
    def test_npu_draft_glue_distinguishes_live_counts_within_bucket(self):
        """A captured padding mask must not discard a newly live request row."""
        runner = _runner()
        runner.device = "npu:0"
        runner.capture_forward_mode = mod.ForwardMode.TARGET_VERIFY
        runner._draft_metadata_glue = True
        runner._early_verify_metadata = None
        mode = str(mod.ForwardMode.TARGET_VERIFY)
        # All three batches use one forward graph bucket, but their metadata
        # graphs capture different host-scalar raw batch sizes.
        keys = [runner._glue_key(4, mode, None, raw_bs=raw_bs) for raw_bs in (2, 3, 4)]
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(keys[-1], runner._glue_key(4, mode, None))
        self.assertEqual(keys[0], runner._glue_key(4, mode, None, raw_bs=2))

    def test_other_glue_paths_keep_their_existing_keys(self):
        """Draft padding keys must not split CUDA or early target variants."""
        for device, draft in (("cuda:0", True), ("npu:0", False)):
            with self.subTest(device=device, draft=draft):
                runner = _runner(draft=draft)
                runner.device = device
                runner.capture_forward_mode = mod.ForwardMode.TARGET_VERIFY
                runner._draft_metadata_glue = draft
                runner._early_verify_metadata = None if draft else object()
                mode = str(mod.ForwardMode.TARGET_VERIFY)
                variant = next(iter(mod.DSV41_EARLY_VERIFY_VARIANTS))
                full = runner._glue_key(4, mode, variant)
                self.assertEqual(full, runner._glue_key(4, mode, variant, raw_bs=2))
                self.assertEqual(full, runner._glue_key(4, mode, variant, raw_bs=4))
                if not draft:
                    self.assertEqual(full[-1], "early")
                    for sibling in mod.DSV41_EARLY_VERIFY_VARIANTS:
                        self.assertEqual(full, runner._glue_key(4, mode, sibling))

    def test_the_glue_reads_the_registry_slot(self):
        runner = _runner()
        runner.buffers = SimpleNamespace(out_cache_loc=torch.arange(16))
        step_own = torch.arange(100, 106)
        view = SimpleNamespace(out_cache_loc=step_own)
        runner._draft_metadata_glue = False
        runner._glue_draft_inputs(view, 6)
        self.assertIs(view.out_cache_loc, step_own)
        runner._draft_metadata_glue = True
        runner._glue_draft_inputs(view, 6)
        slot = view.out_cache_loc
        self.assertEqual(slot.data_ptr(), runner.buffers.out_cache_loc.data_ptr())
        self.assertEqual(slot.shape, step_own.shape)
        runner._glue_draft_inputs(view, 8)
        self.assertEqual(view.out_cache_loc.shape, (8,))
        idle = SimpleNamespace(out_cache_loc=None)
        runner._glue_draft_inputs(idle, 0)
        self.assertIsNone(idle.out_cache_loc)


if __name__ == "__main__":
    unittest.main()
