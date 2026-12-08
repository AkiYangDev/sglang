import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.engram import _engram_gate_fused_supported
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestEngramGateDispatch(unittest.TestCase):
    def test_worker_roles_and_prefill_limit(self):
        with patch.dict("os.environ", SGLANG_NPU_ENGRAM_GATE_FUSED_MAX_TOKENS="16"):
            for role in ("null", "decode", "prefill"):
                with patch("sglang.srt.layers.engram.get_disagg") as get_disagg:
                    get_disagg.return_value.disaggregation_mode = role
                    for mode, rows, expected in (
                        (ForwardMode.DECODE, 32, role in ("null", "decode")),
                        (ForwardMode.TARGET_VERIFY, 32, role in ("null", "decode")),
                        (ForwardMode.EXTEND, 16, role == "null"),
                        (ForwardMode.EXTEND, 17, False),
                        (ForwardMode.IDLE, 32, False),
                    ):
                        with self.subTest(role=role, mode=mode, rows=rows):
                            batch = SimpleNamespace(forward_mode=mode)
                            x = torch.empty((rows, 4, 5120), device="meta")
                            self.assertEqual(
                                _engram_gate_fused_supported(batch, x), expected
                            )
