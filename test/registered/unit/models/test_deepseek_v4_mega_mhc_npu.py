"""NPU decode dispatch and shifted pre-mix propagation for DeepSeek-V4.1."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNpuMegaMhc(unittest.TestCase):
    def setUp(self):
        self.cfg = mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False)
        self.y = torch.zeros(4, 5120, dtype=torch.bfloat16)
        self.addCleanup(mhc._has_npu_mega_mhc.cache_clear)
        mhc._has_npu_mega_mhc.cache_clear()

    def test_optional_provider(self):
        for provider in (
            None,
            SimpleNamespace(),
            SimpleNamespace(mega_mhc=Mock(), get_num_sms=lambda: 28),
        ):
            with patch.dict(sys.modules, deep_gemm=provider):
                mhc._has_npu_mega_mhc.cache_clear()
                self.assertFalse(mhc._has_npu_mega_mhc())

    def test_dispatch(self):
        flag = envs.SGLANG_NPU_DSV41_MEGA_MHC_DECODE
        with (
            patch.object(mhc, "is_npu_arch35", return_value=True),
            patch.object(mhc, "is_batch_invariant_mode_enabled", return_value=False),
            patch.object(mhc, "_has_npu_mega_mhc", return_value=True) as available,
            flag.override(False),
        ):
            self.assertFalse(mhc._can_use_npu_decode_mhc(self.cfg, self.y))
            available.assert_not_called()
            with flag.override(True):
                self.assertTrue(mhc._can_use_npu_decode_mhc(self.cfg, self.y))
                for cfg in (
                    self.cfg._replace(cp_prefill=True),
                    self.cfg._replace(pre_from_prev=False),
                    self.cfg._replace(hidden=4096),
                ):
                    self.assertFalse(mhc._can_use_npu_decode_mhc(cfg, self.y))

    def test_decode_carries_previous_pre_and_reuses_next_stats(self):
        cfg = self.cfg
        norm = SimpleNamespace(weight=torch.ones(5120), variance_epsilon=1e-20)
        hc = mhc.HcSubLayer(cfg, Mock(), Mock(), Mock(), norm)
        boundary = mhc.HcNextBoundary(norm, False, True, hc)
        residual = torch.zeros(4, 4, 5120, dtype=torch.bfloat16)
        pre, post, comb = torch.rand(4, 4), torch.rand(4, 4), torch.rand(4, 4, 4)
        stats = (pre.clone(), post.clone(), comb.clone())
        normalized = torch.ones_like(self.y)
        with (
            patch.object(mhc, "_is_npu", True),
            patch.object(mhc, "_is_hip", False),
            patch.object(mhc, "_can_use_npu_decode_mhc", return_value=True),
            patch.object(mhc, "_can_use_mega_mhc", return_value=False),
            patch.object(
                mhc, "get_platform", return_value=SimpleNamespace(is_blackwell=False)
            ),
            patch.object(mhc, "post", return_value=residual),
            patch.object(
                mhc, "mhc_mega_boundary", return_value=(residual, normalized, stats)
            ) as fused,
        ):
            for nxt in (
                None,
                boundary._replace(extend=True),
                boundary._replace(norm_fusable=False),
            ):
                mhc._post_fusion(hc, self.y, residual, (pre, post, comb), nxt)
            fused.assert_not_called()
            state = mhc._post_fusion(hc, self.y, residual, (pre, post, comb), boundary)
            self.assertIs(fused.call_args.args[2], pre)
            self.assertIs(state.pre, pre)
            self.assertIs(state.stats, stats)
            self.assertIs(mhc.combine(hc, state), normalized)


if __name__ == "__main__":
    unittest.main()
