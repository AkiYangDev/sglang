# SPDX-License-Identifier: Apache-2.0
"""Batch-owned storage for serial V4.1 Prefill projections."""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.npu.extra_ops_loader import OpLibSpec, TorchOpLoader


_OPS = TorchOpLoader(
    OpLibSpec(
        name="Ascend V4.1 Q workspace",
        so_env="SGLANG_NPU_MXFP8_Q_OUT_LIBRARY",
        namespace="sgl_ascend_mxfp8",
        required_ops=("matmul_out",),
        pre_load_imports=("torch_npu",),
    )
)
_MIN_ROWS = 8192
_MAX_OUTPUT_BYTES = 512 << 20
_CANN_WORKSPACE_BYTES = 32 << 20


class Dsv41ProjectionWorkspace:
    """Reuse Q-sized storage for serial projections within one model forward.

    Each returned view aliases the same allocation. Its consumer must finish
    on the owning stream before another projection borrows the storage.
    """

    def __init__(self, query_width: int):
        self.query_width = query_width
        self.output: torch.Tensor | None = None
        self.scratch: torch.Tensor | None = None
        self.stream = None

    def project(self, linear, activation, width):
        if (
            activation.ndim != 2
            or activation.dtype != torch.bfloat16
            or not activation.is_contiguous()
            or linear.bias is not None
            or torch.npu.is_current_stream_capturing()
        ):
            return None
        rows, inner = activation.shape
        if (
            rows < _MIN_ROWS
            or width > self.query_width
            or rows * self.query_width * activation.element_size() > _MAX_OUTPUT_BYTES
            or inner % 64
        ):
            return None

        weight = linear.weight
        weight_scale = getattr(linear, "weight_scale_inv", None)
        if weight_scale is None or weight.dtype != torch.float8_e4m3fn:
            return None
        groups = inner // 64
        if weight.shape == (inner, width):
            weight = weight.T
        if weight_scale.shape == (groups, width, 2):
            weight_scale = weight_scale.transpose(0, 1)
        if weight_scale.shape == (width, 2 * groups) and weight_scale.is_contiguous():
            weight_scale = weight_scale.view(width, groups, 2)
        if (
            weight.shape != (width, inner)
            or not weight.is_contiguous()
            or weight_scale.shape != (width, groups, 2)
            or not weight_scale.is_contiguous()
            or weight_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        ):
            return None

        stream = torch.npu.current_stream(activation.device)
        if self.output is None:
            _OPS.initialize()
            # Both outputs die on this stream before the next projection.
            # Allocate once for the wider Q projection, then take flat views.
            self.output = activation.new_empty(rows * self.query_width)
            self.scratch = torch.empty(
                _CANN_WORKSPACE_BYTES, device=activation.device, dtype=torch.uint8
            )
            self.stream = stream
        elif self.output.numel() != rows * self.query_width or self.stream != stream:
            return None

        out = self.output[:rows * width].view(rows, width)
        quantized, scale = torch.ops.npu.npu_dynamic_mx_quant(
            activation, dst_type=torch.float8_e4m3fn
        )
        torch.ops.sgl_ascend_mxfp8.matmul_out(
            quantized,
            weight,
            scale.view(torch.float8_e8m0fnu),
            weight_scale.view(torch.float8_e8m0fnu),
            self.scratch,
            out,
        )
        return out
