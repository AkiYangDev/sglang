"""Ascend graph refresh for the DSV4.1 direct SWA ring."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import NPURingWindowLayout


@triton.jit
def _refresh_direct_swa_ring_kernel(
    req_slots,
    positions,
    cache_locs,
    row_req_out,
    positions_out,
    indices_out,
    lengths_out,
    write_locs_out,
    kv_lens_out,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    WINDOW_PAD: tl.constexpr,
    CAPACITY: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SINK_ROW: tl.constexpr,
    BLOCK_R: tl.constexpr,
    WRITE_POS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    valid_row = row < ROWS
    request = row // WIDTH
    req = tl.load(req_slots + request, valid_row, other=0).to(tl.int64)
    pos = tl.load(positions + row, valid_row, other=0).to(tl.int64)
    first_pos = tl.load(positions + request * WIDTH, valid_row, other=0).to(tl.int64)
    loc = tl.load(cache_locs + row, valid_row, other=0)
    live = loc >= PAGE_SIZE
    floor = tl.maximum(first_pos - (WINDOW - 1), 0)
    length = tl.where(live, tl.minimum(tl.maximum(pos - floor + 1, 0), WINDOW), 0)

    ring_base = req * CAPACITY
    offset = pos % CAPACITY
    offset = tl.where(offset < 0, offset + CAPACITY, offset)
    dst = tl.where(live, ring_base + offset, SINK_ROW)

    lookback = tl.arange(0, WINDOW_PAD)
    delta = offset[:, None] - lookback[None, :]
    read = ring_base[:, None] + tl.where(delta < 0, delta + CAPACITY, delta)
    indices = tl.where(lookback[None, :] < length[:, None], read, -1)
    tl.store(
        indices_out + row[:, None] * WINDOW + lookback[None, :],
        indices,
        valid_row[:, None] & (lookback[None, :] < WINDOW),
    )
    tl.store(row_req_out + row, req, valid_row)
    if WRITE_POS:
        tl.store(positions_out + row, pos, valid_row)
    tl.store(lengths_out + row, length, valid_row)
    tl.store(write_locs_out + row, dst, valid_row)
    tl.store(kv_lens_out + request, WIDTH, valid_row & (row % WIDTH == 0))


def refresh_direct_swa_ring_npu(
    req_slots: torch.Tensor,
    positions: torch.Tensor,
    cache_locs: torch.Tensor,
    layout: NPURingWindowLayout,
    *,
    width: int,
    capacity: int,
    page_size: int,
    sink_row: int,
) -> None:
    """Write a fixed-width graph bucket without staging new layout buffers."""
    rows = positions.numel()
    window = layout.indices.shape[1]
    block_rows = 8
    _refresh_direct_swa_ring_kernel[(triton.cdiv(rows, block_rows),)](
        req_slots,
        positions,
        cache_locs,
        layout.req,
        layout.pos,
        layout.indices,
        layout.lengths,
        layout.write_loc,
        layout.kv_lens,
        rows,
        width,
        window,
        max(16, triton.next_power_of_2(window)),
        capacity,
        page_size,
        sink_row,
        block_rows,
        layout.pos.data_ptr() != positions.data_ptr(),
    )
