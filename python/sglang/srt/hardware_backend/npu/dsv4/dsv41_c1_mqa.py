"""C1 sparse scoring for the V4.1 layers that share a cache and candidate set."""

import functools
import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.srt.hardware_backend.npu.dsv4.dsv41_paged_mqa_metadata import (
    expand_index_page_row,
    query_owner_and_length,
)
from sglang.srt.model_executor.forward_context import get_forward_context


logger = logging.getLogger(__name__)


@functools.cache
def c1_mqa_ops():
    try:
        from deep_gemm import (
            fp8_fp4_paged_sparse_mqa_logits,
            get_paged_sparse_mqa_logits_metadata,
        )
        from deep_select.interface import topk
    except (ImportError, OSError) as exc:
        logger.warning("C1 DeepGEMM indexer unavailable; retaining QSLI: %s", exc)
        return None
    logger.info("C1 Decode/Verify indexer using DeepGEMM and DeepSelect")
    return fp8_fp4_paged_sparse_mqa_logits, get_paged_sparse_mqa_logits_metadata, topk


@triton.jit(
    do_not_specialize=[
        "requests", "page_cols", "page_stride", "page_col_stride", "block_cols"
    ]
)
def _prepare_c1_rows(
    final_lens,
    cu_query_lens,
    pages,
    candidates,
    counts,
    causal_lens,
    owners,
    row_pages,
    compact_lens,
    requests,
    page_cols,
    page_stride,
    page_col_stride,
    block_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    owner, live, length = query_owner_and_length(
        row, final_lens, cu_query_lens, requests
    )
    tl.store(owners + row, owner)
    tl.store(causal_lens + row, length)

    count = tl.load(counts + row)
    last = tl.load(candidates + row * block_cols + count - 1, count > 0, -1)
    # Only the newest logical block can be incomplete. For QLI candidates it
    # can also be absent. Sorting places a selected partial block at the end.
    tail = (count > 0) & (last == (length - 1) // BLOCK)
    missing = (BLOCK - length % BLOCK) % BLOCK
    compact = count * BLOCK - tl.where(tail, missing, 0)
    tl.store(compact_lens + row, tl.where(live, compact, 0))

    expand_index_page_row(
        pages, row_pages, row, owner, live, page_cols, page_stride, page_col_stride
    )


@triton.jit(do_not_specialize=["block_cols", "k", "row_stride"])
def _restore_logical_ids(
    ids, candidates, block_cols, k, row_stride, BLOCK: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    ptr = ids + row * row_stride + col
    compact = tl.load(ptr, col < k, -1)
    picked = compact >= 0
    block = tl.load(candidates + row * block_cols + compact // BLOCK, picked, 0)
    result = tl.where(picked, block * BLOCK + compact % BLOCK, -1)
    tl.store(ptr, result, col < k)


class _C1Plan(NamedTuple):
    blocks: torch.Tensor
    compact_lens: torch.Tensor
    schedule: torch.Tensor


class _C1PlanState(NamedTuple):
    forward: object
    candidates: torch.Tensor
    packed_cache: torch.Tensor
    plan: _C1Plan


def _prepare_plan(
    make_schedule, final_lens, cu_query_lens, page_table,
    candidate_indices, candidate_lengths, page_size, block_size,
):
    blocks = candidate_indices.squeeze(1)
    rows, block_cols = blocks.shape
    counts = candidate_lengths.reshape(rows, 1)
    slots = torch.arange(block_cols, device=blocks.device, dtype=torch.int32)
    # Native QLI returns candidate IDs in score order. DeepGEMM expects the
    # active prefix in logical order, with any padding outside that prefix.
    padded_blocks = blocks.masked_fill(slots >= counts, torch.iinfo(torch.int32).max)
    sorted_blocks = padded_blocks.sort(dim=1).values
    page_cols = page_table.shape[1]
    causal_lens = final_lens.new_empty(rows, dtype=torch.int32)
    owners = final_lens.new_empty(rows, dtype=torch.int32)
    row_pages = page_table.new_empty((rows, page_cols))
    compact_lens = final_lens.new_empty(rows, dtype=torch.int32)
    _prepare_c1_rows[(rows,)](
        final_lens, cu_query_lens, page_table, sorted_blocks, counts,
        causal_lens, owners, row_pages, compact_lens,
        final_lens.numel(), page_cols, page_table.stride(0), page_table.stride(1),
        block_cols, block_size,
        num_warps=1,
    )
    schedule = make_schedule(
        causal_lens, row_pages, owners, page_size, sorted_blocks, torch.int8, block_size
    )
    return _C1Plan(sorted_blocks, compact_lens, schedule)


def c1_decode_topk(
    metadata, q, scales, weights, packed_cache, page_size, final_lens,
    candidate_indices, candidate_lengths, block_size, k,
):
    """Gather candidate KV once and score it with each consumer layer's own Q."""
    score, make_schedule, select = c1_mqa_ops()
    rows, heads, width = q.shape
    if rows == 0:
        return final_lens.new_empty((0, k), dtype=torch.int32)
    scope = get_forward_context()
    state = getattr(metadata, "dsv41_c1_mqa_plan", None)
    # DeepGEMM caches the selected K bytes on the first scoring call. Reuse
    # requires the same source cache and candidate set within one forward.
    if (
        state is None
        or state.forward is not scope
        or state.candidates is not candidate_indices
        or state.packed_cache is not packed_cache
    ):
        plan = _prepare_plan(
            make_schedule, final_lens, metadata.actual_seq_lengths_q_pa,
            metadata.c1_index_page_table, candidate_indices, candidate_lengths,
            page_size, block_size,
        )
        metadata.dsv41_c1_mqa_plan = _C1PlanState(
            scope, candidate_indices, packed_cache, plan
        )
    else:
        plan = state.plan
    q_packed = q.view(torch.int8).unsqueeze(1)
    q_scales = scales.view(rows, 1, heads, -1).view(torch.int16)
    block_cols = plan.blocks.shape[1]
    logits = score(
        (q_packed, q_scales), packed_cache.view(-1, page_size, 1, width + 4),
        weights, plan.schedule, block_cols, block_size,
    )
    _, indices = select(
        logits, k, end=plan.compact_lens, indices_type=torch.int32,
        sorted_index=True, idx_oob_fill_value=-1, return_value=False,
    )
    _restore_logical_ids[(rows,)](
        indices, plan.blocks, block_cols, k, indices.stride(0), block_size,
        triton.next_power_of_2(k), num_warps=1,
    )
    return indices
