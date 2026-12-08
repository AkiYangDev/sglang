"""Ascend V4.1 C2 index scoring over block-wide FP4 Index-K pages."""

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
def dense_mqa_ops():
    from deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata
    from deep_select.interface import topk

    return fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata, topk


@functools.cache
def c2_mqa_ops():
    """Resolve the optional device bindings before choosing the cache layout."""
    try:
        ops = dense_mqa_ops()
    except (ImportError, OSError) as exc:
        logger.warning("C2 DeepGEMM indexer unavailable; retaining QLI: %s", exc)
        return None
    logger.info("C2 Decode/Verify indexer using DeepGEMM and DeepSelect")
    return ops


@triton.jit(
    do_not_specialize=["requests", "page_cols", "page_stride", "page_col_stride"]
)
def _prepare_dense_rows(
    final_lens,
    cu_query_lens,
    pages,
    row_lens,
    row_requests,
    row_pages,
    requests,
    page_cols,
    page_stride,
    page_col_stride,
    COMPRESS_RATIO: tl.constexpr,
):
    row = tl.program_id(0)
    owner, live, visible = query_owner_and_length(
        row, final_lens, cu_query_lens, requests
    )
    # Verify appends several queries from the same request. A row can only
    # see groups completed by its own position, including that position.
    tl.store(row_lens + row, visible // COMPRESS_RATIO)
    # Padding has its own request ID. DeepGEMM groups adjacent equal IDs
    # and takes the last row's length, so padding cannot share ID 0.
    tl.store(row_requests + row, owner)

    expand_index_page_row(
        pages, row_pages, row, owner, live, page_cols, page_stride, page_col_stride
    )


class _DensePlan(NamedTuple):
    lengths: torch.Tensor
    requests: torch.Tensor
    page_table: torch.Tensor
    schedule: torch.Tensor


class _C2PlanState(NamedTuple):
    forward: object
    metadata: object
    plan: _DensePlan


def prepare_dense_rows(
    final_lens: torch.Tensor,
    cu_query_lens: torch.Tensor,
    page_table: torch.Tensor,
    rows: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-query causal lengths and logical request-page mapping."""
    pages = page_table.shape[1]
    lengths = final_lens.new_empty((rows, 1), dtype=torch.int32)
    owners = final_lens.new_empty(rows, dtype=torch.int32)
    tables = final_lens.new_empty((rows, pages), dtype=torch.int32)
    if rows:
        _prepare_dense_rows[(rows,)](
            final_lens,
            cu_query_lens,
            page_table,
            lengths,
            owners,
            tables,
            final_lens.numel(),
            pages,
            page_table.stride(0),
            page_table.stride(1),
            compress_ratio,
            num_warps=1,
        )
    return lengths, owners, tables


def prepare_dense_plan(
    make_schedule, final_lens, metadata, page_table, rows, heads, compress_ratio
):
    lengths, requests, pages = prepare_dense_rows(
        final_lens, metadata.actual_seq_lengths_q_pa, page_table, rows, compress_ratio
    )
    return _DensePlan(lengths, requests, pages, make_schedule(lengths, heads, requests))


def c2_decode_topk(
    forward_batch,
    metadata,
    q: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    packed_cache: torch.Tensor,
    page_size: int,
    final_lens: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Score the C2 index pages and return compressed logical token IDs."""
    score, make_schedule, select = c2_mqa_ops()
    rows, heads, width = q.shape
    if rows == 0:
        return final_lens.new_empty((0, k), dtype=torch.int32)
    scope = get_forward_context()
    state = getattr(forward_batch, "dsv41_c2_mqa_plan", None)
    # Graph warmup and capture share ForwardBatch and metadata, but each runs
    # in a fresh ForwardContext. Allocate the plan inside the captured forward.
    if state is None or state.forward is not scope or state.metadata is not metadata:
        plan = prepare_dense_plan(
            make_schedule,
            final_lens,
            metadata,
            metadata.c2_index_page_table,
            rows,
            heads,
            compress_ratio=2,
        )
        forward_batch.dsv41_c2_mqa_plan = _C2PlanState(scope, metadata, plan)
    else:
        plan = state.plan
    logits = score_index_pages(score, q, scales, weights, packed_cache, page_size, plan)
    return select_logical_topk(select, logits, plan.lengths.view(-1), k)


def score_index_pages(score, q, scales, weights, packed_cache, page_size, plan):
    rows, heads, width = q.shape
    q_data = q.view(torch.int8).unsqueeze(1)
    q_scales = scales.view(rows, 1, heads, 4).view(torch.int16)
    # DeepGEMM's tensor shape describes the bytes per entry. The actual page
    # packs all keys first and then all scales (use_ascend_kv_layout=False).
    return score(
        (q_data, q_scales),
        packed_cache.view(-1, page_size, 1, width + 4),
        weights,
        plan.lengths,
        plan.page_table,
        plan.schedule,
        plan.page_table.shape[1] * page_size,
        indices=plan.requests,
        use_ascend_kv_layout=False,
    )


def select_logical_topk(select, logits, lengths, k):
    select_k = min(k, logits.shape[1])
    _, result = select(
        logits,
        select_k,
        sorted=False,
        end=lengths,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    if select_k < k:
        result = torch.nn.functional.pad(result, (0, k - select_k), value=-1)
    return result
