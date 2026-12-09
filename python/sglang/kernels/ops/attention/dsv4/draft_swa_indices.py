"""Build physical FlashMLA slots for a block-noncausal DSpark window."""

import torch
import triton
import triton.language as tl


@triton.jit
def _build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots_out,
    lengths_out,
    positions,
    swa_loc_out,
    actual_seq_lengths_kv_out,
    batch_size,
    page_row_stride,
    num_pages,
    WINDOW: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SPARSE_WIDTH: tl.constexpr,
    RING_SIZE: tl.constexpr,
    FUSED_METADATA: tl.constexpr,
):
    query = tl.program_id(0)
    request = query // DRAFT_WIDTH
    live = request < batch_size
    columns = tl.arange(0, SPARSE_WIDTH)
    prefix_len = tl.load(seq_lens + request, mask=live, other=0).to(tl.int32)
    start = tl.maximum(prefix_len - WINDOW, 0)
    if RING_SIZE or valid_from is not None:
        pool_slot = tl.load(req_pool_indices + request, mask=live, other=0)
    if valid_from is not None:
        start = tl.maximum(
            start, tl.load(valid_from + pool_slot, mask=live, other=0).to(tl.int32)
        )
    window_len = tl.maximum(prefix_len - start, 0)
    length = tl.where(prefix_len > 0, window_len + DRAFT_WIDTH, 0)

    # Every query in the draft block sees the same prefix window and block.
    position = tl.where(
        columns < window_len, start + columns, prefix_len + columns - window_len
    )
    valid = columns < length
    if RING_SIZE:
        # Positions are nonnegative. Bound them in tokens without translating
        # them to logical pages, then wrap within the selected request's ring.
        valid &= position < num_pages * PAGE_SIZE
        slot = pool_slot.to(tl.int32) * RING_SIZE + position % RING_SIZE
        physical = tl.where(valid & (pool_slot >= 0), slot, -1)
    else:
        logical_page = position // PAGE_SIZE
        page = tl.load(
            page_table + request * page_row_stride + logical_page,
            mask=valid & (logical_page < num_pages),
            other=-1,
        )
        physical = tl.where(page >= 0, page * PAGE_SIZE + position % PAGE_SIZE, -1)
    tl.store(slots_out + query * SPARSE_WIDTH + columns, physical)
    tl.store(lengths_out + query, length)

    if FUSED_METADATA:
        # The writer's slot map covers the entire captured bucket, including
        # padded rows. Unlike the reader above it uses each row's supplied
        # position and request slot, exactly as ring_row_loc does.
        write_request = tl.load(req_pool_indices + request).to(tl.int64)
        write_position = tl.load(positions + query).to(tl.int64)
        tl.store(
            swa_loc_out + query,
            write_request * RING_SIZE + write_position % RING_SIZE,
        )
        # Match the replay's zero-padded int32 lengths and clamp. Only one
        # query writes each request scalar; no cross-program write races.
        if query % DRAFT_WIDTH == 0:
            actual_kv = tl.where(prefix_len > 0, prefix_len + DRAFT_WIDTH, prefix_len)
            tl.store(actual_seq_lengths_kv_out + request, tl.maximum(actual_kv, 1))


def build_draft_swa_slots(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_from: torch.Tensor | None,
    page_table: torch.Tensor,
    slots_out: torch.Tensor,
    lengths_out: torch.Tensor,
    *,
    window: int,
    draft_width: int,
    page_size: int,
    ring_size: int = 0,
    positions: torch.Tensor | None = None,
    swa_loc_out: torch.Tensor | None = None,
    actual_seq_lengths_kv_out: torch.Tensor | None = None,
    raw_batch_size: int | None = None,
) -> None:
    """Fill [queries, 1, sparse_width] slots and [queries, 1] lengths in place.

    The graph bucket owns both output buffers. The live sequence lengths exclude
    request padding. Extra query rows get zero length and only -1 slots.
    With a direct ring, only the captured page capacity is needed from the
    table. Otherwise the kernel reads the per-request physical pages.

    With all three metadata tensors supplied, also refresh the direct-ring
    writer slots and int32 attention lengths in this launch. This mode serves
    static, ratio-less Draft replay with contiguous bucket-sized buffers.
    ``raw_batch_size`` masks dirty padded sequence lengths; padded writer slots
    still use the supplied request ids and positions, matching the eager path.
    No metadata tensors are allocated and no input values are read on the host.
    """
    metadata = (positions, swa_loc_out, actual_seq_lengths_kv_out)
    fused = any(tensor is not None for tensor in metadata)
    raw_bs = seq_lens.numel() if raw_batch_size is None else int(raw_batch_size)
    if raw_bs < 0 or raw_bs > min(seq_lens.numel(), req_pool_indices.numel()):
        raise ValueError("raw_batch_size must fit the sequence and request buffers")
    if fused:
        if not all(tensor is not None for tensor in metadata) or ring_size <= 0:
            raise ValueError(
                "fused draft metadata requires all three buffers and a ring"
            )
        rows = slots_out.shape[0]
        if (
            draft_width <= 0
            or rows % draft_width
            or raw_bs > rows // draft_width
            or req_pool_indices.numel() != rows // draft_width
            or positions.numel() != rows
            or swa_loc_out.numel() != rows
            or actual_seq_lengths_kv_out.numel() != rows // draft_width
            or slots_out.ndim != 3
            or slots_out.shape[1] != 1
            or lengths_out.numel() != rows
        ):
            raise ValueError(
                "fused draft metadata requires matching static bucket shapes"
            )
        tensors = (seq_lens, req_pool_indices, slots_out, lengths_out, *metadata)
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise ValueError("fused draft metadata requires contiguous buffers")
        if any(tensor.device != seq_lens.device for tensor in tensors):
            raise ValueError("fused draft metadata buffers must share a device")
        if (
            seq_lens.dtype not in (torch.int32, torch.int64)
            or req_pool_indices.dtype not in (torch.int32, torch.int64)
            or positions.dtype not in (torch.int32, torch.int64)
            or swa_loc_out.dtype != torch.int64
            or actual_seq_lengths_kv_out.dtype != torch.int32
            or slots_out.dtype != torch.int32
            or lengths_out.dtype != torch.int32
        ):
            raise ValueError("unsupported fused draft metadata buffer dtype")
    if slots_out.shape[0] == 0:
        return
    _build_draft_swa_slots[(slots_out.shape[0],)](
        seq_lens,
        req_pool_indices,
        valid_from,
        None if ring_size else page_table,
        slots_out,
        lengths_out,
        positions,
        swa_loc_out,
        actual_seq_lengths_kv_out,
        raw_bs,
        0 if ring_size else page_table.stride(0),
        page_table.shape[1],
        window,
        draft_width,
        page_size,
        slots_out.shape[-1],
        ring_size,
        fused,
    )
