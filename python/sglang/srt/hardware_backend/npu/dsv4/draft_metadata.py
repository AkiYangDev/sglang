"""Metadata replay for the ratio-less, direct-ring 528B Draft reader."""

from sglang.srt.environ import envs


def refresh_direct_draft_metadata(backend, forward_batch) -> bool:
    """Fuse the Draft lengths, SWA write locations and physical read slots.

    This layout has no compression/window metadata or library dispatch table.
    Other layouts retain the generic refresh pipeline. Run before constructing
    its replay context: deriving live/final lengths there would launch the
    very zero/cast/add operations this path replaces.
    """
    if not envs.SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED.get():
        return False
    if getattr(backend, "_draft_glue_failed", False):
        return False
    if not (
        backend._is_dspark_draft_worker
        and backend._dsv4_is_v41_model
        and backend._draft_uses_528b
        and backend._draft_direct_swa_ring_size
        and not backend._dsv4_has_low_ratio
        and not backend._dsv4_has_c4
        and not backend._dsv4_has_c128
        and forward_batch.forward_mode.is_target_verify()
    ):
        return False
    runtime_mode = (
        getattr(forward_batch, "actual_forward_mode", None)
        or forward_batch.forward_mode
    )
    if runtime_mode.is_idle() or forward_batch.ragged_verify_layout is not None:
        return False
    fm = backend.forward_metadata
    if (
        getattr(fm, "request_window_layout", None) is not None
        or getattr(fm, "dsv4_cycle_state_block_table", None) is not None
        or getattr(fm, "dsv4_explicit_state_block_tables", {})
        or getattr(fm, "dsv41_live_mask_buf", None) is not None
    ):
        return False
    bs = int(forward_batch.batch_size)
    width = int(backend._dsv4_graph_tokens_per_req)
    raw_bs = bs - int(getattr(forward_batch, "num_padding", 0) or 0)
    if not (bs > 0 and 0 <= raw_bs <= bs):
        return False
    if any(
        tensor is None
        for tensor in (
            forward_batch.positions,
            fm.swa_loc,
            fm.actual_seq_lengths_kv,
            fm.ori_sparse_indices,
            fm.ori_topk_length,
            fm.swa_page_table,
        )
    ):
        return False
    if (
        forward_batch.positions.numel() != bs * width
        or forward_batch.req_pool_indices.numel() < bs
        or forward_batch.seq_lens.numel() < raw_bs
        or fm.swa_loc.numel() != bs * width
        or fm.actual_seq_lengths_kv.numel() != bs
        or fm.ori_sparse_indices.shape[0] != bs * width
    ):
        return False

    from sglang.kernels.ops.attention.dsv4.draft_swa_indices import (
        build_draft_swa_slots,
    )

    build_draft_swa_slots(
        forward_batch.seq_lens,
        forward_batch.req_pool_indices,
        getattr(backend.token_to_kv_pool, "swa_valid_from", None),
        fm.swa_page_table,
        fm.ori_sparse_indices,
        fm.ori_topk_length,
        window=backend._dsv4_sliding_window_size,
        draft_width=width,
        page_size=backend.page_size,
        ring_size=backend._draft_direct_swa_ring_size,
        positions=forward_batch.positions,
        swa_loc_out=fm.swa_loc,
        actual_seq_lengths_kv_out=fm.actual_seq_lengths_kv,
        raw_batch_size=raw_bs,
    )
    fm.dsv41_draft_glue_filled = True
    return True
