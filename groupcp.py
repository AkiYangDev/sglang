"""Exchange query rows to make consecutive queries visible to the BF16 indexer."""
import torch
import torch.distributed as dist

def _transpose_rows(x, size, group):
    # Destination j receives queries j, j+size, ... from each source rank.
    # Interleave the received stripes by source rank. This map is its own inverse.
    rows = x.size(0)
    parts = x.reshape(rows // size, size, -1).transpose(0, 1).contiguous()
    received = torch.empty_like(parts)
    dist.all_to_all_single(received, parts, group=group)
    return received.transpose(0, 1).contiguous().view_as(x)

def grouped_candidates(indexer, q, k, w, topk, config, kwargs, parallel):
    n = parallel.attn_cp_size
    rank = parallel.attn_cp_rank
    group = parallel.attn_cp_group.device_group
    def exchange(x):
        return _transpose_rows(x, n, group)
    grouped = dict(kwargs)
    grouped['cu_seqlens_q'] = torch.arange(0, len(q)+1, n, device=q.device, dtype=torch.int32)
    grouped['seqused_k'] = kwargs['seqused_k'][rank::n].contiguous() + (n-1-rank)
    grouped['block_table'] = kwargs['block_table'][rank::n].contiguous()
    result, _, candidates, lengths = indexer(
        exchange(q), k, exchange(w), topk, candidate_topk_blocks=config.candidate_topk_blocks,
        candidate_block_size=config.candidate_block_size, **grouped)
    assert lengths.numel() == 0
    return exchange(result), exchange(candidates), lengths
