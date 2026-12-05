"""Compare complete and request-tiled MQSMLA using live attention inputs."""
from itertools import accumulate
from typing import NamedTuple


class QueryTile(NamedTuple):
    requests: slice
    rows: slice
    cu_q: tuple


def plan_tiles(query_lengths, row_count, row_cap=8192):
    if (
        row_count <= row_cap
        or not query_lengths
        or any(length <= 0 or length > row_cap for length in query_lengths)
        or sum(query_lengths) != row_count
    ):
        return ()
    request_start = row_start = tile_rows = 0
    tiles = []
    for request_id, length in enumerate(query_lengths):
        if tile_rows + length > row_cap:
            tiles.append(
                QueryTile(
                    slice(request_start, request_id),
                    slice(row_start, row_start + tile_rows),
                    (0, *accumulate(query_lengths[request_start:request_id])),
                )
            )
            row_start += tile_rows
            request_start = request_id
            tile_rows = 0
        tile_rows += length
    tiles.append(
        QueryTile(
            slice(request_start, len(query_lengths)),
            slice(row_start, row_count),
            (0, *accumulate(query_lengths[request_start:])),
        )
    )
    return tuple(tiles)


_REQUEST_ARGUMENTS = (
    "ori_block_table",
    "cmp_block_table",
    "seqused_ori_kv",
    "seqused_cmp_kv",
)
_QUERY_ARGUMENTS = (
    "ori_sparse_indices",
    "cmp_sparse_indices",
    "ori_topk_length",
    "cmp_topk_length",
)


def tile_args(kwargs, tile):
    result = kwargs.copy()
    for key in _REQUEST_ARGUMENTS:
        if key in result and result[key] is not None:
            result[key] = result[key][tile.requests]
    for key in _QUERY_ARGUMENTS:
        if key in result:
            result[key] = result[key][tile.rows]
    return result
