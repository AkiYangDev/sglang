"""Pack and assemble replies from row-sharded Engram tables."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_owned_engram_rows(
    ids,
    weight,
    scale,
    output,
    row_start,
    shard_rows,
    DIM: tl.constexpr,
    SCALES: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    BLOCK_SCALES: tl.constexpr,
):
    reply_row = tl.program_id(0)
    local_row = tl.load(ids + reply_row).to(tl.int64) - row_start
    owned = (local_row >= 0) & (local_row < shard_rows)
    d = tl.arange(0, BLOCK_DIM)
    s = tl.arange(0, BLOCK_SCALES)
    codes = tl.load(weight + local_row * DIM + d, mask=owned & (d < DIM), other=0)
    exponents = tl.load(
        scale + local_row * SCALES + s, mask=owned & (s < SCALES), other=0
    )
    out = output + reply_row * (DIM + SCALES)
    tl.store(out + d, codes, mask=d < DIM)
    tl.store(out + DIM + s, exponents, mask=s < SCALES)


@triton.jit
def _assemble_engram_replies(
    replies,
    reply_slots,
    output,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    DIM: tl.constexpr,
    OWNER_LANES: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
):
    row_column = tl.program_id(0)
    row = row_column // COLS
    column = row_column % COLS
    d = tl.arange(0, BLOCK_DIM)
    reply_width: tl.constexpr = DIM + DIM // SCALE_GROUP if SCALE_GROUP else DIM
    if SCALE_GROUP:
        codes = tl.full((BLOCK_DIM,), 0, tl.uint8)
        scales = tl.full((BLOCK_DIM,), 0, tl.uint8)
    else:
        value = tl.full((BLOCK_DIM,), 0, tl.float32)
    for lane in tl.static_range(OWNER_LANES):
        slot = tl.load(reply_slots + column * OWNER_LANES + lane)
        base = replies + (slot * ROWS + row) * reply_width
        valid = (slot < NUM_SLOTS) & (d < DIM)
        reply = tl.load(base + d, mask=valid, other=0)
        if SCALE_GROUP:
            # Only the owning shard sends bytes for this ID. Merge first so
            # the FP8 row is dequantized once, even when a column spans shards.
            codes |= reply
            scales |= tl.load(base + DIM + d // SCALE_GROUP, mask=valid, other=0)
        else:
            value += reply.to(tl.float32)
    if SCALE_GROUP:
        exponent = scales.to(tl.int32)
        scale = tl.where(
            exponent == 0, 2.0**-127, (exponent << 23).to(tl.float32, bitcast=True)
        )
        value = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale
        # Round to nearest even in integer space, including BF16 subnormals.
        bits = value.to(tl.uint32, bitcast=True)
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).to(tl.uint16)
        is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
        rounded = tl.where(is_nan, (bits >> 16) | 0x0040, rounded)
        # The original assembly sums with positive zero.
        value = tl.where((rounded & 0x7FFF) == 0, 0, rounded).to(tl.uint16)
    tl.store(output + row_column * DIM + d, value, mask=d < DIM)


def pack_fp8_engram_replies(
    ids: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, row_start: int
) -> torch.Tensor:
    """Write each requested row as its FP8 bytes followed by its E8M0 bytes."""
    shard_rows, dim = weight.shape
    scales = scale.shape[1]
    output = ids.new_empty((*ids.shape, dim + scales), dtype=torch.uint8)
    _pack_owned_engram_rows[(ids.numel(),)](
        ids,
        weight.view(torch.uint8),
        scale.view(torch.uint8),
        output,
        row_start,
        shard_rows,
        dim,
        scales,
        triton.next_power_of_2(dim),
        triton.next_power_of_2(scales),
    )
    return output


def assemble_engram_replies(
    replies: torch.Tensor,
    reply_slots: torch.Tensor,
    dim: int,
    *,
    scale_group: int = 0,
) -> torch.Tensor:
    """Assemble BF16 replies or packed FP8/scale rows in token order."""
    num_slots, rows, _ = replies.shape
    columns, owner_lanes = reply_slots.shape
    output = replies.new_empty((rows, columns * dim), dtype=torch.bfloat16)
    _assemble_engram_replies[(rows * columns,)](
        replies,
        reply_slots,
        output.view(torch.uint16) if scale_group else output,
        rows,
        columns,
        dim,
        owner_lanes,
        num_slots,
        triton.next_power_of_2(dim),
        scale_group,
    )
    return output
