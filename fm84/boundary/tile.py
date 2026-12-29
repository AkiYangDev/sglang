"""Bound the intermediate size of an image's per-row feed-forward network."""
from pathlib import Path

file = Path("python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py")
source = file.read_text()
original = """def _mlp(x, mlp):
    return mlp.w2(packed_silu_mul(mlp.w1(x)))"""
replacement = """_MLP_TILE_ROWS = 1024


def _mlp_rows(x, mlp):
    return mlp.w2(packed_silu_mul(mlp.w1(x)))


def _mlp(x, mlp):
    # Individual patch rows are independent after attention and normalization.
    if x.size(0) <= _MLP_TILE_ROWS:
        return _mlp_rows(x, mlp)

    output = torch.empty_like(x)
    for start in range(0, x.size(0), _MLP_TILE_ROWS):
        rows = slice(start, start + _MLP_TILE_ROWS)
        output[rows].copy_(_mlp_rows(x[rows], mlp))
    return output"""
assert source.count(original) == 1
file.write_text(source.replace(original, replacement))
