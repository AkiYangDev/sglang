"""Rotate normalized V4.1 rows and write the 288-byte FlashMLA cache."""

import tile_kernels
import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from .flashmla_kv_ops.asc.kv_quant import build_reciprocal_table, make_kv_quant_impl
from .flashmla_kv_ops.cache_common import V41_FP4_FORMAT


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _writer(page_size: int, rotary_dim: int, position_dtype: str):
    layout = V41_FP4_FORMAT
    dim = layout.num_elements
    n = T.dynamic("rows")
    pages = T.dynamic("pages")
    max_pos = T.dynamic("max_pos")
    page_pitch = T.dynamic("page_pitch", dtype="int64")
    row_pitch = T.dynamic("row_pitch", dtype="int64")
    cores = tile_kernels.get_num_vec_cores()
    # Use the same E4M3 scale rounding and FP4 tie handling as store_kv_cache.
    _, scales_for_registers, pack = make_kv_quant_impl(
        True, layout.elements_per_sf, layout.sf_format, True, packed_main=True
    )

    @T.prim_func
    def dsv41_rotate_store_main_kv(
        x: T.Tensor((n, dim), T.bfloat16),
        cos: T.Tensor((max_pos, rotary_dim), T.bfloat16),
        sin: T.Tensor((max_pos, rotary_dim), T.bfloat16),
        positions: T.Tensor((n,), position_dtype),
        slots: T.Tensor((n,), T.int32),
        cache: T.StridedTensor((pages, page_size, layout.bytes_per_token),
                               (page_pitch, row_pitch, 1), T.uint8),
    ):
        with T.Kernel(cores) as core:
            # A BF16 vector holds 128 values. Pad its tail for the 64-dim RoPE.
            data = T.alloc_shared((dim + 128 - rotary_dim,), T.bfloat16)
            cos_row = T.alloc_shared((128,), T.bfloat16)
            sin_row = T.alloc_shared((128,), T.bfloat16)
            out = T.alloc_shared((2 * layout.bytes_per_token,), T.float4_e2m1fn)
            raw = T.view(out, (layout.bytes_per_token,), T.uint8)
            for row in T.Persistent([n], cores, core, group_size=1, num_stages=1):
                slot = slots[row]
                if slot >= 0:
                    pos = positions[row]
                    T.copy(x[row, :], data[:dim])
                    T.copy(cos[pos, :], cos_row[:rotary_dim])
                    T.copy(sin[pos, :], sin_row[:rotary_dim])
                    with T.SimdVF():
                        tail = S.vld(data[dim - rotary_dim])
                        even = S.vcvt(tail, T.float32, part=0)
                        odd = S.vcvt(tail, T.float32, part=1)
                        c = S.vcvt(S.vld(cos_row[0]), T.float32, part=0)
                        s = S.vcvt(S.vld(sin_row[0]), T.float32, part=0)
                        re = S.alloc_var(T.float32)
                        im = S.alloc_var(T.float32)
                        re = S.vmul(odd, S.vneg(s))
                        im = S.vmul(odd, c)
                        S.vmula(re, even, c)
                        S.vmula(im, even, s)
                        lo = S.vcvt(re, T.bfloat16, part=0)
                        hi = S.vcvt(im, T.bfloat16, part=1)
                        rotated = S.vor(T.reinterpret(lo, "uint16x128"), T.reinterpret(hi, "uint16x128"))
                        mask16 = S.pset(16)
                        S.vsts(data[dim - rotary_dim], T.reinterpret(rotated, "bfloat16x128"), mask16)
                    with T.SimdVF():
                        values = S.alloc_local((4,), T.bfloat16)
                        for j in T.unroll(4, explicit=True):
                            values[j] = S.vld(data[128 * j])
                        reciprocal = build_reciprocal_table()
                        inv, sf = scales_for_registers(values, reciprocal)
                        lane = T.reinterpret(S.vci(0, T.int32), "uint32x64")
                        # The packed scale primitive interleaves the four source
                        # registers in 0, 2, 1, 3 order within each group.
                        group = S.vshls(S.vshrs(lane, 3), 2)
                        mask32 = S.pset(32)
                        for j in T.unroll(4, explicit=True):
                            scale = S.vselr(inv, S.vadds(group, (j % 2) * 2 + j // 2))
                            code = pack(S.vcvt(values[j], T.float32, part=0),
                                        S.vcvt(values[j], T.float32, part=1), scale)
                            S.vsts(out[j * 128], T.reinterpret(code, "float4_e2m1fnx512"),
                                   mask32, dist="PK4_B32", extent=128)
                        chunk = S.vshrs(lane, 3)
                        order = S.vadd(S.vshls(S.vand(chunk, S.vdup(1, T.uint32)), 1), S.vshrs(chunk, 1))
                        sf_index = S.vadd(S.vshls(S.vand(lane, S.vdup(7, T.uint32)), 2), order)
                        scales = S.vselr(sf, sf_index)
                        scale_mask = S.vcmps(lane, layout.num_scales, op="lt")
                        S.vsts(raw[dim // 2], T.reinterpret(scales, "uint8x256"),
                               scale_mask, dist="PK4_B32", extent=32)
                    T.copy(raw[:], cache[slot // page_size, slot % page_size, :])

    return dsv41_rotate_store_main_kv


def rotate_and_store_main_kv(latent, cos, sin, positions, slots, cache):
    """Preserve every pre-RoPE latent, including rows that skip the KV store."""
    values = latent.view(-1, latent.shape[-1])
    if values.shape[0] != slots.numel() or positions.numel() != slots.numel():
        raise ValueError("Each compressed KV row needs one position and one slot")
    if slots.numel():
        write = _writer(cache.shape[1], cos.shape[1], str(positions.dtype).removeprefix("torch."))
        write(values, cos, sin, positions, slots, cache.squeeze(2))
