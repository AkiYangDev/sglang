import torch
def projection(shape, shared):
    # Both projections select the first coordinate. Pack E2M1 pairs low nibble first.
    rows, cols = shape[-2:]
    batch = shape[:-2]
    if shared:
        data = torch.zeros(shape, dtype=torch.uint8, device="npu")
        data[:, 0] = 0x38  # E4M3 1.0
        data = data.view(torch.float8_e4m3fn)
    else:
        data = torch.zeros((*batch, rows, cols // 2), dtype=torch.int8, device="npu")
        data[..., 0] = 0x02  # E2M1 (1, 0)
    # Each int16 contains two E8M0 unit scales, one per 32 values.
    scales = torch.full(
        (*batch, rows, cols // 64), 0x7F7F, dtype=torch.int16, device="npu"
    )
    return data, scales


