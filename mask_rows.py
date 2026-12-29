"""Verify which values can reach each query. CPU, PyTorch only."""

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def read(values, rows, mask=None, causal=False):
    v = torch.tensor(values, dtype=torch.float64).view(1, 1, -1, 1)
    k = torch.zeros_like(v)
    q = k[:, :, :rows]
    return sdpa(q, k, v, attn_mask=mask, is_causal=causal).flatten()


def check(label, actual, expected):
    torch.testing.assert_close(actual, actual.new_tensor(expected))
    print(label, actual.round(decimals=4).tolist())


v = [2, 4, 6, 8, 10, 12, 14]
image = torch.tensor([0, 0, 1, 1])
same_image = image[:, None] == image[None, :]
check("vision", read(v[:4], 4, same_image), [3, 3, 7, 7])
check("vision, no boundary", read(v[:4], 4), [5] * 4)
keep = torch.tensor([[True, True, False]])
check("bool", read([2, 4, 12], 1, keep), [3])
bias = torch.zeros_like(keep, dtype=torch.float64).masked_fill(~keep, -torch.inf)
check("additive", read([2, 4, 12], 1, bias), [3])
e = torch.e
check("float 1/0", read([2, 4, 12], 1, keep.double()), [(6 * e + 12) / (2 * e + 1)])

full = read(v, 7, causal=True)
check("full", full, [2, 3, 4, 5, 6, 7, 8])
q_pos = torch.arange(5, 7)
k_pos = torch.arange(7)
allow = k_pos[None, :] <= q_pos[:, None]
check("suffix", read(v, 2, allow), [7, 8])
torch.testing.assert_close(read(v, 2, allow), full[-2:])
check("suffix, upper left", read(v, 2, causal=True), [2, 3])
check("suffix, unmasked", read(v, 2), [8, 8])
check("single, exact KV", read(v[:6], 1), [7])
check("single, upper left", read(v[:6], 1, causal=True), [2])
check("change future", read(v[:-1] + [140], 2, allow), [7, 26])
check("change future, unmasked", read(v[:-1] + [140], 2), [26, 26])

request = torch.tensor([0] * 5 + [1] * 2)
same_request = request[:, None] == request[None, :]
packed = same_request.tril()
for a in (v[:5], [200] * 5):
    batch = a + [12, 14]
    torch.testing.assert_close(read(batch, 7, packed)[:5], read(a, 5, causal=True))
    check("request B", read(batch, 7, packed)[5:], [12, 13])
    check(
        "request B, global triangle",
        read(batch, 7, causal=True)[5:],
        [(sum(a) + 12) / 6, (sum(a) + 26) / 7],
    )
