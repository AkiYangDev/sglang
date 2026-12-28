"""CPU exercise for DeepSeek V4.1. No checkpoint or accelerator needed."""
import torch
import torch.nn.functional as F


def compare(h, w):
    # Unique values expose permutations even within one 3x3 window.
    c, r = 1024, 3
    x = torch.arange(h * w * c, dtype=torch.float32).view(h, w, c)
    chw = F.pad(x.permute(2, 0, 1), (0, -w % r, 0, -h % r))
    reference = F.unfold(chw.unsqueeze(0), r, stride=r).squeeze(0).T

    grid = F.pad(x, (0, 0, 0, -w % r, 0, -h % r))
    rows, cols = grid.shape[0] // r, grid.shape[1] // r
    windows = grid.view(rows, r, cols, r, c)
    merged = windows.permute(4, 1, 3, 0, 2).reshape(c * r * r, -1).T
    assert torch.equal(reference, merged)
    assert reference.stride() == merged.stride()
    dense = merged.contiguous()
    assert torch.equal(reference, dense)
    print(f"{h}x{w} -> {rows}x{cols}  shape={tuple(merged.shape)}  "
          f"stride={merged.stride()}  contiguous={dense.stride()}")
    return x, reference


if __name__ == "__main__":
    compare(28, 55)
    compare(55, 28)
