"""Layout regression: small exact examples and a 1214 PIL image."""

import json
import torch
from torch.nn import functional as F
from PIL import Image
from reference import args, sg


def info(x, base):
    return dict(
        shape=list(x.shape),
        stride=list(x.stride()),
        offset=x.storage_offset(),
        contiguous=x.is_contiguous(),
        shared=x.untyped_storage().data_ptr() == base.untyped_storage().data_ptr(),
    )


def tiles(x, side):
    c, h, w = x.shape
    split = x.reshape(c, h // side, side, w // side, side)
    order = split.permute(1, 3, 0, 2, 4)
    patches = order.reshape(-1, c, side, side)
    return split, order, patches


def main():
    x = torch.arange(16).view(4, 4)
    y = x.t()
    assert y[1, 2].item() == 9 and x[1, 2].item() == 6
    assert y.contiguous().view(-1).tolist() == y.reshape(-1).tolist()
    assert x.contiguous() is x
    try:
        y.view(-1)
    except RuntimeError:
        failed = True
    else:
        failed = False
    assert failed
    examples = [
        x,
        y,
        x[1:, 1:3],
        x[:, ::2],
        x[:, ::2].view(-1),
        y.reshape(-1),
        y.contiguous(),
    ]
    split, order, tiled = tiles(x[None], 2)
    assert tiled.flatten(1).tolist() == [
        [0, 1, 4, 5],
        [2, 3, 6, 7],
        [8, 9, 12, 13],
        [10, 11, 14, 15],
    ]
    # Distinguish channel-first unfold order from a row-major list of vectors.
    z = torch.arange(18.0).view(3, 3, 2)
    correct = F.unfold(z.permute(2, 0, 1)[None], 3, stride=3)[0].T
    wrong = z.reshape(1, -1)
    assert torch.equal(correct, z.permute(2, 0, 1).reshape(1, -1))
    assert not torch.equal(correct, wrong)
    torch.manual_seed(1214)
    pic = torch.randint(256, (420, 756, 3), dtype=torch.uint8)
    pixels = (pic.float().permute(2, 0, 1) / 255 - 0.5).div(0.5).bfloat16()
    s, o, p = tiles(pixels, 14)
    official, *grid = sg.patchify_image(Image.fromarray(pic.numpy()), args)
    assert grid == [30, 54, 10, 18] and torch.equal(p, official)
    assert torch.equal(p[54], pixels[:, 14:28, :14])
    out = dict(
        small=[info(t, x) for t in examples],
        patches=tiled.flatten(1).tolist(),
        unfold=correct.tolist(),
        wrong=wrong.tolist(),
        real=[info(t, pixels) for t in [pixels, s, o, p, p.flatten(1)]],
        flat_shares_patches=info(p.flatten(1), p)["shared"],
    )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
